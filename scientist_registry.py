"""Local run registry and a conservative external-evaluation reuse guard."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
import re
import sqlite3
import uuid
from pathlib import Path

import joblib
import sklearn

from scientist_core import read_table, row_groups, sha256

MAX_REPORT = 2_000_000
MAX_MODEL = 200_000_000
RUN_ID = re.compile(r"^[0-9a-f]{32}$")


def _safe_run(root: Path, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    base = root.resolve()
    directory = root / run_id
    if not directory.is_dir() or directory.is_symlink() or directory.resolve().parent != base:
        raise ValueError("Run directory is missing or outside registry")
    return directory


def _safe_file(directory: Path, name: str, size: int) -> Path:
    target = directory / name
    if not target.is_file() or target.is_symlink() or target.resolve().parent != directory.resolve():
        raise ValueError("Run artifact is absent or outside its run directory")
    if target.stat().st_size > size:
        raise ValueError("Run artifact exceeds size limit")
    return target


def read_report(root: Path, run_id: str):
    directory = _safe_run(root, run_id)
    path = _safe_file(directory, "report.json", MAX_REPORT)
    report = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("schema_version") != 2
            or not isinstance(report.get("plan"), dict) or not isinstance(report.get("held_out_metrics"), dict)):
        raise ValueError("Unsupported report schema")
    return report


def list_runs(root: Path):
    if not root.is_dir():
        return []
    records = []
    for item in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not RUN_ID.fullmatch(item.name):
            continue
        try:
            report = read_report(root, item.name)
            records.append((item.name, report))
        except (OSError, ValueError, TypeError):
            # An incomplete/corrupted run is never silently loaded as a model.
            continue
    return records[:100]


def verified_model_file(root: Path, run_id: str):
    directory = _safe_run(root, run_id)
    report = read_report(root, run_id)
    path = _safe_file(directory, "model.joblib", MAX_MODEL)
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != report.get("model_sha256"):
        raise ValueError("Model hash mismatch; do not load it")
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(_safe_file(directory, "manifest.json", MAX_REPORT).read_text(encoding="utf-8"))
        expected = manifest.get("sha256", {})
        if manifest.get("run_id") != run_id or expected.get("model.joblib") != digest:
            raise ValueError("Export manifest model integrity mismatch")
        for name in ("report.json", "report.md"):
            if sha256(_safe_file(directory, name, MAX_REPORT).read_bytes()) != expected.get(name):
                raise ValueError("Export manifest report integrity mismatch")
    return path, report


def load_trusted_run(root: Path, run_id: str, *, trusted=False):
    """Explicit trust is still required: a matching hash is integrity, not authenticity."""
    if not trusted:
        raise ValueError("Only load trusted, locally generated joblib models")
    path, report = verified_model_file(root, run_id)
    if report.get("versions", {}).get("scikit-learn") != sklearn.__version__:
        raise ValueError("scikit-learn version differs from the saved experiment")
    # Read and hash the very same bytes that joblib will deserialize.
    import io
    raw = path.read_bytes()
    if sha256(raw) != report["model_sha256"]:
        raise ValueError("Model changed after verification")
    return joblib.load(io.BytesIO(raw)), report


def evaluation_fingerprint(data: bytes, target: str, group_column=None):
    table = read_table(data, min_rows=50)
    if target not in table:
        raise ValueError("External target missing")
    excluded = [target] + ([group_column] if group_column else [])
    if any(c not in table for c in excluded):
        raise ValueError("External target or group column missing")
    features = table.drop(columns=excluded)
    # Ignore column order, row order and labels. Reordering or relabelling the
    # same external feature population does not make it an independent test.
    features = features[sorted(features.columns)]
    groups = sorted(set(int(v) for v in row_groups(features)))
    payload = json.dumps({"columns": list(features.columns), "feature_groups": groups},
                         ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return sha256(payload)


def reserve_external(root: Path, data: bytes, target: str, *, allow_reuse=False, group_column=None):
    """Atomically record an external set before its results can be accessed.

    'First use' means first use known to this registry, never proof that the
    dataset was untouched outside this workspace. Failed attempts are recorded
    conservatively and require an explicit repeat override.
    """
    fingerprint = evaluation_fingerprint(data, target, group_column)
    raw_hash = sha256(data)
    root.mkdir(parents=True, exist_ok=True)
    previous = any(report.get("external_sha256") == raw_hash or report.get("evaluation_fingerprint") == fingerprint
                   for _, report in list_runs(root))
    db = root / "evaluation_registry.sqlite3"
    with closing(sqlite3.connect(db, timeout=10, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS external_attempts ("
                     "fingerprint TEXT NOT NULL, source_hash TEXT NOT NULL, attempt TEXT PRIMARY KEY)")
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT 1 FROM external_attempts WHERE fingerprint=? OR source_hash=? LIMIT 1",
                           (fingerprint, raw_hash)).fetchone()
        reused = bool(previous or row)
        if reused and not allow_reuse:
            conn.execute("ROLLBACK")
            raise ValueError("This external feature population has already been evaluated or reserved. "
                             "Use new untouched data, or explicitly permit reuse for reproducibility only.")
        receipt = uuid.uuid4().hex
        conn.execute("INSERT INTO external_attempts VALUES (?,?,?)", (fingerprint, raw_hash, receipt))
        conn.execute("COMMIT")
    return {"evaluation_fingerprint": fingerprint, "evaluation_receipt": receipt,
            "evaluation_status": "external_reuse_development" if reused else "external_first_use_local_registry",
            "evaluation_warning": "Registry tracks local attempts only; independent use outside this workspace cannot be verified."}
