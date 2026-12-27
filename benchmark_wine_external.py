"""Predeclared, external domain-shift benchmark; do not tune against its scores."""
import io
import json
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from scientist_core import read_table, table_bytes, sha256, row_groups
from scientist_agent import CATALOG, fetch_dataset, research, _UciRedirect, _check_uci, MAX_DOWNLOAD

def main():
    spec = CATALOG["wine_quality"]
    red, _, _ = fetch_dataset("wine_quality")
    opener = urllib.request.build_opener(_UciRedirect())
    with opener.open(spec.url, timeout=30) as response:
        _check_uci(response.geturl())
        archive = response.read(MAX_DOWNLOAD + 1)
    if len(archive) > MAX_DOWNLOAD:
        raise ValueError("Archive exceeds size budget")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        member = z.getinfo("winequality-white.csv")
        if member.file_size > MAX_DOWNLOAD:
            raise ValueError("Member exceeds size budget")
        white_raw = z.read(member)
    red_frame = read_table(red)
    white_frame = read_table(white_raw, delimiter=";", min_rows=50)
    overlap = np.isin(row_groups(white_frame.drop(columns=["quality"])),
                      row_groups(red_frame.drop(columns=["quality"])))
    external = table_bytes(white_frame.loc[~overlap])
    provenance = {
        "source": "UCI Wine Quality, white wine samples", "license": "CC BY 4.0", "doi": spec.doi,
        "member_sha256": sha256(white_raw),
        "changes": f"Normalized CSV and excluded {int(overlap.sum())} feature-identical rows overlapping development data.",
        "benchmark_note": "Previously evaluated during development; reruns are reproducibility checks, not new independent final tests."
    }
    print(f"Removed {int(overlap.sum())} overlapping rows before scoring", flush=True)
    _, report, directory = research(
        "Predict wine quality from physicochemical attributes; minimize mean absolute error",
        dataset="wine_quality", external=external, external_provenance=provenance,
        output_root=Path(__file__).resolve().parent / "research_runs", allow_external_reuse=True,
        progress=lambda message: print(message, flush=True))
    print(json.dumps({"run": str(directory), "metrics": report["held_out_metrics"],
                      "selected": report["selected_model"], "llm": report["local_llm"]}, indent=2))

if __name__ == "__main__":
    main()
