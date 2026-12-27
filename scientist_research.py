"""Bounded public scholarly and dataset discovery. No uploaded data is sent."""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser

from scientist_core import MAX_BYTES, MAX_FEATURES, MAX_ROWS, read_table, table_bytes, prepare, sha256

UCI = "archive.ics.uci.edu"
CROSSREF = "api.crossref.org"
DOI = re.compile(r"^10\.\d{4,9}/[^\s<>\"?#]+$", re.I)
PUBLIC_QUERY_MAX = 100
API_LIMIT = 1_500_000


def clean(value, limit=250):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(value or ""))).split())[:limit]



# Narrow, explainable topic checks. These catch obvious mismatches, not all semantic ones.
TOPIC_PATTERNS = {
    "car": r"\b(?:cars?|automobiles?|vehicles?|car acceptability)\b",
    "banknote": r"\b(?:banknotes?|currency|counterfeit notes?)\b",
    "digits": r"\b(?:handwritten|handwriting|digits?)\b",
    "ionosphere": r"\b(?:ionosphere|ionospheric)\b",
    "rice": r"\b(?:rice|cammeo|osmancik)\b",
    "chess": r"\bchess\b",
    "concrete": r"\bconcrete\b",
    "airfoil": r"\bairfoil\b",
    "real estate": r"\b(?:real estate|house prices?|house valuation|property valuation|property prices?)\b",
    "wine_quality": r"\bwine\b",
    "abalone": r"\b(?:abalone|shellfish)\b",
    "glass": r"\bglass\b",
    "textile": r"\b(?:textiles?|fabric|cloth)\b",
}

def goal_topic(text):
    hits=[name for name,pattern in TOPIC_PATTERNS.items() if re.search(pattern,str(text or ""),re.I)]
    return hits[0] if len(hits)==1 else None

def goal_alignment_error(goal, other, label="dataset"):
    a,b=goal_topic(goal),goal_topic(other)
    if a and b and a!=b:
        return f"Goal appears to concern {a.replace('_',' ')}, but the selected {label} concerns {b.replace('_',' ')}. Choose matching data and research keywords."
    return None

def check_goal_alignment(goal, other, label="dataset"):
    error=goal_alignment_error(goal,other,label)
    if error: raise ValueError(error)

def query_text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > PUBLIC_QUERY_MAX:
        raise ValueError("Provide 1-100 characters of nonconfidential public search keywords.")
    if any(ord(c) < 32 for c in value):
        raise ValueError("Search keywords must be single-line text")
    return value.strip()


def check_url(url, host):
    p = urllib.parse.urlsplit(url)
    if (p.scheme != "https" or p.netloc != host or p.username or p.password
            or p.fragment or not p.path.startswith("/")):
        raise ValueError("Only the named public HTTPS API host is allowed")
    return p


class FixedHostRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, host):
        self.host = host

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.host)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, host, limit=API_LIMIT):
    check_url(url, host)
    opener = urllib.request.build_opener(FixedHostRedirect(host))
    request = urllib.request.Request(url, headers={"User-Agent": "Local-AI-Scientist/3.0",
                                                   "Accept-Encoding": "identity"})
    with opener.open(request, timeout=18) as resp:
        check_url(resp.geturl(), host)
        raw = resp.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Public response exceeds safety size limit")
    return raw


def json_api(url, host, fetcher=fetch):
    result = json.loads(fetcher(url, host))
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object from public API")
    return result


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def find_papers(keywords, fetcher=fetch):
    keywords = query_text(keywords)
    params = urllib.parse.urlencode({"query.bibliographic": keywords, "rows": 6,
        "filter": "type:journal-article,type:proceedings-article", "select": "DOI,title,author,published,abstract,type,container-title"})
    result = json_api("https://" + CROSSREF + "/works?" + params, CROSSREF, fetcher)
    papers = []
    seen = set()
    for item in result.get("message", {}).get("items", [])[:6]:
        doi = item.get("DOI")
        if not isinstance(doi, str) or not DOI.fullmatch(doi) or doi.lower() in seen:
            continue
        title = clean((item.get("title") or [""])[0], 220)
        if not title or item.get("type") not in ("journal-article", "proceedings-article"):
            continue
        seen.add(doi.lower())
        abstract = clean(item.get("abstract"), 1800)
        dates = (item.get("published") or {}).get("date-parts") or [[]]
        year = dates[0][0] if dates[0] and isinstance(dates[0][0], int) else None
        authors = [clean(a.get("family"), 60) for a in (item.get("author") or [])[:3] if isinstance(a, dict)]
        papers.append({"id": "P" + str(len(papers)+1), "doi": doi, "url": "https://doi.org/" + doi,
                       "title": title, "year": year, "authors": authors,
                       "journal": clean((item.get("container-title") or [""])[0], 100),
                       "abstract_available": bool(abstract), "abstract": abstract})
    return papers


METHOD_PATTERNS = {
    "kernel": r"\b(?:support vector (?:machine|regression)|svm|svr|kernel methods?)\b",
    "neighbors": r"\b(?:k[- ]?nearest neighbou?rs?|knn)\b",
    "forest": r"\b(?:random forests?|extra trees?|extremely randomized trees?)\b",
    "linear": r"\b(?:logistic regression|linear regression|ridge regression)\b",
    "poly": r"\b(?:polynomial (?:features?|regression|kernel)|feature interactions?)\b",
    "boosting": r"\b(?:gradient boosting|adaboost|xgboost|lightgbm)\b",
    "neural": r"\b(?:neural networks?|deep learning|convolutional networks?)\b",
}

def method_mentions(paper):
    """Explicit lexical evidence only; this does not infer a method's performance."""
    return [name for name,pattern in METHOD_PATTERNS.items()
            if re.search(pattern,paper.get("abstract",""),re.I)]

def public_citations(papers):
    # Only bibliographic facts and method mention tags, never republish publisher abstracts.
    return [dict({k:v for k,v in p.items() if k!="abstract"},abstract_method_mentions=method_mentions(p)) for p in papers]


def dataset_search(keywords, fetcher=fetch):
    keywords = query_text(keywords)
    url = "https://" + UCI + "/api/datasets/list?" + urllib.parse.urlencode({"search": keywords, "Python": "true"})
    result = json_api(url, UCI, fetcher)
    if result.get("status") != 200 or not isinstance(result.get("data"), list):
        raise ValueError("UCI dataset search failed")
    choices = []
    for item in result["data"][:8]:
        if type(item.get("id")) is int and 0 < item["id"] < 100000 and item.get("name"):
            choices.append({"id": item["id"], "name": clean(item["name"], 150)})
    return choices


class LicenseAnchor(HTMLParser):
    """Match the repository's explicit CC-BY 4.0 license hyperlink and label."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.active = False
        self.label = ""
        self.found = False

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            self.active = href.rstrip("/") in {
                "https://creativecommons.org/licenses/by/4.0",
                "https://creativecommons.org/licenses/by/4.0/legalcode"}
            self.label = ""

    def handle_data(self, data):
        if self.active:
            self.label += data

    def handle_endtag(self, tag):
        if tag == "a":
            if self.active and "creative commons attribution 4.0" in self.label.casefold():
                self.found = True
            self.active = False


def open_uci_dataset(dataset_id, task, fetcher=fetch):
    if type(dataset_id) is not int or not 0 < dataset_id < 100000 or task not in ("classification", "regression"):
        raise ValueError("Invalid UCI dataset ID or prediction task")
    result = json_api(f"https://{UCI}/api/dataset?id={dataset_id}", UCI, fetcher)
    m = result.get("data")
    if result.get("status") != 200 or not isinstance(m, dict) or m.get("uci_id") != dataset_id:
        raise ValueError("UCI metadata does not match requested dataset")
    if task.capitalize() not in (m.get("tasks") or []):
        raise ValueError("Publisher does not list the selected supervised task")
    if type(m.get("num_instances")) is not int or not 50 <= m["num_instances"] <= MAX_ROWS:
        raise ValueError("Dataset has unsupported row count (50-10,000)")
    if not isinstance(m.get("additional_info"), dict):
        raise ValueError("Dataset does not provide sufficient metadata")
    info = m["additional_info"]
    if info.get("recommended_data_splits"):
        raise ValueError("Publisher recommends a split; use explicitly prepared development and external CSV files")
    if info.get("sensitive_data") and str(info["sensitive_data"]).strip().casefold() not in ("no", "none", "not applicable", "n/a"):
        raise ValueError("Publisher reports potentially sensitive data; use a separately rights-reviewed local dataset")
    url = m.get("repository_url") or ""
    page = check_url(url, UCI)
    if not re.fullmatch(r"/dataset/" + str(dataset_id) + r"/[^/]+/?", page.path) or page.query:
        raise ValueError("Unexpected UCI dataset page path")
    doi = m.get("dataset_doi")
    if not isinstance(doi, str) or not DOI.fullmatch(doi):
        raise ValueError("Dataset DOI missing or invalid")
    # Only standardized single-file official CSV exports; no arbitrary URL or archive extraction.
    csv_url = f"https://{UCI}/static/public/{dataset_id}/data.csv"
    if m.get("data_url") != csv_url:
        raise ValueError("No supported publisher-provided standardized CSV")
    license_check = LicenseAnchor()
    license_check.feed(fetcher(url, UCI, 3_000_000).decode("utf-8"))
    if not license_check.found:
        raise ValueError("Explicit CC BY 4.0 license not verified on the repository page")
    variables = m.get("variables") or []
    if not isinstance(variables, list) or any(not isinstance(v, dict) for v in variables):
        raise ValueError("No structured variable metadata")
    names = [v.get("name") for v in variables]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(names) != len(set(names)):
        raise ValueError("Metadata has ambiguous column names")
    features = [v["name"] for v in variables if v.get("role") == "Feature"]
    targets = [v["name"] for v in variables if v.get("role") == "Target"]
    ids = [v["name"] for v in variables if v.get("role") == "ID"]
    if len(targets) != 1 or not 1 <= len(features) <= MAX_FEATURES:
        raise ValueError("Automatic runs require a single declared target and 1-64 features")
    if m.get("target_col") != targets:
        raise ValueError("Conflicting target metadata")
    raw = fetcher(csv_url, UCI, MAX_BYTES)
    frame = read_table(raw, min_rows=50)
    if len(frame) != m["num_instances"] or set(frame) != set(names):
        raise ValueError("CSV rows or schema do not match publisher metadata")
    # Ids/other columns never become predictors; repeated explicit IDs require domain-aware grouping.
    group = None
    repeated = [n for n in ids if frame[n].duplicated().any()]
    if repeated:
        if len(repeated) != 1 or frame[repeated[0]].isna().any():
            raise ValueError("Multiple or incomplete dependent identifiers: upload a reviewed dataset")
        group = repeated[0]
    data = table_bytes(frame[features + ([group] if group else []) + targets])
    prepare(data, targets[0], task)
    provenance = {"source": clean(m.get("name"), 150), "repository": url, "dataset_id": dataset_id,
                  "doi": "https://doi.org/" + doi, "creators": [clean(c, 100) for c in (m.get("creators") or [])[:15]],
                  "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                  "license_evidence": "Explicit CC BY 4.0 link and label verified on UCI page",
                  "download_url": csv_url, "original_sha256": sha256(raw),
                  "retrieved_utc": utc_now(), "target": targets[0], "excluded_columns": [n for n in names if n not in features + targets + ([group] if group else [])],
                  "caveat": "Repository license statement is evidence, not a guarantee of upstream rights or absence of sensitive data; domain and rights review remain required."}
    return data, targets[0], group, provenance



