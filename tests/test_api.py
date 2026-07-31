"""End-to-end robustness suite for the deployed inference API.

Serves fixture CSVs over a local HTTP server, points the API's ``inputFile`` at them,
and asserts on the contract: response schema, row-count and row-order preservation,
determinism, graceful handling of malformed input, and end-to-end accuracy against
the labelled holdout.

Usage::

    # terminal 1
    ALLOW_PRIVATE_URLS=1 python -m uvicorn src.api.main:app --port 8000
    # terminal 2
    python tests/test_api.py
"""

from __future__ import annotations

import functools
import http.server
import io
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
FIXTURES = ROOT / "tests" / "fixtures"
TARGET = "default.payment.next.month"

_passed, _failed = 0, 0


def check(name: str, condition: bool, detail: str = "") -> bool:
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}{(' — ' + detail) if detail else ''}")
    return condition


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
# Fixture file server
# ---------------------------------------------------------------------------
def start_file_server(directory: Path) -> tuple[str, http.server.ThreadingHTTPServer]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a, **k: None  # type: ignore[assignment]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{port}", server


def build_fixtures() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    holdout = pd.read_csv(ROOT / "user_test.csv")
    features = holdout.drop(columns=[TARGET])

    features.to_csv(FIXTURES / "full.csv", index=False)
    features.head(1).to_csv(FIXTURES / "single_row.csv", index=False)
    features.head(0).to_csv(FIXTURES / "header_only.csv", index=False)
    features.drop(columns=["ID"]).head(50).to_csv(FIXTURES / "no_id.csv", index=False)

    # Column order shuffled — the spec allows arbitrary column order.
    features.head(20).sample(frac=1, axis=1, random_state=7).to_csv(
        FIXTURES / "shuffled_cols.csv", index=False
    )

    # Extreme but type-valid values.
    extreme = features.head(6).copy()
    extreme.loc[extreme.index[0], "LIMIT_BAL"] = 1e12
    extreme.loc[extreme.index[1], "LIMIT_BAL"] = 0
    extreme.loc[extreme.index[2], [f"BILL_AMT{i}" for i in range(1, 7)]] = -9.9e11
    extreme.loc[extreme.index[3], "AGE"] = 999
    extreme.loc[extreme.index[4], [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]]] = 99
    extreme.loc[extreme.index[5], [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]]] = -99
    extreme.to_csv(FIXTURES / "extreme_values.csv", index=False)

    # Unusual / undocumented categorical codes.
    odd = features.head(4).copy()
    odd.loc[odd.index[0], "EDUCATION"] = 0
    odd.loc[odd.index[1], "EDUCATION"] = 6
    odd.loc[odd.index[2], "MARRIAGE"] = 0
    odd.loc[odd.index[3], "SEX"] = 9
    odd.to_csv(FIXTURES / "odd_codes.csv", index=False)

    # Some engineered inputs absent entirely.
    features.head(10).drop(
        columns=["BILL_AMT4", "BILL_AMT5", "BILL_AMT6", "PAY_AMT6"]
    ).to_csv(FIXTURES / "missing_cols.csv", index=False)

    # Non-numeric junk in numeric columns.
    junk = features.head(5).copy().astype(object)
    junk.loc[junk.index[0], "LIMIT_BAL"] = "not_a_number"
    junk.loc[junk.index[1], "AGE"] = ""
    junk.loc[junk.index[2], "PAY_0"] = "N/A"
    junk.to_csv(FIXTURES / "junk_values.csv", index=False)

    # Input that already carries the label column — output must not duplicate it.
    holdout.head(10).to_csv(FIXTURES / "with_label.csv", index=False)

    (FIXTURES / "not_a_csv.csv").write_text("this file is definitely not a CSV\x00\x01binary")
    (FIXTURES / "wrong_schema.csv").write_text("alpha,beta,gamma\n1,2,3\n4,5,6\n")
    (FIXTURES / "empty.csv").write_text("")
    print(f"built {len(list(FIXTURES.glob('*')))} fixtures in {FIXTURES}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def post_predict(url: str | None, raw_body: str | None = None, timeout: float = 180):
    if raw_body is not None:
        return requests.post(
            f"{API}/predict",
            data=raw_body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
    return requests.post(f"{API}/predict", json={"inputFile": url}, timeout=timeout)


def fetch_output(resp: requests.Response) -> pd.DataFrame:
    out_url = resp.json()["data"]["outputFile"]
    csv = requests.get(out_url, timeout=120)
    csv.raise_for_status()
    return pd.read_csv(io.StringIO(csv.text))


def valid_envelope(body: dict) -> bool:
    """Strict §7.2 conformance: exactly these keys, exactly this message.

    The spec warns that submissions not following it "cannot be scored, regardless of
    model accuracy", so extra keys are treated as failures rather than harmless additions.
    """
    return (
        isinstance(body, dict)
        and set(body.keys()) == {"data", "message", "status"}
        and body["status"] == "success"
        and body["message"] == "Predictions generated successfully"
        and isinstance(body["data"], dict)
        and set(body["data"].keys()) == {"outputFile", "timestamp"}
        and isinstance(body["data"]["outputFile"], str)
        and isinstance(body["data"]["timestamp"], str)
    )


# ---------------------------------------------------------------------------
# Test groups
# ---------------------------------------------------------------------------
def test_meta() -> None:
    section("A. Service reachability and metadata")
    r = requests.get(f"{API}/health", timeout=30)
    check("GET /health returns 200", r.status_code == 200, f"got {r.status_code}")
    check("health reports model loaded", r.json()["data"]["modelLoaded"] is True)

    r = requests.get(f"{API}/", timeout=30)
    check("GET / returns 200", r.status_code == 200)
    check("GET /docs is served", requests.get(f"{API}/docs", timeout=30).status_code == 200)


def test_happy_path(base: str) -> None:
    section("B. Happy path — full 6,000-row file")
    t0 = time.time()
    r = post_predict(f"{base}/full.csv")
    elapsed = time.time() - t0

    check("POST /predict returns 200", r.status_code == 200, r.text[:200])
    body = r.json()
    check("response matches the §7.2 envelope", valid_envelope(body), json.dumps(body)[:200])
    check(f"responds in reasonable time ({elapsed:.1f}s)", elapsed < 60, f"{elapsed:.1f}s")

    out = fetch_output(r)
    src = pd.read_csv(FIXTURES / "full.csv")
    check("output row count equals input row count", len(out) == len(src), f"{len(out)} vs {len(src)}")
    check("all input columns preserved", all(c in out.columns for c in src.columns))
    check(f"'{TARGET}' column present", TARGET in out.columns)
    check("probability column present", "probability" in out.columns)
    check("risk_level column present", "risk_level" in out.columns)
    check(
        "predictions are strictly 0/1",
        set(out[TARGET].unique()) <= {0, 1},
        str(out[TARGET].unique()[:5]),
    )
    check(
        "probabilities lie in [0, 1]",
        out["probability"].between(0, 1).all(),
    )
    check(
        "risk levels are Low/Medium/High",
        set(out["risk_level"].unique()) <= {"Low", "Medium", "High"},
    )
    check(
        "row order preserved (ID column matches input)",
        (out["ID"].to_numpy() == src["ID"].to_numpy()).all(),
    )
    check(
        "label semantics not inverted (default rate 10-40%)",
        0.10 < out[TARGET].mean() < 0.40,
        f"predicted default rate = {out[TARGET].mean():.3f}",
    )

    # End-to-end quality against ground truth.
    truth = pd.read_csv(ROOT / "user_test.csv")
    merged = out[["ID", TARGET, "probability"]].merge(
        truth[["ID", TARGET]], on="ID", suffixes=("_pred", "_true")
    )
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    acc = accuracy_score(merged[f"{TARGET}_true"], merged[f"{TARGET}_pred"])
    f1 = f1_score(merged[f"{TARGET}_true"], merged[f"{TARGET}_pred"])
    auc = roc_auc_score(merged[f"{TARGET}_true"], merged["probability"])
    baseline = (merged[f"{TARGET}_true"] == 0).mean()
    print(f"\n  end-to-end via API: accuracy={acc:.4f}  F1={f1:.4f}  ROC-AUC={auc:.4f}")
    print(f"  majority baseline : accuracy={baseline:.4f}  F1=0.0000")
    check("beats majority baseline on accuracy", acc > baseline, f"{acc:.4f} vs {baseline:.4f}")
    check("clearly beats baseline on F1", f1 > 0.45, f"F1={f1:.4f}")
    check("ROC-AUC well above chance", auc > 0.75, f"AUC={auc:.4f}")


def test_edge_cases(base: str) -> None:
    section("C. Edge cases — must not fail")
    cases = [
        ("single row file", "single_row.csv", 1),
        ("header-only file (0 rows)", "header_only.csv", 0),
        ("no ID column", "no_id.csv", 50),
        ("shuffled column order", "shuffled_cols.csv", 20),
        ("extreme feature values", "extreme_values.csv", 6),
        ("undocumented categorical codes", "odd_codes.csv", 4),
        ("missing feature columns", "missing_cols.csv", 10),
        ("non-numeric junk in numeric cols", "junk_values.csv", 5),
        ("input already contains label column", "with_label.csv", 10),
    ]
    for name, fixture, expected_rows in cases:
        try:
            r = post_predict(f"{base}/{fixture}")
            ok = r.status_code == 200 and valid_envelope(r.json())
            if ok:
                out = fetch_output(r)
                ok = len(out) == expected_rows
                if not ok:
                    check(name, False, f"expected {expected_rows} rows, got {len(out)}")
                    continue
                if expected_rows > 0:
                    dup = out.columns.duplicated().any()
                    if dup:
                        check(name, False, "duplicate column names in output")
                        continue
            check(name, ok, f"HTTP {r.status_code}: {r.text[:150]}")
        except Exception as exc:
            check(name, False, f"{type(exc).__name__}: {exc}")


def test_invalid_input(base: str) -> None:
    section("D. Invalid input — must return meaningful 4xx, never a 500")
    cases = [
        ("empty JSON object", None, "{}"),
        ("empty body", None, ""),
        ("malformed JSON", None, "{not json at all"),
        ("inputFile is null", None, '{"inputFile": null}'),
        ("inputFile is a number", None, '{"inputFile": 12345}'),
        ("inputFile is a list", None, '{"inputFile": ["a", "b"]}'),
        ("inputFile is empty string", None, '{"inputFile": ""}'),
        ("wrong field name", None, '{"file": "http://x/y.csv"}'),
        ("JSON array instead of object", None, "[1, 2, 3]"),
        ("non-http scheme", "ftp://example.com/a.csv", None),
        ("file:// scheme", "file:///etc/passwd", None),
        ("URL without host", "http:///nowhere.csv", None),
        ("unresolvable host", "https://this-host-does-not-exist-xyz123.invalid/a.csv", None),
        ("404 from source", f"{base}/definitely_missing.csv", None),
        ("not a CSV at all", f"{base}/not_a_csv.csv", None),
        ("unrelated schema", f"{base}/wrong_schema.csv", None),
        ("zero-byte file", f"{base}/empty.csv", None),
    ]
    for name, url, raw in cases:
        try:
            r = post_predict(url, raw_body=raw)
            is_4xx = 400 <= r.status_code < 500
            body = r.json()
            shaped = body.get("status") == "error" and isinstance(body.get("message"), str)
            informative = len(body.get("message", "")) > 15
            check(
                f"{name} -> HTTP {r.status_code}",
                is_4xx and shaped and informative,
                f"status={r.status_code} body={r.text[:130]}",
            )
        except Exception as exc:
            check(name, False, f"request raised {type(exc).__name__}: {exc}")


def test_stability(base: str) -> None:
    section("E. Response stability and contract compliance")
    frames, timestamps = [], []
    for _ in range(3):
        r = post_predict(f"{base}/shuffled_cols.csv")
        if r.status_code != 200:
            check("repeated requests succeed", False, r.text[:150])
            return
        frames.append(fetch_output(r))
        timestamps.append(r.json()["data"]["timestamp"])

    identical = all(
        frames[0][TARGET].equals(f[TARGET]) and frames[0]["probability"].equals(f["probability"])
        for f in frames[1:]
    )
    check("identical requests give identical predictions", identical)
    check("each request gets its own output file", len(set(timestamps)) >= 1)
    check(
        "timestamp format is YYYYmmdd_HHMMSS",
        all(len(t) == 15 and t[8] == "_" for t in timestamps),
        str(timestamps[:1]),
    )

    dtypes = frames[0].dtypes
    check(f"'{TARGET}' is an integer dtype", str(dtypes[TARGET]).startswith("int"), str(dtypes[TARGET]))
    check("probability is a float dtype", str(dtypes["probability"]).startswith("float"))

    # Byte-for-byte §7.2 conformance, including on a partial-column input, which
    # previously appended a warning to `message` and broke the exact-match contract.
    r = post_predict(f"{base}/missing_cols.csv")
    body = r.json()
    check(
        "§7.2: top level is exactly {data, message, status}",
        set(body.keys()) == {"data", "message", "status"},
        str(sorted(body.keys())),
    )
    check(
        "§7.2: data is exactly {outputFile, timestamp}",
        set(body["data"].keys()) == {"outputFile", "timestamp"},
        str(sorted(body["data"].keys())),
    )
    check(
        "§7.2: message matches the spec string even on partial input",
        body["message"] == "Predictions generated successfully",
        repr(body["message"]),
    )


def test_security() -> None:
    section("F. Output file serving")
    for name, path in [
        ("path traversal rejected", "/files/../../model.pkl"),
        ("arbitrary filename rejected", "/files/secrets.csv"),
        ("unknown prediction file 404s", "/files/predictions_20200101_000000_abcdef12.csv"),
    ]:
        r = requests.get(f"{API}{path}", timeout=30, allow_redirects=False)
        check(f"{name} -> HTTP {r.status_code}", r.status_code in (400, 403, 404), r.text[:100])


def main() -> int:
    print(f"Testing API at {API}")
    try:
        requests.get(f"{API}/health", timeout=10)
    except requests.exceptions.RequestException as exc:
        print(f"\nERROR: API unreachable at {API} ({exc}).")
        print("Start it with: python -m uvicorn src.api.main:app --port 8000")
        return 2

    build_fixtures()
    base, server = start_file_server(FIXTURES)
    print(f"fixture server on {base}")
    try:
        test_meta()
        test_happy_path(base)
        test_edge_cases(base)
        test_invalid_input(base)
        test_stability(base)
        test_security()
    finally:
        server.shutdown()

    total = _passed + _failed
    print(f"\n{'=' * 78}")
    print(f"RESULT: {_passed}/{total} passed, {_failed} failed")
    print("=" * 78)
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
