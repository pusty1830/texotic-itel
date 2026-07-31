"""Hit the deployed endpoint with an S3 URL and score the result against ground truth.

    python tests/score_s3.py https://itpl.texotic.in \
        https://your-bucket.s3.ap-south-1.amazonaws.com/credit_risk_test_6000.csv
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
TARGET = "default.payment.next.month"
TRUTH = ROOT / "s3_test_files" / "ground_truth_6000.csv"


def main(api: str, s3_url: str) -> int:
    api = api.rstrip("/")

    print(f"POST {api}/predict")
    print(f"  inputFile = {s3_url}\n")
    t0 = time.time()
    r = requests.post(f"{api}/predict", json={"inputFile": s3_url}, timeout=300)
    elapsed = time.time() - t0

    print(f"HTTP {r.status_code} in {elapsed:.2f}s")
    try:
        body = r.json()
    except ValueError:
        print("response was not JSON:\n", r.text[:500])
        return 1
    print(json.dumps(body, indent=2))
    if r.status_code != 200:
        return 1

    out_url = body["data"]["outputFile"]
    print(f"\nGET {out_url}")
    if out_url.startswith("http://127.0.0.1") or "localhost" in out_url:
        print("  !! outputFile points at localhost — set PUBLIC_BASE_URL and restart.")
        return 1

    csv = requests.get(out_url, timeout=300)
    print(f"HTTP {csv.status_code}, {len(csv.content):,} bytes")
    if csv.status_code != 200:
        return 1

    out = pd.read_csv(io.StringIO(csv.text))
    print(f"\noutput: {len(out)} rows x {len(out.columns)} cols")
    print(f"columns: {list(out.columns)}")
    for col in (TARGET, "probability", "risk_level"):
        print(f"  {col:<28} {'present' if col in out.columns else 'MISSING'}")

    if not TRUTH.exists():
        print(f"\n(no ground truth at {TRUTH} — skipping accuracy check)")
        return 0

    truth = pd.read_csv(TRUTH)
    if "ID" not in out.columns:
        print("\n(no ID column in output — cannot join to ground truth)")
        return 0

    m = out[["ID", TARGET, "probability"]].merge(truth, on="ID", suffixes=("_pred", "_true"))
    if len(m) == 0:
        print("\n(no overlapping IDs with ground truth — different file, skipping)")
        return 0

    from sklearn.metrics import (accuracy_score, classification_report,
                                 f1_score, roc_auc_score)

    yt, yp = m[f"{TARGET}_true"], m[f"{TARGET}_pred"]
    print(f"\nscored {len(m)} rows against ground truth")
    print(f"  Accuracy : {accuracy_score(yt, yp):.4f}   (baseline {(yt == 0).mean():.4f})")
    print(f"  F1       : {f1_score(yt, yp):.4f}")
    print(f"  ROC-AUC  : {roc_auc_score(yt, m['probability']):.4f}")
    print()
    print(classification_report(yt, yp, target_names=["No default", "Default"], digits=4))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
