#!/usr/bin/env python3
"""Gene-body 5'->3' coverage uniformity QC (--check-coverage) implementing Box 1 Step 1.

Fits exponential 3'-decay rate lambda over core transcript percentiles 10%-90%:
    log(cov(p) + eps) = alpha + lambda * p,   p in [0.10, 0.90]
and assigns Box 1 traffic-light coverage regimes:
    |lambda| < 0.50 : GREEN (Near-Uniform; symmetric trimming safe as conservative default)
    0.50 <= |lambda| < 1.50 : AMBER (Moderate 3'/5' skew; run decay-offset alongside rescue-ref)
    |lambda| >= 1.50 : RED (Strong coverage bias; report closed-form identifiability intervals)
"""
import argparse
import csv
import math
import sys


def fit_decay_lambda(percentiles_100):
    """Fit OLS slope lambda on log(cov + eps) across 10%-90% transcript body bins (pure Python)."""
    if len(percentiles_100) != 100:
        raise ValueError(f"Expected 100 percentile coverage bins, got {len(percentiles_100)}.")
    xs = [i / 100.0 for i in range(10, 91)]
    raw_ys = [max(0.0, float(percentiles_100[i])) for i in range(10, 91)]
    mean_y = sum(raw_ys) / len(raw_ys)
    if mean_y <= 0.0:
        return {"lambda": float("nan"), "ratio_3p_5p": float("nan"), "regime": "RED_ZeroCoverage"}
    eps = max(1e-6, 0.01 * mean_y)
    ys = [math.log(y + eps) for y in raw_ys]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    lam = num / den if den > 0 else 0.0

    cov_5p = sum(percentiles_100[10:30]) / 20.0
    cov_3p = sum(percentiles_100[70:90]) / 20.0
    ratio = (cov_3p + eps) / (cov_5p + eps)

    if abs(lam) < 0.50:
        regime = "GREEN_NearUniform"
    elif abs(lam) < 1.50:
        regime = "AMBER_ModerateSkew"
    else:
        regime = "RED_StrongSkew_FlagTier2"
    return {"lambda": round(lam, 4), "ratio_3p_5p": round(ratio, 4), "regime": regime}


def audit_rseqc_table(rseqc_txt, out_tsv):
    """Parse RSeQC geneBody_coverage.txt (sample rows x 100 percentile columns) and emit Box 1 QC."""
    results = []
    with open(rseqc_txt, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if not header or len(header) < 101:
            raise ValueError("Input must be RSeQC geneBody_coverage.txt with 1 sample column + 100 bin columns.")
        for row in reader:
            if len(row) < 101:
                continue
            sample = row[0].strip()
            bins = [float(x) for x in row[1:101]]
            res = fit_decay_lambda(bins)
            results.append({"sample_id": sample, **res})

    with open(out_tsv, "w", encoding="utf-8", newline="\n") as ofh:
        w = csv.DictWriter(ofh, fieldnames=["sample_id", "lambda", "ratio_3p_5p", "regime"], delimiter="\t")
        w.writeheader()
        w.writerows(results)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="polyheb-audit v3.0.0 --check-coverage: Box 1 Step 1 gene-body coverage uniformity QC."
    )
    ap.add_argument("--rseqc", required=True, help="RSeQC geneBody_coverage.txt table (sample + 100 percentile bins).")
    ap.add_argument("--out", required=True, help="Output QC table (TSV).")
    args = ap.parse_args(argv)
    res = audit_rseqc_table(args.rseqc, args.out)
    print(f"[polyheb --check-coverage] Audited {len(res)} libraries -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
