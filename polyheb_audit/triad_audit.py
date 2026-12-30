#!/usr/bin/env python3
"""Hexaploid (6x A-B-D) triad screening, zero-UTR guard, and directional cosine audit (v3.0.0).

Fixes over v2.0.1:
  - Updated section reference cleanly to Methods 6.
  - Added defensive clamping/validation for negative or NaN UTR inputs.
  - Clarified exact inner-product definition of toward_longest_utr (cos_align > 0 against centered UTR vector).
"""
import argparse
import sys
import numpy as np
import pandas as pd

__version__ = "3.0.0"

SCIENCE2018_CENTROIDS = {
    "Balanced":     np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
    "A_dominant":   np.array([1.0, 0.0, 0.0]),
    "B_dominant":   np.array([0.0, 1.0, 0.0]),
    "D_dominant":   np.array([0.0, 0.0, 1.0]),
    "A_suppressed": np.array([0.0, 0.5, 0.5]),
    "B_suppressed": np.array([0.5, 0.0, 0.5]),
    "D_suppressed": np.array([0.5, 0.5, 0.0]),
}
CENTROID_NAMES = list(SCIENCE2018_CENTROIDS.keys())
CENTROID_MAT = np.vstack([SCIENCE2018_CENTROIDS[k] for k in CENTROID_NAMES])


def to_ternary_simplex(a, b, d):
    """Normalize non-negative (A, B, D) expression arrays to ternary simplex rows."""
    pts = np.column_stack([a, b, d]).astype(float)
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    pts = np.maximum(pts, 0.0)
    row_sums = pts.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0.0, pts / np.maximum(row_sums, 1e-12), 1.0 / 3.0)


def classify_triads_science2018(a, b, d):
    """Assign each 1:1:1 triad to its nearest Ramirez-Gonzalez et al. (Science 2018) centroid."""
    pts = to_ternary_simplex(a, b, d)
    dists = np.linalg.norm(pts[:, None, :] - CENTROID_MAT[None, :, :], axis=2)
    idx = np.argmin(dists, axis=1)
    return np.array([CENTROID_NAMES[i] for i in idx])


def audit_hexaploid_triads(df_triads, pseudocount=100.0, tier2_cutoff=0.50):
    """Screen 1:1:1 hexaploid triads for pairwise UTR asymmetry, centered UTR vectors,
    and single-copy zero-UTR degeneration risk (Methods 6).
    """
    if pseudocount <= 0 or tier2_cutoff < 0:
        raise ValueError("pseudocount must be > 0 and tier2_cutoff must be >= 0.")
    out = df_triads.copy()
    has_raw_utrs = {"utr_A", "utr_B", "utr_D"}.issubset(out.columns)
    if has_raw_utrs:
        raw_a = np.maximum(np.nan_to_num(out["utr_A"].to_numpy(dtype=float), nan=0.0), 0.0)
        raw_b = np.maximum(np.nan_to_num(out["utr_B"].to_numpy(dtype=float), nan=0.0), 0.0)
        raw_d = np.maximum(np.nan_to_num(out["utr_D"].to_numpy(dtype=float), nan=0.0), 0.0)
        out["utr_asym_AB"] = np.log2((raw_a + pseudocount) / (raw_b + pseudocount))
        out["utr_asym_AD"] = np.log2((raw_a + pseudocount) / (raw_d + pseudocount))
        out["utr_asym_BD"] = np.log2((raw_b + pseudocount) / (raw_d + pseudocount))
        min_utr = np.minimum(np.minimum(raw_a, raw_b), raw_d)
        out["min_utr_bp"] = min_utr
        out["has_zero_utr_copy"] = min_utr <= 0.0
        out["rescue_target_utr_bp"] = np.where(min_utr > 0.0, min_utr, np.nan)

    ab = out["utr_asym_AB"].to_numpy(dtype=float)
    ad = out["utr_asym_AD"].to_numpy(dtype=float)
    bd = out["utr_asym_BD"].to_numpy(dtype=float)
    out["max_abs_utr_asym"] = np.maximum(np.maximum(np.abs(ab), np.abs(ad)), np.abs(bd))
    is_tier2 = out["max_abs_utr_asym"] >= tier2_cutoff
    out["audit_tier"] = np.where(is_tier2, "Tier2_Flagged", "Tier1_Pass")

    if has_raw_utrs:
        zero_risk = is_tier2 & out["has_zero_utr_copy"].to_numpy(dtype=bool)
        out["zero_utr_degeneration_risk"] = zero_risk
        out["recommended_rescue_mode"] = np.where(
            ~is_tier2,
            "Tier1_No_Trim",
            np.where(
                zero_risk,
                "Pairwise_or_Offset_Only (0bp_UTR_Trap1A_Risk)",
                "3Way_Symmetric_OK",
            ),
        )

    u_a_rel = (ab + ad) / 3.0
    u_b_rel = (-ab + bd) / 3.0
    u_d_rel = (-ad - bd) / 3.0
    rel_mat = np.column_stack([u_a_rel, u_b_rel, u_d_rel])
    sub_labels = np.array(["A", "B", "D"])
    out["longest_utr_subgenome"] = sub_labels[np.argmax(rel_mat, axis=1)]
    out["shortest_utr_subgenome"] = sub_labels[np.argmin(rel_mat, axis=1)]
    out["utr_rel_A"] = u_a_rel
    out["utr_rel_B"] = u_b_rel
    out["utr_rel_D"] = u_d_rel
    return out


def compute_ternary_cosine_alignment(a_ref, b_ref, d_ref, a_alt, b_alt, d_alt, df_audit, eps=1e-12):
    """Compute ternary displacement vectors and cosine alignment against centered log2 UTR vectors.

    Note: `aligned_with_utr_gradient` (alias `toward_longest_utr`) is True iff
    dot(p_alt - p_ref, u_rel) > 0 in the 2D simplex tangent plane.
    """
    required = {"utr_rel_A", "utr_rel_B", "utr_rel_D"}
    if not required.issubset(df_audit.columns):
        df_audit = audit_hexaploid_triads(df_audit)
    out = df_audit.copy()

    p_ref = to_ternary_simplex(a_ref, b_ref, d_ref)
    p_alt = to_ternary_simplex(a_alt, b_alt, d_alt)
    shift_vec = p_alt - p_ref
    utr_vec = out[["utr_rel_A", "utr_rel_B", "utr_rel_D"]].to_numpy(dtype=float)

    denom = np.linalg.norm(shift_vec, axis=1) * np.linalg.norm(utr_vec, axis=1)
    dot = np.sum(shift_vec * utr_vec, axis=1)
    cos_align = np.full(len(out), np.nan, dtype=float)
    valid = denom > eps
    cos_align[valid] = np.clip(dot[valid] / denom[valid], -1.0, 1.0)

    cls_ref = classify_triads_science2018(a_ref, b_ref, d_ref)
    cls_alt = classify_triads_science2018(a_alt, b_alt, d_alt)
    out["class_ref"] = cls_ref
    out["class_alt"] = cls_alt
    out["category_shifted"] = cls_ref != cls_alt
    out["ternary_displacement"] = np.linalg.norm(shift_vec, axis=1)
    out["cosine_utr_alignment"] = cos_align
    out["aligned_with_utr_gradient"] = np.where(np.isfinite(cos_align), cos_align > 0.0, False)
    out["toward_longest_utr"] = out["aligned_with_utr_gradient"]
    return out


def _run_self_test():
    c_pred = classify_triads_science2018(CENTROID_MAT[:, 0], CENTROID_MAT[:, 1], CENTROID_MAT[:, 2])
    assert list(c_pred) == CENTROID_NAMES
    df = pd.DataFrame({
        "triad_id": ["T_pos", "T_neg", "T_sym", "T_zero", "T_neg_clamp"],
        "utr_A": [1500.0, 1500.0, 400.0, 1200.0, -50.0],
        "utr_B": [100.0,  100.0,  400.0,  900.0, 500.0],
        "utr_D": [100.0,  100.0,  400.0,    0.0, 500.0],
    })
    audited = audit_hexaploid_triads(df)
    assert bool(audited.loc[3, "zero_utr_degeneration_risk"]) is True
    assert bool(audited.loc[4, "has_zero_utr_copy"]) is True
    print(f"polyheb_audit.triad_audit v{__version__} self-test PASSED.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"polyheb-audit v{__version__} hexaploid triad module.")
    ap.add_argument("--input", help="Input TSV/CSV table.")
    ap.add_argument("--output", help="Output TSV/CSV table.")
    ap.add_argument("--pseudocount", type=float, default=100.0)
    ap.add_argument("--tier2-cutoff", type=float, default=0.50)
    ap.add_argument("--ref-cols", nargs=3)
    ap.add_argument("--alt-cols", nargs=3)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _run_self_test()
        return 0
    if not args.input:
        ap.print_help()
        return 0
    sep = "\t" if args.input.lower().endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(args.input, sep=sep)
    res = audit_hexaploid_triads(df, pseudocount=args.pseudocount, tier2_cutoff=args.tier2_cutoff)
    if args.ref_cols and args.alt_cols:
        res = compute_ternary_cosine_alignment(
            df[args.ref_cols[0]], df[args.ref_cols[1]], df[args.ref_cols[2]],
            df[args.alt_cols[0]], df[args.alt_cols[1]], df[args.alt_cols[2]], res
        )
    if args.output:
        out_sep = "\t" if args.output.lower().endswith((".tsv", ".txt")) else ","
        res.to_csv(args.output, sep=out_sep, index=False)
    else:
        print(res.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
