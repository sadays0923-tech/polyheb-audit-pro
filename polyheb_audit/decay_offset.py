#!/usr/bin/env python3
"""Physical-distance decay-aware capture offset (--decay-offset) for polyheb-audit v3.0.0.

Implements Theorem 5 (Full-Quadrant Identifiability Law):
  1. Estimates empirical physical-distance capture kernel w_j(d) exclusively from held-out
     isolated Tier-1 genes (no neighbors within 500 bp), normalized to plateau d0 = [150, 350] bp.
  2. Computes capture integral Phi_j(L) = sum_{bin <= L} w_j(d) * bin_width with monotone
     exponential tail extrapolation beyond the observed kernel range.
  3. Supports Beta-Binomial empirical-Bayes overhang shrinkage (pi_S1) when overhang vs. shared
     read counts are supplied, alongside closed-form identifiability intervals
     [HEB_rescue, HEB_decay_offset] with abstention whenever E[n_ov | S1, lambda_j] < 5.
"""
import argparse
import csv
import math
import os
import sys
import numpy as np


def fit_tier1_physical_distance_kernel(
    profile_matrix,
    bin_width=50.0,
    anchor_min_bp=150.0,
    anchor_max_bp=350.0,
    min_anchor_cov=1.0,
):
    """Fit held-out isolated Tier-1 physical-distance capture kernel w_j(d).

    Parameters
    ----------
    profile_matrix : array-like of shape (n_genes, n_bins)
        Per-gene mean coverage in physical-distance bins measured upstream from the 3' end:
        bin k covers [k*bin_width, (k+1)*bin_width). NaN marks positions beyond a gene's length.
    bin_width : float
        Width of each physical-distance bin in bp (default: 50.0).
    anchor_min_bp, anchor_max_bp : float
        Plateau anchor interval d0 (default: [150, 350] bp).
    min_anchor_cov : float
        Minimum mean coverage in the anchor plateau for a Tier-1 gene to enter kernel estimation.

    Returns
    -------
    dict with keys: bin_centers_bp, w_median_anchor_norm, w_q25, w_q75, n_genes_used, n_per_bin
    """
    mat = np.asarray(profile_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] == 0:
        raise ValueError("profile_matrix must be a 2D array of shape (n_genes, n_bins).")
    n_genes, n_bins = mat.shape
    centers = (np.arange(n_bins) + 0.5) * float(bin_width)
    anchor_mask = (centers >= float(anchor_min_bp)) & (centers <= float(anchor_max_bp))
    if not np.any(anchor_mask):
        raise ValueError("Anchor interval [anchor_min_bp, anchor_max_bp] overlaps zero bins.")

    anchor_cov = np.nanmean(mat[:, anchor_mask], axis=1)
    keep = np.isfinite(anchor_cov) & (anchor_cov >= float(min_anchor_cov))
    if not np.any(keep):
        raise ValueError("No isolated Tier-1 genes met min_anchor_cov in anchor plateau.")

    norm_mat = mat[keep] / anchor_cov[keep, None]
    w_med = np.full(n_bins, np.nan, dtype=float)
    w_q25 = np.full(n_bins, np.nan, dtype=float)
    w_q75 = np.full(n_bins, np.nan, dtype=float)
    n_bin = np.zeros(n_bins, dtype=int)
    for k in range(n_bins):
        vals = norm_mat[:, k]
        vals = vals[np.isfinite(vals) & (vals >= 0.0)]
        n_bin[k] = int(len(vals))
        if len(vals) > 0:
            w_med[k] = float(np.median(vals))
            w_q25[k] = float(np.percentile(vals, 25))
            w_q75[k] = float(np.percentile(vals, 75))

    # Forward-fill any sparse trailing empty bins with last valid median
    valid_idx = np.where(np.isfinite(w_med))[0]
    if len(valid_idx) == 0:
        raise ValueError("Kernel estimation yielded no finite distance bins.")
    first_v = valid_idx[0]
    w_med[:first_v] = w_med[first_v]
    for k in range(first_v + 1, n_bins):
        if not np.isfinite(w_med[k]):
            w_med[k] = w_med[k - 1]
            w_q25[k] = w_q25[k - 1]
            w_q75[k] = w_q75[k - 1]

    # Re-normalize strictly so median over anchor plateau equals 1.0
    anchor_med = float(np.median(w_med[anchor_mask]))
    if anchor_med > 0:
        w_med = w_med / anchor_med
        w_q25 = w_q25 / anchor_med
        w_q75 = w_q75 / anchor_med

    return {
        "bin_centers_bp": centers.tolist(),
        "w_median_anchor_norm": [round(float(x), 6) for x in w_med],
        "w_q25": [round(float(x), 6) for x in w_q25],
        "w_q75": [round(float(x), 6) for x in w_q75],
        "n_genes_used": int(np.sum(keep)),
        "n_per_bin": n_bin.tolist(),
    }


def bootstrap_tier1_kernel_replicates(
    profile_matrix,
    n_boot=50,
    bin_width=50.0,
    anchor_min_bp=150.0,
    anchor_max_bp=350.0,
    min_anchor_cov=1.0,
    seed=42,
):
    """Resample isolated Tier-1 genes with replacement to propagate kernel variance Var(w_hat_j).

    Returns a list of `n_boot` bootstrap kernel vectors w_b(d) for independent-component variance propagation:
        SE_total = sqrt(SE_count^2 + SE_kernel^2)  [assuming Cov(count, kernel) ~= 0; see covariance audit Sheet 57].
    """
    n_boot = int(n_boot)
    if n_boot <= 0:
        return []
    mat = np.asarray(profile_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("profile_matrix must contain >=2 genes for kernel bootstrap.")
    centers = (np.arange(mat.shape[1]) + 0.5) * float(bin_width)
    anchor_mask = (centers >= float(anchor_min_bp)) & (centers <= float(anchor_max_bp))
    anchor_cov = np.nanmean(mat[:, anchor_mask], axis=1)
    keep = np.isfinite(anchor_cov) & (anchor_cov >= float(min_anchor_cov))
    valid_mat = mat[keep]
    if valid_mat.shape[0] < 2:
        raise ValueError("Fewer than 2 Tier-1 genes met min_anchor_cov for bootstrap.")

    rng = np.random.default_rng(int(seed))
    n_g = valid_mat.shape[0]
    reps = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        kr = fit_tier1_physical_distance_kernel(
            valid_mat[idx],
            bin_width=bin_width,
            anchor_min_bp=anchor_min_bp,
            anchor_max_bp=anchor_max_bp,
            min_anchor_cov=min_anchor_cov,
        )
        reps.append(kr["w_median_anchor_norm"])
    return reps


def _estimate_tail_decay_rate(w, bin_width):
    """Estimate non-negative exponential tail decay rate k_tail (per bp) from the final 25% of bins."""
    n = len(w)
    if n < 4:
        return 0.0
    start = max(0, int(0.75 * n))
    tail = w[start:]
    pos = tail > 1e-6
    if np.sum(pos) < 3:
        return 0.0
    xs = np.arange(len(tail), dtype=float)[pos] * float(bin_width)
    ys = np.log(tail[pos])
    mx, my = float(np.mean(xs)), float(np.mean(ys))
    den = float(np.sum((xs - mx) ** 2))
    if den <= 0.0:
        return 0.0
    slope = float(np.sum((xs - mx) * (ys - my)) / den)
    return max(0.0, -slope)


def capture_integral(length_bp, w_bins, bin_width=50.0, tail_mode="exp_decay"):
    """Integrate discrete physical-distance kernel w_j(d) over [0, length_bp].

    tail_mode controls extrapolation beyond the observed kernel range:
      - 'exp_decay' (default): fit non-negative exponential tail rate from final 25% of bins.
      - 'flat_plateau': hold last bin weight constant.
      - 'zero_tail': truncate capture weight to 0 beyond observed bins (conservative lower bound).
    """
    L = max(1.0, float(length_bp))
    bw = float(bin_width)
    full_bins = int(L // bw)
    rem = L - full_bins * bw
    w = np.asarray(w_bins, dtype=float)
    if len(w) == 0:
        return L
    if full_bins >= len(w):
        base_int = float(np.sum(w) * bw)
        extra_L = L - len(w) * bw
        tail_w = max(1e-6, float(w[-1]))
        if tail_mode == "exp_decay":
            k_tail = _estimate_tail_decay_rate(w, bw)
            if k_tail > 1e-7:
                tail_int = tail_w * (1.0 - math.exp(-k_tail * extra_L)) / k_tail
            else:
                tail_int = tail_w * extra_L
        elif tail_mode == "zero_tail":
            tail_int = 0.0
        elif tail_mode in ("flat_plateau", "flat"):
            tail_int = tail_w * extra_L
        else:
            raise ValueError(f"Unsupported tail_mode={tail_mode!r}; use exp_decay, flat_plateau, or zero_tail.")
        return max(1e-6, base_int + tail_int)
    val = float(np.sum(w[:full_bins]) * bw + rem * float(w[full_bins]))
    return max(1e-6, val)


def _detect_count_type(values):
    """Distinguish exact integer BAM read counts from fractional estimated counts (e.g. Salmon/kallisto)."""
    for v in values:
        if v is None:
            continue
        fv = float(v)
        if abs(fv - round(fv)) > 1e-6:
            return "fractional_est"
    return "integer_bam"


def empirical_bayes_overhang_weight(
    n_ov,
    n_shared,
    phi_ov,
    phi_shared,
    prior_pi_s1=0.50,
    overdispersion_rho=0.05,
    count_type="auto",
    strict_integer=False,
):
    """Beta-Binomial empirical-Bayes posterior weight pi_S1 for overhang expression (Theorem 5).

    Compares S1 (expected overhang read fraction p_S1 = phi_ov / (phi_shared + phi_ov)) against
    S2b (near-zero background fraction p_S2b = min(0.01, 0.1 * p_S1)).

    Notes on count_type:
      - Standard Beta-Binomial likelihood assumes non-negative integer counts (BAM direct counts).
      - Fractional estimated counts (e.g. Salmon/kallisto est_counts) are flagged explicitly and
        evaluated via the continuous Gamma/Beta-function quasi-Beta-Binomial extension unless
        strict_integer=True (which raises ValueError).
    """
    ctype = _detect_count_type([n_ov, n_shared]) if count_type == "auto" else count_type
    if strict_integer and ctype != "integer_bam":
        raise ValueError(
            "Fractional estimated counts supplied to Beta-Binomial likelihood with strict_integer=True. "
            "Supply integer BAM counts or use count_type='fractional_est' (quasi-Beta-Binomial)."
        )
    n_tot = max(0.0, float(n_ov) + float(n_shared))
    if n_tot <= 0.0 or phi_ov <= 0.0 or phi_shared <= 0.0:
        return float(prior_pi_s1)
    p_s1 = max(1e-4, min(0.999, float(phi_ov) / (float(phi_shared) + float(phi_ov))))
    p_s2b = min(0.01, 0.10 * p_s1)
    k = max(0.0, float(n_ov))
    # Concentration M = (1 - rho) / rho
    rho = max(1e-4, min(0.5, float(overdispersion_rho)))
    M = (1.0 - rho) / rho

    def _log_bb(p):
        a = max(1e-3, M * p)
        b = max(1e-3, M * (1.0 - p))
        return (
            math.lgamma(k + a) + math.lgamma(n_tot - k + b) - math.lgamma(n_tot + a + b)
            - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
        )

    ll1 = _log_bb(p_s1) + math.log(max(1e-6, float(prior_pi_s1)))
    ll0 = _log_bb(p_s2b) + math.log(max(1e-6, 1.0 - float(prior_pi_s1)))
    diff = max(-60.0, min(60.0, ll1 - ll0))
    return 1.0 / (1.0 + math.exp(-diff))


def calibrate_split_conformal_q(bracket_lo, bracket_hi, y_ref, scale, alpha=0.05):
    """Calibrate finite-sample split-conformal multiplier q_{1-alpha} on a held-out reference set.

    Nonconformity score: s_i = max(0, bracket_lo_i - y_i, y_i - bracket_hi_i) / scale_i.
    Guarantees marginal held-out coverage >= 1 - alpha under exchangeability without assuming
    Gaussian residuals (correcting heavy-tailed cross-platform under-coverage of naive z=1.96).
    """
    blo = np.asarray(bracket_lo, dtype=float)
    bhi = np.asarray(bracket_hi, dtype=float)
    y = np.asarray(y_ref, dtype=float)
    sc = np.maximum(np.asarray(scale, dtype=float), 1e-9)
    n = len(y)
    if n < 2:
        return 1.96
    dist = np.maximum(0.0, np.maximum(blo - y, y - bhi))
    scores = dist / sc
    level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / n)
    return float(np.quantile(scores, level, method="higher"))


def compute_decay_offset_pair(
    count_a, count_b, len_a, len_b, w_bins,
    count_a_rescue=None, count_b_rescue=None,
    expected_ov_reads=None, min_ov_reads=5.0,
    pseudocount=1.0, bin_width=50.0,
    obs_ov_reads=None, prior_pi_s1=0.50,
    kernel_boot_replicates=None,
    conformal_q=1.96,
    tail_mode="exp_decay",
    count_type="auto",
    strict_integer=False,
):
    """Compute fail-closed decay-offset HEB, EB shrinkage, and three distinct uncertainty intervals.

    Strict fail-closed principles (v3.0.1 / PolyHEB v8.2):
      - Missing `count_a_rescue` or `count_b_rescue` NEVER silently defaults to raw counts.
      - Missing `obs_ov_reads` NEVER silently triggers EB shrinkage (`eb_status = EB_Unavailable_MissingObsOv`).
      - Missing `expected_ov_reads` on an asymmetric pair NEVER emits `Identifiable_PointEstimate`
        (`identifiability_status = Unknown_Identifiability`).
      - Separates three interval outputs:
          1. identification_lo / identification_hi  (population bounds under model assumptions)
          2. sampling_ci95_lo / sampling_ci95_hi      (finite-sample CI around central estimate)
          3. sensitivity_env_lo / sensitivity_env_hi  (combined outer envelope; aliased to ci95_lo/hi)
    """
    phi_a = capture_integral(len_a, w_bins, bin_width=bin_width, tail_mode=tail_mode)
    phi_b = capture_integral(len_b, w_bins, bin_width=bin_width, tail_mode=tail_mode)
    offset_log2 = math.log2(phi_a / phi_b)
    heb_raw = math.log2((float(count_a) + pseudocount) / (float(count_b) + pseudocount))
    heb_decay = heb_raw - offset_log2

    is_symmetric = (
        abs(offset_log2) < 0.05
        and abs(float(len_a) - float(len_b)) / max(1.0, min(float(len_a), float(len_b))) < 0.10
    )

    has_rescue = (count_a_rescue is not None) and (count_b_rescue is not None)
    if has_rescue:
        ca_r, cb_r = float(count_a_rescue), float(count_b_rescue)
        heb_rescue = math.log2((ca_r + pseudocount) / (cb_r + pseudocount))
        rescue_status = "OK"
    elif is_symmetric:
        # Symmetric pairs need no distal trim; shared window equals full transcript
        ca_r, cb_r = float(count_a), float(count_b)
        heb_rescue = heb_raw
        rescue_status = "Symmetric_NoTrimRequired"
    else:
        ca_r, cb_r = None, None
        heb_rescue = float("nan")
        rescue_status = "Rescue_Unavailable_MissingInput"

    ctype = _detect_count_type([count_a, count_b, obs_ov_reads, ca_r, cb_r]) if count_type == "auto" else count_type
    phi_shared = min(phi_a, phi_b)
    phi_ov = abs(phi_a - phi_b)
    if obs_ov_reads is None:
        pi_s1 = float("nan")
        heb_eb = float("nan") if not is_symmetric else heb_decay
        eb_status = "Symmetric_NotRequired" if is_symmetric else "EB_Unavailable_MissingObsOv"
    elif not has_rescue and not is_symmetric:
        pi_s1 = float("nan")
        heb_eb = float("nan")
        eb_status = "EB_Unavailable_MissingRescueCounts"
    elif phi_ov <= 1e-6:
        pi_s1 = float(prior_pi_s1)
        heb_eb = heb_decay
        eb_status = "Symmetric_ZeroOverhang"
    else:
        shared_long = ca_r if len_a >= len_b else cb_r
        pi_s1 = empirical_bayes_overhang_weight(
            obs_ov_reads, shared_long, phi_ov, phi_shared,
            prior_pi_s1=prior_pi_s1, count_type=ctype, strict_integer=strict_integer,
        )
        heb_eb = pi_s1 * heb_decay + (1.0 - pi_s1) * heb_rescue
        eb_status = "QuasiBB_FractionalCounts" if ctype == "fractional_est" else "ExactBB_IntegerCounts"

    # Count sampling SE (delta-method on log2 count ratio) + optional bootstrap kernel SE
    se_count = (1.0 / math.log(2.0)) * math.sqrt(
        1.0 / max(1.0, float(count_a) + pseudocount) + 1.0 / max(1.0, float(count_b) + pseudocount)
    )
    if kernel_boot_replicates and len(kernel_boot_replicates) >= 2:
        boot_offsets = [
            math.log2(
                capture_integral(len_a, wb, bin_width=bin_width, tail_mode=tail_mode)
                / capture_integral(len_b, wb, bin_width=bin_width, tail_mode=tail_mode)
            )
            for wb in kernel_boot_replicates
        ]
        se_kernel = float(np.std(boot_offsets, ddof=1))
    else:
        se_kernel = 0.0
    # Independent-component variance propagation: SE_total = sqrt(SE_count^2 + SE_kernel^2)
    se_total = math.hypot(se_count, se_kernel)
    q_mult = max(0.0, float(conformal_q))
    interval_basis = (
        f"SplitConformal_q{q_mult:.2f}" if abs(q_mult - 1.96) > 1e-6 else "Gaussian_z1.96_CountPlusKernel"
    )

    center_est = heb_eb if math.isfinite(heb_eb) else heb_decay
    samp_lo = center_est - q_mult * se_total
    samp_hi = center_est + q_mult * se_total

    if has_rescue or is_symmetric:
        id_lo, id_hi = min(heb_rescue, heb_decay), max(heb_rescue, heb_decay)
        sens_lo = id_lo - q_mult * se_total
        sens_hi = id_hi + q_mult * se_total
        crosses_zero = (id_lo <= 0.0 <= id_hi)
    else:
        id_lo = id_hi = sens_lo = sens_hi = float("nan")
        crosses_zero = False

    # Fail-closed identifiability decision
    if is_symmetric:
        regime = "Regime1_Symmetric"
        bias_src = "Symmetric"
        abstain_reason = "None"
        status = "Identifiable"
        legacy_status = "Identifiable_PointEstimate"
    elif expected_ov_reads is None:
        regime = "Unknown_MissingOverhangInfo"
        bias_src = "Unknown_MissingExpectedOv"
        abstain_reason = "missing_expected_ov_reads"
        status = "Unknown_Identifiability"
        legacy_status = "Unknown_Identifiability"
    elif float(expected_ov_reads) < float(min_ov_reads):
        regime = "Regime5_Abstain"
        bias_src = "Unidentifiable_LowOverhangInfo"
        abstain_reason = f"E[n_ov]={float(expected_ov_reads):.2f}<{float(min_ov_reads):.1f}"
        status = "Insufficient_Information"
        legacy_status = (
            "Unidentifiable_ShortRead_Interval" if (has_rescue and crosses_zero)
            else "Interval_Abstain_DirectionConsistent"
        )
    elif not has_rescue:
        regime = "Unknown_MissingRescueCounts"
        bias_src = "Missing_Rescue_Counts"
        abstain_reason = "missing_count_rescue"
        status = "Unknown_Identifiability"
        legacy_status = "Unknown_Identifiability"
    elif not math.isnan(pi_s1) and pi_s1 < 0.25:
        regime = "Regime3_Overhang_S2b"
        bias_src = "S2b_Overhang"
        abstain_reason = "None"
        status = "Identifiable"
        legacy_status = "Identifiable_PointEstimate"
    elif math.isnan(pi_s1):
        regime = "Regime_PartiallyIdentifiable_NoObsOv"
        bias_src = "Missing_Observed_Overhang_Reads"
        abstain_reason = "missing_obs_ov_reads"
        status = "Partially_Identifiable"
        legacy_status = "Partially_Identifiable_Interval"
    else:
        regime = "Regime4_DecayOffset_S1"
        bias_src = "S1_APA_or_Decay"
        abstain_reason = "None"
        status = "Identifiable"
        legacy_status = "Identifiable_PointEstimate"

    def _r(x):
        return "NA" if (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)

    return {
        "offset_log2": round(offset_log2, 4),
        "heb_raw": round(heb_raw, 4),
        "heb_rescue": _r(heb_rescue),
        "rescue_status": rescue_status,
        "heb_decay_offset": round(heb_decay, 4),
        "eb_pi_s1": _r(pi_s1),
        "heb_eb_shrunk": _r(heb_eb),
        "eb_status": eb_status,
        "count_type_detected": ctype,
        "tail_mode": tail_mode,
        "se_count": round(se_count, 4),
        "se_kernel": round(se_kernel, 4),
        "se_total": round(se_total, 4),
        "identification_lo": _r(id_lo),
        "identification_hi": _r(id_hi),
        "sampling_ci95_lo": _r(samp_lo),
        "sampling_ci95_hi": _r(samp_hi),
        "sensitivity_env_lo": _r(sens_lo),
        "sensitivity_env_hi": _r(sens_hi),
        # Backward-compatible aliases
        "interval_lo": _r(id_lo),
        "interval_hi": _r(id_hi),
        "ci95_lo": _r(sens_lo),
        "ci95_hi": _r(sens_hi),
        "interval_basis": interval_basis,
        "identifiability_regime": regime,
        "bias_source": bias_src,
        "abstention_reason": abstain_reason,
        "decision_class": status,
        "identifiability_status": legacy_status,
    }


def _load_profile_matrix(path):
    delim = "\t" if str(path).lower().endswith((".tsv", ".txt")) else ","
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        rd = csv.reader(fh, delimiter=delim)
        hdr = next(rd, None)
        if not hdr or len(hdr) < 2:
            raise ValueError("Tier-1 profile matrix must have gene_id + >=1 distance-bin columns.")
        for r in rd:
            if len(r) < 2:
                continue
            vals = []
            for x in r[1:]:
                xs = x.strip()
                vals.append(float("nan") if (xs == "" or xs.upper() == "NA") else float(xs))
            rows.append(vals)
    return np.asarray(rows, dtype=float)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="polyheb-audit decay-offset",
        description="Physical-distance capture offset (--decay-offset), Tier-1 kernel fitting, EB shrinkage & identifiability intervals.",
    )
    ap.add_argument("--input", help="TSV/CSV with gene_A, gene_B, count_A, count_B, len_A, len_B (optional count_A_rescue, count_B_rescue, expected_ov_reads, obs_ov_reads).")
    ap.add_argument("--kernel", help="Precomputed held-out Tier-1 kernel CSV/TSV with w_median_anchor_norm column.")
    ap.add_argument("--fit-kernel-profiles", help="Optional isolated Tier-1 per-gene distance-bin coverage table (TSV/CSV) to fit w_j(d) on the fly.")
    ap.add_argument("--kernel-out", help="Optional output TSV path when fitting w_j(d) via --fit-kernel-profiles.")
    ap.add_argument("--out", help="Output pair offset TSV path (required when --input is supplied).")
    ap.add_argument("--min-ov-reads", type=float, default=5.0, help="Abstention threshold E[n_ov|S1,lambda_j] (default: 5.0).")
    ap.add_argument("--bin-width", type=float, default=50.0, help="Physical distance bin width in bp (default: 50.0).")
    ap.add_argument("--kernel-boot", type=int, default=0, help="Bootstrap resamples of isolated Tier-1 genes (e.g. 50) to propagate Var(w_hat_j) via independent-component variance propagation (default: 0).")
    ap.add_argument("--conformal-q", type=float, default=1.96, help="Interval multiplier (default: 1.96; supply split-conformal quantile e.g. 2.30 from calibrate_split_conformal_q for heavy-tailed 95% coverage).")
    ap.add_argument("--tail-mode", choices=["exp_decay", "flat_plateau", "zero_tail"], default="exp_decay", help="Extrapolation rule beyond observed kernel bins (default: exp_decay).")
    ap.add_argument("--count-type", choices=["auto", "integer_bam", "fractional_est"], default="auto", help="Count input type for EB likelihood (default: auto-detect).")
    ap.add_argument("--strict-integer", action="store_true", help="Raise ValueError if fractional counts are supplied to the Beta-Binomial likelihood.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for --kernel-boot (default: 42).")
    args = ap.parse_args(argv)

    w_bins = []
    boot_reps = None
    if args.fit_kernel_profiles:
        mat = _load_profile_matrix(args.fit_kernel_profiles)
        kres = fit_tier1_physical_distance_kernel(mat, bin_width=args.bin_width)
        w_bins = kres["w_median_anchor_norm"]
        if args.kernel_boot > 0:
            boot_reps = bootstrap_tier1_kernel_replicates(
                mat, n_boot=args.kernel_boot, bin_width=args.bin_width, seed=args.seed
            )
        if args.kernel_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.kernel_out)), exist_ok=True)
            with open(args.kernel_out, "w", encoding="utf-8", newline="\n") as kofh:
                kw = csv.DictWriter(
                    kofh,
                    fieldnames=["bin_center_bp", "w_median_anchor_norm", "w_q25", "w_q75", "n_genes_in_bin"],
                    delimiter="\t",
                )
                kw.writeheader()
                for c, m, q1, q3, nb in zip(
                    kres["bin_centers_bp"], kres["w_median_anchor_norm"],
                    kres["w_q25"], kres["w_q75"], kres["n_per_bin"]
                ):
                    kw.writerow({
                        "bin_center_bp": c, "w_median_anchor_norm": m,
                        "w_q25": q1, "w_q75": q3, "n_genes_in_bin": nb,
                    })
            print(f"[polyheb decay-offset] Fitted Tier-1 kernel w_j(d) from {kres['n_genes_used']} isolated genes -> {args.kernel_out}")
        if not args.input:
            return 0
    elif args.kernel:
        kdelim = "\t" if args.kernel.lower().endswith((".tsv", ".txt")) else ","
        with open(args.kernel, "r", encoding="utf-8") as kfh:
            for row in csv.DictReader(kfh, delimiter=kdelim):
                val = row.get("w_median_anchor_norm") or row.get("w_j_d") or row.get("weight")
                if val is not None and str(val).strip() != "":
                    w_bins.append(float(val))
    else:
        ap.error("Provide either --kernel OR --fit-kernel-profiles.")

    if not w_bins:
        raise ValueError("Kernel contains no valid w_median_anchor_norm weights.")
    if not args.input or not args.out:
        ap.error("Provide both --input and --out to compute pair offsets.")

    idelim = "\t" if args.input.lower().endswith((".tsv", ".txt")) else ","
    rows_out = []
    with open(args.input, "r", encoding="utf-8") as ifh:
        rd = csv.DictReader(ifh, delimiter=idelim)
        for r in rd:
            res = compute_decay_offset_pair(
                count_a=float(r["count_A"]), count_b=float(r["count_B"]),
                len_a=float(r["len_A"]), len_b=float(r["len_B"]),
                w_bins=w_bins,
                count_a_rescue=float(r["count_A_rescue"]) if r.get("count_A_rescue") else None,
                count_b_rescue=float(r["count_B_rescue"]) if r.get("count_B_rescue") else None,
                expected_ov_reads=float(r["expected_ov_reads"]) if r.get("expected_ov_reads") else None,
                min_ov_reads=args.min_ov_reads,
                bin_width=args.bin_width,
                obs_ov_reads=float(r["obs_ov_reads"]) if r.get("obs_ov_reads") else None,
                kernel_boot_replicates=boot_reps,
                conformal_q=args.conformal_q,
                tail_mode=args.tail_mode,
                count_type=args.count_type,
                strict_integer=args.strict_integer,
            )
            out_r = {"gene_A": r.get("gene_A", ""), "gene_B": r.get("gene_B", "")}
            out_r.update(res)
            rows_out.append(out_r)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as ofh:
        w = csv.DictWriter(ofh, fieldnames=list(rows_out[0].keys()) if rows_out else ["gene_A", "gene_B"], delimiter="\t")
        w.writeheader()
        w.writerows(rows_out)
    print(f"[polyheb decay-offset] Computed offsets & identifiability intervals for {len(rows_out)} pairs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
