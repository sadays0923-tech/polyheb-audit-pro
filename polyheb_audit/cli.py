#!/usr/bin/env python3
"""Unified CLI entrypoint for polyheb-audit v3.0.0.

Subcommands:
  run            Single-command Box 1 entrypoint (guardrail + audit + coverage-qc + HTML report)
  audit          Pairwise tetraploid UTR-asymmetry screening (+ --coverage-qc + excluded_non_1to1.tsv)
  check-coverage Box 1 Step 1 5'->3' gene-body coverage uniformity QC (lambda)
  diagnose-bam   Short-read BAM S1 (APA) vs S2a (truncation) vs S2b (overhang) classifier (MAPQ>=10)
  rescue-ref     Decoy-buffered symmetric-UTR transcriptome FASTA builder (--decoy-sink + 3'-tag guard)
  rescue-gtf     Coordinate-level symmetric-UTR GTF trimmer (symmetric multi-isoform policy + 3'-tag guard)
  decay-offset   Physical-distance capture offset w_j(d) & closed-form identifiability intervals
  triads         Hexaploid (6x A-B-D) triad screening, 0-bp UTR guard & cosine alignment
  demo           Offline 3-second verification demo generating TSV + interactive HTML report
"""
import argparse
import csv
import math
import os
import random
import sys

from . import __version__
from . import coverage_qc, decay_offset, diagnose_bam, html_report, rescue_gtf, rescue_ref, triad_audit


def enforce_library_type_guardrail(library_type, action="rescue-ref"):
    """Hard guardrail prohibiting distal UTR trimming on 3'-tag chemistries (Deep Audit 8)."""
    lt = str(library_type or "full_length").strip().lower()
    if lt in ("3prime_tag", "3p_tag", "10x_3prime", "quantseq") and action in ("rescue-ref", "rescue-gtf"):
        raise ValueError(
            f"CONTRAINDICATED ({lt}): Distal UTR trimming ({action}) is prohibited on 3'-tag chemistries "
            "(10x 3'-scRNA-seq / 3'-QuantSeq) because UMIs accumulate at 3' ends. Audit 0-bp UTR copies instead."
        )
    return True


def flag_multi_isoform_dtu_caution(n_iso_a, n_iso_b, major_iso_frac=None, delta_if=None):
    """Flag multi_isoform_DTU_caution (Countermeasure 2)."""
    if delta_if is not None and abs(float(delta_if)) >= 0.20:
        return "RED_DTU_SHIFT"
    if major_iso_frac is not None and float(major_iso_frac) < 0.70:
        return "AMBER_LOW_MAJOR_ISOFORM"
    if max(int(n_iso_a), int(n_iso_b)) >= 3:
        return "CAUTION_MULTI_ISOFORM_GE3"
    return "OK"


def _load_coverage_qc(cov_path):
    if not cov_path or not os.path.exists(cov_path):
        return []
    delim = "\t" if str(cov_path).lower().endswith((".tsv", ".txt")) else ","
    with open(cov_path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def run_pairwise_audit(
    in_table,
    out_tsv,
    utr_cutoff=0.50,
    pseudocount=100.0,
    min_delta_mrna=0.0,
    html_out=None,
    coverage_qc_tsv=None,
    excluded_out=None,
):
    """Pure-Python pairwise UTR-asymmetry audit with 1:1 duplicate exclusion, DTU caution & coverage QC."""
    if utr_cutoff < 0 or pseudocount <= 0 or min_delta_mrna < 0:
        raise ValueError("utr_cutoff >= 0, pseudocount > 0, and min_delta_mrna >= 0 required.")
    delim = "\t" if str(in_table).lower().endswith((".tsv", ".txt")) else ","
    rows_out = []
    excluded_rows = []
    seen_genes = set()
    n_t2 = n_z_end = 0
    with open(in_table, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            raise ValueError("Input table is empty or missing header row.")
        for r in reader:
            ga = (r.get("gene_A") or r.get("gene_PvK") or r.get("gene_1") or "").strip()
            gb = (r.get("gene_B") or r.get("gene_PvN") or r.get("gene_2") or "").strip()
            if not ga or not gb or ga == gb or (ga in seen_genes) or (gb in seen_genes):
                excluded_rows.append({"gene_A": ga, "gene_B": gb, "reason": "non_1to1_or_duplicate_gene_id"})
                continue
            seen_genes.add(ga)
            seen_genes.add(gb)
            ua = max(0.0, float(r.get("utr_A") or r.get("utr_total_bp_K") or 0.0))
            ub = max(0.0, float(r.get("utr_B") or r.get("utr_total_bp_N") or 0.0))
            ma = float(r.get("mrna_A") or r.get("mrna_bp_K") or 0.0)
            mb = float(r.get("mrna_B") or r.get("mrna_bp_N") or 0.0)
            n_iso_a = int(float(r.get("n_isoforms_A") or r.get("n_isoforms_K") or 1))
            n_iso_b = int(float(r.get("n_isoforms_B") or r.get("n_isoforms_N") or 1))
            d_utr = math.log2((ua + pseudocount) / (ub + pseudocount))
            d_mrna = math.log2((ma + 1.0) / (mb + 1.0)) if (ma > 0 and mb > 0) else float("nan")
            pass_mrna = True if math.isnan(d_mrna) or min_delta_mrna == 0.0 else (abs(d_mrna) >= min_delta_mrna)
            is_t2 = (abs(d_utr) >= utr_cutoff) and pass_mrna
            zero_tot = min(ua, ub) == 0.0
            if is_t2:
                n_t2 += 1
                if zero_tot:
                    n_z_end += 1
            status = (
                "Tier2_0bpUTR_Trap1A_Warn" if (is_t2 and zero_tot)
                else ("Tier2_Flagged" if is_t2 else "Tier1_Safe")
            )
            dtu_flag = flag_multi_isoform_dtu_caution(n_iso_a, n_iso_b)
            rows_out.append({
                "gene_A": ga,
                "gene_B": gb,
                "utr_A": int(round(ua)),
                "utr_B": int(round(ub)),
                "delta_UTR_log2": f"{d_utr:.4f}",
                "delta_mRNA_log2": "NA" if math.isnan(d_mrna) else f"{d_mrna:.4f}",
                "zero_end": "Yes" if zero_tot else "No",
                "dtu_caution": dtu_flag,
                "status": status,
            })

    out_dir = os.path.dirname(os.path.abspath(out_tsv))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as ofh:
        w = csv.DictWriter(
            ofh,
            fieldnames=["gene_A", "gene_B", "utr_A", "utr_B", "delta_UTR_log2", "delta_mRNA_log2", "zero_end", "dtu_caution", "status"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(rows_out)

    excl_path = excluded_out or os.path.join(out_dir, "excluded_non_1to1.tsv")
    with open(excl_path, "w", encoding="utf-8", newline="\n") as efh:
        ew = csv.DictWriter(efh, fieldnames=["gene_A", "gene_B", "reason"], delimiter="\t")
        ew.writeheader()
        ew.writerows(excluded_rows)

    cov_rows = _load_coverage_qc(coverage_qc_tsv)
    summary = {
        "version": __version__,
        "n_pairs_matched": len(rows_out),
        "n_excluded_non_1to1": len(excluded_rows),
        "n_tier2_pairs": n_t2,
        "tier2_pct": (100.0 * n_t2 / len(rows_out)) if rows_out else 0.0,
        "n_zero_utr_end_tier2": n_z_end,
    }
    if html_out:
        flagged = sorted(
            [r for r in rows_out if r["status"].startswith("Tier2")],
            key=lambda x: abs(float(x["delta_UTR_log2"])),
            reverse=True,
        )
        doc = html_report.build_html_report(
            summary, flagged, coverage_rows=cov_rows, title=f"polyheb-audit v{__version__} Pairwise Audit"
        )
        with open(html_out, "w", encoding="utf-8", newline="\n") as hfh:
            hfh.write(doc)
    return summary


def run_demo(outdir, seed=42):
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    in_tsv = os.path.join(outdir, "demo_pairs.tsv")
    out_tsv = os.path.join(outdir, "demo_audit.tsv")
    out_html = os.path.join(outdir, "demo_report.html")
    with open(in_tsv, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("gene_A\tgene_B\tutr_A\tutr_B\tmrna_A\tmrna_B\n")
        for i in range(1, 51):
            cds = rng.randint(600, 1800)
            if i <= 12:
                ua, ub = rng.randint(1200, 3200), (0 if i <= 3 else rng.randint(80, 350))
            else:
                base = rng.randint(250, 700)
                ua, ub = base + rng.randint(-40, 40), base + rng.randint(-40, 40)
            fh.write(f"SubgA_G{i:03d}\tSubgB_G{i:03d}\t{ua}\t{ub}\t{cds + ua}\t{cds + ub}\n")
    summary = run_pairwise_audit(in_tsv, out_tsv, html_out=out_html)
    print(f"[polyheb-audit v{__version__} demo] Audited {summary['n_pairs_matched']} pairs "
          f"({summary['n_tier2_pairs']} Tier-2, {summary['n_zero_utr_end_tier2']} 0-bp warn) -> {out_html}")
    return 0


def _extract_library_type(rest):
    lt = "full_length"
    cleaned = []
    i = 0
    while i < len(rest):
        if rest[i] == "--library-type" and i + 1 < len(rest):
            lt = rest[i + 1]
            i += 2
        elif rest[i].startswith("--library-type="):
            lt = rest[i].split("=", 1)[1]
            i += 1
        else:
            cleaned.append(rest[i])
            i += 1
    return lt, cleaned


def main(argv=None):
    ap = argparse.ArgumentParser(prog="polyheb-audit", description=f"polyheb-audit v{__version__} unified CLI.")
    ap.add_argument("--version", action="version", version=f"polyheb-audit {__version__}")
    ap.add_argument("--seed", type=int, default=42, help="Global deterministic seed (default: 42).")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="Single-command Box 1 pipeline (guardrail + audit + optional coverage-qc / diagnose-bam / rescue / decay-offset + HTML report).")
    p_run.add_argument("--input", required=True, help="Homoeolog pairs TSV/CSV.")
    p_run.add_argument("--out-dir", "--outdir", dest="out_dir", required=True, help="Output directory.")
    p_run.add_argument("--library-type", default="full_length", choices=["full_length", "total_rna", "3prime_tag"], help="Library chemistry guardrail.")
    p_run.add_argument("--utr-cutoff", type=float, default=0.50)
    p_run.add_argument("--pseudocount", type=float, default=100.0)
    p_run.add_argument("--coverage-qc", default=None, help="Optional precomputed coverage-qc TSV to embed in HTML traffic-light report.")
    p_run.add_argument("--rseqc", default=None, help="Optional RSeQC geneBody_coverage.txt to run check-coverage automatically.")
    p_run.add_argument("--cov-table", default=None, help="Optional coverage table TSV/CSV to run diagnose-bam automatically.")
    p_run.add_argument("--gff", default=None, help="Optional reference GFF3/GTF to run rescue-gtf automatically (blocked for 3prime_tag).")
    p_run.add_argument("--fasta", default=None, help="Optional transcriptome FASTA to run rescue-ref automatically (blocked for 3prime_tag).")
    p_run.add_argument("--rescue-pairs", default=None, help="Optional tx-level pairs TSV for --fasta rescue-ref.")
    p_run.add_argument("--kernel", default=None, help="Optional held-out Tier-1 kernel TSV/CSV for decay-offset.")
    p_run.add_argument("--decay-input", default=None, help="Optional pair-count input TSV/CSV for decay-offset.")
    p_run.add_argument("--allow-trim", action="store_true", help="Assert whether distal UTR trimming is requested (blocked for 3prime_tag).")

    p_aud = sub.add_parser("audit", help="Screen pairwise tetraploid homoeolog UTR asymmetry.")
    p_aud.add_argument("--input", required=True)
    p_aud.add_argument("--out", required=True)
    p_aud.add_argument("--utr-cutoff", type=float, default=0.50)
    p_aud.add_argument("--pseudocount", type=float, default=100.0)
    p_aud.add_argument("--min-delta-mrna", type=float, default=0.0)
    p_aud.add_argument("--html-report", help="Optional standalone HTML report output path.")
    p_aud.add_argument("--coverage-qc", default=None, help="Optional coverage-qc TSV to wire into HTML report.")

    p_demo = sub.add_parser("demo", help="Run 3-second offline demo with TSV + interactive HTML report.")
    p_demo.add_argument("--out-dir", "--outdir", dest="outdir", default="polyheb_demo_out")

    for name in ("rescue-ref", "rescue-gtf", "triads", "check-coverage", "diagnose-bam", "decay-offset"):
        sub.add_parser(name, add_help=False)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "run":
        wants_trim = bool(args.allow_trim or args.gff or args.fasta)
        if wants_trim:
            enforce_library_type_guardrail(args.library_type, action="rescue-gtf" if args.gff else "rescue-ref")
        os.makedirs(args.out_dir, exist_ok=True)
        cov_qc_path = args.coverage_qc
        steps_ran = ["audit"]
        if args.rseqc:
            cov_qc_path = os.path.join(args.out_dir, "coverage_qc.tsv")
            coverage_qc.audit_rseqc_table(args.rseqc, cov_qc_path)
            steps_ran.append("check-coverage")
        out_tsv = os.path.join(args.out_dir, "polyheb_audit.tsv")
        out_html = os.path.join(args.out_dir, "polyheb_report.html")
        s = run_pairwise_audit(
            args.input, out_tsv, args.utr_cutoff, args.pseudocount, 0.0, out_html, coverage_qc_tsv=cov_qc_path
        )
        if args.cov_table:
            diag_tsv = os.path.join(args.out_dir, "diagnose_bam.tsv")
            s["diagnose_bam"] = diagnose_bam.run_diagnose_from_coverage_table(args.cov_table, diag_tsv)
            steps_ran.append("diagnose-bam")
        if args.gff:
            out_gtf = os.path.join(args.out_dir, "polyheb_rescue.gtf")
            out_gtf_stats = os.path.join(args.out_dir, "polyheb_rescue_gtf_stats.tsv")
            s["rescue_gtf"] = rescue_gtf.rescue_gtf_pipeline(
                args.gff, args.input, out_gtf, utr_cutoff=args.utr_cutoff,
                pseudocount=args.pseudocount, stats_out=out_gtf_stats,
            )
            steps_ran.append("rescue-gtf")
        if args.fasta and args.rescue_pairs:
            out_fa = os.path.join(args.out_dir, "polyheb_rescue.fa")
            out_dec = os.path.join(args.out_dir, "polyheb_decoys.txt")
            s["rescue_ref"] = rescue_ref.rescue_fasta_with_decoy_sink(
                args.fasta, args.rescue_pairs, out_fa, decoy_sink_fasta="INLINE",
                decoy_names_out=out_dec, utr_cutoff=args.utr_cutoff, pseudocount=args.pseudocount,
            )
            steps_ran.append("rescue-ref")
        if args.decay_input and args.kernel:
            out_do = os.path.join(args.out_dir, "polyheb_decay_offset.tsv")
            decay_offset.main(["--input", args.decay_input, "--kernel", args.kernel, "--out", out_do])
            steps_ran.append("decay-offset")
        s["library_type"] = args.library_type
        s["trim_allowed"] = (args.library_type != "3prime_tag")
        s["steps_executed"] = steps_ran
        print(f"[polyheb run] {s}")
        return 0
    if args.cmd == "audit":
        s = run_pairwise_audit(
            args.input, args.out, args.utr_cutoff, args.pseudocount, args.min_delta_mrna,
            args.html_report, coverage_qc_tsv=args.coverage_qc,
        )
        print(f"[polyheb audit] {s}")
        return 0
    if args.cmd == "demo":
        return run_demo(args.outdir, seed=args.seed)
    if args.cmd == "rescue-ref":
        lt, rest_clean = _extract_library_type(rest)
        enforce_library_type_guardrail(lt, action="rescue-ref")
        return rescue_ref.main(rest_clean)
    if args.cmd == "rescue-gtf":
        lt, rest_clean = _extract_library_type(rest)
        enforce_library_type_guardrail(lt, action="rescue-gtf")
        return rescue_gtf.main(rest_clean)
    if args.cmd == "triads":
        return triad_audit.main(rest)
    if args.cmd == "check-coverage":
        return coverage_qc.main(rest)
    if args.cmd == "diagnose-bam":
        return diagnose_bam.main(rest)
    if args.cmd == "decay-offset":
        return decay_offset.main(rest)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
