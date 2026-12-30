#!/usr/bin/env python3
"""Short-read BAM empirical boundary classifier (--diagnose-bam) distinguishing:
  - S1_Biological_APA       : Distal overhang on longer copy is genuinely transcribed AND
                              flanking downstream region of shorter copy has no read spillover.
  - S2a_Unilateral_Trunc    : Shorter copy shows strong unannotated read spillover immediately
                              past its annotated UTR boundary (annotation truncation artifact).
  - S2b_Unexpressed_Overhang: Longer copy's annotated distal UTR overhang has near-zero read
                              support relative to CDS (over-annotation / true Trap 2 source).
  - Unresolved_LowDepth     : Insufficient CDS coverage to classify reliably.

Pure-Python core works directly on precomputed coverage tables or bedGraph; optional pysam
accelerates direct indexed BAM querying (pip install polyheb-audit[bam]).
"""
import argparse
import csv
import sys


def classify_pair_coverage(
    cov_cds_long,
    cov_distal_long,
    cov_cds_short,
    cov_flank_short,
    min_cds_cov=5.0,
    overhang_min_ratio=0.15,
    spillover_min_ratio=0.25,
):
    """Classify a single Tier-2 homoeolog pair into S1 / S2a / S2b / Unresolved."""
    if cov_cds_long < min_cds_cov or cov_cds_short < min_cds_cov:
        return {
            "r_overhang_long": float("nan"),
            "r_spillover_short": float("nan"),
            "diagnosis": "Unresolved_LowDepth",
            "recommended_action": "Flag_Tier2_Check_HigherDepth",
        }
    r_over = cov_distal_long / max(cov_cds_long, 1e-9)
    r_spill = cov_flank_short / max(cov_cds_short, 1e-9)

    if r_over < overhang_min_ratio:
        diag = "S2b_Unexpressed_Overhang"
        rec = "Apply_RescueRef_DecoySink (True_Trap2_OverAnnotation)"
    elif r_spill >= spillover_min_ratio:
        diag = "S2a_Unilateral_Trunc"
        rec = "Extend_Short_UTR_or_Apply_RescueRef (Annotation_Truncation)"
    else:
        diag = "S1_Biological_APA"
        rec = "Explicit_PairOffset_or_RescueRef_Sensitivity (True_UTR_Divergence)"

    return {
        "r_overhang_long": round(r_over, 4),
        "r_spillover_short": round(r_spill, 4),
        "diagnosis": diag,
        "recommended_action": rec,
    }


def query_bam_mean_depth(bam, chrom, start_1based, end_1based, min_mapq=10, strand=None):
    """Compute strict filtered mean per-base read depth over a 1-based closed interval (Bug #2 fix).
    Excludes unmapped (0x4), secondary (0x100), qcfail (0x200), duplicate (0x400), supplementary (0x800),
    and alignments with MAPQ < min_mapq.
    """
    s0 = max(0, int(start_1based) - 1)
    e0 = max(s0 + 1, int(end_1based))
    length = e0 - s0
    total_bases = 0
    for col in bam.pileup(
        chrom, s0, e0,
        truncate=True,
        stepper="all",
        min_mapping_quality=int(min_mapq),
        ignore_overlaps=True,
        ignore_orphans=False,
        flag_filter=0x4 | 0x100 | 0x200 | 0x400 | 0x800,
        max_depth=100000,
    ):
        if strand in ("+", "-"):
            want_rev = (strand == "-")
            total_bases += sum(1 for pr in col.pileups if (not pr.is_del and not pr.is_refskip and pr.alignment.is_reverse == want_rev))
        else:
            total_bases += col.nsegments
    return total_bases / float(length)


def annotate_neighbor_3p_overlap_1kb(gene_intervals, window_bp=1000):
    """Flag genes whose 3' end lies within window_bp of any neighboring gene (Bug #2 enhancement)."""
    flags = {}
    by_chr = {}
    for gid, (chrom, start, end, strand) in gene_intervals.items():
        by_chr.setdefault(chrom, []).append((start, end, gid, strand))
    for chrom, items in by_chr.items():
        items.sort()
        for i, (s, e, gid, st) in enumerate(items):
            p3 = e if st == "+" else s
            hit = False
            for j in range(max(0, i - 15), min(len(items), i + 16)):
                if i == j:
                    continue
                os_, oe_, _, _ = items[j]
                if os_ - window_bp <= p3 <= oe_ + window_bp:
                    hit = True
                    break
            flags[gid] = hit
    return flags


def run_diagnose_from_coverage_table(in_tsv, out_tsv, min_cds_cov=5.0, overhang_min=0.15, spillover_min=0.25):
    """Classify pairs from a TSV containing cov_cds_long, cov_distal_long, cov_cds_short, cov_flank_short."""
    rows_out = []
    counts = {}
    with open(in_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t" if in_tsv.endswith((".tsv", ".txt")) else ",")
        fieldnames = list(reader.fieldnames) + [
            "r_overhang_long", "r_spillover_short", "diagnosis", "recommended_action"
        ]
        for row in reader:
            res = classify_pair_coverage(
                float(row["cov_cds_long"]),
                float(row["cov_distal_long"]),
                float(row["cov_cds_short"]),
                float(row["cov_flank_short"]),
                min_cds_cov=min_cds_cov,
                overhang_min_ratio=overhang_min,
                spillover_min_ratio=spillover_min,
            )
            row.update(res)
            rows_out.append(row)
            counts[res["diagnosis"]] = counts.get(res["diagnosis"], 0) + 1

    with open(out_tsv, "w", encoding="utf-8", newline="\n") as ofh:
        writer = csv.DictWriter(ofh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows_out)
    return counts


def run_diagnose_from_bam(bam_path, coords_tsv, out_tsv, min_cds_cov=5.0, overhang_min=0.15, spillover_min=0.25):
    """Directly query indexed BAM over genomic intervals for Tier-2 pairs (requires optional pysam)."""
    try:
        import pysam
    except ImportError as exc:
        raise ImportError(
            "Direct BAM querying requires optional dependency 'pysam'. "
            "Install via: pip install polyheb-audit[bam] (or supply a precomputed --cov-table)."
        ) from exc

    rows_out = []
    counts = {}
    with pysam.AlignmentFile(bam_path, "rb") as bam, open(coords_tsv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames) + [
            "cov_cds_long", "cov_distal_long", "cov_cds_short", "cov_flank_short",
            "r_overhang_long", "r_spillover_short", "diagnosis", "recommended_action",
        ]
        for row in reader:
            c_cl = query_bam_mean_depth(bam, row["chrom_long"], row["cds_start_long"], row["cds_end_long"])
            c_dl = query_bam_mean_depth(bam, row["chrom_long"], row["distal_start_long"], row["distal_end_long"])
            c_cs = query_bam_mean_depth(bam, row["chrom_short"], row["cds_start_short"], row["cds_end_short"])
            c_fs = query_bam_mean_depth(bam, row["chrom_short"], row["flank_start_short"], row["flank_end_short"])
            res = classify_pair_coverage(c_cl, c_dl, c_cs, c_fs, min_cds_cov, overhang_min, spillover_min)
            row.update({
                "cov_cds_long": round(c_cl, 3),
                "cov_distal_long": round(c_dl, 3),
                "cov_cds_short": round(c_cs, 3),
                "cov_flank_short": round(c_fs, 3),
                **res,
            })
            rows_out.append(row)
            counts[res["diagnosis"]] = counts.get(res["diagnosis"], 0) + 1

    with open(out_tsv, "w", encoding="utf-8", newline="\n") as ofh:
        writer = csv.DictWriter(ofh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows_out)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="polyheb-audit v3.0.0 --diagnose-bam: classify Tier-2 pairs into S1 (APA) vs S2a (truncation) vs S2b (over-annotation)."
    )
    ap.add_argument("--bam", help="Indexed STAR/HISAT2 BAM file (requires optional pysam).")
    ap.add_argument("--coords", help="Tier-2 genomic interval table (TSV) when using --bam.")
    ap.add_argument("--cov-table", help="Precomputed coverage table (TSV/CSV) for pure-Python mode.")
    ap.add_argument("--out", required=True, help="Output diagnosis table (TSV).")
    ap.add_argument("--min-cds-cov", type=float, default=5.0)
    ap.add_argument("--overhang-min", type=float, default=0.15)
    ap.add_argument("--spillover-min", type=float, default=0.25)
    args = ap.parse_args(argv)

    if args.cov_table:
        counts = run_diagnose_from_coverage_table(
            args.cov_table, args.out, args.min_cds_cov, args.overhang_min, args.spillover_min
        )
    elif args.bam and args.coords:
        counts = run_diagnose_from_bam(
            args.bam, args.coords, args.out, args.min_cds_cov, args.overhang_min, args.spillover_min
        )
    else:
        ap.error("Provide either --cov-table OR both --bam and --coords.")
    print(f"[polyheb --diagnose-bam] Classification summary -> {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
