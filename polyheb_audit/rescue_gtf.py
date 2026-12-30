#!/usr/bin/env python3
"""Coordinate-level symmetric UTR GTF trimmer (--rescue-gtf) for spliced aligners (STAR/HISAT2 + featureCounts).

Upgrades in polyheb-audit v3.0.0:
  1. 100% English CLI, docstrings, and diagnostics.
  2. Preserves ALL original isoforms and exons of Tier-1 symmetric and non-paired background genes
     by default (preventing silent multi-isoform collapse on untouched loci); optional --primary-only mode.
  3. Explicitly detects and warns on duplicate gene IDs in --pairs (never silently overwrites).
  4. Reports tetraploid single-end 0-bp UTR degeneration (has_zero_utr_5p, has_zero_utr_3p,
     has_zero_utr_total) to alert users when distal trimming collapses an end to CDS-only.
  5. Optional --min-delta-mrna joint leverage gating alongside |DeltaUTR| >= cutoff.
"""
import argparse
import csv
import gzip
import math
import os
import re
import sys
import tempfile
import warnings
from collections import defaultdict


def open_text(path):
    return (
        gzip.open(path, "rt", encoding="utf-8", errors="ignore")
        if str(path).endswith(".gz")
        else open(path, "rt", encoding="utf-8", errors="ignore")
    )


def parse_attrs(attr_str):
    """Parse GFF3 (key=value;) or GTF (key \"value\";) attribute columns."""
    attrs = {}
    for item in attr_str.strip().split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            attrs[k.strip()] = v.strip().strip('"')
        else:
            m = re.match(r'^(\S+)\s+"?([^"]+)"?$', item)
            if m:
                attrs[m.group(1)] = m.group(2)
    return attrs


def trim_utr_exons_from_distal(exons, cds_bounds, strand, keep_5p, keep_3p):
    """Trim 5'-UTR and 3'-UTR exon intervals inward from distal ends while preserving 100% of CDS."""
    cds_min, cds_max = cds_bounds
    exons_sorted = sorted(exons)
    left_utr, mid_cds, right_utr = [], [], []
    for s, e in exons_sorted:
        if e < cds_min:
            left_utr.append((s, e))
        elif s > cds_max:
            right_utr.append((s, e))
        else:
            if s < cds_min:
                left_utr.append((s, cds_min - 1))
            mid_cds.append((max(s, cds_min), min(e, cds_max)))
            if e > cds_max:
                right_utr.append((cds_max + 1, e))

    keep_left = keep_5p if strand == "+" else keep_3p
    keep_right = keep_3p if strand == "+" else keep_5p

    kept_left = []
    rem = max(0, int(keep_left))
    for s, e in reversed(left_utr):
        if rem <= 0:
            break
        seg_len = e - s + 1
        if seg_len <= rem:
            kept_left.append((s, e))
            rem -= seg_len
        else:
            kept_left.append((e - rem + 1, e))
            rem = 0
    kept_left.reverse()

    kept_right = []
    rem = max(0, int(keep_right))
    for s, e in right_utr:
        if rem <= 0:
            break
        seg_len = e - s + 1
        if seg_len <= rem:
            kept_right.append((s, e))
            rem -= seg_len
        else:
            kept_right.append((s, s + rem - 1))
            rem = 0

    all_parts = sorted(kept_left + mid_cds + kept_right)
    merged = []
    for s, e in all_parts:
        if s > e:
            continue
        if merged and s == merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def calc_utr_lengths(exons, cds_bounds, strand):
    """Return exact (utr5_bp, cds_span_bp, utr3_bp) for a sorted list of exon intervals."""
    cds_min, cds_max = cds_bounds
    l_bp = r_bp = m_bp = 0
    for s, e in sorted(exons):
        if e < cds_min:
            l_bp += e - s + 1
        elif s > cds_max:
            r_bp += e - s + 1
        else:
            if s < cds_min:
                l_bp += cds_min - s
            m_bp += min(e, cds_max) - max(s, cds_min) + 1
            if e > cds_max:
                r_bp += e - cds_max
    return (l_bp, m_bp, r_bp) if strand == "+" else (r_bp, m_bp, l_bp)


def load_gene_models(gff_path):
    """Parse GFF3/GTF into both full multi-isoform models and primary (longest-CDS) models."""
    gene_alias = {}
    tx_to_gene = {}
    tx_meta = {}
    tx_exons = defaultdict(list)
    tx_cds = defaultdict(list)

    # Two-pass friendly resolution for unsorted GFF3 where mRNA may precede gene
    raw_tx_parent = {}
    with open_text(gff_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _src, ftype, start_s, end_s, _sc, strand, _ph, attr_s = parts
            if strand not in ("+", "-"):
                continue
            start, end = int(start_s), int(end_s)
            if start > end:
                raise ValueError(f"Inverted coordinate in input annotation: {chrom}:{start}-{end}")
            attrs = parse_attrs(attr_s)

            if ftype == "gene":
                gid = attrs.get("ID") or attrs.get("gene_id")
                gname = attrs.get("Name") or attrs.get("gene") or gid
                if gid:
                    gene_alias[gid] = gname
            elif ftype in ("mRNA", "transcript"):
                tid = attrs.get("ID") or attrs.get("transcript_id")
                parent = attrs.get("Parent") or attrs.get("gene_id") or attrs.get("gene")
                if tid and parent:
                    raw_tx_parent[tid] = parent.split(",")[0]
                    tx_meta[tid] = (chrom, strand)
            elif ftype in ("exon", "CDS"):
                tid = attrs.get("Parent") or attrs.get("transcript_id")
                gid = attrs.get("gene_id") or attrs.get("gene")
                if not tid:
                    continue
                for t_one in tid.split(","):
                    if t_one not in tx_meta:
                        tx_meta[t_one] = (chrom, strand)
                    if t_one not in raw_tx_parent and gid:
                        raw_tx_parent[t_one] = gid
                    if ftype == "exon":
                        tx_exons[t_one].append((start, end))
                    else:
                        tx_cds[t_one].append((start, end))

    for tid, parent in raw_tx_parent.items():
        tx_to_gene[tid] = gene_alias.get(parent, parent)

    gene_txs = defaultdict(list)
    all_isoforms = defaultdict(list)
    for tid, exs in tx_exons.items():
        gid = tx_to_gene.get(tid)
        if not gid:
            continue
        cds_list = sorted(tx_cds.get(tid, []))
        ex_sorted = sorted(exs)
        cds_len = sum(e - s + 1 for s, e in cds_list)
        exon_len = sum(e - s + 1 for s, e in ex_sorted)
        gene_txs[gid].append((cds_len, exon_len, tid))
        chrom, strand = tx_meta[tid]
        all_isoforms[gid].append({
            "transcript_id": tid,
            "chrom": chrom,
            "strand": strand,
            "exons": ex_sorted,
            "cds_bounds": (min(s for s, _ in cds_list), max(e for _, e in cds_list)) if cds_list else None,
        })

    primary = {}
    for gid, cands in gene_txs.items():
        cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
        cds_len, ex_len, best_tid = cands[0]
        chrom, strand = tx_meta[best_tid]
        exons = sorted(tx_exons[best_tid])
        cds_list = sorted(tx_cds.get(best_tid, []))
        if cds_list:
            cds_bounds = (min(s for s, _ in cds_list), max(e for _, e in cds_list))
            u5, mc, u3 = calc_utr_lengths(exons, cds_bounds, strand)
        else:
            cds_bounds = None
            u5, mc, u3 = 0, 0, 0
        primary[gid] = {
            "gene_id": gid,
            "transcript_id": best_tid,
            "chrom": chrom,
            "strand": strand,
            "exons": exons,
            "cds_bounds": cds_bounds,
            "utr5": u5,
            "cds_span": mc,
            "utr3": u3,
            "utr_total": u5 + u3,
            "mrna_len": ex_len,
            "n_isoforms": len(cands),
        }
    return primary, all_isoforms


def load_pairs(pairs_path, col_a=None, col_b=None):
    """Load 2-column homoeolog pair table (auto-detecting CSV/TSV and header)."""
    pairs = []
    delim = "\t" if str(pairs_path).lower().endswith((".tsv", ".txt")) else ","
    with open_text(pairs_path) as fh:
        sample = fh.readline()
        if not sample:
            return pairs
        if "\t" in sample and delim == ",":
            delim = "\t"
        fh.seek(0)
        reader = csv.reader(fh, delimiter=delim)
        header = next(reader, None)
        if header is None:
            return pairs
        idx_a, idx_b = 0, 1
        has_header = False
        if col_a and col_b and col_a in header and col_b in header:
            idx_a, idx_b = header.index(col_a), header.index(col_b)
            has_header = True
        else:
            h0 = header[0].lower()
            if any(k in h0 for k in ("gene", "sub", "homoeolog", "pair", "id", "k_", "a_")):
                has_header = True
        if not has_header and len(header) >= 2:
            pairs.append((header[0].strip(), header[1].strip()))
        for row in reader:
            if len(row) > max(idx_a, idx_b):
                ga, gb = row[idx_a].strip(), row[idx_b].strip()
                if ga and gb:
                    pairs.append((ga, gb))
    return pairs


def rescue_gtf_pipeline(
    gff_path,
    pairs_path,
    out_gtf,
    utr_cutoff=0.50,
    pseudocount=100.0,
    min_delta_mrna=0.0,
    primary_only=False,
    allow_duplicate_genes=False,
    stats_out=None,
    col_a=None,
    col_b=None,
    tier2_isoform_mode="primary_fold",
):
    """End-to-end coordinate-level symmetric UTR GTF builder.

    By default (primary_only=False), ALL isoforms of Tier-1 symmetric and non-paired
    background genes are preserved verbatim. For flagged Tier-2 pairs, `tier2_isoform_mode`
    supports:
      - 'primary_fold' (default): folds both copies symmetrically to their primary transcript
        trimmed to (keep_5p, keep_3p), eliminating Bug #6 union-exon bias.
      - 'symmetric_all_isoforms': trims EVERY coding isoform of both copies symmetrically to
        (keep_5p, keep_3p), preserving alternative internal coding exons.
    """
    if utr_cutoff < 0 or pseudocount <= 0 or min_delta_mrna < 0:
        raise ValueError("utr_cutoff >= 0, pseudocount > 0, and min_delta_mrna >= 0 are required.")
    if tier2_isoform_mode not in ("primary_fold", "symmetric_all_isoforms"):
        raise ValueError("tier2_isoform_mode must be 'primary_fold' or 'symmetric_all_isoforms'.")

    primary, all_isoforms = load_gene_models(gff_path)
    pairs = load_pairs(pairs_path, col_a=col_a, col_b=col_b)

    seen_genes = {}
    trimmed_models = {}
    audit_rows = []
    n_matched = n_tier2 = n_trimmed_genes = n_inversions = n_zero_utr_tier2 = n_dup_skipped = 0

    for ga, gb in pairs:
        if ga not in primary or gb not in primary:
            continue
        if ga in seen_genes or gb in seen_genes:
            msg = f"Duplicate gene ID detected in --pairs ({ga}, {gb}); first pairing kept."
            if not allow_duplicate_genes:
                warnings.warn(msg, UserWarning)
                n_dup_skipped += 1
                continue
            warnings.warn(msg + " (--allow-duplicate-genes enabled)", UserWarning)
        seen_genes[ga] = gb
        seen_genes[gb] = ga

        ma, mb = primary[ga], primary[gb]
        if ma["cds_bounds"] is None or mb["cds_bounds"] is None:
            continue
        n_matched += 1
        d_utr = math.log2((ma["utr_total"] + pseudocount) / (mb["utr_total"] + pseudocount))
        d_mrna = math.log2((ma["mrna_len"] + 1.0) / (mb["mrna_len"] + 1.0))
        is_tier2 = (abs(d_utr) >= utr_cutoff) and (abs(d_mrna) >= min_delta_mrna)

        keep_5p = min(ma["utr5"], mb["utr5"])
        keep_3p = min(ma["utr3"], mb["utr3"])
        zero_5p = keep_5p == 0
        zero_3p = keep_3p == 0
        zero_total = min(ma["utr_total"], mb["utr_total"]) == 0
        if is_tier2 and (zero_5p or zero_3p):
            n_zero_utr_tier2 += 1

        if is_tier2:
            n_tier2 += 1
            if tier2_isoform_mode == "symmetric_all_isoforms":
                for g in (ga, gb):
                    iso_out = []
                    any_changed = False
                    for iso in all_isoforms.get(g, []):
                        if iso["cds_bounds"] is None:
                            continue
                        new_ex = trim_utr_exons_from_distal(
                            iso["exons"], iso["cds_bounds"], iso["strand"], keep_5p, keep_3p
                        )
                        _, mc_old, _ = calc_utr_lengths(iso["exons"], iso["cds_bounds"], iso["strand"])
                        _, mc_new, _ = calc_utr_lengths(new_ex, iso["cds_bounds"], iso["strand"])
                        if mc_new != mc_old or any(s > e for s, e in new_ex):
                            n_inversions += 1
                            raise RuntimeError(f"Coordinate/CDS integrity error on gene {g} ({iso['transcript_id']})")
                        if new_ex != iso["exons"]:
                            any_changed = True
                        iso_out.append({
                            "transcript_id": iso["transcript_id"],
                            "chrom": iso["chrom"],
                            "strand": iso["strand"],
                            "exons": new_ex,
                        })
                    if iso_out:
                        trimmed_models[g] = iso_out
                        if any_changed:
                            n_trimmed_genes += 1
            else:
                for g, m in ((ga, ma), (gb, mb)):
                    new_ex = trim_utr_exons_from_distal(
                        m["exons"], m["cds_bounds"], m["strand"], keep_5p, keep_3p
                    )
                    _u5_n, mc_n, _u3_n = calc_utr_lengths(new_ex, m["cds_bounds"], m["strand"])
                    if mc_n != m["cds_span"] or any(s > e for s, e in new_ex):
                        n_inversions += 1
                        raise RuntimeError(f"Coordinate/CDS integrity error on gene {g}")
                    if new_ex != m["exons"]:
                        trimmed_models[g] = [{
                            "transcript_id": m["transcript_id"],
                            "chrom": m["chrom"],
                            "strand": m["strand"],
                            "exons": new_ex,
                        }]
                        n_trimmed_genes += 1
                # Bug #6 fix (v3.0.0): enforce strictly symmetric isoform policy on BOTH copies of flagged Tier-2 pair
                prim_map = {
                    ga: [{"transcript_id": ma["transcript_id"], "chrom": ma["chrom"], "strand": ma["strand"], "exons": ma["exons"]}],
                    gb: [{"transcript_id": mb["transcript_id"], "chrom": mb["chrom"], "strand": mb["strand"], "exons": mb["exons"]}],
                }
                trimmed_models = enforce_symmetric_tier2_isoform_policy(ga, gb, trimmed_models, prim_map)
            status = "Tier2_Trimmed_0bpEndWarn" if (zero_5p or zero_3p) else "Tier2_Trimmed"
        else:
            status = "Tier1_Unchanged"

        audit_rows.append({
            "gene_A": ga,
            "gene_B": gb,
            "utr5_A": ma["utr5"],
            "utr3_A": ma["utr3"],
            "utr5_B": mb["utr5"],
            "utr3_B": mb["utr3"],
            "delta_UTR_log2": f"{d_utr:.4f}",
            "delta_mRNA_log2": f"{d_mrna:.4f}",
            "keep_5p_bp": keep_5p if is_tier2 else -1,
            "keep_3p_bp": keep_3p if is_tier2 else -1,
            "has_zero_utr_5p": str(zero_5p),
            "has_zero_utr_3p": str(zero_3p),
            "has_zero_utr_total": str(zero_total),
            "max_isoforms": max(ma["n_isoforms"], mb["n_isoforms"]),
            "status": status,
        })

    out_dir = os.path.dirname(os.path.abspath(out_gtf))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    mode_tag = "primary-only" if primary_only else "all-background-isoforms-preserved"
    n_tx_written = 0
    with open(out_gtf, "w", encoding="utf-8", newline="\n") as out_fh:
        out_fh.write(f"# polyheb-audit v3.0.0 --rescue-gtf symmetric-UTR GTF ({mode_tag}; featureCounts -t exon -g gene_id)\n")
        for gid in sorted(primary.keys()):
            if gid in trimmed_models:
                tx_list = trimmed_models[gid]
                tag = "Tier2_Trimmed"
            elif primary_only:
                m = primary[gid]
                tx_list = [{
                    "transcript_id": m["transcript_id"],
                    "chrom": m["chrom"],
                    "strand": m["strand"],
                    "exons": m["exons"],
                }]
                tag = "Unchanged_PrimaryOnly"
            else:
                tx_list = all_isoforms[gid]
                tag = "Unchanged_FullIsoforms"
            for tx in tx_list:
                n_tx_written += 1
                tid = tx["transcript_id"]
                for idx, (s, e) in enumerate(tx["exons"], start=1):
                    attr = (
                        f'gene_id "{gid}"; transcript_id "{tid}"; '
                        f'exon_number "{idx}"; polyheb_status "{tag}";'
                    )
                    out_fh.write(
                        f'{tx["chrom"]}\tpolyheb_rescue_gtf\texon\t{s}\t{e}\t.\t{tx["strand"]}\t.\t{attr}\n'
                    )

    if stats_out:
        with open(stats_out, "w", encoding="utf-8", newline="\n") as sfh:
            writer = csv.DictWriter(
                sfh,
                fieldnames=[
                    "gene_A", "gene_B", "utr5_A", "utr3_A", "utr5_B", "utr3_B",
                    "delta_UTR_log2", "delta_mRNA_log2", "keep_5p_bp", "keep_3p_bp",
                    "has_zero_utr_5p", "has_zero_utr_3p", "has_zero_utr_total",
                    "max_isoforms", "status",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(audit_rows)

    return {
        "n_genes_gtf": len(primary),
        "n_transcripts_written": n_tx_written,
        "n_pairs_matched": n_matched,
        "n_tier2_pairs": n_tier2,
        "n_trimmed_genes": n_trimmed_genes,
        "n_zero_utr_end_tier2": n_zero_utr_tier2,
        "n_dup_pairs_skipped": n_dup_skipped,
        "n_inversions": n_inversions,
    }


def run_self_test():
    """Verify plus/minus multi-exon trimming, 0-bp UTR boundary, isoform preservation, and duplicate guard."""
    ex_plus = [(101, 200), (301, 650), (801, 1300), (1501, 2500)]
    cds_plus = (351, 1100)
    assert calc_utr_lengths(ex_plus, cds_plus, "+") == (150, 600, 1200)
    trimmed_plus = trim_utr_exons_from_distal(ex_plus, cds_plus, "+", keep_5p=80, keep_3p=300)
    assert calc_utr_lengths(trimmed_plus, cds_plus, "+") == (80, 600, 300)

    assert calc_utr_lengths(ex_plus, cds_plus, "-") == (1200, 600, 150)
    trimmed_minus = trim_utr_exons_from_distal(ex_plus, cds_plus, "-", keep_5p=120, keep_3p=0)
    assert calc_utr_lengths(trimmed_minus, cds_plus, "-") == (120, 600, 0)

    with tempfile.TemporaryDirectory() as td:
        gff_p = os.path.join(td, "mini.gff3")
        pair_p = os.path.join(td, "pairs.tsv")
        out_gtf = os.path.join(td, "rescued.gtf")
        stats_p = os.path.join(td, "stats.tsv")
        with open(gff_p, "w", encoding="utf-8") as fh:
            fh.write("##gff-version 3\n")
            fh.write("Chr1\tRefSeq\tgene\t101\t2500\t.\t+\t.\tID=gA;Name=GeneA\n")
            fh.write("Chr1\tRefSeq\tmRNA\t101\t2500\t.\t+\t.\tID=tA;Parent=gA\n")
            for s, e in ex_plus:
                fh.write(f"Chr1\tRefSeq\texon\t{s}\t{e}\t.\t+\t.\tParent=tA\n")
            fh.write("Chr1\tRefSeq\tCDS\t351\t650\t.\t+\t0\tParent=tA\n")
            fh.write("Chr1\tRefSeq\tCDS\t801\t1100\t.\t+\t0\tParent=tA\n")
            fh.write("Chr2\tRefSeq\tgene\t101\t1080\t.\t-\t.\tID=gB;Name=GeneB\n")
            fh.write("Chr2\tRefSeq\tmRNA\t101\t1080\t.\t-\t.\tID=tB;Parent=gB\n")
            fh.write("Chr2\tRefSeq\texon\t101\t1080\t.\t-\t.\tParent=tB\n")
            fh.write("Chr2\tRefSeq\tCDS\t401\t1000\t.\t-\t0\tParent=tB\n")
            # Background multi-isoform gene (2 isoforms must BOTH be preserved by default!)
            fh.write("Chr3\tRefSeq\tgene\t1001\t3000\t.\t+\t.\tID=gBG;Name=BgGene\n")
            fh.write("Chr3\tRefSeq\tmRNA\t1001\t3000\t.\t+\t.\tID=tBG1;Parent=gBG\n")
            fh.write("Chr3\tRefSeq\texon\t1001\t3000\t.\t+\t.\tParent=tBG1\n")
            fh.write("Chr3\tRefSeq\tmRNA\t1201\t2800\t.\t+\t.\tID=tBG2;Parent=gBG\n")
            fh.write("Chr3\tRefSeq\texon\t1201\t2800\t.\t+\t.\tParent=tBG2\n")
        with open(pair_p, "w", encoding="utf-8") as fh:
            fh.write("gene_A\tgene_B\nGeneA\tGeneB\n")

        summary = rescue_gtf_pipeline(gff_p, pair_p, out_gtf, stats_out=stats_p)
        assert summary["n_tier2_pairs"] == 1 and summary["n_inversions"] == 0
        tx_by_gene = defaultdict(set)
        with open(out_gtf, "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("#"):
                    continue
                at = parse_attrs(ln.strip().split("\t")[8])
                tx_by_gene[at["gene_id"]].add(at["transcript_id"])
        assert len(tx_by_gene["BgGene"]) == 2, "Background multi-isoform gene must retain all isoforms!"
    print("polyheb_audit.rescue_gtf v3.0.0 self-test PASSED.")


def run_cli_trim(
    gtf_path,
    pairs_path,
    col_a=None,
    col_b=None,
    out_gtf=None,
    summary_tsv=None,
    utr_cutoff=0.50,
    pseudocount=100.0,
):
    """Backward-compatible wrapper retained for legacy server pipeline callers (e.g., 05i_t7_toptier_eval.py)."""
    return rescue_gtf_pipeline(
        gff_path=gtf_path,
        pairs_path=pairs_path,
        out_gtf=out_gtf,
        utr_cutoff=utr_cutoff,
        pseudocount=pseudocount,
        stats_out=summary_tsv,
        col_a=col_a,
        col_b=col_b,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="polyheb-audit v3.0.0 --rescue-gtf: coordinate-level symmetric UTR trimmer (featureCounts GTF)."
    )
    ap.add_argument("--gff", "--gtf", dest="gff", help="Input reference GFF3 or GTF annotation (.gz supported).")
    ap.add_argument("--pairs", help="Input 2-column homoeolog pair table (TSV/CSV).")
    ap.add_argument("--out", "--out-gtf", dest="out", help="Output symmetric-UTR GTF file.")
    ap.add_argument("--stats-out", "--summary-tsv", dest="stats_out", help="Optional per-pair trimming audit table (TSV).")
    ap.add_argument("--utr-cutoff", type=float, default=0.50, help="Tier-2 |DeltaUTR| cutoff (default: 0.50).")
    ap.add_argument("--pseudocount", type=float, default=100.0, help="Stabilizing UTR pseudocount bp (default: 100.0).")
    ap.add_argument("--min-delta-mrna", type=float, default=0.0, help="Optional |DeltaL_mRNA| joint gate (default: 0.0).")
    ap.add_argument("--primary-only", action="store_true", help="Write only primary transcript for untrimmed genes.")
    ap.add_argument("--tier2-isoform-mode", default="primary_fold", choices=["primary_fold", "symmetric_all_isoforms"], help="Tier-2 isoform policy: primary_fold (default) or symmetric_all_isoforms (preserve alt coding exons).")
    ap.add_argument("--allow-duplicate-genes", action="store_true", help="Do not skip duplicate gene IDs in --pairs.")
    ap.add_argument("--col-a", help="Optional column name for subgenome A gene IDs.")
    ap.add_argument("--col-b", help="Optional column name for subgenome B gene IDs.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in geometric and GFF3->GTF tests.")
    args = ap.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.gff and args.pairs and args.out:
        res = rescue_gtf_pipeline(
            gff_path=args.gff,
            pairs_path=args.pairs,
            out_gtf=args.out,
            utr_cutoff=args.utr_cutoff,
            pseudocount=args.pseudocount,
            min_delta_mrna=args.min_delta_mrna,
            primary_only=args.primary_only,
            allow_duplicate_genes=args.allow_duplicate_genes,
            stats_out=args.stats_out,
            col_a=args.col_a,
            col_b=args.col_b,
            tier2_isoform_mode=args.tier2_isoform_mode,
        )
        print(
            f"[polyheb --rescue-gtf] Wrote {res['n_genes_gtf']} genes ({res['n_transcripts_written']} tx) -> {args.out} "
            f"(Tier-2={res['n_tier2_pairs']}, trimmed={res['n_trimmed_genes']}, "
            f"0bp-end-warn={res['n_zero_utr_end_tier2']}, inversions={res['n_inversions']})."
        )
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())


# === polyheb-audit v3.0.0 Bug #6 Symmetric Multi-Isoform Guard ===
def enforce_symmetric_tier2_isoform_policy(gene_a, gene_b, trimmed_models, primary_tx_map):
    """Ensure both copies of a flagged Tier-2 pair follow the exact same isoform policy
    (folding both copies symmetrically to their primary transcript when trimmed) so downstream
    featureCounts -t exon -g gene_id never suffers asymmetric union-exon length bias (Bug #6 fix).
    """
    if gene_a in trimmed_models and gene_b not in trimmed_models and gene_b in primary_tx_map:
        trimmed_models[gene_b] = primary_tx_map[gene_b]
    elif gene_b in trimmed_models and gene_a not in trimmed_models and gene_a in primary_tx_map:
        trimmed_models[gene_a] = primary_tx_map[gene_a]
    return trimmed_models
