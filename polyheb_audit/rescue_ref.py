#!/usr/bin/env python3
"""Decoy-buffered symmetric-UTR transcriptome FASTA builder (--rescue-ref --decoy-sink).

Innovation in polyheb-audit v3.0.0:
  Instead of hard-deleting trimmed distal UTR overhangs (which allows ~35-49% of excised
  overhang reads to migrate off-target to paralogs or non-RBH background genes), --decoy-sink
  retains every excised distal UTR segment (>= min_decoy_bp) as an explicit decoy sink sequence
  (plus a Salmon-ready decoys.txt list), absorbing distal overhang reads without inflating the
  longer homoeolog or contaminating untrimmed genes.
"""
import argparse
import csv
import gzip
import math
import os
import sys


def open_text(path):
    return (
        gzip.open(path, "rt", encoding="utf-8", errors="ignore")
        if str(path).endswith(".gz")
        else open(path, "rt", encoding="utf-8", errors="ignore")
    )


def read_fasta(path, warn_duplicates=True):
    """Read FASTA with duplicate sequence-ID guard (Bug #5 fix)."""
    seqs = {}
    dup_ids = []
    cur_id = None
    buf = []
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    if cur_id in seqs:
                        dup_ids.append(cur_id)
                    else:
                        seqs[cur_id] = "".join(buf)
                cur_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur_id is not None:
            if cur_id in seqs:
                dup_ids.append(cur_id)
            else:
                seqs[cur_id] = "".join(buf)
    if warn_duplicates and dup_ids:
        sys.stderr.write(f"[WARN] Skipped {len(dup_ids)} duplicate FASTA record IDs (first: {dup_ids[0]}).\n")
    return seqs


def strip_decoys_and_renormalize_kallisto(in_abundance_tsv, out_abundance_tsv, decoy_prefix="POLYHEB_DECOY"):
    """Remove POLYHEB_DECOY* sink transcripts prior to DESeq2/edgeR import and renormalize TPM to 1e6 (Bug #5 fix)."""
    rows = []
    with open_text(in_abundance_tsv) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        fns = list(rd.fieldnames or [])
        for r in rd:
            tid = r.get("target_id", "")
            if tid.startswith(decoy_prefix):
                continue
            rows.append(r)
    tot_tpm = sum(float(r.get("tpm", 0.0)) for r in rows)
    scale = (1e6 / tot_tpm) if tot_tpm > 0 else 1.0
    for r in rows:
        if "tpm" in r:
            r["tpm"] = f"{float(r['tpm']) * scale:.6f}"
    with open(out_abundance_tsv, "w", encoding="utf-8", newline="\n") as ofh:
        w = csv.DictWriter(ofh, fieldnames=fns, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_fasta_record(fh, seq_id, seq, width=80):
    fh.write(f">{seq_id}\n")
    for i in range(0, len(seq), width):
        fh.write(seq[i : i + width] + "\n")


def rescue_fasta_with_decoy_sink(
    mrna_fasta,
    pairs_tsv,
    out_fasta,
    decoy_sink_fasta=None,
    decoy_names_out=None,
    utr_cutoff=0.50,
    pseudocount=100.0,
    min_delta_mrna=0.0,
    min_decoy_bp=31,
    strict_coords=False,
):
    """Build symmetric-UTR FASTA with optional distal-UTR decoy sink records.

    pairs_tsv must contain columns:
      tx_A, tx_B, utr5_A, cds_A, utr3_A, utr5_B, cds_B, utr3_B

    CDS integrity guard (v3.0.0): verifies utr5 + cds + utr3 == len(seq) for every
    trimmed transcript so mismatched tables can never slice into coding sequence.
    """
    seqs = read_fasta(mrna_fasta)
    trimmed = {}
    decoys = []
    seen_decoy_ids = set()
    n_tier2 = n_trimmed_tx = n_decoys = n_coord_mismatch_skipped = 0

    with open_text(pairs_tsv) as fh:
        reader = csv.DictReader(fh, delimiter="\t" if pairs_tsv.endswith((".tsv", ".txt")) else ",")
        for row in reader:
            ta, tb = row["tx_A"].strip(), row["tx_B"].strip()
            if ta not in seqs or tb not in seqs:
                continue
            u5a, cdsa, u3a = int(row["utr5_A"]), int(row["cds_A"]), int(row["utr3_A"])
            u5b, cdsb, u3b = int(row["utr5_B"]), int(row["cds_B"]), int(row["utr3_B"])
            utot_a, utot_b = u5a + u3a, u5b + u3b
            d_utr = math.log2((utot_a + pseudocount) / (utot_b + pseudocount))
            d_mrna = math.log2((len(seqs[ta]) + 1.0) / (len(seqs[tb]) + 1.0))
            if abs(d_utr) < utr_cutoff or abs(d_mrna) < min_delta_mrna:
                continue

            # CDS-protection coordinate length validation before trimming
            bad_len = ((u5a + cdsa + u3a) != len(seqs[ta])) or ((u5b + cdsb + u3b) != len(seqs[tb]))
            if bad_len:
                msg = (
                    f"[WARN] Transcript length mismatch for pair ({ta}, {tb}): "
                    f"FASTA=({len(seqs[ta])}, {len(seqs[tb])}) vs utr5+cds+utr3=({u5a+cdsa+u3a}, {u5b+cdsb+u3b}); "
                    "skipping trim to protect CDS integrity."
                )
                if strict_coords:
                    raise ValueError(msg)
                sys.stderr.write(msg + "\n")
                n_coord_mismatch_skipped += 1
                continue

            n_tier2 += 1
            keep_5p = min(u5a, u5b)
            keep_3p = min(u3a, u3b)
            for tx_id, u5, cds, u3 in ((ta, u5a, cdsa, u3a), (tb, u5b, cdsb, u3b)):
                s = seqs[tx_id]
                cut_5p = max(0, u5 - keep_5p)
                cut_3p = max(0, u3 - keep_3p)
                if cut_5p == 0 and cut_3p == 0:
                    continue
                end_idx = len(s) - cut_3p if cut_3p > 0 else len(s)
                if cut_5p >= end_idx or (end_idx - cut_5p) < cds:
                    continue
                trimmed[tx_id] = s[cut_5p:end_idx]
                n_trimmed_tx += 1
                if cut_5p >= min_decoy_bp:
                    did = f"POLYHEB_DECOY_5P__{tx_id}"
                    if did not in seen_decoy_ids:
                        seen_decoy_ids.add(did)
                        decoys.append((did, s[:cut_5p]))
                        n_decoys += 1
                if cut_3p >= min_decoy_bp:
                    did = f"POLYHEB_DECOY_3P__{tx_id}"
                    if did not in seen_decoy_ids:
                        seen_decoy_ids.add(did)
                        decoys.append((did, s[end_idx:]))
                        n_decoys += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_fasta)), exist_ok=True)
    with open(out_fasta, "w", encoding="utf-8", newline="\n") as out_fh:
        for tx_id, s in seqs.items():
            write_fasta_record(out_fh, tx_id, trimmed.get(tx_id, s))
        if decoy_sink_fasta == "INLINE":
            for d_id, d_seq in decoys:
                write_fasta_record(out_fh, d_id, d_seq)

    if decoy_sink_fasta and decoy_sink_fasta != "INLINE":
        os.makedirs(os.path.dirname(os.path.abspath(decoy_sink_fasta)), exist_ok=True)
        with open(decoy_sink_fasta, "w", encoding="utf-8", newline="\n") as dfh:
            for d_id, d_seq in decoys:
                write_fasta_record(dfh, d_id, d_seq)

    if decoy_names_out:
        with open(decoy_names_out, "w", encoding="utf-8", newline="\n") as nfh:
            for d_id, _ in decoys:
                nfh.write(d_id + "\n")

    return {
        "n_transcripts_total": len(seqs),
        "n_tier2_pairs": n_tier2,
        "n_trimmed_transcripts": n_trimmed_tx,
        "n_decoy_sinks": n_decoys,
        "n_coord_mismatch_skipped": n_coord_mismatch_skipped,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="polyheb-audit v3.0.0 --rescue-ref: decoy-buffered symmetric-UTR FASTA builder."
    )
    ap.add_argument("--fasta", required=True, help="Input reference transcriptome FASTA.")
    ap.add_argument("--pairs", required=True, help="Pairs TSV with tx_A/B and utr5/cds/utr3 lengths.")
    ap.add_argument("--out", required=True, help="Output rescued transcriptome FASTA.")
    ap.add_argument("--decoy-sink", help="Optional output FASTA for excised distal UTR decoys (or 'INLINE' to append to --out for Salmon gentrome).")
    ap.add_argument("--decoy-names", help="Optional output decoys.txt listing decoy sink sequence IDs (for Salmon -d).")
    ap.add_argument("--utr-cutoff", type=float, default=0.50)
    ap.add_argument("--pseudocount", type=float, default=100.0)
    ap.add_argument("--min-delta-mrna", type=float, default=0.0)
    ap.add_argument("--min-decoy-bp", type=int, default=31, help="Minimum excised overhang bp written as decoy (default: 31).")
    ap.add_argument("--strict-coords", action="store_true", help="Abort with ValueError if utr5+cds+utr3 != len(seq).")
    args = ap.parse_args(argv)
    res = rescue_fasta_with_decoy_sink(
        mrna_fasta=args.fasta,
        pairs_tsv=args.pairs,
        out_fasta=args.out,
        decoy_sink_fasta=args.decoy_sink,
        decoy_names_out=args.decoy_names,
        utr_cutoff=args.utr_cutoff,
        pseudocount=args.pseudocount,
        min_delta_mrna=args.min_delta_mrna,
        min_decoy_bp=args.min_decoy_bp,
        strict_coords=args.strict_coords,
    )
    print(
        f"[polyheb --rescue-ref] Wrote {res['n_transcripts_total']} tx -> {args.out} "
        f"(Tier-2={res['n_tier2_pairs']}, trimmed={res['n_trimmed_transcripts']}, decoy_sinks={res['n_decoy_sinks']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
