"""Comprehensive v3.0.0 integration, edge-case, and statistical-boundary test suite (L6 upgrade)."""
import math
import os
import tempfile
import unittest
import numpy as np
import pandas as pd

from polyheb_audit import (
    cli,
    coverage_qc,
    decay_offset,
    diagnose_bam,
    rescue_gtf,
    rescue_ref,
    triad_audit,
)


class TestPolyHEBv300IntegrationAndEdges(unittest.TestCase):
    # --- 1. Decay-offset kernel, tail, and EB parameter boundaries ---
    def test_capture_integral_zero_and_tiny_length(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9]
        self.assertGreaterEqual(decay_offset.capture_integral(0.0, w), 0.0)
        self.assertGreater(decay_offset.capture_integral(25.0, w), 0.0)
        self.assertGreater(decay_offset.capture_integral(500.0, w), decay_offset.capture_integral(100.0, w))

    def test_capture_integral_monotone_in_length_for_positive_kernel(self):
        w = [0.05, 0.3, 1.34, 1.0, 0.88, 0.82, 0.80]  # non-monotone proximal, positive integrable!
        vals = [decay_offset.capture_integral(L, w, bin_width=50.0) for L in (50, 150, 350, 600, 1200)]
        for a, b in zip(vals, vals[1:]):
            self.assertGreater(b, a)

    def test_capture_integral_non_monotone_proximal_tail_positive(self):
        w = [0.049, 0.25, 0.60, 1.338, 1.05, 0.89, 0.85, 0.80]
        phi_short = decay_offset.capture_integral(200.0, w, bin_width=50.0)
        phi_long = decay_offset.capture_integral(2000.0, w, bin_width=50.0, tail_mode="exp_decay")
        self.assertTrue(math.isfinite(phi_short) and phi_short > 0.0)
        self.assertTrue(math.isfinite(phi_long) and phi_long > phi_short)

    def test_eb_weight_prior_monotonicity(self):
        p_lo = decay_offset.empirical_bayes_overhang_weight(5, 100, 300, 600, prior_pi_s1=0.2)
        p_mid = decay_offset.empirical_bayes_overhang_weight(5, 100, 300, 600, prior_pi_s1=0.5)
        p_hi = decay_offset.empirical_bayes_overhang_weight(5, 100, 300, 600, prior_pi_s1=0.8)
        self.assertLessEqual(p_lo, p_mid)
        self.assertLessEqual(p_mid, p_hi)

    def test_eb_weight_rho_bounds_clamped_safely(self):
        for rho in (0.0, 1e-6, 0.01, 0.1, 0.3, 0.5, 0.9):
            w = decay_offset.empirical_bayes_overhang_weight(
                10, 100, 300, 600, overdispersion_rho=rho
            )
            self.assertTrue(0.0 <= w <= 1.0)

    def test_eb_weight_zero_phi_overhang_returns_prior(self):
        w = decay_offset.empirical_bayes_overhang_weight(0, 100, 0.0, 600.0, prior_pi_s1=0.42)
        self.assertAlmostEqual(w, 0.42, places=6)

    def test_eb_weight_zero_total_reads_returns_prior(self):
        w = decay_offset.empirical_bayes_overhang_weight(0, 0, 400.0, 600.0, prior_pi_s1=0.55)
        self.assertAlmostEqual(w, 0.55, places=6)

    def test_eb_weight_increases_with_overhang_reads(self):
        ws = [
            decay_offset.empirical_bayes_overhang_weight(k, 100, 300.0, 500.0)
            for k in (0, 2, 10, 30, 80)
        ]
        for a, b in zip(ws, ws[1:]):
            self.assertLessEqual(a, b)
        self.assertLess(ws[0], 0.15)
        self.assertGreater(ws[-1], 0.90)

    def test_decay_offset_pair_symmetric_returns_zero_offset(self):
        w = [0.2, 0.6, 1.0, 1.0, 1.0, 0.9]
        res = decay_offset.compute_decay_offset_pair(
            200, 200, 500, 500, w, count_a_rescue=120, count_b_rescue=120, expected_ov_reads=0.0
        )
        self.assertAlmostEqual(res["interval_lo"], res["interval_hi"], places=4)

    def test_decay_offset_pair_high_overhang_uses_point_estimate(self):
        w = [0.2, 0.6, 1.0, 1.0, 1.0, 0.9]
        res = decay_offset.compute_decay_offset_pair(
            1000, 200, 1300, 500, w, count_a_rescue=200, count_b_rescue=180, expected_ov_reads=50.0, obs_ov_reads=45
        )
        self.assertTrue(math.isfinite(res["heb_decay_offset"]))
        self.assertLessEqual(res["interval_lo"], res["interval_hi"])

    def test_fit_tier1_kernel_handles_zero_row_gracefully(self):
        mat = np.vstack([np.zeros(10), np.ones((8, 10)) * 5.0])
        res = decay_offset.fit_tier1_physical_distance_kernel(mat, bin_width=50.0)
        self.assertEqual(res["n_genes_used"], 8)
        self.assertTrue(np.all(np.isfinite(res["w_median_anchor_norm"])))

    def test_fit_tier1_kernel_rejects_empty_matrix(self):
        with self.assertRaises((ValueError, Exception)):
            decay_offset.fit_tier1_physical_distance_kernel(np.zeros((3, 10)), bin_width=50.0)

    # --- 2. Negative-strand GFF3 / CDS preservation & multi-isoform rescue ---
    def test_rescue_gtf_minus_strand_preserves_cds(self):
        with tempfile.TemporaryDirectory() as td:
            gff = os.path.join(td, "minus.gff3")
            pairs = os.path.join(td, "pairs.tsv")
            out_gtf = os.path.join(td, "minus_out.gtf")
            with open(gff, "w", encoding="utf-8") as fh:
                fh.write("##gff-version 3\n")
                # Minus-strand gene with long 3'-UTR on the LEFT (genomic coords 101..1100)
                fh.write("Chr1\tRef\tgene\t101\t2000\t.\t-\t.\tID=gA;Name=GeneA\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2000\t.\t-\t.\tID=tA;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t2000\t.\t-\t.\tParent=tA\n")
                fh.write("Chr1\tRef\tCDS\t1101\t1800\t.\t-\t0\tParent=tA\n")
                fh.write("Chr2\tRef\tgene\t101\t1100\t.\t-\t.\tID=gB;Name=GeneB\n")
                fh.write("Chr2\tRef\tmRNA\t101\t1100\t.\t-\t.\tID=tB;Parent=gB\n")
                fh.write("Chr2\tRef\texon\t101\t1100\t.\t-\t.\tParent=tB\n")
                fh.write("Chr2\tRef\tCDS\t201\t900\t.\t-\t0\tParent=tB\n")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\nGeneA\tGeneB\n")
            res = rescue_gtf.rescue_gtf_pipeline(gff, pairs, out_gtf, tier2_isoform_mode="primary_fold")
            self.assertEqual(res["n_inversions"], 0)
            self.assertEqual(res["n_tier2_pairs"], 1)
            gtf_rows = [ln.split("\t") for ln in open(out_gtf, encoding="utf-8") if ln and not ln.startswith("#")]
            ga_row = [r for r in gtf_rows if 'gene_id "GeneA"' in r[8]][0]
            # Exact minus-strand CDS (1101..1800) MUST lie fully inside trimmed exon (1001..2000)!
            self.assertEqual((int(ga_row[3]), int(ga_row[4])), (1001, 2000))
            self.assertTrue(int(ga_row[3]) <= 1101 and int(ga_row[4]) >= 1800)

    def test_rescue_gtf_tier1_pair_unmodified(self):
        with tempfile.TemporaryDirectory() as td:
            gff = os.path.join(td, "sym.gff3")
            pairs = os.path.join(td, "pairs.tsv")
            out_gtf = os.path.join(td, "sym_out.gtf")
            with open(gff, "w", encoding="utf-8") as fh:
                fh.write("##gff-version 3\n")
                for ch, gn, tx in [("Chr1", "GeneA", "tA"), ("Chr2", "GeneB", "tB")]:
                    fh.write(f"{ch}\tRef\tgene\t101\t1000\t.\t+\t.\tID=g{gn};Name={gn}\n")
                    fh.write(f"{ch}\tRef\tmRNA\t101\t1000\t.\t+\t.\tID={tx};Parent=g{gn}\n")
                    fh.write(f"{ch}\tRef\texon\t101\t1000\t.\t+\t.\tParent={tx}\n")
                    fh.write(f"{ch}\tRef\tCDS\t201\t800\t.\t+\t0\tParent={tx}\n")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\nGeneA\tGeneB\n")
            res = rescue_gtf.rescue_gtf_pipeline(gff, pairs, out_gtf)
            self.assertEqual(res["n_tier2_pairs"], 0)
            self.assertEqual(res["n_inversions"], 0)

    def test_rescue_gtf_symmetric_all_isoforms_keeps_minus_strand_cds(self):
        with tempfile.TemporaryDirectory() as td:
            gff = os.path.join(td, "malt.gff3")
            pairs = os.path.join(td, "pairs.tsv")
            out_gtf = os.path.join(td, "malt_out.gtf")
            with open(gff, "w", encoding="utf-8") as fh:
                fh.write("##gff-version 3\n")
                fh.write("Chr1\tRef\tgene\t101\t2500\t.\t-\t.\tID=gA;Name=GeneA\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2500\t.\t-\t.\tID=tA1;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t2500\t.\t-\t.\tParent=tA1\n")
                fh.write("Chr1\tRef\tCDS\t1501\t2200\t.\t-\t0\tParent=tA1\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2500\t.\t-\t.\tID=tA2;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t2500\t.\t-\t.\tParent=tA2\n")
                fh.write("Chr1\tRef\tCDS\t1301\t2200\t.\t-\t0\tParent=tA2\n")
                fh.write("Chr2\tRef\tgene\t101\t1000\t.\t-\t.\tID=gB;Name=GeneB\n")
                fh.write("Chr2\tRef\tmRNA\t101\t1000\t.\t-\t.\tID=tB1;Parent=gB\n")
                fh.write("Chr2\tRef\texon\t101\t1000\t.\t-\t.\tParent=tB1\n")
                fh.write("Chr2\tRef\tCDS\t201\t800\t.\t-\t0\tParent=tB1\n")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\nGeneA\tGeneB\n")
            res = rescue_gtf.rescue_gtf_pipeline(
                gff, pairs, out_gtf, tier2_isoform_mode="symmetric_all_isoforms"
            )
            self.assertEqual(res["n_inversions"], 0)
            gtf_rows = [ln.split("\t") for ln in open(out_gtf, encoding="utf-8") if ln and not ln.startswith("#")]
            ta1 = [r for r in gtf_rows if 'transcript_id "tA1"' in r[8]][0]
            ta2 = [r for r in gtf_rows if 'transcript_id "tA2"' in r[8]][0]
            # Both isoforms preserve their full CDS ranges (tA1: 1501..2200, tA2: 1301..2200)!
            self.assertTrue(int(ta1[3]) <= 1501 and int(ta1[4]) >= 2200)
            self.assertTrue(int(ta2[3]) <= 1301 and int(ta2[4]) >= 2200)

    # --- 3. RescueRef FASTA decoy sink & sequence preservation ---
    def test_rescue_ref_preserves_cds_sequence_verbatim(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "tx.fa")
            pr = os.path.join(td, "pairs.tsv")
            out_fa = os.path.join(td, "out.fa")
            utr5_a, cds_a, utr3_a = "A" * 200, "ATG" + "GCT" * 198 + "TAA", "C" * 1000
            utr5_b, cds_b, utr3_b = "A" * 100, "ATG" + "GCC" * 198 + "TAA", "T" * 200
            with open(fa, "w", encoding="utf-8") as fh:
                fh.write(f">txA\n{utr5_a}{cds_a}{utr3_a}\n>txB\n{utr5_b}{cds_b}{utr3_b}\n")
            with open(pr, "w", encoding="utf-8") as fh:
                fh.write("tx_A\ttx_B\tutr5_A\tcds_A\tutr3_A\tutr5_B\tcds_B\tutr3_B\n")
                fh.write(f"txA\ttxB\t200\t{len(cds_a)}\t1000\t100\t{len(cds_b)}\t200\n")
            res = rescue_ref.rescue_fasta_with_decoy_sink(fa, pr, out_fa)
            self.assertEqual(res["n_trimmed_transcripts"], 1)
            seqs = rescue_ref.read_fasta(out_fa, warn_duplicates=False)
            self.assertIn(cds_a, seqs["txA"])
            self.assertIn(cds_b, seqs["txB"])
            self.assertEqual(len(seqs["txA"]), len(seqs["txB"]))

    def test_rescue_ref_decoy_id_deduplication(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "tx.fa")
            pr = os.path.join(td, "pairs.tsv")
            out_fa = os.path.join(td, "out.fa")
            with open(fa, "w", encoding="utf-8") as fh:
                fh.write(">txA\n" + "A" * 100 + "G" * 300 + "C" * 800 + "\n")
                fh.write(">txB\n" + "A" * 100 + "T" * 300 + "C" * 100 + "\n")
            with open(pr, "w", encoding="utf-8") as fh:
                fh.write("tx_A\ttx_B\tutr5_A\tcds_A\tutr3_A\tutr5_B\tcds_B\tutr3_B\n")
                fh.write("txA\ttxB\t100\t300\t800\t100\t300\t100\n")
            rescue_ref.rescue_fasta_with_decoy_sink(fa, pr, out_fa)
            ids = []
            with open(out_fa, encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith(">"):
                        ids.append(ln[1:].strip().split()[0])
            self.assertEqual(len(ids), len(set(ids)))

    def test_kallisto_strip_renormalizes_tpm_to_1e6(self):
        with tempfile.TemporaryDirectory() as td:
            ab = os.path.join(td, "abund.tsv")
            out_ab = os.path.join(td, "clean.tsv")
            with open(ab, "w", encoding="utf-8") as fh:
                fh.write(
                    "target_id\tlength\teff_length\test_counts\ttpm\n"
                    "G1\t1000\t800\t100\t300000\n"
                    "POLYHEB_DECOY_G1\t500\t300\t50\t400000\n"
                    "G2\t1000\t800\t100\t300000\n"
                )
            rescue_ref.strip_decoys_and_renormalize_kallisto(ab, out_ab)
            df = pd.read_csv(out_ab, sep="\t")
            self.assertAlmostEqual(float(df["tpm"].sum()), 1e6, places=1)

    # --- 4. Coverage QC Box 1 thresholds & 3'-tag guardrails ---
    def test_coverage_qc_box1_thresholds_050_150(self):
        res_u = coverage_qc.fit_decay_lambda([100.0] * 100)
        res_m = coverage_qc.fit_decay_lambda([100.0 * math.exp(1.0 * i / 100.0) for i in range(100)])
        res_s = coverage_qc.fit_decay_lambda([100.0 * math.exp(2.2 * i / 100.0) for i in range(100)])
        self.assertEqual(res_u["regime"], "GREEN_NearUniform")
        self.assertEqual(res_m["regime"], "AMBER_ModerateSkew")
        self.assertEqual(res_s["regime"], "RED_StrongSkew_FlagTier2")

    def test_3prime_tag_blocks_all_trimming_actions(self):
        for act in ("rescue-ref", "rescue-gtf"):
            with self.assertRaises(ValueError):
                cli.enforce_library_type_guardrail("3prime_tag", action=act)
        # Non-trimming full_length passes
        self.assertTrue(cli.enforce_library_type_guardrail("full_length", action="rescue-gtf"))

    # --- 5. Neighbor 3'-overlap diagnostics ---
    def test_neighbor_overlap_opposite_chroms_false(self):
        iv = {"G1": ("chr1", 100, 1000, "+"), "G2": ("chr2", 100, 1000, "+")}
        fl = diagnose_bam.annotate_neighbor_3p_overlap_1kb(iv, window_bp=1000)
        self.assertFalse(fl["G1"])
        self.assertFalse(fl["G2"])

    def test_neighbor_overlap_exact_boundary(self):
        iv = {"G1": ("chr1", 100, 1000, "+"), "G2": ("chr1", 1800, 2500, "+")}
        fl = diagnose_bam.annotate_neighbor_3p_overlap_1kb(iv, window_bp=1000)
        self.assertTrue(fl["G1"])

    # --- 6. End-to-end CLI subcommands ---
    def test_cli_demo_exits_zero(self):
        with tempfile.TemporaryDirectory() as td:
            rc = cli.main(["demo", "--out-dir", td])
            self.assertEqual(rc, 0)

    def test_cli_audit_produces_tsv(self):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "pairs.tsv")
            out = os.path.join(td, "audit.tsv")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\tmrna_A\tmrna_B\nA1\tB1\t1200\t150\t2200\t1150\nA2\tB2\t300\t280\t1300\t1280\n")
            rc = cli.main(["audit", "--input", inp, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))
            df = pd.read_csv(out, sep="\t")
            self.assertEqual(len(df), 2)

    def test_cli_rescue_ref_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "tx.fa")
            pr = os.path.join(td, "pairs.tsv")
            out_fa = os.path.join(td, "resc.fa")
            with open(fa, "w", encoding="utf-8") as fh:
                fh.write(">A1\n" + "A" * 100 + "G" * 300 + "C" * 900 + "\n>B1\n" + "A" * 100 + "T" * 300 + "C" * 150 + "\n")
            with open(pr, "w", encoding="utf-8") as fh:
                fh.write("tx_A\ttx_B\tutr5_A\tcds_A\tutr3_A\tutr5_B\tcds_B\tutr3_B\nA1\tB1\t100\t300\t900\t100\t300\t150\n")
            rc = cli.main(["rescue-ref", "--fasta", fa, "--pairs", pr, "--out", out_fa])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out_fa))

    def test_cli_run_with_3prime_tag_audit_only_safe(self):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "pairs.tsv")
            outd = os.path.join(td, "o")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\nA1\tB1\t1200\t100\n")
            # Audit-only (no --gff/--fasta) succeeds cleanly with trimming disabled
            rc = cli.main(["run", "--input", inp, "--out-dir", outd, "--library-type", "3prime_tag"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(outd, "polyheb_report.html")))

    def test_cli_check_coverage_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            rseqc = os.path.join(td, "rseqc.txt")
            out = os.path.join(td, "cov.tsv")
            with open(rseqc, "w", encoding="utf-8") as fh:
                fh.write("Percentile\t" + "\t".join(str(i) for i in range(1, 101)) + "\n")
                fh.write("Sample1\t" + "\t".join(["100.0"] * 100) + "\n")
            rc = cli.main(["check-coverage", "--rseqc", rseqc, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))

    def test_cli_decay_offset_rejects_missing_args_cleanly(self):
        with self.assertRaises(SystemExit):
            cli.main(["decay-offset"])

    def test_cli_version_flag(self):
        with self.assertRaises(SystemExit) as cm:
            cli.main(["--version"])
        self.assertEqual(cm.exception.code, 0)

    def test_triad_audit_balanced_vs_dominant(self):
        self.assertTrue(hasattr(triad_audit, "main"))
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "triads.tsv")
            out = os.path.join(td, "triads_out.tsv")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write(
                    "triad_id\tutr_A\tutr_B\tutr_D\tA_tpm\tB_tpm\tD_tpm\n"
                    "T1\t100\t100\t100\t10\t10\t10\n"
                    "T2\t1500\t100\t100\t30\t5\t5\n"
                )
            rc = cli.main(["triads", "--input", inp, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out))

    def test_cli_audit_handles_zero_bp_utr(self):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "z.tsv")
            out = os.path.join(td, "zo.tsv")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\nA0\tB0\t0\t1000\n")
            rc = cli.main(["audit", "--input", inp, "--out", out])
            self.assertEqual(rc, 0)
            df = pd.read_csv(out, sep="\t")
            self.assertTrue(np.isfinite(float(df["delta_UTR_log2"].iloc[0])))
            self.assertEqual(df["zero_end"].iloc[0], "Yes")

    def test_cli_audit_tier_classification_symmetry(self):
        with tempfile.TemporaryDirectory() as td:
            i1, i2 = os.path.join(td, "a.tsv"), os.path.join(td, "b.tsv")
            o1, o2 = os.path.join(td, "ao.tsv"), os.path.join(td, "bo.tsv")
            with open(i1, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\nX\tY\t1200\t200\n")
            with open(i2, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\nX\tY\t200\t1200\n")
            cli.main(["audit", "--input", i1, "--out", o1])
            cli.main(["audit", "--input", i2, "--out", o2])
            d1, d2 = pd.read_csv(o1, sep="\t"), pd.read_csv(o2, sep="\t")
            self.assertAlmostEqual(abs(float(d1["delta_UTR_log2"].iloc[0])), abs(float(d2["delta_UTR_log2"].iloc[0])), places=5)

    # --- 7. Kernel bootstrap variance propagation (--kernel-boot 50) & standardized audit schema ---
    def test_kernel_bootstrap_propagates_positive_se_for_asymmetric_pair(self):
        rng = np.random.default_rng(7)
        # 40 heterogeneous Tier-1 genes with slightly varying decay tails
        n_genes, n_bins = 40, 20
        d_kb = (np.arange(n_bins) + 0.5) * 0.05
        lambdas = rng.uniform(0.3, 1.8, size=(n_genes, 1))
        mat = 20.0 * np.exp(-lambdas * d_kb[None, :])
        kres = decay_offset.fit_tier1_physical_distance_kernel(mat, bin_width=50.0)
        reps = decay_offset.bootstrap_tier1_kernel_replicates(mat, n_boot=50, bin_width=50.0, seed=42)
        self.assertEqual(len(reps), 50)
        res = decay_offset.compute_decay_offset_pair(
            500, 300, 1500, 400, kres["w_median_anchor_norm"],
            count_a_rescue=300, count_b_rescue=300, expected_ov_reads=180.0, obs_ov_reads=200.0,
            kernel_boot_replicates=reps,
        )
        self.assertGreater(res["se_kernel"], 0.0)
        self.assertGreater(res["se_total"], res["se_count"])
        self.assertLessEqual(res["ci95_lo"], res["interval_lo"])
        self.assertGreaterEqual(res["ci95_hi"], res["interval_hi"])
        self.assertEqual(res["identifiability_regime"], "Regime4_DecayOffset_S1")
        self.assertEqual(res["abstention_reason"], "None")

    def test_kernel_bootstrap_zero_se_for_equal_length_pair(self):
        rng = np.random.default_rng(9)
        mat = rng.uniform(5.0, 20.0, size=(20, 16))
        kres = decay_offset.fit_tier1_physical_distance_kernel(mat, bin_width=50.0)
        reps = decay_offset.bootstrap_tier1_kernel_replicates(mat, n_boot=25, bin_width=50.0, seed=11)
        res = decay_offset.compute_decay_offset_pair(
            200, 200, 500, 500, kres["w_median_anchor_norm"], kernel_boot_replicates=reps
        )
        self.assertAlmostEqual(res["se_kernel"], 0.0, places=6)
        self.assertAlmostEqual(res["se_total"], res["se_count"], places=4)
        self.assertEqual(res["identifiability_regime"], "Regime1_Symmetric")

    def test_kernel_bootstrap_deterministic_seed(self):
        rng = np.random.default_rng(3)
        mat = rng.uniform(4.0, 15.0, size=(25, 12))
        r1 = decay_offset.bootstrap_tier1_kernel_replicates(mat, n_boot=15, seed=123)
        r2 = decay_offset.bootstrap_tier1_kernel_replicates(mat, n_boot=15, seed=123)
        self.assertEqual(r1, r2)

    def test_decay_offset_abstention_populates_regime5_fields(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            40, 35, 1400, 350, w, count_a_rescue=25, count_b_rescue=35,
            expected_ov_reads=2.1, min_ov_reads=5.0, obs_ov_reads=1.0
        )
        self.assertEqual(res["identifiability_regime"], "Regime5_Abstain")
        self.assertIn("2.10<5.0", res["abstention_reason"])

    def test_cli_decay_offset_kernel_boot_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            prof = os.path.join(td, "tier1_prof.tsv")
            inp = os.path.join(td, "pairs.tsv")
            out = os.path.join(td, "offsets.tsv")
            rng = np.random.default_rng(21)
            with open(prof, "w", encoding="utf-8") as fh:
                fh.write("gene_id\t" + "\t".join(f"b{i}" for i in range(16)) + "\n")
                for g in range(30):
                    lam = rng.uniform(0.2, 1.6)
                    vals = [f"{15.0 * math.exp(-lam * (i + 0.5) * 0.05):.3f}" for i in range(16)]
                    fh.write(f"T1_{g}\t" + "\t".join(vals) + "\n")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tcount_A\tcount_B\tlen_A\tlen_B\tcount_A_rescue\tcount_B_rescue\texpected_ov_reads\tobs_ov_reads\n")
                fh.write("A1\tB1\t400\t200\t1200\t350\t220\t200\t30\t28\n")
            rc = cli.main([
                "decay-offset", "--fit-kernel-profiles", prof, "--input", inp, "--out", out,
                "--kernel-boot", "25", "--seed", "42",
            ])
            self.assertEqual(rc, 0)
            df = pd.read_csv(out, sep="\t")
            self.assertGreater(float(df["se_kernel"].iloc[0]), 0.0)
            self.assertIn("ci95_lo", df.columns)
            self.assertIn("identifiability_regime", df.columns)

    def test_split_conformal_calibration_hits_nominal_95_on_heavy_tails(self):
        rng = np.random.default_rng(77)
        n = 4000
        # Heavy-tailed Student-t(df=4) residuals where naive Gaussian 1.96 under-covers (~90-92%)
        y = rng.standard_t(df=4, size=n)
        blo = np.full(n, -0.05)
        bhi = np.full(n, 0.05)
        scale = np.ones(n)
        q95 = decay_offset.calibrate_split_conformal_q(blo[:2000], bhi[:2000], y[:2000], scale[:2000], alpha=0.05)
        self.assertGreater(q95, 2.15)
        cov_tst = float(np.mean((y[2000:] >= blo[2000:] - q95 * scale[2000:]) & (y[2000:] <= bhi[2000:] + q95 * scale[2000:])))
        self.assertGreaterEqual(cov_tst, 0.935)
        self.assertLessEqual(cov_tst, 0.965)

    def test_cli_conformal_q_widens_interval_and_tags_basis(self):
        with tempfile.TemporaryDirectory() as td:
            kpath = os.path.join(td, "k.tsv")
            inp = os.path.join(td, "in.tsv")
            out = os.path.join(td, "out.tsv")
            with open(kpath, "w", encoding="utf-8") as fh:
                fh.write("bin_center_bp\tw_median_anchor_norm\n25\t0.5\n75\t0.9\n175\t1.0\n275\t1.0\n375\t0.8\n")
            with open(inp, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tcount_A\tcount_B\tlen_A\tlen_B\tcount_A_rescue\tcount_B_rescue\texpected_ov_reads\tobs_ov_reads\n")
                fh.write("A1\tB1\t200\t180\t1200\t400\t160\t180\t25\t20\n")
            rc = cli.main(["decay-offset", "--kernel", kpath, "--input", inp, "--out", out, "--conformal-q", "2.35"])
            self.assertEqual(rc, 0)
            df = pd.read_csv(out, sep="\t")
            self.assertEqual(df["interval_basis"].iloc[0], "SplitConformal_q2.35")
            width_c = float(df["ci95_hi"].iloc[0] - df["ci95_lo"].iloc[0])
            res_g = decay_offset.compute_decay_offset_pair(
                200, 180, 1200, 400, [0.5, 0.9, 1.0, 1.0, 0.8],
                count_a_rescue=160, count_b_rescue=180, expected_ov_reads=25, obs_ov_reads=20, conformal_q=1.96
            )
            self.assertGreater(width_c, res_g["ci95_hi"] - res_g["ci95_lo"])

    def test_split_conformal_small_sample_fallback(self):
        q = decay_offset.calibrate_split_conformal_q([0.0], [0.1], [0.05], [1.0])
        self.assertAlmostEqual(q, 1.96, places=4)

    def test_overdispersion_reduces_eb_posterior_certainty(self):
        # At identical overhang counts (k=6, n_shared=30), higher overdispersion rho yields less extreme posterior
        p_low = decay_offset.empirical_bayes_overhang_weight(6, 30, 100.0, 400.0, overdispersion_rho=0.01)
        p_hi  = decay_offset.empirical_bayes_overhang_weight(6, 30, 100.0, 400.0, overdispersion_rho=0.25)
        self.assertGreater(p_low, p_hi)

    def test_partial_id_bounds_contain_true_population_ratio_across_alpha(self):
        # For any overhang activity alpha in [0, 1], population S2b (rescue) and S1 (decay-offset) strictly bracket true theta=0
        w = [1.0] * 40  # uniform capture
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            c_sh = 1000.0
            c_ov = alpha * 1000.0  # L_A = 2000, L_B = 1000 -> phi_A/phi_B = 2.0
            res = decay_offset.compute_decay_offset_pair(
                c_sh + c_ov, c_sh, 2000, 1000, w, count_a_rescue=c_sh, count_b_rescue=c_sh, pseudocount=0.0
            )
            self.assertLessEqual(res["interval_lo"], 1e-6)
            self.assertGreaterEqual(res["interval_hi"], -1e-6)

    def test_benchmark_demo_end_to_end_gtf_rescue(self):
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gff = os.path.join(pkg_root, "benchmark_demo", "mini_homoeologs.gff3")
        self.assertTrue(os.path.exists(gff))
        with tempfile.TemporaryDirectory() as td:
            pairs = os.path.join(td, "p.tsv")
            out_gtf = os.path.join(td, "res.gtf")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("pair_id\tgene_A\tgene_B\tCDS_A\tCDS_B\tUTR_A\tUTR_B\n")
                fh.write("UNE12\tgene_K\tgene_N\t200\t200\t400\t200\n")
            stats_d = rescue_gtf.rescue_gtf_pipeline(gff, pairs, out_gtf, utr_cutoff=0.50, pseudocount=100.0)
            self.assertEqual(stats_d["n_inversions"], 0)
            self.assertEqual(stats_d["n_transcripts_written"], 2)
            self.assertTrue(os.path.exists(out_gtf))

    def test_fail_closed_missing_expected_ov_reads(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            300, 150, 1400, 400, w, count_a_rescue=160, count_b_rescue=150,
            expected_ov_reads=None, obs_ov_reads=80
        )
        self.assertEqual(res["decision_class"], "Unknown_Identifiability")
        self.assertEqual(res["identifiability_status"], "Unknown_Identifiability")
        self.assertEqual(res["abstention_reason"], "missing_expected_ov_reads")

    def test_fail_closed_missing_rescue_counts_never_copies_raw(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            300, 150, 1400, 400, w, count_a_rescue=None, count_b_rescue=None,
            expected_ov_reads=40.0, obs_ov_reads=35
        )
        self.assertEqual(res["rescue_status"], "Rescue_Unavailable_MissingInput")
        self.assertEqual(res["heb_rescue"], "NA")
        self.assertEqual(res["identification_lo"], "NA")
        self.assertEqual(res["decision_class"], "Unknown_Identifiability")

    def test_fail_closed_missing_obs_ov_reads_disables_eb(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            300, 150, 1400, 400, w, count_a_rescue=160, count_b_rescue=150,
            expected_ov_reads=40.0, obs_ov_reads=None
        )
        self.assertEqual(res["eb_status"], "EB_Unavailable_MissingObsOv")
        self.assertEqual(res["eb_pi_s1"], "NA")
        self.assertEqual(res["heb_eb_shrunk"], "NA")
        self.assertEqual(res["decision_class"], "Partially_Identifiable")

    def test_three_distinct_interval_outputs_ordered(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            500, 200, 1500, 400, w, count_a_rescue=210, count_b_rescue=200,
            expected_ov_reads=60.0, obs_ov_reads=55, conformal_q=2.30
        )
        self.assertLessEqual(res["sensitivity_env_lo"], res["identification_lo"])
        self.assertGreaterEqual(res["sensitivity_env_hi"], res["identification_hi"])
        self.assertLess(res["sampling_ci95_lo"], res["sampling_ci95_hi"])
        self.assertEqual(res["decision_class"], "Identifiable")

    def test_fractional_counts_flagged_and_strict_integer_raises(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(
            300.4, 150.2, 1400, 400, w, count_a_rescue=160.1, count_b_rescue=150.2,
            expected_ov_reads=40.0, obs_ov_reads=35.7
        )
        self.assertEqual(res["count_type_detected"], "fractional_est")
        self.assertEqual(res["eb_status"], "QuasiBB_FractionalCounts")
        with self.assertRaises(ValueError):
            decay_offset.empirical_bayes_overhang_weight(35.7, 160.1, 400.0, 500.0, strict_integer=True)

    def test_tail_mode_ordering_zero_le_exp_le_flat(self):
        w = [0.2, 0.8, 1.0, 0.9, 0.7, 0.5, 0.4, 0.3]
        p_zero = decay_offset.capture_integral(1200, w, bin_width=50.0, tail_mode="zero_tail")
        p_exp = decay_offset.capture_integral(1200, w, bin_width=50.0, tail_mode="exp_decay")
        p_flat = decay_offset.capture_integral(1200, w, bin_width=50.0, tail_mode="flat_plateau")
        self.assertLess(p_zero, p_exp)
        self.assertLessEqual(p_exp, p_flat)
        with self.assertRaises(ValueError):
            decay_offset.capture_integral(1200, w, bin_width=50.0, tail_mode="bogus")

    def test_partial_id_counts_symmetric_without_rescue_counts(self):
        w = [0.2, 0.8, 1.0, 1.0, 0.9, 0.8]
        res = decay_offset.compute_decay_offset_pair(200, 200, 500, 500, w)
        self.assertEqual(res["decision_class"], "Identifiable")
        self.assertEqual(res["rescue_status"], "Symmetric_NoTrimRequired")


if __name__ == "__main__":
    unittest.main()
