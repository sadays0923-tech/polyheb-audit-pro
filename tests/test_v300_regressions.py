import os, tempfile, unittest
from polyheb_audit import __version__, cli, decay_offset, diagnose_bam, rescue_gtf, rescue_ref

class TestPolyHEBv300Regressions(unittest.TestCase):
    def test_semver_v300(self):
        self.assertEqual(__version__, "3.0.0")

    def test_bug1_dockerfile_copies_readme(self):
        df = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
        txt = open(df, encoding="utf-8").read()
        self.assertIn("COPY pyproject.toml README.md ./", txt)

    def test_bug2_neighbor_overlap_flag(self):
        iv = {
            "G1": ("chr1", 1000, 2000, "+"),
            "G2": ("chr1", 2500, 3500, "-"),
            "G3": ("chr1", 9000, 10000, "+"),
        }
        fl = diagnose_bam.annotate_neighbor_3p_overlap_1kb(iv, window_bp=1000)
        self.assertTrue(fl["G1"])
        self.assertFalse(fl["G3"])

    def test_bug5_duplicate_fasta_guard_and_kallisto_strip(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "dup.fa")
            with open(fa, "w", encoding="utf-8") as f:
                f.write(">T1\nACGTACGT\n>T1\nTTTTTTTT\n>T2\nGGGGCCCC\n")
            seqs = rescue_ref.read_fasta(fa, warn_duplicates=False)
            self.assertEqual(seqs["T1"], "ACGTACGT")
            self.assertEqual(len(seqs), 2)

            ab = os.path.join(td, "abund.tsv")
            with open(ab, "w", encoding="utf-8") as f:
                f.write("target_id\tlength\teff_length\test_counts\ttpm\n"
                        "G1\t1000\t800\t100\t400000\n"
                        "POLYHEB_DECOY_G1\t500\t300\t50\t200000\n"
                        "G2\t1000\t800\t100\t400000\n")
            out_ab = os.path.join(td, "abund_clean.tsv")
            n = rescue_ref.strip_decoys_and_renormalize_kallisto(ab, out_ab)
            self.assertEqual(n, 2)
            out_txt = open(out_ab, encoding="utf-8").read()
            self.assertNotIn("POLYHEB_DECOY", out_txt)

    def test_bug6_symmetric_multi_isoform_policy(self):
        trimmed = {"G_long": "tx_long_trimmed"}
        prim = {"G_long": "tx_long_prim", "G_short": "tx_short_prim"}
        out = rescue_gtf.enforce_symmetric_tier2_isoform_policy("G_long", "G_short", trimmed, prim)
        self.assertEqual(out["G_short"], "tx_short_prim")

    def test_decay_offset_and_identifiability_interval(self):
        w = [0.05, 0.20, 0.45, 0.95, 1.0, 1.0, 1.0, 1.0]
        res = decay_offset.compute_decay_offset_pair(
            200, 100, 400, 200, w, count_a_rescue=100, count_b_rescue=100, expected_ov_reads=2.0
        )
        self.assertIn("Interval", res["identifiability_status"])
        self.assertLessEqual(res["interval_lo"], res["interval_hi"])

    def test_3prime_tag_guardrail_blocks_trim(self):
        with self.assertRaises(ValueError):
            cli.enforce_library_type_guardrail("3prime_tag", action="rescue-ref")
        self.assertTrue(cli.enforce_library_type_guardrail("full_length", action="rescue-ref"))

    def test_fit_tier1_kernel_and_eb_shrinkage_and_tail(self):
        import numpy as np
        # 20 isolated Tier-1 genes with smooth 3' decay from anchor [150,350] bp
        n_bins = 20
        d = (np.arange(n_bins) + 0.5) * 50.0
        base = np.exp(-0.0008 * np.maximum(0.0, d - 250.0))
        mat = np.vstack([base * (10.0 + i) for i in range(20)])
        kres = decay_offset.fit_tier1_physical_distance_kernel(mat, bin_width=50.0)
        self.assertEqual(kres["n_genes_used"], 20)
        w = kres["w_median_anchor_norm"]
        # Anchor median normalized to ~1.0
        self.assertAlmostEqual(float(np.median(w[3:7])), 1.0, places=3)
        # Exponential tail extrapolation beyond len(w)*50 must stay strictly below flat extrapolation
        phi_exp = decay_offset.capture_integral(3000.0, w, bin_width=50.0, tail_mode="exp_decay")
        phi_flat = decay_offset.capture_integral(3000.0, w, bin_width=50.0, tail_mode="flat")
        self.assertLess(phi_exp, phi_flat)
        # EB shrinkage: high overhang reads -> pi_s1 close to 1; zero overhang reads -> pi_s1 close to 0
        pi_hi = decay_offset.empirical_bayes_overhang_weight(n_ov=80, n_shared=100, phi_ov=400, phi_shared=500)
        pi_lo = decay_offset.empirical_bayes_overhang_weight(n_ov=0, n_shared=200, phi_ov=400, phi_shared=500)
        self.assertGreater(pi_hi, 0.90)
        self.assertLess(pi_lo, 0.10)

    def test_rescue_ref_cds_coord_mismatch_guard(self):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "tx.fa")
            pr = os.path.join(td, "pairs.tsv")
            out_fa = os.path.join(td, "out.fa")
            with open(fa, "w", encoding="utf-8") as fh:
                fh.write(">txA\n" + "A" * 500 + "\n>txB\n" + "C" * 500 + "\n")
            with open(pr, "w", encoding="utf-8") as fh:
                fh.write("tx_A\ttx_B\tutr5_A\tcds_A\tutr3_A\tutr5_B\tcds_B\tutr3_B\n")
                # Sum = 100+600+1200 = 1900 != 500! Must skip instead of slicing CDS.
                fh.write("txA\ttxB\t100\t600\t1200\t100\t300\t100\n")
            res = rescue_ref.rescue_fasta_with_decoy_sink(fa, pr, out_fa)
            self.assertEqual(res["n_coord_mismatch_skipped"], 1)
            self.assertEqual(res["n_trimmed_transcripts"], 0)
            with self.assertRaises(ValueError):
                rescue_ref.rescue_fasta_with_decoy_sink(fa, pr, out_fa, strict_coords=True)

    def test_cli_run_orchestrates_box1_and_blocks_3prime_gff(self):
        with tempfile.TemporaryDirectory() as td:
            pairs = os.path.join(td, "pairs.tsv")
            gff = os.path.join(td, "mini.gff3")
            rseqc = os.path.join(td, "rseqc.txt")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\tutr_A\tutr_B\tmrna_A\tmrna_B\nGeneA\tGeneB\t1300\t200\t1900\t800\n")
            with open(gff, "w", encoding="utf-8") as fh:
                fh.write("##gff-version 3\n")
                fh.write("Chr1\tRef\tgene\t101\t2000\t.\t+\t.\tID=gA;Name=GeneA\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2000\t.\t+\t.\tID=tA;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t2000\t.\t+\t.\tParent=tA\n")
                fh.write("Chr1\tRef\tCDS\t201\t800\t.\t+\t0\tParent=tA\n")
                fh.write("Chr2\tRef\tgene\t101\t900\t.\t+\t.\tID=gB;Name=GeneB\n")
                fh.write("Chr2\tRef\tmRNA\t101\t900\t.\t+\t.\tID=tB;Parent=gB\n")
                fh.write("Chr2\tRef\texon\t101\t900\t.\t+\t.\tParent=tB\n")
                fh.write("Chr2\tRef\tCDS\t201\t800\t.\t+\t0\tParent=tB\n")
            with open(rseqc, "w", encoding="utf-8") as fh:
                fh.write("Percentile\t" + "\t".join(str(i) for i in range(1, 101)) + "\n")
                fh.write("Sample1\t" + "\t".join(["100.0"] * 100) + "\n")
            outdir = os.path.join(td, "out")
            rc = cli.main(["run", "--input", pairs, "--out-dir", outdir, "--rseqc", rseqc, "--gff", gff])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(outdir, "coverage_qc.tsv")))
            self.assertTrue(os.path.exists(os.path.join(outdir, "polyheb_rescue.gtf")))
            self.assertTrue(os.path.exists(os.path.join(outdir, "polyheb_report.html")))
            with self.assertRaises(ValueError):
                cli.main(["run", "--input", pairs, "--out-dir", outdir, "--library-type", "3prime_tag", "--gff", gff])

    def test_rescue_gtf_symmetric_all_isoforms_preserves_alt_cds(self):
        with tempfile.TemporaryDirectory() as td:
            gff = os.path.join(td, "alt.gff3")
            pairs = os.path.join(td, "pairs.tsv")
            out_gtf = os.path.join(td, "out_alliso.gtf")
            with open(gff, "w", encoding="utf-8") as fh:
                fh.write("##gff-version 3\n")
                # GeneA has 2 coding isoforms with different internal CDS exons and long 3'-UTR
                fh.write("Chr1\tRef\tgene\t101\t2500\t.\t+\t.\tID=gA;Name=GeneA\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2500\t.\t+\t.\tID=tA1;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t2500\t.\t+\t.\tParent=tA1\n")
                fh.write("Chr1\tRef\tCDS\t201\t800\t.\t+\t0\tParent=tA1\n")
                fh.write("Chr1\tRef\tmRNA\t101\t2500\t.\t+\t.\tID=tA2;Parent=gA\n")
                fh.write("Chr1\tRef\texon\t101\t600\t.\t+\t.\tParent=tA2\n")
                fh.write("Chr1\tRef\texon\t701\t2500\t.\t+\t.\tParent=tA2\n")
                fh.write("Chr1\tRef\tCDS\t201\t600\t.\t+\t0\tParent=tA2\n")
                fh.write("Chr1\tRef\tCDS\t701\t950\t.\t+\t0\tParent=tA2\n")
                # GeneB has short UTR
                fh.write("Chr2\tRef\tgene\t101\t1000\t.\t+\t.\tID=gB;Name=GeneB\n")
                fh.write("Chr2\tRef\tmRNA\t101\t1000\t.\t+\t.\tID=tB1;Parent=gB\n")
                fh.write("Chr2\tRef\texon\t101\t1000\t.\t+\t.\tParent=tB1\n")
                fh.write("Chr2\tRef\tCDS\t201\t800\t.\t+\t0\tParent=tB1\n")
            with open(pairs, "w", encoding="utf-8") as fh:
                fh.write("gene_A\tgene_B\nGeneA\tGeneB\n")
            res = rescue_gtf.rescue_gtf_pipeline(
                gff, pairs, out_gtf, tier2_isoform_mode="symmetric_all_isoforms"
            )
            self.assertEqual(res["n_tier2_pairs"], 1)
            self.assertEqual(res["n_inversions"], 0)
            txt = open(out_gtf, encoding="utf-8").read()
            self.assertIn('transcript_id "tA1"', txt)
            self.assertIn('transcript_id "tA2"', txt)

if __name__ == "__main__":
    unittest.main()
