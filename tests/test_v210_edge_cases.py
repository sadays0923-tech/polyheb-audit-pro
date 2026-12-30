"""Comprehensive edge-case unit test suite for polyheb-audit v3.0.0."""
import os
import tempfile
import warnings
import pytest

from polyheb_audit import cli, coverage_qc, diagnose_bam, rescue_gtf, rescue_ref, triad_audit


def test_rescue_gtf_preserves_background_isoforms_and_warns_duplicates():
    with tempfile.TemporaryDirectory() as td:
        gff = os.path.join(td, "test.gff3")
        pairs = os.path.join(td, "pairs.tsv")
        out_gtf = os.path.join(td, "out.gtf")
        stats = os.path.join(td, "stats.tsv")
        with open(gff, "w", encoding="utf-8") as fh:
            # Unsorted GFF3: mRNA appears before gene!
            fh.write("Chr1\tRef\tmRNA\t101\t2000\t.\t+\t.\tID=tA;Parent=gA\n")
            fh.write("Chr1\tRef\tgene\t101\t2000\t.\t+\t.\tID=gA;Name=GeneA\n")
            fh.write("Chr1\tRef\texon\t101\t2000\t.\t+\t.\tParent=tA\n")
            fh.write("Chr1\tRef\tCDS\t301\t900\t.\t+\t0\tParent=tA\n")
            fh.write("Chr2\tRef\tgene\t101\t700\t.\t-\t.\tID=gB;Name=GeneB\n")
            fh.write("Chr2\tRef\tmRNA\t101\t700\t.\t-\t.\tID=tB;Parent=gB\n")
            fh.write("Chr2\tRef\texon\t101\t700\t.\t-\t.\tParent=tB\n")
            fh.write("Chr2\tRef\tCDS\t101\t700\t.\t-\t0\tParent=tB\n")  # 0-bp UTR!
            fh.write("Chr3\tRef\tgene\t100\t900\t.\t+\t.\tID=gBG;Name=BG\n")
            fh.write("Chr3\tRef\tmRNA\t100\t900\t.\t+\t.\tID=tBG1;Parent=gBG\n")
            fh.write("Chr3\tRef\texon\t100\t900\t.\t+\t.\tParent=tBG1\n")
            fh.write("Chr3\tRef\tmRNA\t200\t800\t.\t+\t.\tID=tBG2;Parent=gBG\n")
            fh.write("Chr3\tRef\texon\t200\t800\t.\t+\t.\tParent=tBG2\n")
        with open(pairs, "w", encoding="utf-8") as fh:
            fh.write("gene_A\tgene_B\nGeneA\tGeneB\nGeneA\tBG\n")  # Duplicate GeneA!

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = rescue_gtf.rescue_gtf_pipeline(gff, pairs, out_gtf, stats_out=stats)
            assert any("Duplicate gene ID" in str(x.message) for x in w)
        assert res["n_tier2_pairs"] == 1
        assert res["n_zero_utr_end_tier2"] == 1
        assert res["n_dup_pairs_skipped"] == 1
        assert res["n_inversions"] == 0
        txt = open(out_gtf, encoding="utf-8").read()
        assert 'transcript_id "tBG1"' in txt and 'transcript_id "tBG2"' in txt


def test_rescue_ref_decoy_sink_creates_decoys_without_losing_cds():
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "tx.fa")
        pr = os.path.join(td, "pairs.tsv")
        out_fa = os.path.join(td, "rescued.fa")
        dec_names = os.path.join(td, "decoys.txt")
        with open(fa, "w", encoding="utf-8") as fh:
            fh.write(">txA\n" + "A" * 100 + "C" * 600 + "G" * 1200 + "\n")
            fh.write(">txB\n" + "A" * 100 + "C" * 600 + "G" * 200 + "\n")
        with open(pr, "w", encoding="utf-8") as fh:
            fh.write("tx_A\ttx_B\tutr5_A\tcds_A\tutr3_A\tutr5_B\tcds_B\tutr3_B\n")
            fh.write("txA\ttxB\t100\t600\t1200\t100\t600\t200\n")
        res = rescue_ref.rescue_fasta_with_decoy_sink(
            fa, pr, out_fa, decoy_sink_fasta="INLINE", decoy_names_out=dec_names
        )
        assert res["n_tier2_pairs"] == 1 and res["n_decoy_sinks"] == 1
        seqs = rescue_ref.read_fasta(out_fa)
        assert len(seqs["txA"]) == 900 and len(seqs["txB"]) == 900
        assert len(seqs["POLYHEB_DECOY_3P__txA"]) == 1000


def test_diagnose_bam_classifies_s1_s2a_s2b_and_low_depth():
    s1 = diagnose_bam.classify_pair_coverage(40, 30, 40, 1)
    s2a = diagnose_bam.classify_pair_coverage(40, 30, 40, 25)
    s2b = diagnose_bam.classify_pair_coverage(40, 1, 40, 1)
    low = diagnose_bam.classify_pair_coverage(2, 1, 40, 0)
    assert s1["diagnosis"] == "S1_Biological_APA"
    assert s2a["diagnosis"] == "S2a_Unilateral_Trunc"
    assert s2b["diagnosis"] == "S2b_Unexpressed_Overhang"
    assert low["diagnosis"] == "Unresolved_LowDepth"


def test_coverage_qc_lambda_regimes():
    import math
    unif = [100.0] * 100
    amber = [10.0 * math.exp(0.95 * (i / 100.0)) for i in range(100)]
    skew = [10.0 * math.exp(1.85 * (i / 100.0)) for i in range(100)]
    r_u = coverage_qc.fit_decay_lambda(unif)
    r_a = coverage_qc.fit_decay_lambda(amber)
    r_s = coverage_qc.fit_decay_lambda(skew)
    assert r_u["regime"] == "GREEN_NearUniform" and abs(r_u["lambda"]) < 0.05
    assert r_a["regime"] == "AMBER_ModerateSkew" and 0.50 <= r_a["lambda"] < 1.50
    assert r_s["regime"] == "RED_StrongSkew_FlagTier2" and r_s["lambda"] >= 1.50
    with pytest.raises(ValueError):
        coverage_qc.fit_decay_lambda([1.0] * 50)


def test_cli_demo_and_invalid_inputs():
    with tempfile.TemporaryDirectory() as td:
        assert cli.run_demo(td, seed=42) == 0
        assert os.path.exists(os.path.join(td, "demo_report.html"))
        empty = os.path.join(td, "empty.tsv")
        open(empty, "w").close()
        with pytest.raises(ValueError):
            cli.run_pairwise_audit(empty, os.path.join(td, "out.tsv"))


def test_triad_negative_and_zero_utr_guard():
    triad_audit._run_self_test()
