# polyheb-audit v3.0.0

> **Core Design Principle:** *PolyHEB is an identifiability-aware auditing framework, not a universal expression-bias correction engine.*

Post-mapping UTR-asymmetry auditing, empirical S1/S2 boundary diagnosis, decoy-buffered symmetric-UTR rescue, and physical-distance decay-aware capture offsets (`--decay-offset`) for polyploid and haplotype-resolved RNA-seq.

## Quick Install (Zero-Compile Pure-Python Core)

```bash
pip install polyheb-audit          # Linux, macOS (ARM64/x86), Windows — no C compiler needed
pip install "polyheb-audit[bam]"   # Optional: adds pysam for direct indexed BAM querying
```

## 3-Second Offline Verification Demo

```bash
polyheb-audit demo --outdir ./demo_out
# Open ./demo_out/demo_report.html in any browser for the interactive traffic-light report
```

## Nine Core CLI Subcommands

| Subcommand | Purpose |
| :--- | :--- |
| `polyheb-audit run` | Single-command Box 1 workflow (`--library-type` guardrail + `audit` + optional `--rseqc`, `--cov-table`, `--gff`, `--fasta`, `--kernel`/`--decay-input` + HTML report) |
| `polyheb-audit audit` | Screen pairwise homoeolog UTR asymmetry (`--utr-cutoff`, `--min-delta-mrna`, `--html-report`, `--coverage-qc`, `excluded_non_1to1.tsv`, DTU caution) |
| `polyheb-audit check-coverage` | Box 1 Step 3 gene-body 5′→3′ coverage slope ($\lambda$) QC from RSeQC output (Green `<0.50`, Amber `0.50–1.50`, Red `≥1.50`) |
| `polyheb-audit diagnose-bam` | Empirical boundary-pattern classification and etiology compatibility assessment (e.g., `S1-compatible`, `S2b-compatible`, or Regime 5 abstention) from short-read overhang profiles—rather than definitive biological etiology identification (Theorem 4 non-identifiability; Cotton ONT AUROC 0.619 S2a vs. S1, 0.527 S2b vs. S1)—with strict `MAPQ>=10` filtering and `neighbor_3p_overlap_1kb` tagging |
| `polyheb-audit rescue-ref` | Build symmetric-UTR FASTA with CDS coordinate-integrity guard, `--decoy-sink`, Salmon `decoys.txt`, and hard `--library-type 3prime_tag` block |
| `polyheb-audit rescue-gtf` | Coordinate-level GFF3/GTF trimmer for STAR/HISAT2 + featureCounts with symmetric Tier-2 multi-isoform handling and 100% background isoform preservation |
| `polyheb-audit decay-offset` | Fit held-out isolated Tier-1 physical-distance kernel $w_j(d)$ (`--fit-kernel-profiles`), compute capture offsets $\Phi_j(L)$, Beta-Binomial EB overhang shrinkage, and identifiability intervals |
| `polyheb-audit triads` | Vectorized hexaploid (6x A–B–D) triad classifier, 0-bp UTR Trap 1A guard, and ternary cosine alignment |
| `polyheb-audit demo` | Self-contained 3-second offline audit generating TSV + interactive HTML report |

## 3′-Tag Library Contraindication Guardrail

For 10x 3′-scRNA-seq or 3′-QuantSeq protocols, distal UTR trimming is strictly blocked when `--library-type 3prime_tag` is passed to `run`, `rescue-ref`, or `rescue-gtf`. Audit 0-bp UTR copies and inspect intergenic spacing instead.

### Multi-Isoform Rescue Mode (`--tier2-isoform-mode`)

`polyheb-audit rescue-gtf` supports `--tier2-isoform-mode {primary_fold, symmetric_all_isoforms}`:
- `primary_fold` (default): canonical single primary-isoform symmetric UTR trimming.
- `symmetric_all_isoforms`: trims every coding isoform of both Tier-2 copies symmetrically while preserving alternative internal coding exons for downstream DTU workflows.

## Bootstrap Kernel Uncertainty, Fail-Closed Guards, Split-Conformal Calibration & Schema (v3.0.0)

- **Fail-closed by default**: Missing `expected_ov_reads` on an asymmetric pair emits `decision_class = Unknown_Identifiability` (never `Identifiable_PointEstimate`); missing `count_a_rescue`/`count_b_rescue` emits `Rescue_Unavailable_MissingInput` (never copies raw counts); missing `obs_ov_reads` emits `EB_Unavailable_MissingObsOv`.
- **Three distinct uncertainty intervals**: Separately emits `identification_lo/hi` (population bounds under model assumptions), `sampling_ci95_lo/hi` (finite-sample CI), and `sensitivity_env_lo/hi` (combined outer envelope; aliased to `ci95_lo/hi`).
- **Count type & tail extrapolation**: Auto-detects `integer_bam` vs. `fractional_est` counts (pass `--strict-integer` to reject fractional inputs to the Beta-Binomial likelihood) and supports `--tail-mode {exp_decay, flat_plateau, zero_tail}`.
- Pass `--kernel-boot 50` to `polyheb-audit decay-offset` to propagate Tier-1 physical-distance kernel estimation variance via independent-component variance propagation (`SE_total = sqrt(SE_count^2 + SE_kernel^2)`), and `--conformal-q` (from `calibrate_split_conformal_q`) for heavy-tailed ~95% coverage.
- Standardized downstream schema emits `identifiability_regime`, `decision_class`, `bias_source`, `abstention_reason`, `eb_status`, `rescue_status`, and `count_type_detected`.
- Offline mini-benchmark: see `benchmark_demo/` (`une12_mini_pairs.tsv`, `mini_homoeologs.fa`, `mini_homoeologs.gff3`, `expected_out/polyheb_report.html`, runs offline in `<1 s`).
- Automated test suite: `pytest -q` (`67/67` tests passing; see Preflight report for exact coverage).
