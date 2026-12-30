# PolyHEB 30-Second Reproducible Demo (`benchmark_demo/`)

Run this command after `pip install polyheb-audit` (or `pip install -e .`) to reproduce the UNE12 / Tier-2 / 0-bp UTR audit and generate an interactive HTML traffic-light report in < 3 seconds:

```bash
polyheb-audit run \
  --input benchmark_demo/une12_mini_pairs.tsv \
  --out-dir benchmark_demo/demo_out \
  --library-type full_length
```

Expected outputs in `benchmark_demo/demo_out/`:
- `polyheb_audit.tsv` (6 pairs audited: 4 `Tier2` flagged including `UNE12_K_Copy / UNE12_N_Copy` with `delta_UTR_log2 = +4.88`, 1 `Tier2_0bpUTR_Trap1A_Warn`, 2 `Tier1_Safe`)
- `polyheb_report.html` (standalone 6-question audit traffic-light report)
- `excluded_non_1to1.tsv` (0 excluded)

To verify the 3'-tag safety guardrail (Regime 5 hard block):
```bash
polyheb-audit run \
  --input benchmark_demo/une12_mini_pairs.tsv \
  --out-dir benchmark_demo/demo_3ptag \
  --library-type 3prime_tag --allow-trim
# Raises ValueError: CONTRAINDICATED (3prime_tag)
```
