# Ethiel 135M — 10M base qualification

Private checkpoint revision `ac240a9014f344e18715fb25aa471e19931edc28`; `9,999,914` training targets. Frozen CPU protocol `ethiel-cpu-en-v2`.

| Benchmark | Ethiel 135M | SmolLM2-135M base | Rows |
|---|---:|---:|---:|
| hellaswag | 24.806% | 42.083% | 10,042 |
| arc | 25.607% | 44.097% | 3,548 |
| piqa | 48.694% | 68.498% | 1,838 |
| mmlu_cloze | 26.399% | 31.149% | 14,042 |
| commonsenseqa | 21.622% | 33.825% | 1,221 |
| triviaqa | 0.000% | 2.212% | 17,944 |
| winogrande | 49.171% | 51.223% | 1,267 |
| openbookqa | 28.600% | 34.400% | 500 |
| gsm8k | 0.000% | 0.834% | 1,319 |
| ↳ ARC-Easy | 26.726% | — | 2,376 |
| ↳ ARC-Challenge | 24.488% | — | 1,172 |

Native byte-BPE needed boundary-constrained tokenization for **18** continuation scores: the joint encoding left no scoreable prefix or suffix. The original text, character normalization, and raw (no BOS) inference were preserved.

Fixed held-out prose NLL: **11.0087963 → 10.8743834** (Round 1 to 10M, 743 records / 160,020 targets).

**Base promotion gate:** mean 33.036% vs 51.559% (-18.524 pp), **not met**. The required gap is at most 2 pp. No additional training or SFT was run.

ARC is the arithmetic mean of ARC-Easy and ARC-Challenge; the JSON report contains both sub-scores. The sealed final suite was not accessed.
