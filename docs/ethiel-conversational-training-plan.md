# Train Ethiel's own English conversational model

**Scope:** Train fresh Ethiel weights in the CPU-only C++ engine, from a train-only Ethiel tokenizer through native pretraining, assistant-masked fine-tuning and native chat. SmolLM2-135M and SmolLM2-135M-Instruct are architecture references and external benchmark comparators only. No upstream weights, teacher-generated evaluation answers, or external chat runtime are part of the deliverable. This is a plan, not a completed training run.

## Model and token budget

Select the [134,515,008-parameter dense profile](../configs/smollm2-shaped-135m-cpu.conf): 30 layers, width 576, 9 query / 3 KV heads of width 64, SwiGLU width 1,536, RMSNorm, RoPE, and tied embeddings at exactly 49,152 vocabulary entries. Start fresh; do not reuse Stage 1B or the hybrid MoE. Initially train with 256-token records; move to 512 after the CPU and validation gates. Keep 2,048 as the native context limit; qualify it with longer evaluations before making long-context claims. Preserve whole dialogues in SFT instead of cutting turns through answers.

| Stage | Fixed budget | Decision |
|---|---:|---|
| CPU preflight | 64 optimizer steps on each proposed training record length | Measure processed targets/sec, peak resident memory, scratch disk and resume parity; calculate the actual wall-time cost before proceeding. |
| Pretraining | 10M, 100M, 1B cumulative target-token checkpoints; **3B hard ceiling** | Only advance when independent prose validation improves and the next stage fits the measured CPU budget. Do not increase size to rescue a miss. |
| SFT | **500K unique assistant targets** for the pilot; **3M unique** for the full mix, at most **6M consumed targets** over two passes | Verify a balanced contrast fitting check, then select by held-out answers, grounded abstention, multi-turn correction and prose retention. Stop if the bounded run does not qualify. |

`consumed` counts loss targets each time they are processed; `unique` refers to the targets in the deduplicated prepared records before repetition. The 3B ceiling is a resource decision, **not** a prediction of reaching published SmolLM2 quality. Its [base model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) reports 2T training tokens on 64 H100s. At a measured 1,000 targets/sec, 3B alone would take about 35 continuous days; at 100/sec about 347 days. These examples are not Ethiel throughput measurements and omit validation, preprocessing and checkpointing. Do not schedule the full run before preflight approval.

## Pinned English training mixture

The [machine-readable manifest](../configs/smollm2-shaped-english-data.json) records sources and immutable revisions. Shares are by **post-tokenization training targets**, not source rows or downloaded bytes.

| Stage | Source | Share | Targets at full planned size |
|---|---|---:|---:|
| Pretrain | FineWeb-Edu-Dedup | 60% | 1.80B consumed |
| Pretrain | Cosmopedia v2 | 25% | 750M consumed |
| Pretrain | English Wikipedia (2023-11) | 15% | 450M consumed |
| SFT | Smol-SmolTalk (short English instruction and dialogue) | 60% | 1.80M unique |
| SFT | Tülu 3 (verified Persona IF subset only; Guanaco lineage unverified) | 25% | 750K unique |
| SFT | SQuAD 2.0 (grounded extractive answers and balanced abstention) | 15% | 450K unique |

Prefer English educational prose with clean source provenance. Suppress template duplicates and boilerplate, cap repeated domains and synthetic forms, screen for personal data, and audit sampled rows. Group Wikipedia and SQuAD by normalized title, group conversation paraphrases by family, and deduplicate across phases as well as within each corpus. Exclude benchmark items, answers and near duplicates from all training and tokenizer-fitting data. Pin hashes of prepared native splits, retain attribution and review source-level redistribution terms. Audit assistant mask, answer boundaries and EOT; do not turn all missing-information examples into one high-frequency target. No preference-tuning stage is budgeted initially.

## Pass/fail: what “excel” means

Establish the external scores **before training**, using the same pinned benchmark harness, task revisions, prompt counts, scoring, and generation caps. Use each model's intended tokenizer and chat template. Do not compare prose perplexity across tokenizers or copy published scores into a mismatched evaluation setup.

- **Base proficiency:** report all nine tasks in the [frozen base suite](ethiel-reference-evaluation.md); compare the zero-shot HellaSwag, ARC average and PIQA scores to SmolLM2-135M base. For promotion, require their equal-weight mean accuracy to be no more than 2 percentage points below the reference; report each task and its uncertainty.
- **Instruction following:** require at least **+3 percentage points** over SmolLM2-135M-Instruct on IFEval prompt-level strict accuracy. Report all eight tasks in the frozen instruction suite, with all four IFEval rates and the strict prompt/instruction average; do not use the average to redefine the pass rule.
- **Native conversational behavior:** freeze a privately authored final suite before training: 100 grounded fact-flip pairs, 50 explicitly unanswerable prompts, and 100 separate multi-turn dialogs scoring recall, correction, and clarification through actual generated turns. Score a pair only when both replies are correct and stop cleanly. Require **at least 80% pair pass**, **80% abstention correctness**, and **75% whole-dialogue success**; require at least **+5 points over the same-size reference** on the equal-weight mean of these three metrics and report paired confidence intervals. Claim a comparative win only if the interval for the relevant difference excludes zero.
- **Prose retention:** after SFT, native loss on a fixed, independently held-out English prose set may rise by at most **0.15 nats per token** versus the same Ethiel base checkpoint, using the same tokenizer and sample order. This is a retention guard, not a quality substitute.

Use separate validation versions of these tasks to choose checkpoints; run the frozen final suite once on the selected model. For the bounded fitting gate, keep the prior rule: **8/8 seen fact-flip pairs at two consecutive checks**, with exact greedy answers and clean EOT. A fitting pass is necessary for this plan, not evidence of generalization. If compute or learning gates fail, close the run with its results rather than changing the benchmark or substituting upstream weights.
