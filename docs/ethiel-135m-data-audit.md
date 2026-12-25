# Step 2 — native Ethiel 135M data audit

**Status:** The bounded Step 2 data preparation and audit passed. Both pilot datasets were materialized and read back on CPU; the [pilot lock](../configs/ethiel-135m-pilot-lock.json) freezes their hashes. The data-only runs initialized no weights or optimizer. The later [CPU preflight](ethiel-135m-cpu-preflight.md) independently rebuilt and checked the pretraining inputs against this lock before training.

## Verified inputs

[Pinned source audit, run 51835432922](https://github.com/nexuss0781/Ethiel/actions/runs/51835432922) inspected the immutable Parquet tree and sampled bounded blocks at the beginning, middle, and end of selected files. It did not upload source text. All scopes below are repository/card notices, not blanket permission to redistribute every row.

| Source | Train Parquet files | Rows sampled | License notice |
|---|---:|---:|---|
| FineWeb-Edu-Dedup | 234 | 1,152 | ODC-BY |
| Cosmopedia v2 | 104 | 1,152 | ODC-BY |
| English Wikipedia, 2023-11-01 | 41 | 1,152 | CC BY-SA 3.0 / GFDL |
| Smol-SmolTalk | 4 | 1,152 | Apache-2.0 |
| Tülu 3 SFT mixture | 6 | 2,304 | ODC-BY; verify constituent attribution |
| SQuAD 2.0 | 1 | 384 | CC BY-SA 4.0 |

For attribution, retain the [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [SmolLM corpus card](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), the [English Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia) and [Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use), the [Smol-SmolTalk card](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), and the [SQuAD 2.0 card](https://huggingface.co/datasets/rajpurkar/squad_v2). Preserve source revision, Parquet path, and source-row evidence; the public audit contains aggregates and hashes, not documents or conversations. The pilot excludes third-party Smol-SmolTalk aggregations and admits only the publisher’s `smol-magpie-ultra-short`, `smollm-rewrite-30k`, and `smol-summarize-20k` labels.

The Tülu sample showed `ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980`, which is the approved Persona IF source. It also showed `ai2-adapt-dev/oasst1_converted`, but that label does not establish that these rows are the intended Guanaco conversion. Keep it out and use Persona IF for Tülu's 25% quota. Use the canonical [training mixture](../configs/smollm2-shaped-english-data.json) for subsequent selections. The [Persona IF card](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) documents use of IFEval’s **constraint taxonomy**. Benchmark prompt/span filtering still applies; this is not training on IFEval rows, but it is not a blind choice of instruction categories.

[Public exclusion build, run 51835480846](https://github.com/nexuss0781/Ethiel/actions/runs/51835480846) indexed all 12 public benchmark families: **2,134,250 unique SHA-256 digests**, `fd36784be5eeaeafef7b2a96ee19d2ada525b857dc1bb4d82b71d631bc398735`. Exact normalized prompts and shared eight-word passages are screened; arbitrary paraphrases are not guaranteed to be caught. The sealed private suite was not accessed.

## Verified pilot outputs

The [final data-only run](https://github.com/nexuss0781/Ethiel/actions/runs/51836558512) produced the [audit manifests](https://github.com/nexuss0781/Ethiel/actions/runs/51836558512/artifacts/17867738340). The [lock run](https://github.com/nexuss0781/Ethiel/actions/runs/51836840905) verified that the 49,152-entry tokenizer and all three 256-context pretraining files were byte-identical to the [independent first build](https://github.com/nexuss0781/Ethiel/actions/runs/51836095250). SFT was frozen from the final data-only run, which preserved dialogue formatting and independently checked every serialized mask. The earlier SFT build was not used for the lock.

| Dataset | Train records / targets | Validation records / targets | Test records / targets |
|---|---:|---:|---:|
| Pretraining, context 256 | 47,060 / 9,999,914 | 743 / 160,020 | 583 / 123,717 |
| SFT, context 512 | 17,251 / 499,996 | 257 / 33,243 | 260 / 28,912 |

Pretraining train shares were **5,999,997 / 2,499,924 / 1,499,993** targets (FineWeb-Edu-Dedup / Cosmopedia v2 / Wikipedia). SFT train shares were **299,996 / 125,000 / 75,000** assistant/EOT targets (Smol-SmolTalk / Persona IF / SQuAD 2.0), including 536 multi-turn conversations. The SQuAD 2.0 validation and test partitions contain five and six distinct article-title groups respectively; these are pilot hold-outs, not substitutes for the sealed final suite. Pretraining validation repacks at 512 and 2,048 have the same 160,020 targets and selection digest as the 256-context version. The frozen public overlap screen rejected **396 pretraining documents** and **1,965 SFT candidates**. Those counts describe the exact/passage filters, not proof of semantic decontamination.

## Materialization and gates

- The first native pretraining pilot is capped at **10M** next-token targets. Source caps are 6.0M / 2.5M / 1.5M. The pilot builder hashes document groups into separate train, validation, and test sets; caps web domains; screens PII and boilerplate heuristically; rejects exact, repeated-boundary, and frozen-public overlaps; then rechecks targets in the native reader. These are conservative heuristic gates, not a proof of zero contamination.
- Train the **tokenizer only** on eligible training documents, never on validation, test, or SFT. Native BPE uses an incremental occurrence index; a differential check matches all merges from the original rule on 35 fixtures. A local native performance test on 11.4 MB of CPython documentation (not pilot training material) reached 49,152 entries in 26.3 seconds at about 673 MiB peak RSS. No model weights, optimizer, or model preflight are part of candidate selection.
- A sampled schema pass is not a qualified SFT corpus. The **500K assistant-target** pilot is checked for native role masks, held-out group isolation, exact SQuAD spans, caps on shared abstention labels, and measured post-tokenization quotas using the same frozen tokenizer. The assembler preserves conversation line breaks and independently checks serialized masks role by role. The larger 3M unique assistant-target mixture is conditional on the subsequent pilot gate.
- Before the 64-update CPU preflight: materialize the data in a private workspace or an isolated runner, verify every file against the frozen lock, and fail closed on any input or output drift. This public repository only retains audit evidence and the deterministic recipe. It does not retain or redistribute the original text, tokenized corpus, or tokenizer as public build artifacts. Do not begin training on metadata alone.

## Readback in a fresh workspace

Use the pinned exclusion artifact from run `51835480846` (or rebuild it from the frozen public protocol and verify the same digest). With that artifact unpacked into `exclusions/` and the workflow’s Node/C++ environment, run the following from a clean checkout in a non-public workspace using a new `prepared/` directory. These commands only build data, not weights.

```sh
npm ci --ignore-scripts --prefix scripts/hub
make -j4 build/ethiel
node scripts/hub/prepare-ethiel135-pretrain.mjs prepared exclusions
node scripts/hub/prepare-ethiel135-sft.mjs prepared exclusions
python3 scripts/data/verify_pilot_masks.py prepared --lock configs/ethiel-135m-pilot-lock.json
```

The lock is for this bounded pilot, not the 100M+ corpus or 3M assistant-target curriculum. Treat deliberate changes to inputs, tokenizer fitting, or admissions as a new dataset version. None of these commands accesses the sealed conversational suite.
