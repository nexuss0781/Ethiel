# Step 2 — native Ethiel 135M data audit

**Status:** The six source snapshots passed read-only inventory and sampled schema checks. The public benchmark exclusion index is verified. Pilot materialization and retention are separate gates; these results do not qualify a model run.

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

The Tülu sample showed `ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980`, which is the approved Persona IF source. It also showed `ai2-adapt-dev/oasst1_converted`, but that label does not establish that these rows are the intended Guanaco conversion. Keep it out and use Persona IF for Tülu's 25% quota. Use the canonical [training mixture](../configs/smollm2-shaped-english-data.json) for subsequent selections.

[Public exclusion build, run 51835480846](https://github.com/nexuss0781/Ethiel/actions/runs/51835480846) indexed all 12 public benchmark families: **2,134,250 unique SHA-256 digests**, `fd36784be5eeaeafef7b2a96ee19d2ada525b857dc1bb4d82b71d631bc398735`. Exact normalized prompts and shared eight-word passages are screened; arbitrary paraphrases are not guaranteed to be caught. The sealed private suite was not accessed.

## Materialization and gates

- The first native pretraining pilot is capped at **10M** next-token targets. Source caps are 6.0M / 2.5M / 1.5M. The pilot builder hashes document groups into separate train, validation, and test sets; caps web domains; screens PII and boilerplate heuristically; rejects exact, repeated-boundary, and frozen-public overlaps; then rechecks targets in the native reader. These are conservative heuristic gates, not a proof of zero contamination.
- Train the **tokenizer only** on eligible training documents, never on validation, test, or SFT. Native BPE uses an incremental occurrence index; a differential check matches all merges from the original rule on 35 fixtures. A local native performance test on 11.4 MB of CPython documentation (not pilot training material) reached 49,152 entries in 26.3 seconds at about 673 MiB peak RSS. No model weights, optimizer, or model preflight are part of candidate selection.
- A sampled schema pass is not a qualified SFT corpus. The **500K assistant-target** pilot still needs verified full role masks, held-out group isolation, exact SQuAD spans, caps on shared abstention labels, and measured post-tokenization quotas using the same frozen tokenizer. The assembler preserves conversation line breaks, counts native masked targets, and independently checks serialized masks role by role. The larger 3M unique assistant-target mixture is conditional on the subsequent pilot gate.
- Before the 64-update CPU preflight: retain immutable, hash-verified artifacts privately, verify that they can be read by a fresh runner, and review dropped/retained counts by source. Do not train or move the next milestone forward on metadata alone.
