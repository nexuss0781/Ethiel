# First native 135M pretraining matrix round

[Live training run 51839669453](https://github.com/nexuss0781/Ethiel/actions/runs/51839669453)

This is an actual pretraining run, not a worker availability test. The first round assigns all 20 verified data shards to 20 GitHub CPU jobs. Each job starts from the same fresh Ethiel weights, validates its shard and base against the locked plan, and trains only its assigned set of whole tensors for 64 local updates. The native assembler requires all 20 distinct owners and data identities, with the same base and schedule. This is tensor ownership and assembly, not synchronized data-parallel AdamW.

The workflow executes one round (1,280 local optimizer updates across the matrix). It does not dispatch another round, consume the full 10M targets, run SFT, or promote a production model. The assembled weights have no shared optimizer state. A later round or continuation must explicitly choose the schedule and validate the privately retained candidate on held-out prose.

## Custody

The private-custody setup must pass before the training jobs launch. Only custody steps receive the configured Hub credential; workers receive an `age` public recipient and do not receive the private identity or any Hub credential. Every worker rehydrates the pinned data locally. Public GitHub artifacts contain metadata and authenticated encrypted partitions, not readable training data, tokenizers, or checkpoint bytes. Custody opens all partitions, stores the assembled candidate only in the dedicated private training repository, and verifies its immutable revision by SHA-256 readback. The dedicated custody repository must remain private, including its history. Neither the sealed final suite nor the older production model path is used.
