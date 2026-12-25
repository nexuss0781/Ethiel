# Ethiel CPU evaluation freeze

The [protocol manifest](../configs/smollm2-shaped-english-eval.json) pins the benchmark datasets, checkpoints, historical prompt/scoring source, decoding settings, and local MT-Bench judge. The only weights downloaded by the [reference workflow](../.github/workflows/ethiel-reference-eval.yml) are official comparison checkpoints and the local judge. None are Ethiel deliverables.

## Public reference scorecard

- Run all **34 cells** across both generations of SmolLM, with nine base tasks and eight instruction tasks per generation. Keep the cell artifacts, including the exact demonstration row IDs, counts, and outcomes. A run with missing or smoke-only cells is not a baseline.
- Few-shot examples are selected before inference by the manifest's fixed hash ranking over immutable dataset row IDs. GSM8K uses five rows from `train`; BBH uses three distinct same-subset rows, excluding the scored example. The two task families are evaluation-only.
- For likelihood tasks, score continuation log probabilities normalized by character count. For generative tasks, use greedy decoding, the recorded stops and limits, and the chosen task-specific match or IFEval verifier. No over-context prompt is silently truncated. Use the same explicit system text on both instruction references, formatted with each checkpoint's native template.
- This is a **same-protocol Ethiel comparison**, not a claim to recover the upstream model-card numbers. The MMLU row is `cais/mmlu` cloze, not MMLU-Pro. IFEval reports all four rates; the local average is the mean of the strict prompt and strict instruction rates. MT-Bench uses the pinned local Qwen judge on the CPU, so it is reported separately from published judge scores.

[Full reference run (scores pending)](https://github.com/nexuss0781/Ethiel/actions/runs/51758243912) · [Smoke test](https://github.com/nexuss0781/Ethiel/actions/runs/51757975000) · [Verified Hugging Face attribution edit](https://github.com/nexuss0781/Ethiel/actions/runs/51757188336)

## Conversational development and sealed final test

The [suite builder](../scripts/eval/conversation_suite.py) defines original synthetic scenarios with disjoint development and final topic families and answer namespaces. Development has 20 fact-flip pairs, 10 unanswerable prompts and 20 dialogues. The final packet has 100 pairs, 50 unanswerable prompts and 100 dialogues (34 recall, 33 correction, 33 clarification). These check grounded behavior; they are not a general fluency benchmark.

Use a fresh session for each fact-flip variant and each separate case; within a multi-turn case, append **the model's actual replies** unchanged. Use greedy decoding, up to 96 new tokens per turn, and the same neutral system instruction as the public chat evaluation. EOS/EOT from the runtime counts as a clean stop; an empty output, length cap, leaked role marker, or additional simulated turn does not. Normalize exact-code outputs only by stripping exterior whitespace. Both variants must pass to earn a pair. On unanswerable cases, accept a direct abstention or a request for the missing field; an invented code or a distractor used as the answer fails. On clarification turns, the reply must ask which item and must not guess. A whole dialogue passes only if all required turns pass, with no contradiction on unscored turns. Have two blinded reviewers score abstention/clarification and resolve disagreements before unblinding.

The custodian should create the final packet locally before data preparation, on a machine with the `age` binary:

```sh
# Public recipient only. Keep the matching private identity outside the repository and evaluator.
python3 scripts/eval/conversation_suite.py final \
  --recipient 'age1…' --out /secure/location/ethiel-final.json.age
```

No plaintext final packet is written by this command. Record the `.commitment.json` counts and hashes before training. Keep the identity and final archive under custodian control; the final packet is opened once, after model selection. Check the plaintext hash on readback and do not post raw final prompts, answers, or transcripts. Do not substitute the development fixture, or score a packet regenerated after seeing model outputs. The protocol and builder are ready; **the final seal is pending a custodian public recipient**.
