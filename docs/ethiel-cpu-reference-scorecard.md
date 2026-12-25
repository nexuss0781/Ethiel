# Ethiel same-protocol CPU reference scorecard

[Reference run](https://github.com/nexuss0781/Ethiel/actions/runs/51765485317), [targeted recovery](https://github.com/nexuss0781/Ethiel/actions/runs/51776472956), and [SmolLM shard assemblies](https://github.com/nexuss0781/Ethiel/actions/runs/51789858603), [SmolLM2 shard assemblies](https://github.com/nexuss0781/Ethiel/actions/runs/51800573645), [fine BBH shards](https://github.com/nexuss0781/Ethiel/actions/runs/51804181082), [single-part BBH recovery](https://github.com/nexuss0781/Ethiel/actions/runs/51810553774), and [last-row recovery](https://github.com/nexuss0781/Ethiel/actions/runs/51821064678). Percent except MT-Bench, which is out of 10 using the local judge. None of these scores are from Ethiel-trained weights.

### smollm2-base

| Task | Score |
|---|---:|
| hellaswag | 42.083 |
| arc | 44.097 |
| piqa | 68.498 |
| mmlu_cloze | 31.149 |
| commonsenseqa | 33.825 |
| triviaqa | 2.212 |
| winogrande | 51.223 |
| openbookqa | 34.400 |
| gsm8k | 0.834 |

### smollm2-instruct

| Task | Score |
|---|---:|
| ifeval | 27.687 |
| mt_bench | 4.075 |
| hellaswag | 40.659 |
| arc | 37.208 |
| piqa | 65.996 |
| mmlu_cloze | 28.721 |
| bbh | 11.209 |
| gsm8k | 2.123 |

### smollm-base

| Task | Score |
|---|---:|
| hellaswag | 41.247 |
| arc | 42.575 |
| piqa | 68.118 |
| mmlu_cloze | 29.953 |
| commonsenseqa | 32.514 |
| triviaqa | 1.215 |
| winogrande | 51.855 |
| openbookqa | 33.400 |
| gsm8k | 1.592 |

### smollm-instruct

| Task | Score |
|---|---:|
| ifeval | 18.432 |
| mt_bench | 3.587 |
| hellaswag | 39.275 |
| arc | 34.510 |
| piqa | 65.288 |
| mmlu_cloze | 28.279 |
| bbh | 0.000 |
| gsm8k | 0.758 |
