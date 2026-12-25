# Ethiel English chat: CPU reference and training data

## Run the chatbot

On Linux x86-64 with Bash, curl and GNU coreutils:

```sh
make chat-setup      # One-time download; both artifacts are pinned and SHA-256 verified
ETHIEL_CHAT_OFFLINE=1 make chat
```

Open **http://127.0.0.1:8080/** on the device running the server. The bundled Ethiel browser UI and `/v1/chat/completions` endpoint use the same local model. No cloud inference, Python ML stack, or GPU is used. Use `ETHIEL_CHAT_PORT` to change the port or `ETHIEL_CHAT_THREADS` to tune CPU threads. `ETHIEL_CHAT_CONTEXT` defaults to 2,048 tokens and can be set between 512 and 8,192. The browser/server endpoint is unauthenticated; keep the default loopback binding unless it is behind a trusted access layer. Set `ETHIEL_LLAMA_SERVER` to a compatible locally installed CPU build on other platforms. The cache is under ignored `run/smollm2-cpu/` by default.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ethiel-smollm2-360m","messages":[{"role":"user","content":"Explain gravity in one simple sentence."}],"max_tokens":96}'
```

The default is Hugging Face's [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct), using bartowski's pinned [Q8_0 GGUF conversion](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec) (386 MB, Apache-2.0), served by pinned native C++ `llama.cpp` CPU inference. It uses the model's own tokenizer and embedded role template. This path does **not** load the GGUF in Ethiel's own `ethiel` trainer binary, and the weights were **not** trained by Ethiel. Existing Stage 1B training and checkpoints are not modified.

We choose 360M because it was the smallest of three stock SmolLM2 variants to pass this [fixed CPU conversation comparison](https://github.com/nexuss0781/Ethiel/actions/runs/51750205846). The generation reports completed; the comparison workflow's legacy bundled-UI check returned HTTP 404 after generating. The supplied Ethiel UI replaces it.

| CPU variant | Basic English tasks with clean stop | Grounded fact-flip pairs | Remember / correct the user’s name |
|---|---:|---:|---|
| 135M Q8 | 1/3 | 2/2 | No / No |
| **360M Q8** | **3/3** | **2/2** | **Yes / Yes** |
| 1.7B Q5 | 2/3 | 2/2 | Yes / Yes |

The [final API and browser smoke run](https://github.com/nexuss0781/Ethiel/actions/runs/51750470148) passed, and the [full set of generated replies](https://github.com/nexuss0781/Ethiel/actions/runs/51750470148/artifacts/17835190845) was retained. The 360M model ended **11/11** replies naturally, answered both variants of both grounded pairs, and switched from Alice to Bob after a correction. The browser test independently used the actual served UI, repeated the correction, and verified that a new chat clears history.

For reproduction after startup: `python3 scripts/chat/smoke.py --out run/smollm2-smoke.json`. For comparison only, set `ETHIEL_CHAT_VARIANT=135m` or `1.7b` for setup and serve and pass the matching `--variant` to the smoke test. A small smoke test does not establish factual reliability, long-context quality, or readiness for untrusted public traffic.

## Ethiel-trained successor: selected data, not executed training

Use the **dense** [SmolLM2-shaped Ethiel profile](../configs/smollm2-shaped-135m-cpu.conf): 30 layers, width 576, 9 query / 3 KV heads, SwiGLU width 1,536, tied input and output embeddings, and a 49,152-entry tokenizer target. This gives **134,515,008** parameters at that vocabulary. The supplied 64-update native configuration is a throughput preflight, not a claim that a CPU run reproduces SmolLM2. Our tokenizer and interleaved RoPE are native Ethiel choices; this profile cannot be warm-started from a GGUF. SmolLM2's base [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) reports 2 trillion training tokens and 64 H100s; we are not trying to recreate that run from scratch on two CPUs.

The [machine-readable data plan](../configs/smollm2-shaped-english-data.json) pins all upstream revisions. Shares refer to post-tokenization targets, **not** downloaded bytes or rows.

| Stage | Selected mixture | Purpose |
|---|---|---|
| Pretraining | **60% [FineWeb-Edu-Dedup](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)**; **25% Cosmopedia v2** from the same corpus; **15% [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)** | Mix natural educational prose, clear explanations, and edited factual passages. Limit synthetic text and repeated templates. |
| SFT | **60% [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)**; **25% [Tülu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)** restricted to short Persona IF and OpenAssistant Guanaco examples; **15% [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2)** | Build short English conversations, follow constraints, answer from supplied text, and ask or abstain when information is missing. No broad Tülu crawl, advanced math/code, or preference tuning in the pilot. |

Use **10M pretraining targets** as a data/cost pilot and **500K assistant targets** as an SFT data pilot, not as sufficiency claims or implicit permission to run repeatedly. Before consuming those budgets, run the 64-update CPU preflight and estimate wall time and disk. A production training budget should depend on observed throughput and held-out learning curves, not on the data cap alone.

Acceptance for a materialized mixture:

- Build the tokenizer from training text only. Select English, remove boilerplate and personal data, deduplicate exact and near duplicates across sources and across splits, and track stable source IDs, rejection counts, licensing and attribution. Group Wikipedia by title and web records by source domain; keep the resulting evaluation sets out of pretraining and SFT. Check raw and derived license obligations before redistributing anything; Tülu's collection terms do not override constituent licenses.
- Audit sampled rows per source and reject malformed role alternation, over-context examples, unsupported answer spans, dead-end dialogues, templated duplicates, and repeated generic refusals. Verify exact assistant-token and EOT masks after serialization. Preserve diversity of user facts and real multi-turn corrections.
- Qualify candidates against the working upstream baseline on new fact flips, instruction constraints, recall and correction across turns, and prose retention. Keep the final evaluation untouched by checkpoint selection. Do not call a lower loss a conversation pass.

No source corpus, upstream weight binary, or training output is checked into this repository.
