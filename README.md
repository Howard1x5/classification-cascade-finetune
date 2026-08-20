# Classification Cascade Fine-Tune

A QLoRA fine-tune of Llama 3.1 8B that replaced a cloud-API classification call with a local model — and the guardrail that had to be built once testing showed the local model couldn't be trusted at face value.

## The problem

A personal automation pipeline was calling the Anthropic API to classify every incoming record into one of six categories (person / project / idea / decision / admin / general) plus structured metadata (people, topics, action items, a summary, a confidence score). The call fired on essentially every write in the system — high frequency, low per-call complexity. That volume profile is exactly the wrong fit for a metered cloud API and exactly the right fit for a small local model.

## First attempt: few-shot prompting on the base model

Before touching any weights, I tried the cheap fix — few-shot examples from the system's own historical (cloud-labeled) data, prompted into a stock `llama3.1:8b` running locally via Ollama.

Result: on a spot-check against real historical labels, the local model disagreed with the original classification on every single example tested. Not subtly wrong — confidently, consistently wrong, while still returning clean, well-formed JSON.

That ruled out "just swap the model" and set up the actual question: is a QLoRA fine-tune worth it, and can it be made safe to trust in production.

## The fine-tune

- **Base model:** `llama3.1:8b`, 4-bit NF4 quantization (`bitsandbytes`)
- **Method:** QLoRA — LoRA adapters on attention + MLP projections, base weights frozen
- **Data:** ~15K examples exported from the system's own history, class-balanced (the raw distribution was ~50% one category before capping)
- **Hardware:** a single older consumer GPU (Pascal architecture, 11GB VRAM) — no tensor cores, no native bf16 support
- **Training:** two-epoch run, split across two nights with full checkpoint resume (same optimizer state and LR schedule picked back up, not restarted) to fit the GPU's realistic throughput

### Real problems hit and fixed along the way
- **OOM on the very first training step** — Llama's ~128K-token vocabulary makes the cross-entropy loss tensor (`batch × seq_len × vocab_size` in fp32) the actual memory spike, not the model weights. Fixed by dropping batch size to 1 and compensating with gradient accumulation.
- **~39-hour projected training time** that turned out to be a driver/dtype problem, not a hardware ceiling — `bf16` silently runs through slow software emulation on pre-Ampere GPUs even though `torch.cuda.is_bf16_supported()` reports `True`. Switching to `fp16` cut it to a still-slow-but-honest hardware limit.
- **Tooling incompatibility** — Unsloth's current release requires a newer CUDA runtime than this GPU's driver supports. Rebuilt the training script on the standard `peft` + `transformers` + `bitsandbytes` stack instead, pinning every package in one resolver pass after two earlier installs silently drifted the torch version out from under the working config.

## The part that actually matters: the model lied about how sure it was

Once fine-tuned, held-out evaluation looked strong — but a side-by-side comparison against the original cloud-model labels surfaced the real risk: **the fine-tuned model reported 80-90% self-confidence on classifications that were objectively wrong just as often as ones that were right.** A naive "auto-accept anything above 60% confidence" policy would have let wrong classifications through silently, indistinguishable from correct ones, forever.

The fix wasn't a better model — it was not trusting the model's own confidence score at all. Every classification produced by the local model is unconditionally routed to a human-in-the-loop review queue, regardless of what confidence it reports. The cloud model's classifications, by contrast, keep their original (empirically better-calibrated) confidence-based routing. Two different models, two different trust policies, enforced explicitly rather than assumed.

## Results (held out, 2,015 examples, never seen during training)

| Metric | Result |
|---|---|
| Valid structured-output rate | 100% |
| Category agreement with ground truth | 82.7% |

| Category | n | Agreement |
|---|---|---|
| project | 482 | 88.2% |
| admin | 456 | 86.4% |
| person | 39 | 84.6% |
| idea | 488 | 85.7% |
| decision | 311 | 81.4% |
| general | 239 | 59.8% |

`general` was the weakest category by a wide margin — it's the catch-all bucket for cases the original cloud model itself was least confident about, so the ground-truth labels there were the noisiest to begin with. The model wasn't failing so much as inheriting ambiguous training signal.

## Files

- `export_dataset.py` — pulls trusted historical labels, class-balances them, writes train/val JSONL
- `train_qlora.py` — the fine-tune itself; supports checkpoint-resume so a multi-night training schedule continues the same run rather than restarting
- `eval_adapter.py` — runs the held-out set through the fine-tuned adapter, reports the metrics above
- `run_scheduled.sh` — the nightly cron dispatcher that made the two-night training schedule fully unattended (stops/restarts the machine's other GPU workload around each run, self-disables once training completes)

## Stack

Python · PyTorch · `transformers` · `peft` · `bitsandbytes` · `trl` · Ollama (inference/serving)

## Setup

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

The `--extra-index-url` matters: a plain `pip install torch` (or letting another package like Unsloth pull it in transitively) grabs whatever CUDA runtime build is newest, which on an older driver reports `torch.cuda.is_available() == False` outright rather than failing loudly with a clear error. Pin the CUDA build explicitly to match your driver rather than trusting the default resolution. Separately, on pre-Ampere GPUs (no native bf16 support, e.g. a 1080 Ti), use `fp16` not `bf16` for training — `torch.cuda.is_bf16_supported()` reports `True` regardless of actual hardware support, but bf16 ops fall back to slow software emulation on that hardware.

## Deploying the adapter to Ollama

Training produces a HuggingFace PEFT adapter; Ollama's `ADAPTER` directive needs
GGUF, so a conversion step sits between the two. `deploy/convert_and_register.sh`
does both: converts via llama.cpp's `convert_lora_to_gguf.py`, then registers the
result as a **separate** named model so the untouched base stays available for
other consumers on the same Ollama instance.

```bash
./deploy/convert_and_register.sh
```

### Match the prompt to what was trained

The adapter was trained on the plain classification prompt in
`export_dataset.py` — no few-shot examples. Sending a few-shot prompt at
inference time is a train/inference mismatch, and it is redundant besides:
teaching the category boundaries is precisely what the fine-tune did. Use the
same prompt shape the training data used.

### Measured on the deployed model

Re-measured after GGUF conversion, on 16 held-out examples with the plain
prompt, comparing the registered model against the untouched base:

| model | valid JSON | category agreement |
|---|---|---|
| `llama3.1:8b` (untuned) | 100% | 56.2% |
| `openbrain-classifier` (tuned) | 100% | 68.8% |

The fine-tune is clearly better than the base, but this lands below the 82.7%
the PEFT-based evaluation measured on 2,015 examples. Two candidate causes, not
disambiguated here: the sample is small enough (n=16) that the gap is within
noise, and Ollama applies the adapter over a **Q4_0-quantized** base whereas the
original evaluation ran it over the fp16 weights via bitsandbytes. Re-running
the full 2,015-example set against the deployed model would settle it.
