"""
QLoRA fine-tune of llama3.1:8b on Open Brain's classification task.

Standard peft/transformers/bitsandbytes stack (not Unsloth -- Unsloth's
current release requires a newer CUDA runtime than this GPU's driver
supports). The base model stays frozen and 4-bit quantized; only a small
LoRA adapter (attached to the attention + MLP projections) gets trained.
This keeps VRAM requirements within the 1080Ti's 11GB and leaves the base
model fully usable for anything else -- the adapter is a separate,
swappable layer, not a replacement for the base weights.

Run with Ollama stopped (frees ~5GB of VRAM it otherwise holds resident).
"""

import glob
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# Ungated mirror of Meta's weights -- avoids needing an approved HF token
# for Meta's gated repo, same model.
MODEL_NAME = "NousResearch/Meta-Llama-3.1-8B-Instruct"
# Llama 3.1's 128k vocab makes the cross-entropy loss tensor the actual memory spike
# (batch_size * seq_len * vocab_size in fp32) -- keep batch_size=1 and seq_len modest,
# and make up throughput via gradient accumulation instead.
MAX_SEQ_LENGTH = 512
OUTPUT_DIR = "adapters/openbrain-classifier"

LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# TARGET_EPOCHS drives how far this run should get to, not how many epochs THIS
# invocation trains -- combined with resume_from_checkpoint, running once nightly
# with TARGET_EPOCHS=2 naturally does epoch 1 the first night (no checkpoint yet)
# and just the remaining epoch 2 the second night (resumes from night 1's checkpoint,
# continuing the same optimizer state and LR schedule rather than starting over).
EPOCHS = int(os.getenv("TARGET_EPOCHS", "2"))
BATCH_SIZE = 1
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4


def find_latest_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda p: int(p.rsplit("-", 1)[-1]))


def load_model():
    # fp16, not bf16: the 1080Ti (Pascal, compute capability 6.1) has no native bf16
    # hardware support -- torch.cuda.is_bf16_supported() reports True anyway (it only
    # checks CUDA/driver version), but bf16 ops actually run through slow emulation.
    # Confirmed empirically: bf16 clocked ~38s/step, ~39hr projected for this dataset.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def format_example(example, tokenizer):
    messages = [
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["completion"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def main():
    model, tokenizer = load_model()

    dataset = load_dataset("json", data_files={"train": "train.jsonl"})["train"]
    dataset = dataset.map(lambda ex: format_example(ex, tokenizer))

    sft_config = SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=20,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        fp16=True,
        logging_steps=25,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        output_dir=OUTPUT_DIR,
        save_strategy="epoch",
        report_to="none",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    resume_path = find_latest_checkpoint(OUTPUT_DIR)
    if resume_path:
        print(f"resuming from checkpoint: {resume_path}")
    trainer.train(resume_from_checkpoint=resume_path)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    with open(os.path.join(OUTPUT_DIR, "EPOCHS_DONE"), "w") as f:
        f.write(str(EPOCHS))
    print(f"adapter saved to {OUTPUT_DIR} (epochs completed: {EPOCHS})")


if __name__ == "__main__":
    main()
