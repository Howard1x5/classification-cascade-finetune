"""
Evaluate the fine-tuned adapter against the held-out validation set.

Measures: JSON validity rate, category agreement rate (vs. the original
trusted labels), and a per-category breakdown so we can see if the thin
"person" category in particular held up. Run this before deciding whether
to cut capture.py over to the fine-tuned model.
"""

import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
ADAPTER_DIR = "adapters/openbrain-classifier"
VAL_FILE = "val.jsonl"


def load():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids, max_new_tokens=300, do_sample=False,
            temperature=None, top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)
    return text.strip()


def parse_json(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def main():
    model, tokenizer = load()

    total = 0
    valid_json = 0
    category_match = 0
    by_category = {}

    with open(VAL_FILE) as f:
        rows = [json.loads(line) for line in f]

    for row in rows:
        expected = json.loads(row["completion"])
        expected_cat = expected["category"]

        raw = generate(model, tokenizer, row["prompt"])
        parsed = parse_json(raw)

        total += 1
        by_category.setdefault(expected_cat, {"n": 0, "match": 0})
        by_category[expected_cat]["n"] += 1

        if parsed is not None:
            valid_json += 1
            if parsed.get("category") == expected_cat:
                category_match += 1
                by_category[expected_cat]["match"] += 1

        if total % 100 == 0:
            print(f"...{total}/{len(rows)} evaluated")

    print("=" * 60)
    print(f"total examples:        {total}")
    print(f"valid JSON rate:       {valid_json/total:.1%}")
    print(f"category agreement:    {category_match/total:.1%}")
    print("per-category agreement:")
    for cat, stats in sorted(by_category.items()):
        rate = stats["match"] / stats["n"] if stats["n"] else 0
        print(f"  {cat:10s} n={stats['n']:5d}  agreement={rate:.1%}")


if __name__ == "__main__":
    main()
