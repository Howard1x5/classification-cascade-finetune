"""
Export a QLoRA training set from Open Brain's memories table.

Pulls memories that were confidently and successfully classified in the past
(high confidence, not flagged needs_review) -- these are the labels we trust
enough to teach the local model to imitate. Formats each as a
(classification prompt -> labeled JSON) pair matching capture.py's prompt
exactly, so the fine-tuned model learns the same input/output contract the
inference code actually uses.

Run this against the Open Brain DB (on LXC150, where the DB lives).
"""

import json
import os
import random

import psycopg2

DATABASE_URL = os.environ["DATABASE_URL"]  # standard libpq connection string, set via environment
VALID_CATEGORIES = {"person", "project", "idea", "decision", "admin", "general"}
MIN_CONFIDENCE = 0.75
VAL_FRACTION = 0.12
SEED = 42

CLASSIFICATION_PROMPT = '''You are a personal knowledge classifier. Extract structured metadata from this thought or note.

Return ONLY valid JSON with these exact fields:
{{
  "category": "<one of: person | project | idea | decision | admin | general>",
  "people": ["<name>", ...],
  "topics": ["<topic>", ...],
  "action_item": "<specific next action if present, else null>",
  "summary": "<one sentence summary, max 15 words>",
  "confidence": <float 0.0-1.0>
}}

No explanation. No markdown. No code blocks. JSON only. If uncertain, use "general" category and lower confidence.

Input: {text}'''


def fetch_rows():
    conn = psycopg2.connect(DATABASE_URL)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT raw_text, category, people, topics, action_item, summary, confidence
            FROM memories
            WHERE category = ANY(%s)
              AND needs_review = false
              AND confidence >= %s
              AND raw_text IS NOT NULL
              AND length(raw_text) BETWEEN 20 AND 1500
            ORDER BY id
            """,
            (list(VALID_CATEGORIES), MIN_CONFIDENCE),
        )
        rows = cur.fetchall()
    conn.close()
    return rows


def build_example(row):
    raw_text, category, people, topics, action_item, summary, confidence = row
    completion = {
        "category": category,
        "people": people or [],
        "topics": topics or [],
        "action_item": action_item,
        "summary": summary,
        "confidence": round(float(confidence), 2),
    }
    prompt = CLASSIFICATION_PROMPT.format(text=raw_text)
    return {"prompt": prompt, "completion": json.dumps(completion, ensure_ascii=False)}


MAX_PER_CATEGORY = 4000


def balance(rows):
    random.seed(SEED)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r[1], []).append(r)
    for cat in by_cat:
        random.shuffle(by_cat[cat])
        by_cat[cat] = by_cat[cat][:MAX_PER_CATEGORY]
    balanced = [r for cat_rows in by_cat.values() for r in cat_rows]
    random.shuffle(balanced)
    return balanced, {cat: len(rs) for cat, rs in by_cat.items()}


def main():
    rows = fetch_rows()
    print(f"fetched {len(rows)} candidate rows (confidence >= {MIN_CONFIDENCE}, needs_review=false)")

    raw_dist = {}
    for r in rows:
        raw_dist[r[1]] = raw_dist.get(r[1], 0) + 1
    print("raw category distribution:", raw_dist)

    rows, balanced_dist = balance(rows)
    print(f"capped at {MAX_PER_CATEGORY}/category -> {len(rows)} rows; balanced distribution:", balanced_dist)

    examples = [build_example(r) for r in rows]

    random.seed(SEED)
    random.shuffle(examples)

    n_val = max(50, int(len(examples) * VAL_FRACTION))
    val_set = examples[:n_val]
    train_set = examples[n_val:]

    with open("train.jsonl", "w") as f:
        for ex in train_set:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open("val.jsonl", "w") as f:
        for ex in val_set:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"wrote {len(train_set)} train examples -> train.jsonl")
    print(f"wrote {len(val_set)} val examples -> val.jsonl")


if __name__ == "__main__":
    main()
