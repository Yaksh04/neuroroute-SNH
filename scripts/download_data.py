import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

def write(name, rows):
    path = OUT / name
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")

# HARD: GSM8K (multi-step math), 50 items from the test split
gsm = load_dataset("openai/gsm8k", "main", split="test")
idx = rng.sample(range(len(gsm)), 50)
write("gsm8k_subset.jsonl", [
    {"id": f"gsm8k-{i}", "question": gsm[i]["question"],
     "gold_answer": gsm[i]["answer"].split("####")[-1].strip().replace(",", ""),
     "source": "gsm8k"} for i in idx
])

# MODERATE: SQuAD (answerable from a passage)
squad = load_dataset("rajpurkar/squad", split="validation")
by_ctx = {}
for r in squad:
    by_ctx.setdefault(r["context"], r)          # one question per passage
ctxs = list(by_ctx.keys())
rng.shuffle(ctxs)
chosen = ctxs[:50]                               # passages that have questions
distractors = ctxs[50:300]                       # extra passages so retrieval is non-trivial
all_ctx = chosen + distractors
ctx_id = {c: f"squad-ctx-{i}" for i, c in enumerate(all_ctx)}
write("squad_contexts.jsonl", [{"id": ctx_id[c], "text": c} for c in all_ctx])
write("squad_subset.jsonl", [
    {"id": f"squad-{by_ctx[c]['id']}", "question": by_ctx[c]["question"],
     "gold_answer": by_ctx[c]["answers"]["text"][0],
     "gold_context_id": ctx_id[c], "source": "squad"} for c in chosen
])

# EASY: ARC-Easy (simple science questions, multiple choice)
arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
idx = rng.sample(range(len(arc)), 50)
rows = []
for i in idx:
    r = arc[i]
    opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
    rows.append({"id": f"arc-{r['id']}",
                 "question": f"{r['question']}\n{opts}\nAnswer with the letter only.",
                 "gold_answer": r["answerKey"], "source": "arc_easy"})
write("easy_arc_subset.jsonl", rows)