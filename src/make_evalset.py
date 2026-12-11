# src/make_evalset.py
"""Generate an in-scope eval set: one question per randomly sampled paper.

Run once:  python -m src.make_evalset
Then open data/eval_set.csv and delete or rewrite any bad questions.
"""
import os
import time

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from src.generate import MODEL
from src.index import load_docs

load_dotenv()

OUT_PATH = "data/eval_set.csv"

PROMPT = """You write test questions for a research-paper search engine.
Given a paper's title and abstract, write ONE natural question a researcher might ask
that this paper answers well.

Rules:
- Paraphrase. Do not copy the title or distinctive phrases from the abstract.
- Do not say "the paper", "this abstract", or "the authors".
- Be specific enough that this paper is a good answer, but sound like a real question.
- Output only the question."""


def main(n=40, seed=42):
    df = load_docs().sample(n=n, random_state=seed)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Using model: {MODEL}\n")

    rows = []
    for _, p in df.iterrows():
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": f"Title: {p['title']}\n\nAbstract: {p['abstract']}"},
                ],
                temperature=0.7,
                max_tokens=1500,   # reasoning models spend tokens thinking before they answer
            )
            q = (resp.choices[0].message.content or "").strip().strip('"')
            if not q:
                print(f"skipped {p['id']}: empty reply (finish_reason={resp.choices[0].finish_reason})")
                continue
            rows.append({"id": p["id"], "question": q})
            print(f"{p['id']}: {q}")
        except Exception as e:
            print(f"skipped {p['id']}: {e}")
        time.sleep(0.5)  # stay under Groq rate limits

    if not rows:
        raise SystemExit("No questions were generated. Check GROQ_MODEL in .env (see messages above).")

    os.makedirs("data", exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(rows)} questions -> {OUT_PATH}")


if __name__ == "__main__":
    main()