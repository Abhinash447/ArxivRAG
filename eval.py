# eval.py
"""Evaluate ArxivRAG.

  python eval.py                 retrieval metrics + threshold sweep (no LLM calls)
  python eval.py --e2e           also test the full pipeline (calls Groq)
  python eval.py --e2e --threshold 0.35 --n 15
"""
import argparse
import json
import os
import re
import time

import pandas as pd

from src.generate import NOT_FOUND, answer
from src.retrieve import Retriever

EVAL_PATH = "data/eval_set.csv"
K_VALUES = [1, 3, 5, 10]
THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

# Questions the dataset cannot answer. The chatbot should refuse all of them.
OUT_OF_SCOPE = [
    "What is the best pizza recipe?",
    "Who won the 2022 FIFA World Cup?",
    "What is the capital of Australia?",
    "How do I treat a sprained ankle?",
    "What is the boiling point of ethanol?",
    "Explain the plot of the movie Inception.",
    "What is the current price of Bitcoin?",
    "How do I change a flat tire?",
    "Who is the prime minister of India?",
    "What are good exercises for lower back pain?",
    "How do I cook biryani?",
    "What is the weather in Hyderabad today?",
    "Which GPU should I buy for gaming?",
    "How do vaccines trigger an immune response?",
    "What caused the fall of the Roman Empire?",
]

ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")


def retrieval_eval(r, ev):
    rows = []
    for _, row in ev.iterrows():
        hits = r.search(row["question"], k=max(K_VALUES), min_score=0.0)
        ids = [h["id"] for h in hits]
        rank = ids.index(row["id"]) + 1 if row["id"] in ids else None
        rows.append({
            "id": row["id"],
            "question": row["question"],
            "rank": rank,
            "top1_score": hits[0]["score"] if hits else 0.0,
        })
    det = pd.DataFrame(rows)

    metrics = {f"hit@{k}": float((det["rank"].notna() & (det["rank"] <= k)).mean()) for k in K_VALUES}
    metrics["mrr"] = float((1.0 / det["rank"]).fillna(0).mean())
    return det, metrics


def oos_scores(r):
    out = []
    for q in OUT_OF_SCOPE:
        hits = r.search(q, k=1, min_score=0.0)
        out.append({"question": q, "top1_score": hits[0]["score"] if hits else 0.0})
    return pd.DataFrame(out)


def threshold_sweep(in_det, oos_det):
    rows = []
    for t in THRESHOLDS:
        answered = float((in_det["top1_score"] >= t).mean())   # in-scope questions that get through
        rejected = float((oos_det["top1_score"] < t).mean())   # out-of-scope questions that are refused
        rows.append({"threshold": t, "in_scope_pass": answered, "oos_rejected": rejected,
                     "balanced": (answered + rejected) / 2})
    return pd.DataFrame(rows)


def e2e_eval(r, ev, oos_n, k, threshold):
    """Full pipeline: retrieve -> Groq -> check grounding behaviour."""
    res = {"in_scope": [], "oos": []}

    for _, row in ev.iterrows():
        hits = r.search(row["question"], k=k, min_score=threshold)
        reply = answer(row["question"], hits)
        retrieved = {h["id"] for h in hits}
        cited = set(ARXIV_ID.findall(reply))
        res["in_scope"].append({
            "question": row["question"],
            "answered": NOT_FOUND not in reply,
            "target_cited": row["id"] in cited,
            "bad_citations": len(cited - retrieved),   # cited a paper that was never retrieved
        })
        time.sleep(1)

    for q in OUT_OF_SCOPE[:oos_n]:
        hits = r.search(q, k=k, min_score=threshold)
        reply = answer(q, hits)
        res["oos"].append({"question": q, "refused": NOT_FOUND in reply, "reply": reply})
        time.sleep(1)

    ins, oos = pd.DataFrame(res["in_scope"]), pd.DataFrame(res["oos"])
    summary = {
        "in_scope_answered": float(ins["answered"].mean()),
        "target_paper_cited": float(ins["target_cited"].mean()),
        "bad_citations_total": int(ins["bad_citations"].sum()),
        "oos_refused": float(oos["refused"].mean()),
    }
    return ins, oos, summary


def pct(x):
    return f"{x * 100:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true", help="also run the full LLM pipeline")
    ap.add_argument("--threshold", type=float, default=0.25, help="min similarity for the e2e run")
    ap.add_argument("--k", type=int, default=5, help="top-k for the e2e run")
    ap.add_argument("--n", type=int, default=15, help="number of questions per group in the e2e run")
    args = ap.parse_args()

    ev = pd.read_csv(EVAL_PATH, dtype={"id": str}).dropna()
    if ev.empty:
        raise SystemExit(f"{EVAL_PATH} has no usable questions. Re-run: python -m src.make_evalset")
    r = Retriever()
    os.makedirs("results", exist_ok=True)
    report = {"n_in_scope": len(ev), "n_out_of_scope": len(OUT_OF_SCOPE)}

    # ---- 1. retrieval quality
    det, metrics = retrieval_eval(r, ev)
    report["retrieval"] = metrics
    det.to_csv("results/retrieval_details.csv", index=False)

    print(f"\n## Retrieval ({len(ev)} questions, exact-match on source paper)\n")
    print("| Metric | Score |\n|---|---|")
    for name, val in metrics.items():
        print(f"| {name} | {val:.3f} |" if name == "mrr" else f"| {name} | {pct(val)} |")

    misses = det[det["rank"].isna() | (det["rank"] > 5)]
    if len(misses):
        print(f"\nQuestions where the right paper was not in the top 5 ({len(misses)}):")
        for _, m in misses.iterrows():
            print(f"  - {m['question']}  (rank: {m['rank']})")

    # ---- 2. threshold sweep
    oos = oos_scores(r)
    sweep = threshold_sweep(det, oos)
    report["threshold_sweep"] = sweep.to_dict(orient="records")
    best = sweep.loc[sweep["balanced"].idxmax()]
    report["suggested_threshold"] = float(best["threshold"])

    print("\n## Similarity threshold (top-1 score)\n")
    print("| Threshold | In-scope kept | Out-of-scope rejected |\n|---|---|---|")
    for _, s in sweep.iterrows():
        print(f"| {s['threshold']:.2f} | {pct(s['in_scope_pass'])} | {pct(s['oos_rejected'])} |")
    print(f"\nBest balance: {best['threshold']:.2f}  "
          f"(in-scope top-1 median {det['top1_score'].median():.2f}, "
          f"out-of-scope median {oos['top1_score'].median():.2f})")

    # ---- 3. end-to-end grounding (optional, uses the Groq API)
    if args.e2e:
        ins, oos_res, summ = e2e_eval(r, ev.head(args.n), args.n, args.k, args.threshold)
        report["e2e"] = {"threshold": args.threshold, "k": args.k, **summ}
        ins.to_csv("results/e2e_in_scope.csv", index=False)
        oos_res.to_csv("results/e2e_out_of_scope.csv", index=False)

        print(f"\n## End-to-end (k={args.k}, threshold={args.threshold})\n")
        print("| Check | Result |\n|---|---|")
        print(f"| In-scope questions answered | {pct(summ['in_scope_answered'])} |")
        print(f"| Answer cites the source paper | {pct(summ['target_paper_cited'])} |")
        print(f"| Citations to papers never retrieved | {summ['bad_citations_total']} |")
        print(f"| Out-of-scope questions refused | {pct(summ['oos_refused'])} |")

    with open("results/eval_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved details to results/")


if __name__ == "__main__":
    main()