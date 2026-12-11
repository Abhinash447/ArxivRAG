# src/retrieve.py
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.index import load_docs, INDEX_PATH, MODEL_NAME


class Retriever:
    def __init__(self):
        self.df = load_docs()                  # same cleaning as index.py, so rows align
        self.index = faiss.read_index(INDEX_PATH)
        self.model = SentenceTransformer(MODEL_NAME)

        assert self.index.ntotal == len(self.df), \
            "Index and data are out of sync. Re-run: python -m src.index"

    def search(self, query, k=5, min_score=0.25):
        q = self.model.encode([query], normalize_embeddings=True)
        q = np.array(q, dtype="float32")

        scores, ids = self.index.search(q, k)

        results = []
        for score, i in zip(scores[0], ids[0]):
            if i == -1 or score < min_score:   # skip weak matches
                continue
            row = self.df.iloc[i]
            results.append({
                "id": row["id"],
                "title": row["title"],
                "abstract": row["abstract"],
                "date": row["date"],
                "score": float(score),
            })
        return results


if __name__ == "__main__":
    r = Retriever()
    for hit in r.search("best pizza recepi?"):
        print(f"{hit['score']:.3f} | {hit['id']} | {hit['title']}")