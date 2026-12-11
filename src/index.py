# src/index.py
import os
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/arxiv_subset.csv"
INDEX_PATH = "data/faiss.index"
MODEL_NAME = "all-MiniLM-L6-v2"

def load_docs():
    df = pd.read_csv(DATA_PATH, dtype={"id": str})
    df = df.dropna(subset=["title", "abstract"]).drop_duplicates("id").reset_index(drop=True)
    df["text"] = df["title"] + ". " + df["abstract"]
    return df

def build_index():
    df = load_docs()
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        df["text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # needed so inner product = cosine similarity
    )
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product on normalized vectors
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    print(f"Indexed {index.ntotal} papers -> {INDEX_PATH}")

if __name__ == "__main__":
    build_index()