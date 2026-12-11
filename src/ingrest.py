# src/ingest.py
import os, json
import kagglehub
import pandas as pd

OUT_PATH = "data/arxiv_subset.csv"

def build_subset(max_rows=5000):
    path = kagglehub.dataset_download("Cornell-University/arxiv")
    print(os.listdir(path))  # check the exact file name

    file = os.path.join(path, "arxiv-metadata-oai-snapshot.json")

    rows = []
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if any(c in p["categories"] for c in ["cs.AI", "cs.LG", "cs.CL"]) \
               and p["update_date"] >= "2023-01-01":
                rows.append({
                    "id": p["id"],
                    "title": " ".join(p["title"].split()),
                    "abstract": " ".join(p["abstract"].split()),
                    "categories": p["categories"],
                    "authors": p["authors"],
                    "date": p["update_date"],
                })
            if len(rows) >= max_rows:
                break

    df = pd.DataFrame(rows).drop_duplicates("id")
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print("Saved:", df.shape)

if __name__ == "__main__":
    build_subset()