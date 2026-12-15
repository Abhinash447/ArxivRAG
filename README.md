# ArxivRAG

A retrieval-augmented chatbot that answers questions about AI research papers, using only a local set of arXiv abstracts, and cites the papers it used.

**Live demo:** https://arxivrag.streamlit.app/

![ArxivRAG screenshot](docs/screenshot.png)

## What it does

- Answers questions about 5,000 arXiv papers in cs.AI, cs.LG and cs.CL (last updated in 2023 or later).
- Answers **only from the retrieved papers**. If the dataset does not contain the answer, it says so instead of guessing.
- Cites sources as clickable arXiv links and shows each source paper with its similarity score and abstract.
- Lets you tune the number of papers retrieved and the minimum similarity from the sidebar.

## How it works

```mermaid
flowchart LR
    A[User question] --> B[Sentence Transformers<br/>all-MiniLM-L6-v2]
    B --> C[FAISS index<br/>cosine similarity]
    C --> D{Top-k above<br/>min similarity?}
    D -- No --> F[Not found in dataset]
    D -- Yes --> E[Prompt: question + retrieved abstracts]
    E --> G[gpt-oss-120b via Groq<br/>temperature 0]
    G --> H[Cited answer + sources]
    F --> I[Streamlit UI]
    H --> I
```

Two layers keep answers grounded:

1. **Similarity threshold.** If no paper scores above the minimum similarity, the LLM is never called and the app replies that the information is not in the dataset.
2. **Grounding prompt.** The model is told to use only the supplied papers, to cite by arXiv id, and to reply with a fixed refusal sentence when the context does not answer the question. Temperature is 0 for stable output.

## Tech stack

| Part | Choice |
|---|---|
| Data | arXiv metadata snapshot (Kaggle, Cornell University), filtered subset |
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers), normalized vectors |
| Vector search | FAISS `IndexFlatIP` (exact search, stored in a local file) |
| LLM | `openai/gpt-oss-120b` through the Groq API (set with `GROQ_MODEL` in `.env`) |
| UI | Streamlit |
| Language | Python 3.10 or 3.11 |

## Project structure

```
ArxivRAG/
├── app.py                  Streamlit UI
├── eval.py                 Evaluation script
├── requirements.txt
├── .env                    GROQ_API_KEY (not committed)
├── .streamlit/config.toml  UI theme
├── data/
│   ├── arxiv_subset.csv    Papers used by the chatbot
│   ├── faiss.index         Vector index (row i = row i of the CSV)
│   └── eval_set.csv        Generated evaluation questions
├── results/                Evaluation output
└── src/
    ├── ingest.py           Download and filter the dataset
    ├── index.py            Build embeddings and the FAISS index
    ├── retrieve.py         Top-k semantic search
    ├── generate.py         Grounding prompt and Groq call
    └── make_evalset.py     Generate evaluation questions
```

## Setup

```bash
git clone https://github.com/Abhinash447/ArxivRAG
cd ArxivRAG

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

Create a `.env` file in the project root with a free key from [console.groq.com](https://console.groq.com):

```
GROQ_API_KEY=your_key_here
```

### Build the data and index (first time only)

The repo includes `data/arxiv_subset.csv` and `data/faiss.index`, so you can skip this step and run the app directly. To rebuild from scratch (needs a Kaggle account and API token):

```bash
python src/ingest.py        # downloads arXiv data, saves a 5,000-paper subset
python -m src.index         # embeds the papers and builds the FAISS index
```

### Run the app

```bash
streamlit run app.py
```

## Evaluation

Run:

```bash
python -m src.make_evalset   # generate questions (review data/eval_set.csv afterwards)
python eval.py --e2e
```

**Method.** 40 papers were sampled at random (seed 42), and an LLM wrote one question for each that the paper answers. A retrieval counts as a hit if that source paper appears in the top-k results. 15 out-of-scope questions (cooking, sports, general knowledge) test whether the app refuses correctly. All 40 retrieval questions are LLM-generated and are long and detailed, so they are easier than typical user queries (see Limitations). _If you add hand-written short questions, report them as a separate row or table and say how many there are._

**Retrieval** (N = 40 questions)

| Metric | Score |
|---|---|
| hit@1 | 95.0% |
| hit@3 | 100.0% |
| hit@5 | 100.0% |
| MRR | 0.975 |

**Similarity threshold** (from `eval.py`, in-scope vs out-of-scope top-1 scores)

| Threshold | In-scope kept | Out-of-scope rejected |
|---|---|---|
| 0.15 | 100.0% | 0.0% |
| 0.20 | 100.0% | 20.0% |
| 0.25 | 100.0% | 53.3% |
| 0.30 | 100.0% | 80.0% |
| **0.35** | **100.0%** | **93.3%** |
| 0.40 | 100.0% | 93.3% |
| 0.45 | 97.5% | 100.0% |
| 0.50 | 97.5% | 100.0% |

The sweep's best balance is 0.45, but the in-scope questions are long and detailed (median top-1 score 0.73, against 0.24 for out-of-scope questions), so shorter real queries will score lower. The default is 0.35, which keeps every in-scope question and rejects 93.3% of out-of-scope ones; the grounding prompt handles the rest.

**End-to-end grounding** (k = 5, threshold = 0.25; 15 in-scope and 15 out-of-scope questions)

| Check | Result |
|---|---|
| In-scope questions answered | 100.0% (15/15) |
| Answer cites the source paper | 86.7% (13/15) |
| Citations to papers that were never retrieved | 0 |
| Out-of-scope questions refused | 100.0% (15/15) |

This run used a threshold of 0.25, more permissive than the app default of 0.35, so about half of the off-topic questions (7 of 15) passed the similarity filter and had to be refused by the model itself.

**What I learned.** Retrieval was near-perfect on the generated questions (hit@3 of 100%), but those questions are long and detailed, so I expect lower scores on short queries. The threshold sweep showed that a cutoff of 0.35 keeps every in-scope question while rejecting 93% of off-topic ones. In the end-to-end test, the model refused all 15 off-topic questions, including the 7 that passed the similarity filter, so the grounding prompt is a real second layer of protection and not just a backup.

## Design decisions

- **FAISS over a vector database.** With 5,000 documents, exact search is instant and needs no server. ChromaDB would add metadata filtering and incremental updates, which this project does not need yet.
- **Title + abstract as the document.** Short enough to embed well, and rich enough to answer topic questions. No chunking is needed because each abstract is one unit.
- **Threshold chosen from data.** The default minimum similarity comes from the evaluation sweep, not a guess.
- **Cited ids are checked.** The evaluation counts citations that point to papers the model was never given.

## Limitations

- Covers only a 5,000-paper subset, not all of arXiv. The subset is the first 5,000 matches in the Kaggle file, filtered by each paper's last-update date (2023 or later), so it is not a random sample and it includes older papers that were revised recently.
- Uses abstracts only, so details that appear only in a paper's full text cannot be answered.
- Each question is answered independently. Follow-ups such as "what about its limitations?" have no memory of earlier turns.
- Questions are matched by meaning only. Rare names or exact terms (a specific model or author) can be missed because there is no keyword search.
- The evaluation questions were generated by an LLM from the abstracts. They are long, specific and close to the abstract's wording, so retrieval scores on them are likely higher than on short questions typed by real users.
- The end-to-end checks measure refusals and citation validity, not whether each answer is factually correct. The out-of-scope set is small (15) and mostly clearly off-topic, so it does not test AI-related questions that the dataset simply does not cover.
- Answers depend on the Groq model and can still contain mistakes. Check the cited papers for anything important.

## Future work

- Hybrid search (BM25 + vectors) and a cross-encoder reranker.
- Conversation memory for follow-up questions.
- Metadata filters (date, category) with ChromaDB.
- A larger, random sample of papers, and an evaluation set of short, hand-written questions to measure retrieval on realistic queries.

## Deployment

Deployed on Streamlit Community Cloud. Add `GROQ_API_KEY` and `GROQ_MODEL = "openai/gpt-oss-120b"` under **Settings > Secrets**. Without `GROQ_MODEL`, the app falls back to the default model in `src/generate.py`, which is not the one the evaluation used. `data/arxiv_subset.csv` and `data/faiss.index` are committed to the repo so the app starts without rebuilding anything.

## License

MIT. Paper metadata comes from the arXiv dataset on Kaggle and remains subject to arXiv's terms.
