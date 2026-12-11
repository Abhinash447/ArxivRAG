# src/generate.py
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
NOT_FOUND = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = f"""You are ArxivRAG, an assistant that answers questions about research papers.

Rules:
- Answer using ONLY the context papers provided by the user message.
- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
- Do not use outside knowledge. Do not invent facts, authors, or results.
- Cite the papers you used by arXiv id in square brackets, e.g. [2301.12345].
- Keep the answer concise."""


def build_context(hits):
    blocks = []
    for h in hits:
        blocks.append(f"[{h['id']}] {h['title']}\n{h['abstract']}")
    return "\n\n".join(blocks)


def answer(question, hits):
    # No relevant papers found, so skip the LLM entirely
    if not hits:
        return NOT_FOUND

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    user_msg = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,      # deterministic, less likely to drift from the context
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


if __name__ == "__main__":
    from src.retrieve import Retriever

    r = Retriever()
    for q in ["How do transformers handle long context?", "Best pizza recipe?"]:
        hits = r.search(q, k=5)
        print(f"\nQ: {q}\nA: {answer(q, hits)}")