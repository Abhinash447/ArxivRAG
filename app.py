# app.py
import html
import re

import streamlit as st

from src.generate import NOT_FOUND, answer
from src.retrieve import Retriever

st.set_page_config(page_title="ArxivRAG", page_icon="📚", layout="centered")

# ---------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&display=swap');

:root {
  --paper: #F5F6F8;
  --surface: #FFFFFF;
  --ink: #14213D;
  --muted: #5B6577;
  --line: #E1E4EA;
  --accent: #2F3FD0;
  --accent-soft: #E9ECFB;
}

.stApp, .stApp p, .stApp label, .stApp button, .stApp textarea, .stApp input {
  font-family: 'Hanken Grotesk', system-ui, sans-serif;
}

/* hide default chrome */
#MainMenu, footer { visibility: hidden; }
.stAppDeployButton { display: none; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { max-width: 760px; padding-top: 2.5rem; padding-bottom: 6rem; }

/* ---- brand / hero ---- */
.brand { margin: 1.5rem 0 1.75rem; }
.brand-name {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600; font-size: 3.4rem; line-height: 1.05;
  letter-spacing: -0.02em; color: var(--ink);
}
.brand-tag {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.3rem; line-height: 1.4; color: var(--muted);
  margin-top: 0.6rem; max-width: 34rem;
}
.brand.compact { margin: 0 0 1rem; }
.brand.compact .brand-name { font-size: 1.9rem; }
.brand.compact .brand-tag { display: none; }
.hint { color: var(--muted); font-size: 0.9rem; margin: 0 0 0.6rem; }

/* ---- example question buttons ---- */
.stButton > button {
  width: 100%; text-align: left; justify-content: flex-start;
  background: var(--surface); color: var(--ink);
  border: 1px solid var(--line); border-radius: 10px;
  padding: 0.8rem 1rem; min-height: 4.2rem; line-height: 1.35;
  transition: border-color .15s, background .15s;
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); background: var(--surface); }
.stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
[data-testid="stSidebar"] .stButton > button { min-height: 0; padding: 0.5rem 0.9rem; }

/* ---- chat messages ---- */
[data-testid="stChatMessage"] { background: transparent; padding: 0.6rem 0; }
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] { display: none; }

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.45rem; font-weight: 600; line-height: 1.3; color: var(--ink);
  border-left: 3px solid var(--accent); padding-left: 0.9rem;
}

.answer p, .answer li {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.18rem; line-height: 1.7; color: var(--ink);
}
a.cite {
  font-family: 'Hanken Grotesk', sans-serif; font-size: 0.78rem; font-weight: 500;
  color: var(--accent); background: var(--accent-soft);
  border-radius: 6px; padding: 1px 7px; margin: 0 1px;
  text-decoration: none; white-space: nowrap;
}
a.cite:hover { background: var(--accent); color: #fff; }

/* ---- not found / error ---- */
.notice {
  border-left: 3px solid #C98A1B; background: #FFF6E5; color: #5C3D00;
  border-radius: 0 8px 8px 0; padding: 0.8rem 1rem; line-height: 1.5;
}
.notice b { display: block; margin-bottom: 2px; }

/* ---- source cards ---- */
.src {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 10px; padding: 0.9rem 1.05rem; margin: 0.6rem 0;
}
.src a.title {
  font-family: 'Newsreader', Georgia, serif; font-size: 1.1rem; font-weight: 600;
  color: var(--ink); text-decoration: none; line-height: 1.3;
}
.src a.title:hover { color: var(--accent); text-decoration: underline; }
.src-meta { display: flex; gap: 1rem; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); margin-top: 0.3rem; }
.score-row { display: flex; align-items: center; gap: 0.7rem; margin-top: 0.7rem; }
.score-label { font-size: 0.78rem; color: var(--muted); }
.bar { flex: 1; height: 4px; background: #E6E9F0; border-radius: 2px; }
.bar span { display: block; height: 100%; background: var(--accent); border-radius: 2px; }
.score-val { font-size: 0.82rem; font-weight: 600; color: var(--ink); min-width: 2.3rem; text-align: right; }
.src details { margin-top: 0.7rem; }
.src summary { cursor: pointer; color: var(--accent); font-size: 0.85rem; }
.src details div { font-size: 0.9rem; line-height: 1.55; color: var(--ink); margin-top: 0.5rem; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.side-title { font-family: 'Newsreader', Georgia, serif; font-size: 1.35rem; font-weight: 600; color: var(--ink); margin-bottom: 0.4rem; }

/* ---- chat input ---- */
[data-testid="stChatInput"] { border-radius: 14px; border: 1px solid var(--line); }
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = [
    "How do transformers handle long context?",
    "What methods reduce hallucination in language models?",
    "Which papers discuss retrieval-augmented generation?",
    "How is reinforcement learning used to align LLMs?",
]

ID = r"\d{4}\.\d{4,5}(?:v\d+)?"
CITE_GROUP = re.compile(rf"\[\s*{ID}(?:\s*[,;]\s*{ID})*\s*\]")


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading model and index...")
def get_retriever():
    return Retriever()


def linkify(text):
    """Turn [2301.12345] or [2301.12345, 2302.00001] into clickable arXiv chips."""

    def repl(m):
        ids = re.findall(ID, m.group(0))
        return " ".join(
            f'<a class="cite" href="https://arxiv.org/abs/{i}" target="_blank">{i}</a>'
            for i in ids
        )

    return CITE_GROUP.sub(repl, text)


def render_answer(text):
    if text == NOT_FOUND:
        st.markdown(
            '<div class="notice"><b>Not in this dataset</b>'
            f"{html.escape(NOT_FOUND)} Try rephrasing, or lower the minimum match in the sidebar."
            "</div>",
            unsafe_allow_html=True,
        )
    elif text.startswith("Something went wrong"):
        st.markdown(
            f'<div class="notice"><b>Could not get an answer</b>{html.escape(text)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="answer">\n\n{linkify(text)}\n\n</div>', unsafe_allow_html=True)


def source_card(h):
    pct = int(max(0.0, min(h["score"], 1.0)) * 100)
    return (
        '<div class="src">'
        f'<a class="title" href="https://arxiv.org/abs/{h["id"]}" target="_blank">{html.escape(h["title"])}</a>'
        f'<div class="src-meta"><span>arXiv {html.escape(str(h["id"]))}</span><span>{html.escape(str(h["date"]))}</span></div>'
        f'<div class="score-row"><span class="score-label">Match</span>'
        f'<div class="bar"><span style="width:{pct}%"></span></div>'
        f'<span class="score-val">{h["score"]:.2f}</span></div>'
        f'<details><summary>Read abstract</summary><div>{html.escape(h["abstract"])}</div></details>'
        "</div>"
    )


def show_sources(hits):
    if not hits:
        return
    with st.expander(f"{len(hits)} source papers"):
        st.markdown("".join(source_card(h) for h in hits), unsafe_allow_html=True)


# ---------------------------------------------------------------- state
retriever = get_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-title">Search settings</div>', unsafe_allow_html=True)
    k = st.slider(
        "Papers to retrieve", 1, 10, 5,
        help="More papers give the model more context, but can add noise.",
    )
    min_score = st.slider(
        "Minimum match", 0.0, 0.8, 0.25, 0.05,
        help="Papers scoring below this are ignored. Raise it to reject off-topic questions.",
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    n_papers = len(retriever.df)
    st.markdown(f"**{n_papers:,} papers** indexed")
    st.caption(
        f"arXiv cs.AI, cs.LG and cs.CL, {retriever.df['date'].min()} to {retriever.df['date'].max()}. "
        "Answers use only these abstracts."
    )

# ---------------------------------------------------------------- main
question = st.chat_input("Ask about a research topic...")
if not question:
    question = st.session_state.pop("pending", None)

has_chat = bool(st.session_state.messages) or bool(question)

if has_chat:
    st.markdown(
        '<div class="brand compact"><div class="brand-name">ArxivRAG</div></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="brand"><div class="brand-name">ArxivRAG</div>'
        '<div class="brand-tag">Ask about AI research. Every answer cites the papers it came from.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="hint">Try one of these</p>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex{i}"):
            st.session_state.pending = q
            st.rerun()

# replay history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_answer(m["content"])
            show_sources(m.get("hits", []))

# new question
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers..."):
            hits = retriever.search(question, k=k, min_score=min_score)
            try:
                reply = answer(question, hits)
            except Exception as e:
                reply = f"Something went wrong calling the LLM: {e}"
                hits = []
        render_answer(reply)
        show_sources(hits)

    st.session_state.messages.append({"role": "assistant", "content": reply, "hits": hits})