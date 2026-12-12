"""Core logic for the Loan Policy Assistant: find the right policy sections, then answer from them."""
import os
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_PATH = Path(__file__).parent / "data" / "loan_policy.md"
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MIN_SCORE = 0.12  # below this similarity the question is treated as "not in the policy"
NOT_FOUND = "I could not find this in the loan policy. Please contact customer care."

SYSTEM_PROMPT = (
    "You are a bank's loan policy assistant. Answer ONLY from the policy sections provided. "
    f"If the answer is not in them, reply exactly: {NOT_FOUND} "
    "Keep the answer under 80 words, write in plain English, and end with the section "
    "name(s) you used in square brackets. Do not give personal financial advice."
)


def load_sections(path=POLICY_PATH):
    """Split the policy markdown into sections that start with '## '."""
    text = Path(path).read_text(encoding="utf-8")
    sections = []
    for block in re.split(r"\n(?=## )", text):
        if block.startswith("## "):
            title, _, body = block.partition("\n")
            sections.append({"title": title[3:].strip(), "text": body.strip()})
    return sections


class PolicyIndex:
    def __init__(self, sections):
        self.sections = sections
        # The title is repeated so that a question like "processing fee" matches its section title strongly.
        docs = [f"{s['title']} {s['title']} {s['text']}" for s in sections]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(docs)

    def retrieve(self, question, k=3):
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [{**self.sections[i], "score": float(scores[i])} for i in order]


def _ask_llm(question, hits):
    import anthropic  # imported here so the app still runs without the package or a key

    context = "\n\n".join(f"[{h['title']}]\n{h['text']}" for h in hits)
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    message = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Policy sections:\n{context}\n\nQuestion: {question}"}],
    )
    return message.content[0].text.strip()


def answer(question, index, use_llm=True, k=3):
    """Return {'answer', 'sources', 'mode'}. Declines when no section is similar enough."""
    hits = index.retrieve(question, k=k)
    if hits[0]["score"] < MIN_SCORE:
        return {"answer": NOT_FOUND, "sources": [], "mode": "declined"}

    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        try:
            return {"answer": _ask_llm(question, hits), "sources": hits, "mode": "llm"}
        except Exception as error:  # network problem, bad key, wrong model name
            note = f" (LLM unavailable: {type(error).__name__}; showing the policy text instead)"
            return {"answer": hits[0]['text'] + note, "sources": hits, "mode": "retrieval"}

    return {"answer": hits[0]['text'], "sources": hits, "mode": "retrieval"}
