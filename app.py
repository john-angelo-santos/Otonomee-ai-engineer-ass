"""
Lumen Audio — grounded Q&A over a knowledge base.

Retrieval-augmented generation (RAG) pipeline:
  1. Chunk the policy docs in data/ by paragraph and embed at startup.
  2. On each /ask request, embed the question and find the closest chunk
     via cosine similarity.
  3. If the best match exceeds the relevance threshold, answer using only
     that context and cite the source file.
  4. If nothing is relevant enough, decline gracefully with an empty sources list.
"""

import os
import glob
import numpy as np
from dotenv import load_dotenv
from flask import Flask, request, jsonify

load_dotenv()

import llm  # embed() and complete() — see llm.py

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.35"))

SYSTEM_PROMPT = (
    "You are a customer support assistant for Lumen Audio. "
    "Answer the customer's question using ONLY the information in the context below. "
    "If the context does not contain enough information to answer, reply with exactly: "
    '"I\'m sorry, I don\'t have information about that in our knowledge base." '
    "Do not use outside knowledge. Be concise and direct."
)


def load_documents():
    """Load every markdown article in data/ as (source_name, text)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.md"))):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read().strip()))
    return docs


def chunk_documents(docs):
    """Split each document into paragraph-level chunks, stripping headings."""
    chunks = []
    for source, text in docs:
        for block in text.split("\n\n"):
            lines = [l for l in block.splitlines() if not l.startswith("#")]
            clean = "\n".join(lines).strip()
            if clean:
                chunks.append((source, clean))
    return chunks


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


# Build the in-memory index once at startup
DOCUMENTS = load_documents()
CHUNKS = chunk_documents(DOCUMENTS)
_chunk_texts = [text for _, text in CHUNKS]
CHUNK_VECTORS = llm.embed(_chunk_texts)


@app.route("/health")
def health():
    return jsonify({"ok": True, "documents_loaded": len(DOCUMENTS)})


@app.route("/ask", methods=["POST"])
def ask():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": 'send JSON like {"question": "..."}'}), 400

    # Retrieve the closest chunk by cosine similarity
    q_vec = llm.embed([question])[0]
    scores = [cosine_similarity(q_vec, cv) for cv in CHUNK_VECTORS]
    best_idx = int(np.argmax(scores))
    best_score = scores[best_idx]

    if best_score < SIMILARITY_THRESHOLD:
        return jsonify({
            "answer": "I'm sorry, I don't have information about that in our knowledge base.",
            "sources": [],
        })

    source, context = CHUNKS[best_idx]
    user_msg = f"Context:\n{context}\n\nCustomer question: {question}"
    answer = llm.complete(SYSTEM_PROMPT, user_msg)

    # Secondary guardrail: if the model still said it can't answer, honour that
    if "don't have information" in answer:
        return jsonify({"answer": answer, "sources": []})

    return jsonify({"answer": answer, "sources": [source]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
