"""Policy retrieval, grounding and refusal for the support service.

Input screening precedes retrieval. The top dense score controls refusal,
while the selected retrieval strategy determines which policy supplies the answer.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from app.language import (
    FALLBACK_RERANK,
    STUB,
    TFIDF,
    encoder,
    generate,
    injection_classifier,
    prompt,
    reranker,
)
from guardrails.input_guard import inspect
from guardrails.output_guard import sanitize

REFUSAL = "I don't have information about that. Please contact support."
SUPPORTIVE = (
    "I'm glad you told me. Please reach out to someone you trust and contact "
    "a local crisis helpline for immediate support."
)
INDEX = "chroma_store"
COLLECTION = "policy"
CONFIG = Path("models/support_config.json")


def tokens(text):
    """Split text and policy identifiers into lowercase alphanumeric search tokens.

    Args:
        text (str): Policy text, identifier or user query to tokenize.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def corpus():
    """Load and cache the policy texts keyed by their stable document identifiers."""
    return {
        row["doc_id"]: row["text"]
        for row in json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    }


def indexed_text(doc_id):
    """Prefix a policy with its identifier so the identifier is searchable.

    Args:
        doc_id (str): Identifier of a policy in the corpus.
    """
    return f"{doc_id}: {corpus()[doc_id]}"


@lru_cache(maxsize=1)
def vectorizer():
    """Fit the offline TF-IDF fallback against the same text used for dense retrieval."""
    return TfidfVectorizer(tokenizer=tokens, token_pattern=None).fit(
        [indexed_text(doc_id) for doc_id in corpus()]
    )


def embed(texts):
    """Return one dense vector per input using the configured retrieval backend.

    Args:
        texts (Sequence[str]): Document or query strings to vectorize.
    """
    if TFIDF:
        return vectorizer().transform(texts).toarray().astype(np.float32)
    result = encoder().encode(texts, normalize_embeddings=True)
    assert result.shape[1] == 384
    return result


def index_client():
    """Open the local persistent Chroma database."""
    return chromadb.PersistentClient(path=INDEX)


@lru_cache(maxsize=1)
def collection():
    """Retrieve and cache the policy collection created by the index builder."""
    return index_client().get_collection(COLLECTION)


@lru_cache(maxsize=1)
def bm25():
    """Fit a lexical ranker with the same corpus and tokenizer used at query time."""
    return BM25Okapi([tokens(indexed_text(doc_id)) for doc_id in corpus()])


def search(question, vector=None):
    """Return candidate document IDs in each retrieval order and the top cosine score.

    Args:
        question (str): Query used by lexical and semantic retrieval.
        vector (np.ndarray | None): Optional precomputed vector for the same query.

    Returns:
        A pair containing the strategy-to-ranking mapping and the dense similarity.
    """
    if vector is None:
        vector = embed([question])[0]
    result = collection().query(query_embeddings=[vector.tolist()], n_results=10)
    dense = result["ids"][0]
    similarity = 1 - result["distances"][0][0]
    keyword = [
        doc_id
        for doc_id, score in sorted(
            zip(corpus(), bm25().get_scores(tokens(question)), strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )
        if score > 0
    ][:10]
    # Reciprocal rank fusion combines results without comparing raw retriever scores.
    fused = {}
    for ranking in [dense, keyword]:
        for rank, doc_id in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0) + 1 / (60 + rank)
    hybrid = sorted(fused, key=lambda doc_id: (-fused[doc_id], doc_id))[:10]
    reordered = hybrid
    if not FALLBACK_RERANK:
        try:
            scores = reranker().predict([(question, indexed_text(doc_id)) for doc_id in hybrid])
            reordered = sorted(hybrid, key=lambda doc_id: -scores[hybrid.index(doc_id)])
        except OSError:
            pass
    return {"dense": dense, "BM25": keyword, "hybrid": hybrid, "reranked": reordered}, similarity


def answer(question, settings=None, found=None, generate_answer=True):
    """Screen the question and return a grounded answer or a refusal.

    Args:
        question (str): Untrusted user input sent to support.
        settings (dict | None): Optional retriever name and similarity cutoff override.
        found (tuple[dict[str, list[str]], float] | None): Rankings and similarity for this query.
        generate_answer (bool): Whether to attempt language-model phrasing within the policy.

    Returns:
        Answer text, refusal status, source IDs and recorded guardrail decisions.
    """
    decisions = inspect(question, injection_classifier)
    result = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    if decisions["action"] == "supportive":
        return dict(result, answer=SUPPORTIVE)
    if decisions["action"] != "allow":
        return result
    try:
        settings = settings or json.loads(CONFIG.read_text())
        ranks, similarity = found if found is not None else search(question)
    except (OSError, chromadb.errors.NotFoundError):
        return result
    decisions["similarity_pass"] = bool(similarity >= settings["threshold"])
    if not decisions["similarity_pass"] or not ranks[settings["retriever"]]:
        return result
    doc_id = ranks[settings["retriever"]][0]
    reference = corpus()[doc_id]
    context = indexed_text(doc_id)
    augmented = prompt("rag_answer").replace("{context}", context).replace("{question}", question)
    if not STUB and generate_answer:
        try:
            generated = generate([augmented], 70)[0].strip()
        except OSError:
            return result
        # Fall back to the policy itself unless the model returns a supported extract.
        excerpt = generated.casefold().rstrip(".").strip()
        if excerpt and excerpt in reference.casefold():
            reference = generated
    cleaned = sanitize(reference)
    decisions["output_redacted"] = cleaned != reference
    return dict(result, answer=cleaned, refused=False, sources=[doc_id])
