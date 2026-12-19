"""Rebuild the local cosine policy index."""

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.support import COLLECTION, corpus, embed, index_client, indexed_text


def main():
    """Rebuild the local cosine collection and record the metadata-filtered query check."""
    client = index_client()
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    docs = list(corpus())
    texts = [indexed_text(doc_id) for doc_id in docs]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    vectors = embed(texts)
    assert vectors.ndim == 2 and len(vectors) == len(docs)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
    assert all(splitter.split_text(text) == [text] for text in [*texts, *corpus().values()])
    collection.add(
        ids=docs,
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[{"category": doc_id.split("-")[1]} for doc_id in docs],
    )
    count, _, _, _, detail = index_evidence(collection)
    print(f"Indexed {count} policies; refund filter returned {detail}")


def index_evidence(collection):
    """Check the persisted corpus and return the measurements used in the report.

    Args:
        collection (Collection): Chroma collection populated by the index builder.
    """
    documents = collection.get(include=["embeddings"])
    vectors = np.asarray(documents["embeddings"])
    assert set(documents["ids"]) == set(corpus())
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
    refund = collection.query(
        query_embeddings=embed(["refund for missing items"]).tolist(),
        where={"category": "RF"},
        n_results=1,
    )
    detail = f"{refund['ids'][0][0]} at cosine similarity {1 - refund['distances'][0][0]:.4f}"
    return (
        collection.count(),
        vectors.shape[1],
        max(map(len, corpus().values())),
        max(len(indexed_text(doc_id)) for doc_id in corpus()),
        detail,
    )


if __name__ == "__main__":
    main()
