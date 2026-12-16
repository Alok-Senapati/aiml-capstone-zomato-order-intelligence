"""Rebuild the local cosine policy index."""

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.support import COLLECTION, corpus, embed, index_client, indexed_text
from src.reporting import write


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
    refund = collection.query(
        query_embeddings=embed(["refund for missing items"]).tolist(),
        where={"category": "RF"},
        n_results=1,
    )
    detail = f"{refund['ids'][0][0]} at cosine similarity {1 - refund['distances'][0][0]:.4f}"
    write(
        "reports/partD_index.md",
        "## Policy index",
        f"{collection.count()} documents, {vectors.shape[1]} dimensions and unit norms within 1e-6. "
        f"The longest original policy is {max(map(len, corpus().values()))} characters and the "
        f"longest indexed policy is {max(map(len, texts))}. The recursive 300-character splitter "
        "left each self-contained policy intact, preserving its conditions alongside its outcome.",
        f"The refund-only metadata query returned {detail}.",
    )
    print(f"Indexed {collection.count()} policies; refund filter returned {detail}")


if __name__ == "__main__":
    main()
