import chromadb

from policy_qa.ingest import PolicyChunk


class PolicyRetriever:
    def __init__(self, chunks: list[PolicyChunk]) -> None:
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(
            name="company_policies",
            configuration={"hnsw": {"space": "cosine"}},
        )

        if chunks:
            self.collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.embedding_text for c in chunks],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "doc_title": c.doc_title,
                        "section": c.section,
                        "section_title": c.section_title,
                        "raw_text": c.raw_text,
                    }
                    for c in chunks
                ],
            )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
        )

        hits: list[dict] = []
        ids = results["ids"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for chunk_id, distance, meta in zip(ids, distances, metadatas):
            similarity = round(1.0 - distance, 4)
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "similarity": similarity,
                    "doc_id": meta["doc_id"],
                    "doc_title": meta["doc_title"],
                    "section": meta["section"],
                    "section_title": meta["section_title"],
                    "raw_text": meta["raw_text"],
                }
            )

        return hits