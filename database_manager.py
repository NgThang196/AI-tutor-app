import chromadb
import numpy as np

# ---- Persistent Client ----
chroma_client = chromadb.PersistentClient(
    path="/Users/nguyenvanthang/Documents/ai_tutor_app/data/vector_db"
)

# ---- Collection ----
collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}  # dùng cosine similarity cho chuẩn
)

def add_document(doc_id: str, content: str, vector: list[float]):
    """
    Thêm 1 document vào collection
    """
    collection.add(
        ids=[doc_id],
        documents=[content],
        embeddings=[vector]
    )

def add_documents(docs: list[dict]):
    """
    Thêm nhiều documents cùng lúc.
    docs = [
        {"id": "doc1", "content": "text1", "vector": [...]},
        {"id": "doc2", "content": "text2", "vector": [...]},
    ]
    """
    ids = [d["id"] for d in docs]
    texts = [d["content"] for d in docs]
    vectors = [d["vector"] for d in docs]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=vectors
    )

def search(query_vector, top_k=5):
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "embeddings", "distances", "metadatas"]
    )
    return results

# ---- Optional: tính cosine thủ công nếu cần kiểm tra ----
def cosine_similarity(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
