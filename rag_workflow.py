import os
from embedding_model import embed_chunks_from_file, embed_text
from database_manager import add_documents, search, cosine_similarity
from llm_local import generate_answer   # <- import LLM local

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
KB_DIR = os.path.join(BASE_DIR, "data/kb")


def build_kb(kb_dir: str, force=False):
    """
    Embed toàn bộ file .txt trong thư mục kb_dir và lưu vào ChromaDB
    """
    txt_files = [f for f in os.listdir(kb_dir) if f.endswith(".txt")]
    if not txt_files:
        print(f"[WARN] Không tìm thấy file .txt nào trong {kb_dir}")
        return

    for file_name in txt_files:
        file_path = os.path.join(kb_dir, file_name)
        embedded_chunks = embed_chunks_from_file(file_path)  # list chứa id, chunk, vector

        add_documents([
            {"id": item["id"], "content": item["chunk"], "vector": item["vector"]}
            for item in embedded_chunks
        ])
        print(f"[INFO] Đã build xong Knowledge Base từ {file_path}")


def rag_query(question: str, top_k=3, score_threshold=0.65):
    """
    Truy vấn KB: trả về các chunk liên quan và câu trả lời từ LLM local.
    """
    q_emb = embed_text(question)
    results = search(q_emb, top_k=top_k)

    docs = results["documents"][0]
    ids = results["ids"][0]
    embeddings = results["embeddings"][0]

    scored = []
    for i, doc in enumerate(docs):
        sim = cosine_similarity(q_emb, embeddings[i])
        scored.append({"id": ids[i], "doc": doc, "score": sim})


    # ⚡ Lọc theo threshold
    filtered = [item for item in scored if item["score"] >= score_threshold]

    # Nếu tất cả dưới ngưỡng thì fallback lấy 1 chunk tốt nhất
    if not filtered and scored:
        filtered = [max(scored, key=lambda x: x["score"])]

    retrieved_docs = [item["doc"] for item in filtered]

    answer = generate_answer(question, retrieved_docs)

    return {"answer": answer, "chunks": filtered}



if __name__ == "__main__":
    #Build KB từ toàn bộ thư mục data/kb
    build_kb(KB_DIR, force=True)

    # Query thử
    question = "Những biểu hiện, lối sống bình dị của Hồ Chí Minh ?"
    result = rag_query(question, top_k=1)

    print("=== ANSWER ===")
    print(result["answer"])

    print("\n=== RETRIEVED CHUNKS ===")
    for i, item in enumerate(result["chunks"], 1):
        print(f"\n--- Chunk {i} (score={item['score']:.3f}) ---\n{item['doc']}")
