import os
import torch
from transformers import AutoTokenizer, AutoModel
from chunking_manager import chunk_text_from_file

# ---- Load model ----
MODEL_NAME = "vinai/phobert-large"  # hoặc "vinai/phobert-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# Xác định thiết bị (ưu tiên MPS nếu có, rồi đến CUDA, cuối cùng CPU)
DEVICE = "mps" if torch.backends.mps.is_available() else (
    "cuda" if torch.cuda.is_available() else "cpu"
)
model.to(DEVICE)
print(f"[INFO] Đang chạy embedding trên: {DEVICE.upper()}")

def embed_text(text: str, device: str = DEVICE):
    """
    Nhận 1 đoạn text và trả về embedding vector (list[float]).
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)  # (1, hidden_size)
    return embeddings.squeeze(0).cpu().numpy().tolist()

def embed_chunks_from_file(file_path: str, device: str = DEVICE):
    """
    Chunk văn bản từ file và nhúng từng chunk thành vector.
    Trả về: list[dict] gồm { "chunk": str, "vector": list[float] }
    """
    chunks = chunk_text_from_file(file_path, method="semantic")
    results = []

    for i, chunk in enumerate(chunks, 1):
        vector = embed_text(chunk, device=device)
        results.append({
            "id": f"{os.path.basename(file_path)}_chunk{i}",
            "chunk": chunk,
            "vector": vector
        })

    return results

# ---- Test ----
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    sample_file = os.path.join(BASE_DIR, "data/kb/NguVan9Tap1.txt")

    print("[INFO] Đang embed file:", sample_file)
    embedded_chunks = embed_chunks_from_file(sample_file, method="semantic", device=DEVICE)

    print(f"[INFO] Tổng số chunks: {len(embedded_chunks)}")
    print("Ví dụ 1 embedding vector (rút gọn):")
    print(embedded_chunks[0]["vector"][:10])  # in 10 giá trị đầu tiên
