import os
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


# ---- Khởi tạo embeddings ----
embeddings = HuggingFaceEmbeddings(
    model_name="keepitreal/vietnamese-sbert", 
    model_kwargs={"device": "mps"}  # nếu chạy Mac M1
)


def chunk_text_semantic(text: str, percentile_threshold: int = 95):
    """
    Chia text thành các đoạn theo Semantic Chunking.
    percentile_threshold càng cao thì chunk càng dài (mặc định 95).
    """
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=percentile_threshold
    )
    return splitter.split_text(text)


def chunk_text_recursive(text: str, chunk_size: int = 700, chunk_overlap: int = 50):
    """
    Chia text thành các đoạn bằng RecursiveCharacterTextSplitter (theo ký tự).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)


def chunk_text_from_file(file_path: str, method: str = "semantic"):
    """
    Đọc text từ file và chunk theo phương pháp chọn.
    method = "semantic" | "recursive"
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    if method == "semantic":
        return chunk_text_semantic(text)
    else:
        return chunk_text_recursive(text)


# ---- Test ----
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    sample_file = os.path.join(BASE_DIR, "data/kb/NguVan9Tap1.txt")

    print("[INFO] Đang chunk file:", sample_file)

    chunks = chunk_text_from_file(sample_file, method="semantic")
    for i, c in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} ---\n{c[:300]}...")  # in 300 ký tự đầu
