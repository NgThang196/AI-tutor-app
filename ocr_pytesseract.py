import os
import re
from pdf2image import convert_from_path
import pytesseract

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data/pdf")
TXT_DIR = os.path.join(BASE_DIR, "data/kb")


def preprocess_text(text: str) -> str:
    """Tiền xử lý văn bản OCR"""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?i)mục lục.*", "", text)
    text = re.sub(r"trang\s*\d+", "", text)
    text = re.sub(r"^[A-ZÂĂĐÊÔƠƯ]{2,}(?:\s+[A-ZÂĂĐÊÔƠƯ]{2,})*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\.\s+", ".\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_to_text(pdf_file: str, lang="vie", preprocess=True):
    """OCR 1 file PDF sang text"""
    pdf_path = os.path.join(PDF_DIR, pdf_file)
    clean_txt_path = os.path.join(TXT_DIR, pdf_file.replace(".pdf", ".txt"))

    print(f"[INFO] Đang OCR file: {pdf_path}")
    pages = convert_from_path(pdf_path)

    text = ""
    for i, page in enumerate(pages):
        page_text = pytesseract.image_to_string(page, lang=lang)
        text += page_text + "\n\n"
        print(f"[INFO] Đã OCR xong trang {i+1}/{len(pages)}")

    # Nếu bật preprocess
    if preprocess:
        text = preprocess_text(text)

    # Lưu file clean OCR
    with open(clean_txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[INFO] Đã lưu bản OCR sạch: {clean_txt_path}")

    return text


def process_all_pdfs(lang="vie", preprocess=True):
    """OCR toàn bộ PDF trong thư mục PDF_DIR"""
    if not os.path.exists(TXT_DIR):
        os.makedirs(TXT_DIR)

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("[WARN] Không tìm thấy file PDF nào trong:", PDF_DIR)
        return

    for pdf_file in pdf_files:
        try:
            pdf_to_text(pdf_file, lang=lang, preprocess=preprocess)
        except Exception as e:
            print(f"[ERROR] Lỗi khi OCR {pdf_file}: {e}")


if __name__ == "__main__":
    process_all_pdfs(lang="vie", preprocess=True)
