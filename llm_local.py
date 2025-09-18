import os
from llama_cpp import Llama

PROMPT_TEMPLATE = """
Bạn là trợ lý ôn tập môn Ngữ Văn lớp 9.
Hãy trả lời các câu hỏi **ngắn gọn, súc tích, đúng trọng tâm** để học sinh dễ ôn tập nhanh.
Chỉ sử dụng thông tin có trong **TÀI LIỆU** bên dưới, không thêm bình luận hay ví dụ dài dòng.
Trả lời **bằng tiếng Việt**, ưu tiên bullet points hoặc câu ngắn dễ nhớ.
Tuyệt đối không trả lời bằng tiếng Anh.

TÀI LIỆU:
{context}

CÂU HỎI / YÊU CẦU ÔN TẬP:
{question}

TRẢ LỜI:

"""




# --- Load model ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/mistral-7b-instruct-v0.2.Q4_K_M.gguf")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=8192,      # context window
    n_threads=8,     # số thread CPU
    n_gpu_layers=-1, # dùng Metal GPU (M1 Pro)
    verbose=False    # <-- tắt log ggml_metal_init
)


def build_context(docs: list, max_chars=8000) -> str:
    joined = ""
    for doc in docs:
        if len(joined) + len(doc) > max_chars:
            break
        joined += doc + "\n\n---\n\n"
    return joined


def generate_answer(question: str, retrieved_docs: list,
                    temperature: float = 0.5, max_tokens: int = 500) -> str:
    """
    Sinh câu trả lời từ LLM local dựa trên question và retrieved_docs.
    - temperature thấp để trả lời ổn định, sát trọng tâm
    - max_tokens vừa đủ tránh bị lan man
    """

    # 1. Build context rút gọn, tránh quá dài
    context = build_context(retrieved_docs, max_chars=4000)

    # 2. Thêm chỉ dẫn rõ ràng hơn cho model
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    #prompt += "\nTrả lời phải **ngắn gọn**, **chỉ nêu thông tin liên quan trực tiếp đến câu hỏi**, hoàn toàn bằng tiếng Việt."

    # 3. Gọi LLM
    output = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        repeat_penalty=1.0,  # tăng nhẹ để tránh lặp
        #stop=["\nCÂU HỎI:", "---"],  # dừng khi thấy prompt kế tiếp
    )

    # 4. Trả về text đã strip
    answer = output["choices"][0]["text"].strip()

    # 5. Loại bỏ các dòng trống đầu/cuối hoặc dấu câu dư thừa
    answer = answer.lstrip("\n").rstrip("\n. ")

    return answer



# if __name__ == "__main__":
#     example_docs = [
#         "Đoạn SGK 1: Ông Hai trong truyện Làng luôn nhớ về làng chợ Dầu...",
#         "Đoạn SGK 2: Khi nghe tin làng theo giặc, ông Hai đau khổ, xấu hổ...",
#         "Đoạn SGK 3: Ông Hai càng yêu làng, gắn tình yêu làng với lòng yêu nước..."
#     ]
#     q = "Truyện ngắn Làng đã xây dựng được một tình huống truyện làm bộc lộ sâu sắc tình yêu làng quê và lòng yêu nước ở nhân vật ông Hai. Đó là tình huống nào?"
#     ans = generate_answer(q, example_docs)
#     print("=== ANSWER ===")
#     print(ans)
