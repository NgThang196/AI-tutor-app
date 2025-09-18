from fastapi import FastAPI

#Khởi tạo
app = FastAPI()

#link đến
@app.get("/")
def root():
    return {"message": "Hello, AI Tutor App!"}

print("ok")