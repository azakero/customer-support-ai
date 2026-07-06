from fastapi import FastAPI

app = FastAPI(
    title="Customer Support AI API",
    version="0.1.0"
)

@app.get("/")
def root():
    return {"message": "Customer Support AI API is running"}