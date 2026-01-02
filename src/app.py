from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import os

app = FastAPI(title="Sentimental-Ops Neural API", description="State-of-the-art sentiment analysis")

class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float

# Load neural model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "neural")

print(f"Loading neural model from: {MODEL_PATH}")

if os.path.exists(MODEL_PATH):
    classifier = pipeline("sentiment-analysis", model=MODEL_PATH, tokenizer=MODEL_PATH)
    print("Neural model loaded successfully!")
else:
    classifier = None
    print("Warning: Neural model not found! Training might be required.")

@app.get("/")
def read_root():
    return {"status": "Service is running", "neural_model_loaded": classifier is not None}

@app.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Neural model not loaded")
    
    result = classifier(request.text)[0]
    
    return SentimentResponse(
        text=request.text,
        sentiment=result['label'],
        confidence=float(result['score'])
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
