import mlflow
import mlflow.transformers
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd
import os
import torch

# Dummy data for the transformer
data = {
    "text": [
        "I love this product!", "Great quality", "Excellent service",
        "Terrible experience", "Not happy with the results", "Worst purchase ever",
        "It's okay, nothing special", "Average performance", "Could be better"
    ],
    "label": ["POSITIVE", "POSITIVE", "POSITIVE", "NEGATIVE", "NEGATIVE", "NEGATIVE", "NEGATIVE", "NEGATIVE", "NEGATIVE"]
}
df = pd.DataFrame(data)

def train_neural_model():
    mlflow.set_experiment("Sentiment_Analysis_Neural")
    
    with mlflow.start_run():
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        
        # In a real scenario, we would fine-tune. Here we load and 'log' as a production step.
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)
        
        # Log parameters
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("framework", "transformers")
        
        # Test model on dummy data
        results = sentiment_pipeline(df['text'].tolist())
        correct = 0
        for i, res in enumerate(results):
            if res['label'] == df['label'][i]:
                correct += 1
        
        accuracy = correct / len(df)
        mlflow.log_metric("accuracy", accuracy)
        
        # Save model locally for the API
        if not os.path.exists("models/neural"):
            os.makedirs("models/neural")
        
        model.save_pretrained("models/neural")
        tokenizer.save_pretrained("models/neural")
        
        # Log to MLflow
        mlflow.transformers.log_model(
            transformers_model=sentiment_pipeline,
            artifact_path="sentiment_model"
        )
        
        print(f"Neural model logged with accuracy: {accuracy}")

if __name__ == "__main__":
    train_neural_model()
