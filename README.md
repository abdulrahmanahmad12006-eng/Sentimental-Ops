# Sentimental-Ops 🚀

An end-to-end MLOps pipeline for Sentiment Analysis with automated monitoring and drift detection.

## 🛠 Tech Stack
- **Model**: DistilBERT (Transformers)
- **API**: FastAPI
- **Tracking**: MLflow
- **Monitoring**: Evidently AI
- **CI/CD**: GitHub Actions
- **Containerization**: Docker

## 📈 Project Goals
1. **Automate Training**: Track every experiment with MLflow.
2. **Robust Serving**: Serve predictions via a containerized FastAPI.
3. **Continuous Monitoring**: Detect when the model needs retraining using Data Drift detection.
