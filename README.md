📘 SuperKart MLOps Pipeline – End‑to‑End Machine Learning & Deployment
This repository contains the complete MLOps pipeline for the SuperKart Sales Prediction Project, covering:

✔ Data Versioning on Hugging Face Dataset Hub
✔ Data Cleaning & Preprocessing
✔ Model Training (XGBoost)
✔ Hyperparameter Tuning
✔ Artifact Management (Model + Preprocessor)
✔ Model Hosting on Hugging Face Model Hub
✔ Streamlit Deployment on Hugging Face Spaces
✔ CI/CD with GitHub Actions


🚀 Project Overview
The goal is to build a fully automated machine learning pipeline that predicts Product_Store_Sales_Total based on product and store attributes.
This project demonstrates best practices in:

Reproducible ML workflows
Cloud‑hosted dataset & model management
Automated model training
Streamlit app deployment
GitHub + Hugging Face integration


📁 Repository Structure
superkart-mlops/
│
├── Updated_SuperKart_MLOps.ipynb
├── SuperKart_MLOps.ipynb
│
├── deployment/
│   ├── app.py
│   ├── predict.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── push_to_hf.py
│
├── .github/
│   └── workflows/
│       └── pipeline.yml
│
├── train.py                             # Optional for CI/CD retraining
├── .gitignore
└── README.md


🔗 Project Links
🗂️ Hugging Face Dataset Repository
https://huggingface.co/datasets/manoj112025/SuperKartDatasetML
🤖 Hugging Face Model Repository
https://huggingface.co/manoj112025/superkart-sales-model
🖥️ Deployed Streamlit App
https://huggingface.co/spaces/manoj112025/superkart-sales-app
🧾 GitHub Repository
👉 (Add your GitHub link here once pushed)

⚙️ How to Run Locally
1️⃣ Clone the repo
Shellgit clone https://github.com/YOUR_USERNAME/superkart-mlopscd superkart-mlopsShow more lines
2️⃣ Install dependencies
Shellpip install -r deployment/requirements.txtShow more lines
3️⃣ Run Streamlit app
Shellstreamlit run deployment/app.pyShow more lines

🤖 Model Training
The model uses XGBoost Regressor, chosen because it performs extremely well on structured tabular data.
Artifacts saved:

preprocessor.joblib
model.joblib
metrics.json

Artifacts are hosted on the Hugging Face Model Hub.

🔄 CI/CD Pipeline
A GitHub Actions workflow automates:

Dependency setup
Dataset loading from HF
Training
Artifact generation

Workflow file:
.github/workflows/pipeline.yml


🧱 Deployment
A Streamlit app is hosted on Hugging Face Spaces using:

predict.py → Downloads model artifacts from HF Model Hub
app.py → Interactive UI
requirements.txt → Environment setup
Dockerfile → Provided for rubric (HF ignores it)

