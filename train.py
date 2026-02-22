import os
import pandas as pd
from huggingface_hub import hf_hub_download, login, HfApi
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import joblib
import json
from pathlib import Path

HF_DATASET_REPO = os.getenv("HF_DATASET_REPO")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN:
    login(HF_TOKEN)

# Download train/test
train_path = hf_hub_download(
    repo_id=HF_DATASET_REPO, filename="train.csv", repo_type="dataset"
)
test_path = hf_hub_download(
    repo_id=HF_DATASET_REPO, filename="test.csv", repo_type="dataset"
)

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Clean labels
train_df["Product_Sugar_Content"] = train_df["Product_Sugar_Content"].replace({"reg": "Regular"})
test_df["Product_Sugar_Content"] = test_df["Product_Sugar_Content"].replace({"reg": "Regular"})

y_train = train_df["Product_Store_Sales_Total"]
X_train = train_df.drop(columns=[col for col in ["Product_Store_Sales_Total", "Product_Id"] if col in train_df.columns])

y_test = test_df["Product_Store_Sales_Total"]
X_test = test_df.drop(columns=[col for col in ["Product_Store_Sales_Total", "Product_Id"] if col in test_df.columns])

num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

model = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

pipe = Pipeline([
    ("pre", preprocessor),
    ("xgb", model)
])

pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = (mean_squared_error(y_test, pred)) ** 0.5
r2 = r2_score(y_test, pred)

Path("artifacts").mkdir(exist_ok=True)
joblib.dump(pipe.named_steps["pre"], "artifacts/preprocessor.joblib")
joblib.dump(pipe.named_steps["xgb"], "artifacts/model.joblib")

with open("artifacts/metrics.json", "w") as f:
    json.dump({"MAE": mae, "RMSE": rmse, "R2": r2}, f, indent=2)

print("Training complete. Metrics:", {"MAE": mae, "RMSE": rmse, "R2": r2})
