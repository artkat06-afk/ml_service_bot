import os
import pandas as pd
import tempfile
from fastapi import FastAPI, UploadFile, File
from ml_service.model import load_model, save_model, get_model, set_model
from ml_service.train_utils import train_catboost, prepare_data_from_csv

app = FastAPI(title="Real Estate ML Service")

load_model()


@app.get("/model/info")
async def model_info():
    model = get_model()
    if model is None:
        return {
            "status": "not_trained",
            "message": "Модель ещё не обучена"
        }
    return {
        "model_name": "CatBoostClassifier",
        "num_features": 20,
        "task_type": "binary_classification",
        "status": "ready"
    }


@app.post("/train")
async def train(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        content = await file.read()
        tmp.write(content)
        temp_path = tmp.name

    try:
        X, y, feature_cols = prepare_data_from_csv(temp_path)
        new_model, metric = train_catboost(X, y)
        set_model(new_model)
        save_model(new_model)

        return {
            "message": "Модель обучена",
            "metric": round(metric, 4),
            "metric_name": "ROC-AUC",
            "feature_count": len(feature_cols),
            "samples": len(X)
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    model = get_model()
    if model is None:
        return {"error": "Модель не обучена"}

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        content = await file.read()
        tmp.write(content)
        temp_path = tmp.name

    try:
        df = pd.read_csv(temp_path)
        feature_cols = [col for col in df.columns if col != "price"]
        X = df[feature_cols]
        predictions = model.predict_proba(X)[:, 1].tolist()
        return {"predictions": predictions[:10], "total": len(predictions)}
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)