import os
from catboost import CatBoostClassifier

MODEL_PATH = "models/catboost_model.cbm"

_current_model = None

def get_model():
    return _current_model

def set_model(model):
    global _current_model
    _current_model = model

def load_model():
    global _current_model
    if os.path.exists(MODEL_PATH):
        _current_model = CatBoostClassifier()
        _current_model.load_model(MODEL_PATH)
        print(f"Модель загружена из {MODEL_PATH}")
    else:
        print("Файл модели не найден")
        _current_model = None

def save_model(model):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Модель сохранена в {MODEL_PATH}")