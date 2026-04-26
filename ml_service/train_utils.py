import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier


def prepare_data_from_csv(csv_path):
    df = pd.read_csv(csv_path)

    if "price" not in df.columns:
        raise ValueError("CSV должен содержать колонку 'price'")

    feature_cols = [col for col in df.columns if col != "price"]
    X = df[feature_cols]
    y = (df["price"] > df["price"].median()).astype(int)

    print(f"Обучающих примеров: {len(X)}")
    print(f"Распределение классов: {y.value_counts().to_dict()}")

    return X, y, feature_cols


def train_catboost(X, y, test_size=0.2, random_state=42):
    # Для очень маленьких данных
    if len(X) < 5:
        print("Слишком мало данных для обучения")
        return None, 0.0

    # Если только один класс или очень мало данных
    if len(y.unique()) == 1 or len(X) < 10:
        print("Мало данных, обучаем без валидации")
        model = CatBoostClassifier(
            iterations=50,
            learning_rate=0.1,
            depth=4,
            verbose=False,
            random_seed=random_state
        )
        model.fit(X, y)
        # Возвращаем модель и метрику по умолчанию
        return model, 0.5

    # Нормальное обучение с валидацией
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = CatBoostClassifier(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        verbose=False,
        random_seed=random_state
    )

    model.fit(X_train, y_train)

    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        metric = roc_auc_score(y_test, y_pred_proba)
    except Exception as e:
        print(f"Ошибка при вычислении метрики: {e}")
        metric = 0.5

    return model, metric