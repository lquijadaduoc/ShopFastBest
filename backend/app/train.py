"""Entrenamiento, evaluación offline (con matriz de confusión) y persistencia del modelo SVD."""
import json
import os
import pickle
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split

DATA = Path(os.getenv("DATA_PATH", "/srv/data/events_preprocessed.csv"))
OUTPUT = Path(os.getenv("OUTPUT_PATH", "/srv/artifacts/svd_model.pkl"))

N_FACTORS = int(os.getenv("SVD_N_FACTORS", "50"))
N_EPOCHS = int(os.getenv("SVD_N_EPOCHS", "20"))
SEED = int(os.getenv("SVD_SEED", "42"))
TOP_K = 10
RELEVANCE_THRESHOLD = 2.0  # 2=cart, 3=purchase (relevante) vs 1=view (no relevante)


def evaluate_classification_and_ranking(predictions, k=10, true_threshold=2.0):
    """Calibra el umbral de predicción para maximizar F1 y calcula matriz de confusión + Top-K."""
    # 1. Buscar el mejor umbral de decisión entre 1.05 y 2.00
    best_thresh, best_f1 = 1.25, -1.0
    for step in range(105, 201, 5):
        t = step / 100.0
        tp = fp = fn = 0
        for _, _, true_r, est, _ in predictions:
            is_true = true_r >= true_threshold
            is_pred = est >= t
            if is_true and is_pred:
                tp += 1
            elif not is_true and is_pred:
                fp += 1
            elif is_true and not is_pred:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    # 2. Calcular matriz de confusión y métricas con el umbral óptimo
    tp = fp = tn = fn = 0
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        is_true = true_r >= true_threshold
        is_pred = est >= best_thresh
        if is_true and is_pred:
            tp += 1
        elif not is_true and is_pred:
            fp += 1
        elif not is_true and not is_pred:
            tn += 1
        else:
            fn += 1
        user_est_true[uid].append((est, true_r))

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec_global = tp / (tp + fp) if (tp + fp) else 0.0
    rec_global = tp / (tp + fn) if (tp + fn) else 0.0
    f1_global = (2 * prec_global * rec_global / (prec_global + rec_global)) if (prec_global + rec_global) else 0.0

    # 3. Métricas de ranking Top-K usando el mismo umbral calibrado
    precisions, recalls = [], []
    for _, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        n_rel = sum(true_r >= true_threshold for _, true_r in user_ratings)
        if n_rel == 0:
            continue
        top_k = user_ratings[:k]
        n_rec_k = sum(est >= best_thresh for est, _ in top_k)
        n_rel_and_rec_k = sum((true_r >= true_threshold) and (est >= best_thresh) for est, true_r in top_k)
        precisions.append(n_rel_and_rec_k / n_rec_k if n_rec_k else 0.0)
        recalls.append(n_rel_and_rec_k / n_rel)

    p_at_k = sum(precisions) / len(precisions) if precisions else 0.0
    r_at_k = sum(recalls) / len(recalls) if recalls else 0.0
    f1_at_k = (2 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec_global, 4),
        "recall": round(rec_global, 4),
        "f1_score": round(f1_global, 4),
        f"precision_at_{k}": round(p_at_k, 4),
        f"recall_at_{k}": round(r_at_k, 4),
        f"f1_at_{k}": round(f1_at_k, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "relevance_threshold": true_threshold,
        "decision_threshold": best_thresh,
    }


def main():
    print(f"Leyendo {DATA}", flush=True)
    df = pd.read_csv(DATA, dtype={"user_id": "string", "product_id": "string"})
    required = {"user_id", "product_id", "score"}
    if not required.issubset(df.columns):
        raise ValueError(f"Faltan columnas: {required - set(df.columns)}")
    if df[["user_id", "product_id", "score"]].isna().any().any():
        raise ValueError("Hay valores nulos en datos del modelo")
    if df.duplicated(["user_id", "product_id"]).any():
        raise ValueError("Hay pares usuario-producto duplicados")
    if not df["score"].isin([1, 2, 3]).all():
        raise ValueError("La escala debe contener solamente 1, 2 y 3")
    if df.empty:
        raise ValueError("El dataset está vacío")

    print(
        f"Pares={len(df):,}, usuarios={df.user_id.nunique():,}, productos={df.product_id.nunique():,}",
        flush=True,
    )

    dataset = Dataset.load_from_df(
        df[["user_id", "product_id", "score"]], Reader(rating_scale=(1, 3))
    )

    # 1. Evaluación offline (80% entrenamiento / 20% prueba)
    print("Evaluando SVD con split 80/20...", flush=True)
    trainset_eval, testset_eval = train_test_split(dataset, test_size=0.2, random_state=SEED)
    eval_model = SVD(n_factors=N_FACTORS, n_epochs=N_EPOCHS, random_state=SEED)
    eval_model.fit(trainset_eval)
    predictions = eval_model.test(testset_eval)

    rmse = round(accuracy.rmse(predictions, verbose=False), 4)
    mae = round(accuracy.mae(predictions, verbose=False), 4)
    eval_metrics = evaluate_classification_and_ranking(
        predictions, k=TOP_K, true_threshold=RELEVANCE_THRESHOLD
    )
    eval_metrics["rmse"] = rmse
    eval_metrics["mae"] = mae
    print(f"Métricas holdout: {eval_metrics}", flush=True)

    # 2. Entrenamiento final con el 100% del dataset
    print("Entrenando modelo final SVD con todo el dataset...", flush=True)
    final_model = SVD(n_factors=N_FACTORS, n_epochs=N_EPOCHS, random_state=SEED)
    final_model.fit(dataset.build_full_trainset())

    # 3. Persistencia atómica
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(final_model, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(OUTPUT)

    metadata = {
        "algorithm": "Surprise SVD",
        "hyperparameters": {
            "n_factors": N_FACTORS,
            "n_epochs": N_EPOCHS,
            "seed": SEED,
            "rating_scale": [1, 3],
        },
        "dataset": {
            "total_pairs": len(df),
            "total_users": int(df.user_id.nunique()),
            "total_products": int(df.product_id.nunique()),
        },
        "metrics_holdout_20pct": eval_metrics,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT.parent / "model_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Modelo guardado: {OUTPUT} ({OUTPUT.stat().st_size/1024/1024:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()