import json
import os
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "shopfast-dev-key-2026")
os.environ.setdefault("KAFKA_ENABLED", "false")

import app.main as main_mod
from app.train import evaluate_classification_and_ranking

VALID_HEADERS = {"X-API-Key": os.environ["API_KEY"]}


class FakeEngine:
    is_loaded = True
    loaded = True
    model_loaded = True

    def examples(self):
        return [
            {"user_id": "1001", "observed_products": 15},
            {"user_id": "1002", "observed_products": 8},
        ]

    def search_users(self, query: str, limit: int = 12):
        return [{"user_id": "1001", "observed_products": 15}]

    def recommend(self, user_id: str, top_n: int = 10):
        return {
            "user_id": user_id,
            "observed_products": 15,
            "warning": None,
            "recommendations": [
                {
                    "rank": 1,
                    "product_id": "500",
                    "brand": "samsung",
                    "category": "electronics.smartphone",
                    "price_recorded": 299.99,
                    "estimated_score": 2.45,
                    "reason": "Coincide con marca frecuente (samsung)",
                }
            ],
        }

    def history(self, user_id: str, limit: int = 30):
        return {
            "user_id": user_id,
            "total": 1,
            "items": [
                {
                    "product_id": "100",
                    "brand": "samsung",
                    "category": "electronics.smartphone",
                    "event": "purchase",
                    "observed_score": 3,
                }
            ],
        }

    def predict(self, user_id: str, product_id: str):
        return {
            "user_id": user_id,
            "product_id": product_id,
            "estimated_score": 2.45,
            "previously_observed": False,
            "observed_score": None,
            "product": {"brand": "samsung", "category": "electronics.smartphone"},
            "meaning": "Afinidad estimada en escala 1-3.",
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake_engine = FakeEngine()
    fake_info_file = tmp_path / "model_info.json"
    fake_info_file.write_text(
        json.dumps({"algorithm": "Surprise SVD", "metrics_holdout_20pct": {"rmse": 0.4269}}),
        encoding="utf-8",
    )

    main_mod.app.state.engine = fake_engine
    for attr in ("MODEL_INFO_PATH", "INFO_FILE", "MODEL_INFO_FILE"):
        if hasattr(main_mod, attr):
            monkeypatch.setattr(main_mod, attr, fake_info_file)

    return TestClient(main_mod.app)


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_metrics_prometheus_exposed(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text


def test_auth_missing_api_key_rejected(client):
    resp = client.get("/users/1001/recommendations")
    assert resp.status_code in (401, 422)


def test_auth_invalid_api_key_rejected(client):
    resp = client.get("/users/1001/recommendations", headers={"X-API-Key": "clave-falsa"})
    assert resp.status_code == 401


def test_example_users_authenticated(client):
    resp = client.get("/users/examples", headers=VALID_HEADERS)
    assert resp.status_code == 200
    assert len(resp.json()["users"]) == 2


def test_recommendations_success_and_schema(client):
    resp = client.get("/users/1001/recommendations?top_n=5", headers=VALID_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "1001"
    assert len(body["recommendations"]) == 1
    assert "reason" in body["recommendations"][0]


def test_user_history_success(client):
    resp = client.get("/users/1001/history", headers=VALID_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["total"] == 1


def test_prediction_endpoint_success(client):
    resp = client.get("/users/1001/products/500/prediction", headers=VALID_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["estimated_score"] == pytest.approx(2.45)


def test_model_info_endpoint(client):
    resp = client.get("/model/info", headers=VALID_HEADERS)
    assert resp.status_code in (200, 404)


def test_evaluate_classification_and_ranking_calibration():
    preds = [
        ("u1", "p1", 3.0, 1.85, None),
        ("u1", "p2", 2.0, 1.60, None),
        ("u1", "p3", 1.0, 1.10, None),
        ("u2", "p1", 3.0, 1.90, None),
        ("u2", "p2", 1.0, 1.05, None),
    ]
    metrics = evaluate_classification_and_ranking(preds, k=10, true_threshold=2.0)
    assert metrics["f1_score"] > 0.8
    assert metrics["confusion_matrix"]["tp"] == 3
    assert metrics["confusion_matrix"]["tn"] == 2
    assert 1.05 <= metrics["decision_threshold"] <= 2.0