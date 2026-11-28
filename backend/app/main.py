"""API REST empresarial con Surprise SVD, API Key, Prometheus y eventos Kafka."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from kafka import KafkaProducer
from prometheus_fastapi_instrumentator import Instrumentator

from .recommender import NotFoundError, Recommender

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/srv/artifacts/svd_model.pkl"))
MODEL_INFO_PATH = Path(os.getenv("MODEL_INFO_PATH", "/srv/artifacts/model_info.json"))
CATALOG_PATH = Path(os.getenv("CATALOG_PATH", "/srv/data/products.csv"))
API_KEY = os.getenv("API_KEY", "shopfast-dev-key-2026")
KAFKA_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "recommendation-events")


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="API Key inválida o ausente")


def send_kafka_event(producer: KafkaProducer | None, event: dict):
    if producer is None:
        return
    try:
        producer.send(KAFKA_TOPIC, value=event)
        producer.flush(timeout=5)
    except Exception as exc:
        print(f"[WARN] Error enviando a Kafka: {exc}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = Recommender.load(MODEL_PATH, CATALOG_PATH)
    try:
        app.state.producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
    except Exception as exc:
        print(f"[WARN] Kafka no disponible al iniciar ({exc}); se continuará sin eventos.", flush=True)
        app.state.producer = None
    yield
    if app.state.producer is not None:
        app.state.producer.close()
    app.state.engine = None


app = FastAPI(
    title="ShopFast | SVD Recommender API",
    description="API REST con Surprise SVD, seguridad por API Key, observabilidad Prometheus y eventos Kafka.",
    version="2.0.0",
    root_path="/api",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.exception_handler(NotFoundError)
def not_found(_: Request, exc: NotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


def engine(request: Request) -> Recommender:
    return request.app.state.engine


@app.get("/health", tags=["Estado"])
def health(request: Request):
    ready = hasattr(request.app.state, "engine") and request.app.state.engine is not None
    return {"status": "ok" if ready else "starting", "model_loaded": ready}


@app.get("/model/info", tags=["Estado"], dependencies=[Depends(verify_api_key)])
def model_info():
    if not MODEL_INFO_PATH.is_file():
        raise HTTPException(status_code=404, detail="No se encontró model_info.json")
    return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))


@app.get("/users/examples", tags=["Usuarios"], dependencies=[Depends(verify_api_key)])
def examples(request: Request):
    return {"users": engine(request).examples()}


@app.get("/users", tags=["Usuarios"], dependencies=[Depends(verify_api_key)])
def users(request: Request, q: str = Query("", max_length=30), limit: int = Query(12, ge=1, le=30)):
    return {"users": engine(request).search_users(q, limit)}


@app.get("/users/{user_id}/history", tags=["Usuarios"], dependencies=[Depends(verify_api_key)])
def history(request: Request, user_id: str, limit: int = Query(20, ge=1, le=100)):
    return engine(request).history(user_id, limit)


@app.get("/users/{user_id}/recommendations", tags=["Recomendaciones"], dependencies=[Depends(verify_api_key)])
def recommendations(
    request: Request,
    background_tasks: BackgroundTasks,
    user_id: str,
    top_n: int = Query(10, ge=1, le=20),
):
    result = engine(request).recommend(user_id, top_n)
    background_tasks.add_task(
        send_kafka_event,
        getattr(request.app.state, "producer", None),
        {
            "event_type": "recommendations_generated",
            "user_id": user_id,
            "top_n": top_n,
            "returned": len(result["recommendations"]),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return result


@app.get("/users/{user_id}/products/{product_id}/prediction", tags=["Recomendaciones"], dependencies=[Depends(verify_api_key)])
def prediction(request: Request, user_id: str, product_id: str):
    return engine(request).predict(user_id, product_id)