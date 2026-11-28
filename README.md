# ShopFast AI — Motor de Recomendación SVD

Sistema empresarial de recomendaciones personalizadas basado en factorización de matrices (**Surprise SVD**), desplegado 100% en contenedores **Docker Compose** con arquitectura orientada a eventos (**Apache Kafka**), observabilidad en tiempo real (**Prometheus + Grafana**), seguridad perimetral (**Nginx + API Key**), pruebas automatizadas (**Pytest + Locust**) y pipeline **CI/CD** en GitHub Actions.

---

## Arquitectura y Servicios

| Servicio | Tecnología | Puerto Local | Función |
| :--- | :--- | :--- | :--- |
| **`web`** | Nginx 1.27 Alpine | `http://localhost:8081` | Frontend SaaS, reverse proxy, balanceo de carga, cabeceras de seguridad y *rate limiting* (`20 req/s`, ráfaga `40`). |
| **`api`** | FastAPI + Surprise SVD | Interno (`8000`) | Inferencia vectorizada Top-N, explicabilidad de negocio, validación `X-API-Key`, métricas `/metrics` y productor Kafka. |
| **`trainer`** | Python + Scikit-Surprise | Bajo demanda (`--profile train`) | Evaluación holdout 80/20 (RMSE, MAE, matriz de confusión, Precision/Recall/F1@10) y entrenamiento final (`svd_model.pkl`). |
| **`kafka`** | Apache Kafka 3.8 (KRaft) | Interno (`9092`) | Broker de mensajería para eventos de inferencia (`recommendation-events`). |
| **`worker`** | Python (`kafka-python-ng`) | Interno | Consumidor asíncrono de eventos de recomendación para auditoría y analítica. |
| **`kafka-ui`** | Provectus Kafka UI | `http://localhost:8082` | Interfaz web para inspeccionar tópicos y mensajes en tiempo real. |
| **`prometheus`** | Prometheus v2.55 | `http://localhost:9090` | Recolección de métricas operativas de FastAPI cada 5 segundos. |
| **`grafana`** | Grafana 11.3 | `http://localhost:3000` | Dashboard operativo auto-aprovisionado (estado, RPS, p50/p95/p99, errores HTTP). Credenciales: `admin` / `admin`. |
| **`locust`** | Locust 2.32 | `http://localhost:8089` | Pruebas de carga y estrés sobre los endpoints de inferencia (`--profile loadtest`). |

---

## Ejecución Local

### 1. Entrenar el modelo y generar métricas offline

    docker compose --profile train run --build --rm trainer

Genera `artifacts/svd_model.pkl` y `artifacts/model_info.json` (incluyendo matriz de confusión con umbral calibrado).

### 2. Levantar toda la plataforma

    docker compose --profile loadtest up --build -d

### 3. Probar escalabilidad horizontal (opcional)

    docker compose up -d --scale api=3

Nginx balancea automáticamente el tráfico entre las réplicas activas usando el DNS interno de Docker.

---

## Testing y Seguridad

* **Pruebas unitarias e integración (12 casos con Pytest):**

      docker compose run --rm api pytest -v

* **Pruebas automatizadas de seguridad (API Key, cabeceras Nginx, SQLi y Rate Limiting HTTP 429):**

      python scripts/security_test.py

* **Pruebas de carga (Locust):** abrir `http://localhost:8089` y ejecutar usuarios concurrentes contra `http://web:80`.
* **Documentación interactiva (Swagger/OpenAPI):** `http://localhost:8081/api/docs` (requiere header `X-API-Key: shopfast-dev-key-2026`).

---

## CI/CD

El flujo `.github/workflows/ci.yml` se ejecuta automáticamente en cada `push` o `pull_request` hacia `main`/`master`:
1. Valida la sintaxis de `docker-compose.yml`.
2. Construye la imagen Docker del backend.
3. Ejecuta la suite completa de 12 pruebas en `pytest`.