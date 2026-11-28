# ShopFast — Laboratorio local de integración API REST + Surprise SVD

**Asignatura:** ITY1102 Arquitectura de Sistemas IA · **Tiempo propuesto:** 2 horas · **Tecnologías:** Docker Compose, FastAPI, Surprise SVD, Nginx y JavaScript.

## ¿Qué se construye?

Un servicio de inferencia real (modelo Surprise SVD), una API REST y una interfaz web independiente. Ningún componente requiere AWS, claves API ni servicios de IA en la nube.

```
Navegador / http://localhost:8080
          │
    Nginx (web) ─────── /api/* ─────> FastAPI (api) ─────> svd_model.pkl
                                         │                     │
                                  endpoints JSON          Surprise SVD
                                                       (se carga 1 vez)
Docker Compose ── trainer (solo 1 vez) ────> artifacts/svd_model.pkl
                     ↑
          data/events_preprocessed.csv
```

**El modelo utiliza el mismo caso de los notebooks 02, 03 y 04:** scores 1–3 con `view=1`, `cart=2`, `purchase=3`; par usuario–producto consolidado con `max`; SVD 50 factores, 20 épocas, random_state=42. Se vuelve a entrenar sobre todos los pares solo para disponer del artefacto definitivo de inferencia; NO se repite el EDA ni la evaluación del notebook 03.

## Requisitos y preparación del docente

- Docker Desktop/Engine con Compose v2 activo y conexión inicial a internet para descargar imágenes Python/Nginx y librerías.
- Recomendado: asignar **4 GB de RAM o más** a Docker; el conjunto completo tiene 556.690 pares, 407.283 clientes y 53.453 productos. El consumo real dependerá del equipo.
- Puerto 8080 libre. La página se expone solo en 127.0.0.1 (no en la red del aula).
- Copiar el ZIP en una carpeta local simple, por ejemplo `C:\labs\shopfast-lab-local` (Windows) o `~/labs/shopfast-lab-local` (Linux/macOS).
- Los cuatro notebooks y `data/events.csv` original se incluyen como referencia para reproducir la secuencia previa, pero **no se necesita repetir el EDA ni el preprocesamiento** durante este taller.
- No se requieren Anaconda, Jupyter o Python instalados para entrenar o servir el proyecto. Solo se requiere Python instalado localmente si se quiere ejecutar `scripts/smoke_test.py` desde el host; no es indispensable.

## Paso 1. Verificar Docker

En PowerShell / Terminal dentro de la carpeta raíz:

```bash
docker --version
docker compose version
docker compose config
```

## Paso 2. Entrenar el SVD y generar el archivo binario

```bash
docker compose --profile train run --build --rm trainer
```

La primera ejecución instala dependencias en la imagen. El entrenamiento genera:

- `artifacts/svd_model.pkl`: modelo de Surprise serializado.
- `artifacts/model_info.json`: información de entrenamiento.

**Alternativa si ya se ejecutó el notebook 03:** copiar su `svd_model.pkl` de confianza a `artifacts/svd_model.pkl`, en lugar de entrenar aquí. El notebook 03 debe haber utilizado **las cadenas `user_id` y `product_id`**, como en el archivo provisto. No ejecutar `pickle.load()` con archivos descargados de orígenes desconocidos.

## Paso 3. Arrancar los servicios

```bash
docker compose up --build -d
docker compose ps
```

- **Interfaz web:** http://localhost:8080
- **Swagger / OpenAPI:** http://localhost:8080/api/docs
- **Health:** http://localhost:8080/api/health

Se ejecutan dos servicios persistentes: `api` y `web`. `trainer` es un trabajo separado que termina cuando genera el modelo.

Si `api` no arranca, comprobar primero que existe `artifacts/svd_model.pkl` y revisar `docker compose logs api`.

## Paso 4. Pruebas de usuario y producto

1. Elegir un **cliente de ejemplo** y solicitar **Top 10**.
2. Ver el **historial observado** del cliente y comprobar que **ningún producto del ranking** aparece en él.
3. Pulsar un producto recomendado: la sección de **predicción cliente-producto** debe mostrar score en rango 1–3 y `Sin interacción previa`.
4. Cambiar a otro cliente y observar el nuevo ranking; dos clientes pueden compartir algunos productos, no se garantiza disimilitud total.
5. Escribir `cliente_inexistente` y solicitar el Top 10: debe aparecer **cold start** (HTTP 404), no un ranking ficticio.
6. En Swagger abrir `GET /users/{user_id}/recommendations` y probar `top_n=21`: debe obtener **HTTP 422** (el máximo autorizado es 20).

Opcional con Python local: `python scripts/smoke_test.py`.

Se preservan los IDs como **cadenas de texto** en Python y JavaScript: los `user_id` pueden superar la precisión de un entero JavaScript convencional.

## Endpoints HTTP (todos detrás del prefijo `/api` en el navegador)

| Método | URL | Propósito |
|---|---|---|
| GET | `/api/health` | Verificar proceso y modelo cargado. |
| GET | `/api/users/examples` | Clientes conocidos con mayor historial. |
| GET | `/api/users?q=...` | Buscar IDs conocidos (mínimo 4 caracteres). |
| GET | `/api/users/{user_id}/history` | Mostrar pares observados. |
| GET | `/api/users/{user_id}/recommendations?top_n=10` | Top-N de **productos no observados**. |
| GET | `/api/users/{user_id}/products/{product_id}/prediction` | Score estimado de un par específico. |

## ¿Cómo funciona?

- El trainer carga el archivo **preprocesado**, usa `Dataset.load_from_df(..., Reader(rating_scale=(1,3)))` y entrena `Surprise.SVD(n_factors=50,n_epochs=20,random_state=42)` con todos los pares; exporta un Pickle de confianza.
- FastAPI carga el archivo una sola vez en `lifespan`, no en cada petición.
- La recomendación obtiene productos **no observados** y puntúa los candidatos usando la misma fórmula interna de Surprise: media global + sesgos + producto de factores latentes. Se vectoriza el cálculo con NumPy para evitar ~53.000 llamadas individuales a `predict()`.
- El endpoint de predicción de un par específico utiliza **`model.predict(user_id, product_id)`**, igual que el notebook 04.
- Se muestran marca, categoría y precio registrado cuando esos campos aparecen en `events.csv`; son **atributos descriptivos**, no entran al SVD. El CSV original no especifica moneda; no se infiere CLP ni USD.

## ¿Qué NO demuestra este laboratorio?

Surprise está pensado para ratings explícitos. Aquí los scores son **señales implícitas transformadas**, como plantean los notebooks; se utiliza SVD con ese compromiso didáctico y no se afirma que prediga compras. Los scores **NO son probabilidades**. El RMSE del notebook 03 mide error sobre el valor transformado, no precisión de ranking, CTR, conversiones o causalidad. Muchos usuarios tienen apenas una interacción; la personalización con tan poca información es débil. Un usuario nuevo no obtiene recomendación personalizada sin un procedimiento de cold-start futuro.

Se omiten Celery, Redis, autenticación JWT y otras capas no necesarias para inferencia SVD rápida **local**. La arquitectura sí demuestra desacoplamiento, serialización, API, pre/postprocesamiento y contenedorización, de acuerdo con el PPT 3.3.1.

## Errores frecuentes

| Síntoma | Explicación / solución |
|---|---|
| `Cannot connect to Docker daemon` | Abrir Docker Desktop y comprobar Compose. |
| `No matching distribution` | Revisar conexión a PyPI; Python 3.11 en imagen, scikit-surprise 1.1.5 con wheel. |
| `No such file ... svd_model.pkl` | Ejecutar el **Paso 2** o copiar modelo confiable desde notebook 03. |
| `port is already allocated` | Liberar puerto 8080 o cambiar `127.0.0.1:8080:80` por otro, por ejemplo `8081:80`. |
| HTTP 404 usuario | No estaba en el entrenamiento: cold start esperado. |
| HTTP 404 producto | Producto no pertenece al universo entrenado. |
| HTTP 422 | Parámetro inválido (p.ej. top_n > 20). |
| API no disponible | Ver `docker compose ps` y `docker compose logs api`. |
| `unexpected module ... pickle` | Verificar versiones y procedencia del archivo; reentrenar con la imagen incluida. |

## Propuestas de evidencia formativa

1. Captura de `docker compose ps` con `web` y `api` disponibles.
2. Vista Top 10 del primer cliente y su historial, sin productos repetidos entre ambas listas.
3. Consulta de otro cliente y consulta cliente-producto.
4. Captura del caso cold start y respuesta HTTP 422 en Swagger.
5. Esquema de arquitectura identificando cliente, Nginx, FastAPI y modelo serializado.

Para finalizar:

```bash
docker compose down
```

El archivo `.pkl` persiste en `artifacts` y no hace falta reentrenar para volver a ejecutar los servicios.

## Fuentes oficiales

- https://surprise.readthedocs.io/en/stable/matrix_factorization.html
- https://surprise.readthedocs.io/en/stable/getting_started.html
- https://fastapi.tiangolo.com/advanced/events/
- https://docs.docker.com/reference/compose-file/services/
