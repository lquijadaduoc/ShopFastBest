# Bitácora de revisión técnica del laboratorio (2026-11-08)

## Comprobaciones realizadas en la preparación del material

- Se leyeron las cuatro notebooks y la presentación 3.3.1 como base didáctica.
- Se validó la consistencia completa entre `events.csv` y `events_preprocessed.csv`: **556.690 pares**, cero pares faltantes, cero diferencias de score.
- Se construyó `products.csv` únicamente con datos observados en `events.csv`, sin inventar atributos.
- Pasaron **7 pruebas unitarias y de contrato HTTP**, con una doble de pruebas (`FakeModel`) que reproduce la interfaz de Surprise y su fórmula de predicción. Estos tests NO equivalen a entrenar Surprise real.
- `node --check frontend/public/app.js` pasó sin errores de sintaxis.
- Se revisaron la sintaxis Python y la estructura YAML de Docker Compose.
- Se generó y revisó visualmente la guía institucional en Word (10 páginas).

## Comprobaciones que quedan para un equipo con Docker e internet

En el equipo docente, dentro de la carpeta raíz:

```bash
docker compose config
docker compose --profile train run --build --rm trainer
docker compose up --build -d
python scripts/smoke_test.py
```

Si Python no está instalado en el equipo, realizar los casos de `README.md` con el navegador y Swagger.

**Limitación de validación:** en el entorno utilizado para crear los archivos no estaban instalados Docker ni Surprise y no se pudieron descargar dependencias; por lo tanto **no se ejecutó un contenedor real ni se entrenó SVD en ese entorno**. No declarar la integración completa certificada sin realizar la prueba docente previa.

## Consejos para el docente

- Comprobar el tiempo y memoria real de entrenamiento en el laboratorio. Si el tiempo es excesivo, entregar un archivo `svd_model.pkl` de confianza generado con el notebook 03, en vez de improvisar filtrado adicional durante el taller.
- Si se utiliza un Pickle del notebook 03, se recomienda usar la misma versión de Surprise y Python que la imagen Docker; frente a un problema de compatibilidad, entrenar dentro del contenedor.
- Los ejemplos automáticos favorecen clientes con más historial. Con uno o dos eventos, la personalización es metodológicamente débil.
- No afirmar que el score 1–3 es probabilidad ni que el RMSE valida Top-N: los notebooks construyen una señal implícita tratada como puntuación.
