"""Pruebas automatizadas de seguridad contra el despliegue local (Nginx + FastAPI)."""
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.parse
import urllib.request

BASE_URL = "http://127.0.0.1:8081"
VALID_KEY = "shopfast-dev-key-2026"
SAMPLE_USER = "1515915625599852988"


def req(path: str, headers: dict | None = None):
    request = urllib.request.Request(f"{BASE_URL}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}


def main():
    print("=== PRUEBAS DE SEGURIDAD SHOPFAST AI ===\n")

    # 1. Sin API Key
    status, _ = req(f"/api/users/{SAMPLE_USER}/recommendations")
    print(f"[1] Acceso sin API Key          -> HTTP {status} (esperado: 401/422) {'OK' if status in (401, 422) else 'FAIL'}")

    # 2. API Key inválida
    status, _ = req(f"/api/users/{SAMPLE_USER}/recommendations", {"X-API-Key": "clave-invalida"})
    print(f"[2] Acceso con API Key falsa    -> HTTP {status} (esperado: 401)     {'OK' if status == 401 else 'FAIL'}")

    # 3. API Key válida + Cabeceras de seguridad
    status, headers = req(f"/api/users/{SAMPLE_USER}/recommendations?top_n=5", {"X-API-Key": VALID_KEY})
    has_xfo = "x-frame-options" in headers
    has_xcto = "x-content-type-options" in headers
    print(f"[3] Acceso autenticado válido   -> HTTP {status} (esperado: 200)     {'OK' if status == 200 else 'FAIL'}")
    print(f"[4] Cabeceras Nginx (XFO/XCTO)  -> XFO={has_xfo}, XCTO={has_xcto}    {'OK' if (has_xfo and has_xcto) else 'FAIL'}")

    # 4. Inyección / Entrada malformada
    payload = urllib.parse.quote("' OR 1=1--")
    status, _ = req(f"/api/users/{payload}/recommendations", {"X-API-Key": VALID_KEY})
    print(f"[5] Entrada maliciosa (SQLi)    -> HTTP {status} (esperado: 404/422) {'OK' if status in (404, 422) else 'FAIL'}")

    # 5. Rate Limiting (ráfaga concurrente de 70 peticiones en <1s)
    with ThreadPoolExecutor(max_workers=20) as pool:
        codes = list(pool.map(lambda _: req("/api/health")[0], range(70)))
    count_429 = codes.count(429)
    print(f"[6] Rate Limiting (70 reqs)     -> {count_429} bloqueadas (HTTP 429) {'OK' if count_429 > 0 else 'FAIL'}")

    print("\n=== FIN DE PRUEBAS DE SEGURIDAD ===")


if __name__ == "__main__":
    main()