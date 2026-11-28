"""Pruebas automatizadas de seguridad contra el despliegue local (Nginx + FastAPI)."""
import urllib.error
import urllib.request

BASE_URL = "http://localhost:8081"
VALID_KEY = "shopfast-dev-key-2026"
SAMPLE_USER = "1515915625599852988"


def req(path: str, headers: dict | None = None):
    request = urllib.request.Request(f"{BASE_URL}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as resp:
            return resp.status, dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers)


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
    has_xfo = "X-Frame-Options" in headers
    has_xcto = "X-Content-Type-Options" in headers
    print(f"[3] Acceso autenticado válido   -> HTTP {status} (esperado: 200)     {'OK' if status == 200 else 'FAIL'}")
    print(f"[4] Cabeceras Nginx (XFO/XCTO)  -> XFO={has_xfo}, XCTO={has_xcto}    {'OK' if (has_xfo and has_xcto) else 'FAIL'}")

    # 4. Inyección / Entrada malformada
    status, _ = req("/api/users/' OR 1=1--/recommendations", {"X-API-Key": VALID_KEY})
    print(f"[5] Entrada maliciosa (SQLi)    -> HTTP {status} (esperado: 404/422) {'OK' if status in (404, 422) else 'FAIL'}")

    # 5. Rate Limiting (ráfaga de 70 peticiones rápidas)
    codes = [req("/api/health")[0] for _ in range(70)]
    count_429 = codes.count(429)
    print(f"[6] Rate Limiting (70 reqs)     -> {count_429} bloqueadas (HTTP 429) {'OK' if count_429 > 0 else 'FAIL'}")

    print("\n=== FIN DE PRUEBAS DE SEGURIDAD ===")


if __name__ == "__main__":
    main()