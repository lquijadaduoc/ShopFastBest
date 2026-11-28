"""Pruebas del despliegue local REAL en localhost:8080; requiere modelo entrenado."""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE='http://127.0.0.1:8081'

def get(path):
    try:
        with urllib.request.urlopen(BASE+path,timeout=25) as res:
            return res.status,json.load(res)
    except urllib.error.HTTPError as exc:
        return exc.code,json.load(exc)


def main():
    code,health=get('/api/health'); assert code==200 and health['model_loaded'],health
    _,users=get('/api/users/examples'); assert users['users'],'No se encuentran clientes de ejemplo'
    u=users['users'][0]['user_id']; print('Cliente elegido automáticamente:',u)
    code,rec=get('/api/users/'+u+'/recommendations?top_n=10'); assert code==200,rec
    code,history=get('/api/users/'+u+'/history?limit=100'); assert code==200,history
    assert not set(r['product_id'] for r in rec['recommendations']) & set(r['product_id'] for r in history['items']), 'Ranking incluye productos ya observados'
    p=rec['recommendations'][0]['product_id']
    code,pred=get('/api/users/'+u+'/products/'+p+'/prediction');assert code==200,pred
    assert pred['previously_observed'] is False
    code,_=get('/api/users/cliente_inexistente/recommendations');assert code==404
    code,_=get('/api/users/'+u+'/recommendations?top_n=21');assert code==422
    with urllib.request.urlopen(BASE+'/',timeout=10) as res: assert res.status==200
    with urllib.request.urlopen(BASE+'/api/docs',timeout=10) as res: assert res.status==200
    print('OK: API, UI, Swagger, ranking Top-N, historial, predict, cold start y validacion.');print('Top 3:',rec['recommendations'][:3])

if __name__=='__main__':
    try: main()
    except Exception as exc: print('FALLÓ:',exc);sys.exit(1)
