from fastapi.testclient import TestClient
from app.main import app
from app.recommender import Recommender


def test_api_respuestas_http(sample_engine, monkeypatch):
    monkeypatch.setattr(Recommender,'load', lambda *args,**kwargs: sample_engine)
    with TestClient(app) as client:
        assert client.get('/health').json()['model_loaded'] is True
        assert client.get('/users/examples').status_code==200
        assert client.get('/users/u1/recommendations?top_n=2').status_code==200
        assert len(client.get('/users/u1/recommendations?top_n=2').json()['recommendations'])==2
        assert client.get('/users/u1/history').status_code==200
        assert client.get('/users/u1/products/i4/prediction').json()['previously_observed'] is False
        assert client.get('/users/unknown/recommendations').status_code==404
        assert client.get('/users/u1/recommendations?top_n=21').status_code==422
        assert client.get('/users/u1/products/unknown/prediction').status_code==404
        assert client.get('/openapi.json').status_code==200
