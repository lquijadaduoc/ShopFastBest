import math
import pytest
from app.recommender import NotFoundError


def test_no_recomienda_items_observados(sample_engine):
    r=sample_engine.recommend('u1',top_n=10)
    assert {item['product_id'] for item in r['recommendations']} == {'i3','i4'}
    assert r['observed_products']==2


def test_formula_vectorizada_coincide_con_predict(sample_engine):
    for item in sample_engine.recommend('u1',top_n=4)['recommendations']:
        p=sample_engine.predict('u1',item['product_id'])
        assert math.isclose(item['estimated_score'],p['estimated_score'],abs_tol=0.00011)


def test_valor_observado_no_es_score_estimado(sample_engine):
    p=sample_engine.predict('u1','i1')
    assert p['previously_observed'] is True
    assert p['observed_score']==1.0
    assert 1<=p['estimated_score']<=3


def test_cold_start_no_inventa_personalizacion(sample_engine):
    with pytest.raises(NotFoundError,match='Cold start'):
        sample_engine.recommend('unknown')


def test_historial_y_ejemplos(sample_engine):
    assert sample_engine.history('u1')['total']==2
    assert sample_engine.history('u1')['items'][0]['event']=='Compra'
    assert sample_engine.search_users('u1')==[] # 4 caracteres mínimo para búsquedas masivas


def test_producto_desconocido(sample_engine):
    with pytest.raises(NotFoundError,match='Producto desconocido'):
        sample_engine.predict('u1','producto-inexistente')
