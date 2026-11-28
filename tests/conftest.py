"""Modelo mínimo de PRUEBA para validar la API sin falsear entrenamiento Surprise."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.recommender import Recommender


class FakeTrainset:
    n_items=4
    global_mean=1.6
    _raw2inner_id_users={'u1':0,'u2':1}
    _raw2inner_id_items={'i1':0,'i2':1,'i3':2,'i4':3}
    ur={0:[(0,1.),(1,3.)],1:[(2,2.)]}
    ir={0:[(0,1.)],1:[(0,3.)],2:[(1,2.)],3:[]}
    def to_inner_uid(self, uid):
        if uid not in self._raw2inner_id_users: raise ValueError('unknown user')
        return self._raw2inner_id_users[uid]
    def to_inner_iid(self, iid):
        if iid not in self._raw2inner_id_items: raise ValueError('unknown item')
        return self._raw2inner_id_items[iid]
    def to_raw_uid(self, uid): return list(self._raw2inner_id_users)[uid]
    def to_raw_iid(self, iid): return list(self._raw2inner_id_items)[iid]


class FakeModel:
    def __init__(self):
        self.trainset=FakeTrainset()
        self.bu=np.array([0.05,-0.10])
        self.bi=np.array([0.0,0.11,-0.1,0.25])
        self.pu=np.array([[0.2,0.1],[0.04,0.4]])
        self.qi=np.array([[0.3,0.1],[0.1,0.2],[0.2,0.6],[0.2,0.7]])
    def predict(self, uid,iid):
        u=self.trainset.to_inner_uid(uid);i=self.trainset.to_inner_iid(iid)
        score=np.clip(self.trainset.global_mean+self.bu[u]+self.bi[i]+self.qi[i]@self.pu[u],1,3)
        return SimpleNamespace(est=float(score))


@pytest.fixture
def sample_engine(): return Recommender(FakeModel())
