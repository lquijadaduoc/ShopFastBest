"""Inferencia local con el SVD ENTRENADO de Surprise; incluye interpretabilidad."""
from __future__ import annotations

import csv
import pickle
from pathlib import Path
from typing import Any

import numpy as np

SCORE_LABELS = {1.0: "Vista", 2.0: "Carrito", 3.0: "Compra"}


class NotFoundError(ValueError):
    pass


class Recommender:
    def __init__(self, model: Any, products_csv: Path | None = None):
        if getattr(model, "trainset", None) is None:
            raise ValueError("Se necesita un modelo Surprise SVD ya entrenado.")
        self.model = model
        self.trainset = model.trainset
        self.user_to_inner = self.trainset._raw2inner_id_users
        self.item_to_inner = self.trainset._raw2inner_id_items
        self.item_ids = [str(self.trainset.to_raw_iid(i)) for i in range(self.trainset.n_items)]
        self.item_counts = [len(self.trainset.ir[i]) for i in range(self.trainset.n_items)]
        self.catalog = {}
        if products_csv and Path(products_csv).exists():
            with Path(products_csv).open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    self.catalog[str(row["product_id"])] = row

        examples = sorted(
            ((str(self.trainset.to_raw_uid(i)), len(hist)) for i, hist in self.trainset.ur.items()),
            key=lambda x: (-x[1], x[0]),
        )
        self.sample_users = [uid for uid, size in examples if size >= 5][:12]

    @classmethod
    def load(cls, model_file: str | Path, catalog_file: str | Path | None = None):
        model_file = Path(model_file)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Falta {model_file}. Primero entrene mediante: docker compose --profile train run --rm trainer"
            )
        with model_file.open("rb") as fh:
            model = pickle.load(fh)
        return cls(model, Path(catalog_file) if catalog_file else None)

    def _user_inner(self, user_id: str) -> int:
        try:
            return self.trainset.to_inner_uid(str(user_id))
        except ValueError as exc:
            raise NotFoundError("Usuario desconocido en el modelo. Cold start: no hay personalización SVD.") from exc

    def _item_inner(self, product_id: str) -> int:
        try:
            return self.trainset.to_inner_iid(str(product_id))
        except ValueError as exc:
            raise NotFoundError("Producto desconocido en el modelo entrenado.") from exc

    def _user_affinities(self, uid: int) -> tuple[set[str], set[str]]:
        brands, categories = set(), set()
        for inner, _ in self.trainset.ur[uid]:
            info = self.catalog.get(self.item_ids[inner], {})
            if info.get("brand"):
                brands.add(info["brand"])
            if info.get("category_code"):
                categories.add(info["category_code"])
        return brands, categories

    def product(self, inner: int) -> dict:
        raw = self.item_ids[inner]
        info = self.catalog.get(raw, {})
        price = info.get("price")
        try:
            price = round(float(price), 2) if price and float(price) >= 0 else None
        except (TypeError, ValueError):
            price = None
        return {
            "product_id": raw,
            "brand": info.get("brand") or None,
            "category": info.get("category_code") or None,
            "price_recorded": price,
            "interactions": self.item_counts[inner],
        }

    def examples(self) -> list[dict]:
        return [
            {"user_id": u, "observed_products": len(self.trainset.ur[self._user_inner(u)])}
            for u in self.sample_users
        ]

    def search_users(self, query: str, limit: int = 12) -> list[dict]:
        query = str(query).strip()
        if not query:
            return self.examples()[:limit]
        if len(query) < 4:
            return []
        found = []
        for uid in self.user_to_inner:
            if query in str(uid):
                found.append({"user_id": str(uid), "observed_products": len(self.trainset.ur[self.user_to_inner[uid]])})
                if len(found) == limit:
                    break
        return found

    def history(self, user_id: str, limit: int = 30) -> dict:
        uid = self._user_inner(user_id)
        ordered = sorted(self.trainset.ur[uid], key=lambda x: (-x[1], self.item_ids[x[0]]))
        entries = []
        for inner, score in ordered[:limit]:
            item = self.product(inner)
            item.update({"observed_score": float(score), "event": SCORE_LABELS.get(float(score), "Interacción")})
            entries.append(item)
        return {"user_id": str(user_id), "total": len(ordered), "items": entries}

    def predict(self, user_id: str, product_id: str) -> dict:
        uid = self._user_inner(user_id)
        iid = self._item_inner(product_id)
        result = self.model.predict(str(user_id), str(product_id))
        observed = {inner: rating for inner, rating in self.trainset.ur[uid]}
        return {
            "user_id": str(user_id),
            "product": self.product(iid),
            "estimated_score": round(float(result.est), 4),
            "previously_observed": iid in observed,
            "observed_score": float(observed[iid]) if iid in observed else None,
            "meaning": "Preferencia estimada de 1 a 3; NO probabilidad ni compra real.",
        }

    def recommend(self, user_id: str, top_n: int = 10) -> dict:
        uid = self._user_inner(user_id)
        seen = {iid for iid, _ in self.trainset.ur[uid]}
        user_brands, user_cats = self._user_affinities(uid)

        scores = np.asarray(
            self.trainset.global_mean + self.model.bu[uid] + self.model.bi + self.model.qi @ self.model.pu[uid],
            dtype=np.float64,
        )
        np.clip(scores, 1.0, 3.0, out=scores)
        for inner in seen:
            scores[inner] = -np.inf

        candidates = min(top_n, scores.size - len(seen))
        if candidates <= 0:
            ranking = []
        else:
            best = np.argsort(-scores, kind="stable")[:candidates]
            ranking = []
            for i, idx in enumerate(best, start=1):
                entry = self.product(int(idx))
                reasons = []
                if entry["brand"] and entry["brand"] in user_brands:
                    reasons.append(f"marca frecuente ({entry['brand']})")
                if entry["category"] and entry["category"] in user_cats:
                    reasons.append(f"categoría afín ({entry['category']})")
                entry["reason"] = (
                    "Coincide con " + " y ".join(reasons)
                    if reasons
                    else "Recomendado por patrones de clientes similares (SVD)"
                )
                entry.update({"rank": i, "estimated_score": round(float(scores[idx]), 4)})
                ranking.append(entry)

        return {
            "user_id": str(user_id),
            "observed_products": len(seen),
            "warning": "Historial muy escaso: interpretar recomendaciones con cautela." if len(seen) < 3 else None,
            "score_scale": "1=view, 2=cart, 3=purchase (señal implícita transformada)",
            "recommendations": ranking,
        }