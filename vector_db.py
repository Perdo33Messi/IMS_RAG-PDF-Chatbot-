from __future__ import annotations

from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


class QdrantStorage:
    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection: str = "docs",
        dim: int = 3072,
    ):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("upsert: ids/vectors/payloads length mismatch")

        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: List[float], top_k: int = 5) -> Dict[str, List[str]]:
        # 新 API：query_points。但不同版本返回结构不一致，需要兼容处理
        resp = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        # ---- normalize "resp" -> points list ----
        # Case A: resp is tuple: (points, next_page_offset)
        if isinstance(resp, tuple):
            points = resp[0]
        # Case B: resp is an object with .points (common)
        elif hasattr(resp, "points"):
            points = resp.points
        # Case C: resp is already a list/iterable of points
        else:
            points = resp

        contexts: List[str] = []
        sources_set = set()

        for p in points:
            # Some versions may wrap each point as a tuple as well
            if isinstance(p, tuple):
                p = p[0]

            payload = getattr(p, "payload", None) or {}

            text = payload.get("text", "")
            source = payload.get("source", "")

            if text:
                contexts.append(text)
            if source:
                sources_set.add(source)

        return {"contexts": contexts, "sources": list(sources_set)}
