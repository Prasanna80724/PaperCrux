import faiss
import numpy as np
import pickle
from typing import List, Tuple

class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.id_to_metadata = {}
        self.next_id = 0

    def add(self, vectors: List[List[float]], metadatas: List[dict]):
        arr = np.array(vectors).astype("float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms
        self.index.add(arr)
        for m in metadatas:
            self.id_to_metadata[self.next_id] = m
            self.next_id += 1

    def search(self, query_vector: List[float], top_k=5) -> List[Tuple[dict, float]]:
        q = np.array([query_vector]).astype("float32")
        q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        D, I = self.index.search(q, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            results.append((self.id_to_metadata.get(int(idx), {}), float(score)))
        return results

    def save(self, file_path: str):
        payload = {
            "index_bytes": faiss.serialize_index(self.index),
            "id_to_metadata": self.id_to_metadata,
            "next_id": self.next_id,
            "dim": self.dim
        }
        with open(file_path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, file_path: str):
        with open(file_path, "rb") as f:
            payload = pickle.load(f)
        store = cls(payload["dim"])
        store.index = faiss.deserialize_index(payload["index_bytes"])
        store.id_to_metadata = payload["id_to_metadata"]
        store.next_id = payload["next_id"]
        return store
