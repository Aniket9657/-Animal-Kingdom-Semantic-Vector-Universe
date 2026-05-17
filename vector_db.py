"""
vector_db.py
Custom in-memory Vector Database for Animal Semantic Universe
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import json


class VectorRecord:
    """Represents a single vector record in the database."""
    
    def __init__(self, animal_name: str, category: str, embedding: np.ndarray):
        self.animal_name = animal_name
        self.category = category
        self.embedding = embedding
        self.vector_size = len(embedding)

    def to_dict(self) -> dict:
        return {
            "animal_name": self.animal_name,
            "category": self.category,
            "embedding": self.embedding.tolist(),
            "vector_size": self.vector_size
        }


class AnimalVectorDB:
    """
    Custom in-memory Vector Database.
    Supports add, search, cosine similarity, and export operations.
    """
    
    def __init__(self):
        self._records: List[VectorRecord] = []
        self._name_index: Dict[str, int] = {}  # name -> list index

    # ── Core Operations ──────────────────────────────────────────────────────

    def add_vector(self, animal_name: str, category: str, embedding: np.ndarray) -> bool:
        """Add or update a vector record."""
        try:
            record = VectorRecord(animal_name, category, embedding)
            if animal_name in self._name_index:
                idx = self._name_index[animal_name]
                self._records[idx] = record
            else:
                self._name_index[animal_name] = len(self._records)
                self._records.append(record)
            return True
        except Exception as e:
            print(f"[VectorDB] Error adding vector for {animal_name}: {e}")
            return False

    def search_similar(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        exclude_name: Optional[str] = None
    ) -> List[Tuple[str, str, float]]:
        """
        Search for top-k most similar vectors using cosine similarity.
        Returns list of (animal_name, category, similarity_score).
        """
        if not self._records:
            return []

        results = []
        for record in self._records:
            if exclude_name and record.animal_name == exclude_name:
                continue
            sim = self.cosine_similarity(query_vector, record.embedding)
            results.append((record.animal_name, record.category, float(sim)))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:top_k]

    def get_all_vectors(self) -> List[VectorRecord]:
        """Return all stored vector records."""
        return self._records.copy()

    def get_vector(self, animal_name: str) -> Optional[VectorRecord]:
        """Retrieve a specific record by name."""
        if animal_name in self._name_index:
            return self._records[self._name_index[animal_name]]
        return None

    # ── Math Utilities ────────────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        try:
            norm_a = np.linalg.norm(vec_a)
            norm_b = np.linalg.norm(vec_b)
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        except Exception:
            return 0.0

    def get_similarity_matrix(self) -> np.ndarray:
        """Compute full N×N cosine similarity matrix."""
        n = len(self._records)
        matrix = np.zeros((n, n))
        embeddings = np.array([r.embedding for r in self._records])
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = embeddings / norms
        matrix = normed @ normed.T
        return matrix

    def find_semantic_connections(self, threshold: float = 0.7) -> List[Tuple[str, str, float]]:
        """
        Find all animal pairs with cosine similarity above threshold.
        Returns list of (animal_a, animal_b, similarity).
        """
        connections = []
        records = self._records
        n = len(records)
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.cosine_similarity(records[i].embedding, records[j].embedding)
                if sim >= threshold:
                    connections.append((
                        records[i].animal_name,
                        records[j].animal_name,
                        float(sim)
                    ))
        return sorted(connections, key=lambda x: x[2], reverse=True)

    # ── Stats ────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return database statistics."""
        if not self._records:
            return {"total": 0}
        
        categories = {}
        for r in self._records:
            categories[r.category] = categories.get(r.category, 0) + 1

        return {
            "total": len(self._records),
            "vector_dim": self._records[0].vector_size if self._records else 0,
            "categories": categories,
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def export_to_json(self) -> str:
        """Serialize entire DB to JSON string."""
        data = [r.to_dict() for r in self._records]
        return json.dumps(data, indent=2)

    def import_from_json(self, json_str: str) -> int:
        """Load records from JSON string. Returns count loaded."""
        try:
            data = json.loads(json_str)
            loaded = 0
            for item in data:
                embedding = np.array(item["embedding"], dtype=np.float32)
                self.add_vector(item["animal_name"], item["category"], embedding)
                loaded += 1
            return loaded
        except Exception as e:
            print(f"[VectorDB] Import error: {e}")
            return 0

    def clear(self):
        """Clear all records."""
        self._records = []
        self._name_index = {}

    def __len__(self):
        return len(self._records)

    def __repr__(self):
        return f"<AnimalVectorDB records={len(self._records)}>"
