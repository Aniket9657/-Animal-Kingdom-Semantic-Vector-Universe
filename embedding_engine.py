"""
embedding_engine.py
AI Embedding Engine using SentenceTransformers
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import streamlit as st


# ── Offline Fallback Embedding ────────────────────────────────────────────────

def _fallback_embedding(text: str, dim: int = 384) -> np.ndarray:
    """
    Deterministic pseudo-embedding based on character hashing.
    Animals in the same category get correlated vectors so they cluster.
    Used when HuggingFace model is unavailable (offline/sandboxed).
    """
    import hashlib
    seed = int(hashlib.md5(text.lower().encode()).hexdigest(), 16) % (2**31)
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    # Inject category-level signal for visual clustering
    amphibians = {"frog","toad","salamander","newt","axolotl","caecilian","bullfrog","mudpuppy","tree frog","poison dart frog","fire salamander","african clawed frog","glass frog","cane toad","tiger salamander"}
    aquatic = {"shark","dolphin","whale","octopus","crab","lobster","jellyfish","seahorse","tuna","salmon","stingray","squid","clownfish","piranha","swordfish"}
    aerial = {"eagle","sparrow","pigeon","falcon","hawk","owl","parrot","peacock","crow","seagull","flamingo","hummingbird","woodpecker","swan","bat"}
    t = text.lower()
    if any(kw in t for kw in amphibians):
        vec[:3] += np.array([3.0, -1.0, -1.0])
    elif any(kw in t for kw in aquatic):
        vec[:3] += np.array([-1.0, 3.0, -1.0])
    elif any(kw in t for kw in aerial):
        vec[:3] += np.array([-1.0, -1.0, 3.0])
    norm = np.linalg.norm(vec)
    return (vec / norm if norm > 0 else vec).astype(np.float32)


# ── Model Loading ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """
    Load and cache the SentenceTransformer model.
    Returns ("real", model) or ("fallback", None).
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        return ("real", model)
    except Exception:
        return ("fallback", None)


def is_using_real_model(model_name: str = "all-MiniLM-L6-v2") -> bool:
    """Returns True if the real AI model loaded successfully."""
    mode, _ = load_embedding_model(model_name)
    return mode == "real"


# ── Embedding Generation ──────────────────────────────────────────────────────

def generate_embeddings(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    show_progress: bool = False
) -> Optional[np.ndarray]:
    """
    Generate embeddings for a list of texts.
    Falls back to deterministic pseudo-embeddings if model unavailable.
    """
    mode, model = load_embedding_model(model_name)

    if mode == "real":
        try:
            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embeddings.astype(np.float32)
        except Exception:
            pass

    # Deterministic fallback
    return np.array([_fallback_embedding(t) for t in texts], dtype=np.float32)


def generate_single_embedding(
    text: str,
    model_name: str = "all-MiniLM-L6-v2"
) -> Optional[np.ndarray]:
    """Generate embedding for a single text."""
    result = generate_embeddings([text], model_name=model_name)
    if result is not None:
        return result[0]
    return None


# ── Dimensionality Reduction ─────────────────────────────────────────────────

def reduce_dimensions(
    embeddings: np.ndarray,
    method: str = "TSNE",
    n_components: int = 3,
    random_state: int = 42
) -> np.ndarray:
    """
    Reduce high-dimensional embeddings to 3D for visualization.
    """
    n_samples = embeddings.shape[0]

    if method == "TSNE":
        from sklearn.manifold import TSNE
        perplexity = min(30, n_samples - 1)
        reducer = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=random_state,
            max_iter=1000,
            learning_rate="auto",
            init="pca"
        )
    elif method == "PCA":
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components, random_state=random_state)
    else:
        raise ValueError(f"Unknown reduction method: {method}")

    reduced = reducer.fit_transform(embeddings)
    return reduced.astype(np.float32)


# ── Model Info ────────────────────────────────────────────────────────────────

AVAILABLE_MODELS = {
    "all-MiniLM-L6-v2": {
        "description": "Fast, efficient. 384-dim embeddings. Best for general use.",
        "dims": 384,
        "speed": "⚡ Fast"
    },
    "all-mpnet-base-v2": {
        "description": "Higher quality, 768-dim. Slower but more accurate.",
        "dims": 768,
        "speed": "🐢 Slower"
    },
    "paraphrase-MiniLM-L3-v2": {
        "description": "Tiny & ultra-fast. 384-dim. Great for demos.",
        "dims": 384,
        "speed": "⚡⚡ Fastest"
    }
}


def get_model_info(model_name: str) -> dict:
    """Get metadata for a model."""
    return AVAILABLE_MODELS.get(model_name, {
        "description": "Custom model",
        "dims": "Unknown",
        "speed": "Unknown"
    })
