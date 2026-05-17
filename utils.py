"""
utils.py
Utility functions for Animal Vector Universe
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_animals(path: str = "data/animals.json") -> Dict:
    """Load animal data from JSON file."""
    try:
        p = Path(__file__).parent / path
        with open(p, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[Utils] Could not load animals.json: {e}")
        return _fallback_animals()


def get_all_animals_flat(data: Dict) -> List[Tuple[str, str]]:
    """Return flat list of (animal_name, category) tuples."""
    result = []
    for category, animals in data["categories"].items():
        for animal in animals:
            result.append((animal, category))
    return result


def _fallback_animals() -> Dict:
    """Minimal fallback in case JSON fails to load."""
    return {
        "categories": {
            "Amphibians": ["Frog", "Toad", "Salamander"],
            "Aquatic": ["Shark", "Dolphin", "Whale"],
            "Aerial": ["Eagle", "Falcon", "Owl"],
        },
        "category_colors": {
            "Amphibians": "#00ff88",
            "Aquatic": "#00cfff",
            "Aerial": "#ff6b9d"
        }
    }


# ── DataFrame Builder ─────────────────────────────────────────────────────────

def build_dataframe(
    animals: List[Tuple[str, str]],
    reduced_embeddings: np.ndarray,
    embeddings: np.ndarray,
    db  # AnimalVectorDB instance
) -> pd.DataFrame:
    """
    Build main visualization DataFrame.
    Includes 3D coords, vector preview, nearest neighbors.
    """
    rows = []
    for i, (animal, category) in enumerate(animals):
        x, y, z = reduced_embeddings[i]
        
        # Vector preview: first 6 values
        vec = embeddings[i][:6]
        vec_preview = "[" + ", ".join(f"{v:.3f}" for v in vec) + " ...]"

        # Nearest neighbors
        nn = db.search_similar(embeddings[i], top_k=3, exclude_name=animal)
        nn_str = "<br>".join(f"  {n} ({s:.2f})" for n, _, s in nn)

        rows.append({
            "animal": animal,
            "category": category,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "vec_preview": vec_preview,
            "nearest_neighbors": nn_str,
        })

    return pd.DataFrame(rows)


# ── Formatting Helpers ────────────────────────────────────────────────────────

def format_similarity_score(score: float) -> str:
    """Return colored badge string for similarity score."""
    if score >= 0.85:
        return f"🟢 {score:.3f}"
    elif score >= 0.70:
        return f"🟡 {score:.3f}"
    elif score >= 0.55:
        return f"🟠 {score:.3f}"
    else:
        return f"🔴 {score:.3f}"


def get_similarity_label(score: float) -> str:
    if score >= 0.90: return "Extremely Similar"
    if score >= 0.75: return "Very Similar"
    if score >= 0.60: return "Moderately Similar"
    if score >= 0.45: return "Somewhat Related"
    return "Dissimilar"


# ── Educational Content ──────────────────────────────────────────────────────

EDUCATIONAL_CONTENT = {
    "What is a Vector Embedding?": {
        "emoji": "🧮",
        "content": """
**Vector embedding** ek aisa method hai jisme words ya sentences ko **numbers ki list** mein convert kiya jata hai.

Jaise "Dog" ko model convert karta hai kuch aise:
```
[0.234, -0.891, 0.156, 0.743, ...]  ← 384 numbers!
```

Ye numbers **meaning** encode karte hain. Similar words ke vectors **similar numbers** hote hain!

**Why it matters:** Computer ko "words" samajh nahi aate, but **numbers** bahut achhe se samajh aate hain. Isliye hum words ko numbers mein convert karte hain. 🤖
"""
    },
    "How Words Become Numbers?": {
        "emoji": "🔢",
        "content": """
**Sentence Transformer** model ek neural network hai jo text ko high-dimensional space mein map karta hai.

**Process:**
1. **Tokenization** → Word ko smaller pieces mein todna
2. **Encoding** → Har token ko initial number assign karna  
3. **Attention** → Context consider karna (surrounding words)
4. **Pooling** → Sab tokens ko ek vector mein combine karna

Result: Ek 384-dimensional vector jisme word ka **poora meaning** store hota hai! 🎯
"""
    },
    "What is Cosine Similarity?": {
        "emoji": "📐",
        "content": """
**Cosine similarity** measure karta hai ki do vectors kitne **same direction** mein point karte hain.

```
similarity = cos(θ) = (A · B) / (|A| × |B|)
```

- **1.0** = Bilkul same direction = Extremely similar
- **0.5** = 60° angle = Somewhat related  
- **0.0** = 90° angle = Completely unrelated
- **-1.0** = Opposite direction = Opposite meaning

**Example:**
- "Frog" aur "Toad" → 0.89 (very similar! 🐸)
- "Eagle" aur "Shark" → 0.31 (quite different 🦅🦈)
"""
    },
    "Why Similar Words Cluster?": {
        "emoji": "🌌",
        "content": """
Jab model **millions of sentences** pe train hota hai, woh seekh leta hai ki similar context mein aane wale words similar hote hain.

**"Frog" aur "Toad"** dono:
- Amphibian hain
- Water ke paas rehte hain  
- Jumping karte hain
- Similar sentences mein appear hote hain

Isliye unke vectors **close** hote hain 3D space mein!

Ye concept **Word2Vec**, **GloVe**, aur modern **transformers** sabmein use hota hai. 🧠
"""
    },
    "What is Dimensionality Reduction?": {
        "emoji": "📊",
        "content": """
Hamara model **384-dimensional** vectors banata hai. Hum **3D** mein dekh sakte hain.

**Problem:** 384D → 3D directly possible nahi!

**Solution:** Dimensionality Reduction algorithms:

**T-SNE (t-Distributed Stochastic Neighbor Embedding)**
- Tries to keep **similar items close** in lower dimensions
- Best for **visualization**
- Computationally expensive

**PCA (Principal Component Analysis)**
- Finds **most important directions** in data
- Faster, but less "clustered" visually
- Good for preserving **global structure**

Dono mein kuch **information loss** hoti hai, but overall structure preserve hoti hai! 📉
"""
    },
    "What is a Vector Database?": {
        "emoji": "🗄️",
        "content": """
**Vector Database** ek special database hai jo vectors store karta hai aur **similarity search** karta hai.

**Normal DB:** "Find all animals where category = 'Bird'"
**Vector DB:** "Find all animals similar to 'ocean predator'"

**Popular Vector DBs:**
- **FAISS** (Facebook AI) - Our app mein use ho raha hai!
- **Pinecone** - Cloud-based
- **Weaviate** - Open source
- **ChromaDB** - Python-friendly

**Use cases:**
- Semantic Search 🔍
- Recommendation Systems 🎯
- RAG (Retrieval Augmented Generation) 🤖
- Image Search 🖼️
"""
    },
    "How Semantic Search Works?": {
        "emoji": "🔍",
        "content": """
**Semantic search** meaning-based search hai, keyword-based nahi!

**Traditional search:** "shark" → exact match dhundega
**Semantic search:** "ocean predator" → Shark, Piranha, Swordfish milenge!

**Process:**
1. Query ko **embedding** mein convert karo
2. Database mein **sab vectors** ke saath compare karo
3. **Cosine similarity** calculate karo  
4. **Top-K most similar** results return karo

**Ye powerful kyun hai?**
Query mein "ocean predator" likha but "Shark" word nahi tha, phir bhi correct result mila! 🎯

Yahi ChatGPT, Google, aur modern AI apps use karte hain!
"""
    },
}
