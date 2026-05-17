# 🌌 Animal Kingdom Semantic Vector Universe

> "ChatGPT meets  semantic  visualization."

An interactive AI-powered web application that converts animal names into high-dimensional vector embeddings and visualizes them in a **3D semantic universe** — where similar animals cluster together and categories form distinct constellations.

---

## 🚀 Quick Start

```bash
# 1. Clone or unzip the project
cd animal_vector_universe

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

App opens at `http://localhost:8501` 🎉

---

## 📁 Project Structure

```
animal_vector_universe/
│
├── app.py                 # Main Streamlit application (UI + orchestration)
├── vector_db.py           # Custom in-memory vector database
├── embedding_engine.py    # AI embedding generation + dimensionality reduction
├── visualization.py       # Plotly 3D/2D visualization builders
├── utils.py               # Utilities, data loading, educational content
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── data/
    └── animals.json       # Animal dataset (45 animals, 3 categories)
```

---

## 🏗️ Architecture

```
animals.json
     │
     ▼
SentenceTransformer (all-MiniLM-L6-v2)
     │   Generates 384-dimensional embeddings
     ▼
AnimalVectorDB (vector_db.py)
     │   In-memory cosine similarity search
     ▼
TSNE / PCA (embedding_engine.py)
     │   Reduces 384D → 3D
     ▼
Plotly 3D Scatter (visualization.py)
     │   Interactive semantic universe
     ▼
Streamlit UI (app.py)
     │   Futuristic dashboard
     ▼
User 🎯
```

---

## 🎯 Features

| Feature | Description |
|---------|-------------|
| **3D Semantic Universe** | Interactive Plotly 3D scatter with hover, zoom, rotate |
| **Semantic Search** | Type "ocean predator" → find Shark, Piranha, Swordfish |
| **Animal Comparison** | Compare any two animals with cosine similarity score |
| **Similarity Heatmap** | Full N×N cosine similarity matrix |
| **Custom Embedding Lab** | Generate embeddings for any custom word in real-time |
| **Export** | Download full vector database as JSON |
| **Educational Panel** | Hinglish explanations of all AI concepts |
| **Cluster Connections** | Semantic relationship lines between similar animals |

---

## 🧠 How Embeddings Work

1. **Text** → Tokenized into subwords
2. **Transformer layers** → Contextual attention applied
3. **Pooling** → Aggregated into single vector
4. **Result** → 384 floating-point numbers encoding meaning

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
vec = model.encode("Shark")  # → [0.234, -0.891, 0.156, ...] (384 dims)
```

---

## 🗄️ Vector Database

The `AnimalVectorDB` class provides:

```python
db = AnimalVectorDB()
db.add_vector("Shark", "Aquatic", embedding)
results = db.search_similar(query_vec, top_k=5)
sim = db.cosine_similarity(vec_a, vec_b)
matrix = db.get_similarity_matrix()
connections = db.find_semantic_connections(threshold=0.75)
json_str = db.export_to_json()
```

---

## 📐 Cosine Similarity Formula

```
similarity(A, B) = cos(θ) = (A · B) / (‖A‖ × ‖B‖)

Range: -1 (opposite) to +1 (identical)
```

---

## 🔮 Future Improvements

- [ ] UMAP dimensionality reduction
- [ ] Support for custom animal datasets via CSV upload
- [ ] Animated "galaxy rotation" view
- [ ] Vector trajectory animation (showing learning process)
- [ ] Semantic constellations (named clusters)
- [ ] Multi-language support
- [ ] FAISS approximate nearest neighbor search integration
- [ ] Comparison of multiple embedding models side by side

---

## 🛠️ Tech Stack

- **Streamlit** — Web UI framework
- **SentenceTransformers** — AI embedding generation
- **scikit-learn** — TSNE/PCA dimensionality reduction
- **Plotly** — 3D interactive visualization
- **NumPy / Pandas** — Data processing
- **FAISS** — (optional) Fast similarity search

---

## 📸 Screenshots

> Launch the app and explore the futuristic dark-mode UI!

- **Tab 1:** 3D Universe with colored clusters
- **Tab 2:** Semantic search with similarity bars
- **Tab 3:** Cosine similarity heatmap
- **Tab 4:** Custom embedding lab
- **Tab 5:** Vector export tools
- **Tab 6:** Educational panel (Hinglish)

---

*Built with ❤️ using SentenceTransformers + Streamlit*
