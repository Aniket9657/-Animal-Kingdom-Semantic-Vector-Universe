"""
app.py
Animal Kingdom Semantic Vector Universe
Main Streamlit Application
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import time
from typing import Optional

# ── Page Config (must be first) ───────────────────────────────────────────────
st.set_page_config(
    page_title="Animal Semantic Universe",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local Imports ─────────────────────────────────────────────────────────────
from vector_db import AnimalVectorDB
from embedding_engine import (
    is_using_real_model,
    generate_embeddings,
    generate_single_embedding,
    reduce_dimensions,
    AVAILABLE_MODELS,
    get_model_info,
)
from visualization import (
    build_3d_scatter,
    build_similarity_heatmap,
    build_category_bar,
)
from utils import (
    load_animals,
    get_all_animals_flat,
    build_dataframe,
    format_similarity_score,
    get_similarity_label,
    EDUCATIONAL_CONTENT,
)

# ── CSS Injection ─────────────────────────────────────────────────────────────

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}
.stApp {
    background: #070b16;
    background-image:
        radial-gradient(ellipse at 20% 20%, rgba(0,180,255,0.06) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 80%, rgba(0,255,136,0.05) 0%, transparent 50%),
        radial-gradient(ellipse at 60% 10%, rgba(255,107,157,0.04) 0%, transparent 40%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(8,13,28,0.95) !important;
    border-right: 1px solid rgba(0,180,255,0.15);
}

/* ── Main Title ── */
.universe-title {
    font-family: 'Orbitron', monospace;
    font-size: 2.2rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00cfff 0%, #00ff88 50%, #ff6b9d 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 2px;
    text-align: center;
    margin-bottom: 0;
    line-height: 1.2;
}
.universe-subtitle {
    text-align: center;
    color: rgba(180,200,255,0.6);
    font-size: 0.85rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    font-family: 'Orbitron', monospace;
    margin-bottom: 1.5rem;
}

/* ── Metric Cards ── */
.metric-card {
    background: rgba(15, 22, 45, 0.8);
    border: 1px solid rgba(0,180,255,0.2);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    backdrop-filter: blur(8px);
    transition: border-color 0.3s;
}
.metric-card:hover {
    border-color: rgba(0,255,136,0.4);
}
.metric-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00cfff;
}
.metric-label {
    font-size: 0.75rem;
    color: rgba(180,200,255,0.6);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 2px;
}

/* ── Section Headers ── */
.section-header {
    font-family: 'Orbitron', monospace;
    font-size: 1rem;
    color: #00cfff;
    letter-spacing: 3px;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0,180,255,0.2);
    padding-bottom: 6px;
    margin: 1.5rem 0 1rem 0;
}

/* ── Result Cards ── */
.result-card {
    background: rgba(15, 22, 45, 0.85);
    border: 1px solid rgba(0,180,255,0.15);
    border-left: 3px solid;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    backdrop-filter: blur(6px);
    transition: all 0.2s;
}
.result-card:hover {
    background: rgba(20, 32, 65, 0.95);
    transform: translateX(3px);
}

/* ── Edu Card ── */
.edu-card {
    background: rgba(10,16,35,0.9);
    border: 1px solid rgba(0,255,136,0.15);
    border-radius: 10px;
    padding: 1.2rem;
    margin: 0.6rem 0;
}

/* ── Similarity Bar ── */
.sim-bar-track {
    background: rgba(255,255,255,0.1);
    border-radius: 4px;
    height: 6px;
    margin-top: 4px;
}
.sim-bar-fill {
    height: 6px;
    border-radius: 4px;
    background: linear-gradient(90deg, #003366, #00cfff);
    transition: width 0.5s ease;
}

/* ── Tab overrides ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(8,13,28,0.8);
    border-bottom: 1px solid rgba(0,180,255,0.15);
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Orbitron', monospace;
    font-size: 0.7rem;
    letter-spacing: 1px;
    color: rgba(180,200,255,0.6);
    padding: 8px 14px;
}
.stTabs [aria-selected="true"] {
    color: #00cfff !important;
    background: rgba(0,180,255,0.08) !important;
    border-bottom: 2px solid #00cfff !important;
}

/* ── Sidebar Labels ── */
.sidebar-label {
    font-family: 'Orbitron', monospace;
    font-size: 0.65rem;
    color: rgba(0,180,255,0.8);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 4px;
}

/* ── Spinner ── */
.stSpinner > div {
    border-top-color: #00cfff !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #070b16; }
::-webkit-scrollbar-thumb { background: rgba(0,180,255,0.3); border-radius: 3px; }

/* Star field background */
.stars-bg {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0;
    background-image:
        radial-gradient(1px 1px at 10% 20%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1px 1px at 30% 60%, rgba(255,255,255,0.3) 0%, transparent 100%),
        radial-gradient(1px 1px at 70% 15%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1px 1px at 90% 80%, rgba(255,255,255,0.3) 0%, transparent 100%),
        radial-gradient(1px 1px at 50% 40%, rgba(255,255,255,0.2) 0%, transparent 100%);
}
</style>
""", unsafe_allow_html=True)


# ── Session State Init ────────────────────────────────────────────────────────

def init_session_state():
    defaults = {
        "db": None,
        "embeddings": None,
        "reduced_coords": None,
        "df": None,
        "animals_flat": None,
        "initialized": False,
        "current_model": None,
        "current_method": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Data Initialization ───────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cached_embeddings(model_name: str, animal_texts: tuple) -> np.ndarray:
    """Cache embeddings per model."""
    texts = list(animal_texts)
    embs = generate_embeddings(texts, model_name=model_name, show_progress=False)
    return embs


def initialize_universe(model_name: str, reduction_method: str):
    """Load animals, generate embeddings, build DB and reduce dimensions."""
    data = load_animals()
    animals_flat = get_all_animals_flat(data)
    animal_names = [a for a, _ in animals_flat]

    # Generate embeddings (cached)
    with st.spinner("🧠 Generating embeddings from AI model..."):
        embs = cached_embeddings(model_name, tuple(animal_names))

    if embs is None:
        st.error("Failed to generate embeddings. Check model installation.")
        return False

    # Build vector DB
    db = AnimalVectorDB()
    for (name, cat), emb in zip(animals_flat, embs):
        db.add_vector(name, cat, emb)

    # Dimensionality reduction
    with st.spinner(f"📊 Running {reduction_method} dimensionality reduction..."):
        reduced = reduce_dimensions(embs, method=reduction_method, n_components=3)

    # Build DataFrame
    df = build_dataframe(animals_flat, reduced, embs, db)

    # Store in session
    st.session_state.db = db
    st.session_state.embeddings = embs
    st.session_state.reduced_coords = reduced
    st.session_state.df = df
    st.session_state.animals_flat = animals_flat
    st.session_state.initialized = True
    st.session_state.current_model = model_name
    st.session_state.current_method = reduction_method

    return True


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
<div style="text-align:center; padding:1rem 0 0.5rem">
  <div style="font-family:'Orbitron',monospace; font-size:1.1rem; color:#00cfff; letter-spacing:3px">🌌 VECTOR UNIVERSE</div>
  <div style="font-size:0.65rem; color:rgba(180,200,255,0.5); letter-spacing:2px; margin-top:4px">CONTROL PANEL</div>
</div>
<hr style="border:none; border-top:1px solid rgba(0,180,255,0.15); margin:0.8rem 0">
""", unsafe_allow_html=True)

        # Model selector
        st.markdown('<div class="sidebar-label">🤖 Embedding Model</div>', unsafe_allow_html=True)
        model_options = list(AVAILABLE_MODELS.keys())
        model_name = st.selectbox(
            "", model_options,
            format_func=lambda x: f"{x} {AVAILABLE_MODELS[x]['speed']}",
            label_visibility="collapsed"
        )
        info = get_model_info(model_name)
        st.caption(f"📐 {info['dims']} dims  •  {info['description'][:50]}...")

        st.markdown("---")

        # Reduction method
        st.markdown('<div class="sidebar-label">📊 Reduction Method</div>', unsafe_allow_html=True)
        reduction_method = st.selectbox(
            "", ["TSNE", "PCA"],
            label_visibility="collapsed"
        )

        st.markdown("---")

        # Visual controls
        st.markdown('<div class="sidebar-label">🎨 Visual Controls</div>', unsafe_allow_html=True)
        show_labels = st.toggle("Show Animal Labels", value=True)
        dark_mode = st.toggle("Dark Mode", value=True)
        show_connections = st.toggle("Show Connections", value=True)

        st.markdown("---")

        # Similarity threshold
        st.markdown('<div class="sidebar-label">🔗 Connection Threshold</div>', unsafe_allow_html=True)
        sim_threshold = st.slider("", 0.5, 0.99, 0.75, 0.01, label_visibility="collapsed")

        st.markdown("---")

        # Search
        st.markdown('<div class="sidebar-label">🔍 Search Animal</div>', unsafe_allow_html=True)
        search_animal = st.text_input("", placeholder="e.g. Shark, Eagle...", label_visibility="collapsed")

        st.markdown("---")

        # Rebuild button
        rebuild = st.button("⚡ REBUILD UNIVERSE", use_container_width=True, type="primary")

        st.markdown("""
<div style="margin-top:1.5rem; text-align:center; font-size:0.65rem; color:rgba(180,200,255,0.3); letter-spacing:1px; font-family:'Orbitron',monospace">
SEMANTIC VECTOR UNIVERSE v1.0<br>Powered by SentenceTransformers
</div>
""", unsafe_allow_html=True)

    return {
        "model_name": model_name,
        "reduction_method": reduction_method,
        "show_labels": show_labels,
        "dark_mode": dark_mode,
        "show_connections": show_connections,
        "sim_threshold": sim_threshold,
        "search_animal": search_animal,
        "rebuild": rebuild,
    }


# ── Metric Cards ──────────────────────────────────────────────────────────────

def render_metrics(db: AnimalVectorDB, model_name: str, method: str):
    stats = db.get_stats()
    info = get_model_info(model_name)
    
    cols = st.columns(5)
    metrics = [
        ("🐾", str(stats["total"]), "Total Vectors"),
        ("📐", str(info.get("dims", 384)), "Vector Dims"),
        ("🗄️", "3", "Categories"),
        ("🔗", "Active", "Vector DB"),
        ("⚡", method, "Reduction"),
    ]
    for col, (icon, val, label) in zip(cols, metrics):
        with col:
            st.markdown(f"""
<div class="metric-card">
  <div style="font-size:1.3rem">{icon}</div>
  <div class="metric-value">{val}</div>
  <div class="metric-label">{label}</div>
</div>
""", unsafe_allow_html=True)


# ── 3D Universe Tab ───────────────────────────────────────────────────────────

def render_universe_tab(opts: dict):
    db = st.session_state.db
    df = st.session_state.df
    embs = st.session_state.embeddings
    animals_flat = st.session_state.animals_flat

    # Find highlight animal
    highlight = None
    if opts["search_animal"]:
        query = opts["search_animal"].strip().title()
        if query in df["animal"].values:
            highlight = query
        else:
            st.warning(f"'{opts['search_animal']}' not found. Showing all animals.")

    # Get connections
    connections = None
    if opts["show_connections"]:
        connections = db.find_semantic_connections(threshold=opts["sim_threshold"])

    fig = build_3d_scatter(
        df,
        connections=connections,
        show_labels=opts["show_labels"],
        highlight_animal=highlight,
        dark_mode=opts["dark_mode"]
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

    if connections:
        st.markdown(f"""
<div style="text-align:center; font-size:0.75rem; color:rgba(0,180,255,0.6); font-family:'Orbitron',monospace; letter-spacing:2px; margin-top:-1rem">
  🔗 {len(connections)} SEMANTIC CONNECTIONS  •  THRESHOLD: {opts['sim_threshold']:.2f}
</div>
""", unsafe_allow_html=True)


# ── Similarity Search Tab ─────────────────────────────────────────────────────

def render_search_tab(opts: dict):
    db = st.session_state.db
    embs_array = st.session_state.embeddings
    animals_flat = st.session_state.animals_flat

    st.markdown('<div class="section-header">🔍 Semantic Similarity Search</div>', unsafe_allow_html=True)
    st.markdown("""
<div style="color:rgba(180,200,255,0.7); font-size:0.9rem; margin-bottom:1rem">
Type any concept, phrase, or animal name. The AI will find the most semantically similar animals in the universe.
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("", placeholder="🌊 ocean predator  |  🌲 forest creature  |  🐸 amphibian jumper",
                               label_visibility="collapsed")
    with col2:
        top_k = st.selectbox("", [3, 5, 7, 10], index=1, label_visibility="collapsed")

    if query:
        with st.spinner("🧠 Generating query embedding..."):
            q_emb = generate_single_embedding(query, model_name=opts["model_name"])

        if q_emb is not None:
            results = db.search_similar(q_emb, top_k=top_k)

            st.markdown(f"""
<div style="font-family:'Orbitron',monospace; font-size:0.7rem; color:rgba(0,255,136,0.7); 
     letter-spacing:2px; margin: 1rem 0 0.8rem; text-transform:uppercase">
  ✅ Top {len(results)} matches for: "{query}"
</div>
""", unsafe_allow_html=True)

            cat_colors = {"Amphibians": "#00ff88", "Aquatic": "#00cfff", "Aerial": "#ff6b9d"}

            for i, (name, category, score) in enumerate(results):
                color = cat_colors.get(category, "#888")
                bar_width = int(score * 100)
                rank_icon = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"
                label = get_similarity_label(score)

                st.markdown(f"""
<div class="result-card" style="border-left-color:{color}">
  <div style="display:flex; justify-content:space-between; align-items:center">
    <div>
      <span style="font-size:1.2rem">{rank_icon}</span>
      <span style="font-family:'Orbitron',monospace; font-size:1rem; color:#fff; margin-left:8px">{name}</span>
      <span style="font-size:0.75rem; color:{color}; margin-left:8px">● {category}</span>
    </div>
    <div style="text-align:right">
      <div style="font-family:'Orbitron',monospace; font-size:1rem; color:{color}">{score:.4f}</div>
      <div style="font-size:0.7rem; color:rgba(180,200,255,0.5)">{label}</div>
    </div>
  </div>
  <div class="sim-bar-track">
    <div class="sim-bar-fill" style="width:{bar_width}%; background:linear-gradient(90deg, #003366, {color})"></div>
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Animal-to-Animal Comparison ──
    st.markdown("---")
    st.markdown('<div class="section-header">⚖️ Compare Two Animals</div>', unsafe_allow_html=True)

    all_names = [a for a, _ in animals_flat]
    c1, c2 = st.columns(2)
    with c1:
        a1 = st.selectbox("Animal A", all_names, index=0)
    with c2:
        a2 = st.selectbox("Animal B", all_names, index=5)

    if a1 and a2:
        rec1 = st.session_state.db.get_vector(a1)
        rec2 = st.session_state.db.get_vector(a2)
        if rec1 and rec2:
            sim = db.cosine_similarity(rec1.embedding, rec2.embedding)
            label = get_similarity_label(sim)
            bar = int(sim * 100)
            color = "#00ff88" if sim > 0.75 else "#00cfff" if sim > 0.55 else "#ff6b9d"

            st.markdown(f"""
<div style="background:rgba(15,22,45,0.85); border:1px solid rgba(0,180,255,0.2); border-radius:12px; padding:1.5rem; text-align:center; margin-top:1rem">
  <div style="font-family:'Orbitron',monospace; font-size:0.75rem; color:rgba(180,200,255,0.5); letter-spacing:2px">COSINE SIMILARITY</div>
  <div style="font-size:3rem; font-family:'Orbitron',monospace; color:{color}; font-weight:900; margin:0.5rem 0">{sim:.4f}</div>
  <div style="color:{color}; font-size:1rem; letter-spacing:2px; margin-bottom:1rem">{label}</div>
  <div style="background:rgba(255,255,255,0.08); border-radius:6px; height:10px; margin:0 2rem">
    <div style="height:10px; border-radius:6px; width:{bar}%; background:linear-gradient(90deg, #003366, {color}); transition:width 0.5s"></div>
  </div>
  <div style="margin-top:1rem; font-size:0.8rem; color:rgba(180,200,255,0.5)">
    <span style="color:#fff">{a1}</span> ↔ <span style="color:#fff">{a2}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Analysis Tab ──────────────────────────────────────────────────────────────

def render_analysis_tab(opts: dict):
    db = st.session_state.db
    df = st.session_state.df

    st.markdown('<div class="section-header">📊 Clustering Analysis</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        # Heatmap
        st.markdown("##### Cosine Similarity Heatmap")
        records = db.get_all_vectors()
        names = [r.animal_name for r in records]
        sim_matrix = db.get_similarity_matrix()
        fig_heat = build_similarity_heatmap(sim_matrix, names, dark_mode=opts["dark_mode"])
        st.plotly_chart(fig_heat, use_container_width=True)

    with c2:
        # Category stats
        st.markdown("##### Category Distribution")
        fig_bar = build_category_bar(df, dark_mode=opts["dark_mode"])
        st.plotly_chart(fig_bar, use_container_width=True)

        # Top connections
        st.markdown("##### Strongest Connections")
        conns = db.find_semantic_connections(threshold=0.6)[:8]
        if conns:
            for a1, a2, sim in conns:
                bar = int(sim * 100)
                st.markdown(f"""
<div style="display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.8rem">
  <span style="color:#00cfff; width:90px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap">{a1}</span>
  <span style="color:rgba(180,200,255,0.4)">↔</span>
  <span style="color:#00ff88; width:90px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap">{a2}</span>
  <div style="flex:1; background:rgba(255,255,255,0.08); border-radius:3px; height:5px">
    <div style="width:{bar}%; height:5px; border-radius:3px; background:linear-gradient(90deg,#003366,#00cfff)"></div>
  </div>
  <span style="font-family:'Orbitron',monospace; font-size:0.7rem; color:#fff; width:40px">{sim:.3f}</span>
</div>
""", unsafe_allow_html=True)

    # Intra-category stats
    st.markdown("---")
    st.markdown('<div class="section-header">📐 Intra-Category Statistics</div>', unsafe_allow_html=True)

    categories = df["category"].unique()
    cols = st.columns(len(categories))
    cat_colors = {"Amphibians": "#00ff88", "Aquatic": "#00cfff", "Aerial": "#ff6b9d"}
    records = db.get_all_vectors()

    for col, cat in zip(cols, categories):
        cat_records = [r for r in records if r.category == cat]
        if len(cat_records) < 2:
            continue
        sims = []
        for i in range(len(cat_records)):
            for j in range(i + 1, len(cat_records)):
                s = db.cosine_similarity(cat_records[i].embedding, cat_records[j].embedding)
                sims.append(s)
        avg = np.mean(sims)
        mx = np.max(sims)
        mn = np.min(sims)
        color = cat_colors.get(cat, "#888")
        with col:
            st.markdown(f"""
<div class="metric-card" style="border-color:rgba({','.join(str(int(c, 16)) for c in [color[1:3], color[3:5], color[5:7]])},0.3)">
  <div style="font-family:'Orbitron',monospace; font-size:0.9rem; color:{color}; margin-bottom:0.5rem">{cat}</div>
  <div style="font-size:0.8rem; color:rgba(180,200,255,0.7)">Avg Sim: <b style="color:{color}">{avg:.3f}</b></div>
  <div style="font-size:0.8rem; color:rgba(180,200,255,0.7)">Max: <b>{mx:.3f}</b>  Min: <b>{mn:.3f}</b></div>
  <div style="font-size:0.75rem; color:rgba(180,200,255,0.5)">{len(cat_records)} animals</div>
</div>
""", unsafe_allow_html=True)


# ── Export Tab ────────────────────────────────────────────────────────────────

def render_export_tab():
    db = st.session_state.db
    st.markdown('<div class="section-header">💾 Export & Database Tools</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Export Vectors as JSON")
        json_data = db.export_to_json()
        st.download_button(
            "⬇️ Download vector_database.json",
            data=json_data,
            file_name="animal_vector_database.json",
            mime="application/json",
            use_container_width=True
        )
        st.markdown("#### Vector Preview")
        rec = db.get_vector("Eagle")
        if rec:
            vec_str = np.array2string(rec.embedding[:12], precision=4, separator=", ")
            st.code(f"Eagle embedding (first 12 dims):\n{vec_str}...", language="text")

    with c2:
        st.markdown("#### Import Vector Database")
        uploaded = st.file_uploader("Upload vector_database.json", type=["json"])
        if uploaded:
            json_str = uploaded.read().decode("utf-8")
            loaded = db.import_from_json(json_str)
            st.success(f"✅ Loaded {loaded} vectors from file!")

        st.markdown("#### Database Stats")
        stats = db.get_stats()
        st.json(stats)


# ── Custom Embedding Tab ──────────────────────────────────────────────────────

def render_custom_tab(opts: dict):
    db = st.session_state.db
    st.markdown('<div class="section-header">🧪 Custom Embedding Lab</div>', unsafe_allow_html=True)
    st.markdown("""
<div style="color:rgba(180,200,255,0.7); margin-bottom:1rem">
Generate real-time embeddings for any word or phrase and compare with animals.
</div>
""", unsafe_allow_html=True)

    custom_text = st.text_input("Enter any word or phrase:", placeholder="cave dweller, flying hunter, water ghost...")

    if custom_text:
        with st.spinner("⚡ Generating embedding..."):
            emb = generate_single_embedding(custom_text, model_name=opts["model_name"])

        if emb is not None:
            # Show vector info
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
<div class="metric-card">
  <div class="metric-value">{len(emb)}</div>
  <div class="metric-label">Vector Dimensions</div>
</div>
""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
<div class="metric-card">
  <div class="metric-value">{emb.mean():.4f}</div>
  <div class="metric-label">Mean Value</div>
</div>
""", unsafe_allow_html=True)

            # Vector preview chart
            import plotly.graph_objects as go
            sample = emb[:50]
            fig = go.Figure(go.Bar(
                x=list(range(50)),
                y=sample,
                marker_color=["#00cfff" if v > 0 else "#ff6b9d" for v in sample],
                marker_line_width=0
            ))
            fig.update_layout(
                title=f'First 50 dimensions of "{custom_text}"',
                paper_bgcolor="#0a0e1a",
                plot_bgcolor="#0a0e1a",
                font=dict(color="#e0e8ff", family="Rajdhani"),
                height=200,
                margin=dict(l=20, r=20, t=40, b=20),
                showlegend=False,
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="#1a2040"),
                title_font=dict(size=12)
            )
            st.plotly_chart(fig, use_container_width=True)

            # Similarity to all animals
            results = db.search_similar(emb, top_k=8)
            st.markdown(f"**Top 8 most similar animals to '{custom_text}':**")
            
            cat_colors = {"Amphibians": "#00ff88", "Aquatic": "#00cfff", "Aerial": "#ff6b9d"}
            for name, cat, score in results:
                color = cat_colors.get(cat, "#888")
                bar = int(score * 100)
                st.markdown(f"""
<div style="display:flex; align-items:center; gap:10px; padding:4px 0; font-size:0.85rem">
  <span style="width:130px; color:#fff; font-weight:600">{name}</span>
  <span style="color:{color}; font-size:0.75rem; width:90px">{cat}</span>
  <div style="flex:1; background:rgba(255,255,255,0.08); border-radius:3px; height:6px">
    <div style="width:{bar}%; height:6px; border-radius:3px; background:linear-gradient(90deg,#003366,{color})"></div>
  </div>
  <span style="font-family:'Orbitron',monospace; font-size:0.75rem; color:{color}; width:50px">{score:.3f}</span>
</div>
""", unsafe_allow_html=True)


# ── Education Tab ─────────────────────────────────────────────────────────────

def render_education_tab():
    st.markdown('<div class="section-header">📚 Learn: How Vector Embeddings Work</div>', unsafe_allow_html=True)
    st.markdown("""
<div style="color:rgba(180,200,255,0.7); font-size:0.9rem; margin-bottom:1.5rem">
Simple Hinglish mein samjhein — Vector Embeddings, Cosine Similarity, aur Semantic Search kaise kaam karta hai.
</div>
""", unsafe_allow_html=True)

    for title, content in EDUCATIONAL_CONTENT.items():
        with st.expander(f"{content['emoji']}  {title}", expanded=False):
            st.markdown(f"""
<div class="edu-card">
{content['content']}
</div>
""", unsafe_allow_html=True)


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    inject_css()
    init_session_state()

    # Title
    st.markdown("""
<div class="universe-title">🌌 ANIMAL SEMANTIC VECTOR UNIVERSE</div>
<div class="universe-subtitle">AI-Powered Vector Database Visualization</div>
""", unsafe_allow_html=True)

    # Sidebar
    opts = render_sidebar()

    # Model status banner
    if not is_using_real_model(opts["model_name"]):
        st.info(
            "ℹ️ **Demo Mode** — HuggingFace model not loaded (no internet / first run). "
            "Using deterministic pseudo-embeddings so clustering is visible. "
            "Install `sentence-transformers` and run with internet access for real AI embeddings.",
            icon="🤖"
        )

    # Check if rebuild needed
    needs_rebuild = (
        not st.session_state.initialized or
        opts["rebuild"] or
        st.session_state.current_model != opts["model_name"] or
        st.session_state.current_method != opts["reduction_method"]
    )

    if needs_rebuild:
        with st.container():
            st.markdown("""
<div style="text-align:center; padding:2rem; background:rgba(15,22,45,0.7); border-radius:12px; border:1px solid rgba(0,180,255,0.2); margin-bottom:1rem">
  <div style="font-family:'Orbitron',monospace; font-size:1.1rem; color:#00cfff; letter-spacing:3px">⚡ INITIALIZING UNIVERSE</div>
  <div style="color:rgba(180,200,255,0.6); margin-top:8px">Loading AI model and computing embeddings...</div>
</div>
""", unsafe_allow_html=True)
            success = initialize_universe(opts["model_name"], opts["reduction_method"])
            if success:
                st.rerun()
            else:
                st.error("Failed to initialize. Please check that sentence-transformers is installed.")
                return

    if not st.session_state.initialized:
        return

    # Metrics
    render_metrics(st.session_state.db, opts["model_name"], opts["reduction_method"])
    st.markdown("")

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🌌  UNIVERSE",
        "🔍  SEARCH",
        "📊  ANALYSIS",
        "🧪  LAB",
        "💾  EXPORT",
        "📚  LEARN",
    ])

    with tab1:
        render_universe_tab(opts)
    with tab2:
        render_search_tab(opts)
    with tab3:
        render_analysis_tab(opts)
    with tab4:
        render_custom_tab(opts)
    with tab5:
        render_export_tab()
    with tab6:
        render_education_tab()


if __name__ == "__main__":
    main()
