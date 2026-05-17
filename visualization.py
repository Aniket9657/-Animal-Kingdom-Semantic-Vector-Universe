"""
visualization.py
3D Plotly Visualization for Animal Semantic Universe
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict, Optional, Tuple


# ── Color Palette ─────────────────────────────────────────────────────────────

CATEGORY_COLORS = {
    "Amphibians": "#00ff88",
    "Aquatic":    "#00cfff",
    "Aerial":     "#ff6b9d",
}

DARK_BG = "#0a0e1a"
GRID_COLOR = "#1a2040"


# ── Main 3D Plot ──────────────────────────────────────────────────────────────

# ── Main 3D Plot ──────────────────────────────────────────────────────────────

def build_3d_scatter(
    df: pd.DataFrame,
    connections: Optional[List[Tuple[str, str, float]]] = None,
    show_labels: bool = True,
    highlight_animal: Optional[str] = None,
    dark_mode: bool = True
) -> go.Figure:
    """
    Build the main 3D semantic universe scatter plot.
    """
    bg_color = DARK_BG if dark_mode else "#f0f4ff"
    text_color = "#e0e8ff" if dark_mode else "#1a1a2e"
    grid_col = GRID_COLOR if dark_mode else "#d0d8f0"

    fig = go.Figure()

    # Draw connection lines first
    if connections:
        _add_connection_lines(fig, df, connections, dark_mode)

    # Draw points per category
    for category, base_color in CATEGORY_COLORS.items():
        cat_df = df[df["category"] == category].copy()
        if cat_df.empty:
            continue

        marker_colors = []
        sizes = []

        for animal in cat_df["animal"]:
            if highlight_animal and animal == highlight_animal:
                sizes.append(20)
                alpha = 1.0
            elif highlight_animal:
                sizes.append(8)
                alpha = 0.4
            else:
                sizes.append(11)
                alpha = 0.92

            # Hex to RGBA
            r = int(base_color[1:3], 16)
            g = int(base_color[3:5], 16)
            b = int(base_color[5:7], 16)
            marker_colors.append(f'rgba({r},{g},{b},{alpha})')

        # Hover texts
        hover_texts = []
        for _, row in cat_df.iterrows():
            vec_preview = row.get("vec_preview", "")
            neighbors = row.get("nearest_neighbors", "")
            hover_texts.append(
                f"<b style='font-size:14px'>{row['animal']}</b><br>"
                f"<span style='color:{base_color}'>● {row['category']}</span><br>"
                f"──────────────────<br>"
                f"<b>Vector Preview:</b><br>{vec_preview}<br>"
                f"<b>Nearest Neighbors:</b><br>{neighbors}"
            )

        scatter = go.Scatter3d(
            x=cat_df["x"],
            y=cat_df["y"],
            z=cat_df["z"],
            mode="markers+text" if show_labels else "markers",
            name=category,
            text=cat_df["animal"] if show_labels else None,
            textposition="top center",
            textfont=dict(size=9, color=base_color, family="Orbitron, monospace"),
            marker=dict(
                size=sizes,
                color=marker_colors,
                symbol="circle",
                line=dict(width=1, color="rgba(255,255,255,0.3)"),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            hoverlabel=dict(
                bgcolor="#0d1b2a",
                font_color="#e0e8ff",
                font_size=12,
                bordercolor=base_color
            )
        )
        fig.add_trace(scatter)

        # Glow halo for highlighted animal
        if highlight_animal and highlight_animal in cat_df["animal"].values:
            hl = cat_df[cat_df["animal"] == highlight_animal].iloc[0]
            r = int(base_color[1:3], 16)
            g = int(base_color[3:5], 16)
            b = int(base_color[5:7], 16)
            fig.add_trace(go.Scatter3d(
                x=[hl["x"]], y=[hl["y"]], z=[hl["z"]],
                mode="markers",
                marker=dict(size=28, color=f'rgba({r},{g},{b},0.15)', symbol="circle"),
                showlegend=False,
                hoverinfo="skip"
            ))

    # Layout
    fig.update_layout(
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            bgcolor="rgba(10,14,26,0.7)",
            font=dict(color=text_color, size=12, family="Orbitron, monospace"),
            bordercolor="#1a2040",
            borderwidth=1,
            x=0.01, y=0.99
        ),
        scene=dict(
            bgcolor=bg_color,
            xaxis=dict(showgrid=True, gridcolor=grid_col, showticklabels=False, title="", zeroline=False, backgroundcolor=bg_color),
            yaxis=dict(showgrid=True, gridcolor=grid_col, showticklabels=False, title="", zeroline=False, backgroundcolor=bg_color),
            zaxis=dict(showgrid=True, gridcolor=grid_col, showticklabels=False, title="", zeroline=False, backgroundcolor=bg_color),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2), up=dict(x=0, y=0, z=1)),
        ),
        font=dict(family="Orbitron, monospace", color=text_color),
        height=620,
    )

    return fig


def _add_connection_lines(
    fig: go.Figure,
    df: pd.DataFrame,
    connections: List[Tuple[str, str, float]],
    dark_mode: bool
):
    """Add semantic connection lines between similar animals."""
    pos = df.set_index("animal")[["x", "y", "z"]].to_dict("index")
    
    for a1, a2, sim in connections:
        if a1 not in pos or a2 not in pos:
            continue
        p1, p2 = pos[a1], pos[a2]
        alpha = max(0.1, min(0.6, (sim - 0.6) * 2))
        color = f"rgba(180, 220, 255, {alpha:.2f})" if dark_mode else f"rgba(80, 120, 200, {alpha:.2f})"
        fig.add_trace(go.Scatter3d(
            x=[p1["x"], p2["x"], None],
            y=[p1["y"], p2["y"], None],
            z=[p1["z"], p2["z"], None],
            mode="lines",
            line=dict(color=color, width=1.5),
            showlegend=False,
            hoverinfo="skip",
        ))
# ── Similarity Heatmap ────────────────────────────────────────────────────────

def build_similarity_heatmap(
    sim_matrix: np.ndarray,
    labels: List[str],
    dark_mode: bool = True
) -> go.Figure:
    """Build cosine similarity heatmap."""
    bg = DARK_BG if dark_mode else "#f0f4ff"

    fig = go.Figure(data=go.Heatmap(
        z=sim_matrix,
        x=labels,
        y=labels,
        colorscale=[
            [0.0, "#0a0e1a"],
            [0.4, "#003366"],
            [0.7, "#0066cc"],
            [0.85, "#00ccff"],
            [1.0, "#00ff88"]
        ],
        zmin=0,
        zmax=1,
        hoverongaps=False,
        hovertemplate="<b>%{y}</b> ↔ <b>%{x}</b><br>Similarity: %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family="Orbitron, monospace", color="#e0e8ff", size=8),
        margin=dict(l=80, r=10, t=10, b=80),
        height=500,
        xaxis=dict(tickangle=-45, tickfont=dict(size=8)),
        yaxis=dict(tickfont=dict(size=8)),
    )
    return fig


# ── Category Distribution Bar ─────────────────────────────────────────────────

def build_category_bar(df: pd.DataFrame, dark_mode: bool = True) -> go.Figure:
    """Animated bar chart showing category distribution."""
    counts = df["category"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]

    colors = [CATEGORY_COLORS.get(c, "#888") for c in counts["Category"]]
    bg = DARK_BG if dark_mode else "#f0f4ff"

    fig = go.Figure(go.Bar(
        x=counts["Category"],
        y=counts["Count"],
        marker_color=colors,
        marker_line_width=0,
        text=counts["Count"],
        textposition="outside",
        textfont=dict(color="#e0e8ff"),
    ))
    fig.update_layout(
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family="Orbitron, monospace", color="#e0e8ff"),
        xaxis=dict(showgrid=False, tickfont=dict(size=11)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COLOR),
        margin=dict(l=20, r=20, t=20, b=20),
        height=220,
        showlegend=False,
    )
    return fig
