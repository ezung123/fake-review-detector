"""Generate the 5-layer architecture diagram for the Fake & AI-Generated Review Detector.

Outputs:
- docs/layered_architecture.png
- docs/layered_architecture.svg
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0f172a",
    body_color: str = "#334155",
    badge: str | None = None,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)

    if badge:
        badge_w = 0.115 if w < 0.5 else 0.145
        badge_h = 0.030
        badge_patch = mpatches.FancyBboxPatch(
            (x + 0.012, y + h - badge_h - 0.010),
            badge_w,
            badge_h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            linewidth=0,
            facecolor=edgecolor,
            zorder=3,
        )
        ax.add_patch(badge_patch)
        ax.text(
            x + 0.012 + badge_w / 2,
            y + h - badge_h / 2 - 0.010,
            badge,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#ffffff",
            zorder=4,
        )
        ax.text(
            x + 0.020 + badge_w,
            y + h - badge_h / 2 - 0.010,
            title,
            ha="left",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + (h - badge_h - 0.018) / 2,
            body,
            ha="center",
            va="center",
            fontsize=9.1,
            color=body_color,
            linespacing=1.35,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=8.8,
            color=body_color,
            linespacing=1.3,
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str | None = None,
    color: str = "#475569",
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", lw=1.7, color=color),
        zorder=5,
    )
    if label:
        mx = (x0 + x1) / 2 + 0.012
        my = (y0 + y1) / 2
        ax.text(
            mx,
            my,
            label,
            ha="left",
            va="center",
            fontsize=8.0,
            color="#475569",
            style="italic",
            zorder=6,
        )


def generate_diagram() -> tuple[Path, Path]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 10.0), dpi=300)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(
        0.5,
        0.968,
        "Fake & AI-Generated Review Detector — 5-Layer Hybrid Architecture",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.938,
        "Independent Dual-Axis Inference (Authorship + Deception) with Shared clean_text() Normalization & Stub Fallback",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    # Layer 1: Presentation
    _draw_box(
        ax,
        x=0.06,
        y=0.780,
        w=0.88,
        h=0.115,
        badge="LAYER 1 · UI",
        title="Presentation — Next.js 15 Web UI (App Router, TypeScript, Tailwind CSS)",
        body=(
            "2×2 Verdict Matrix (genuine_human | deceptive_human | ai_genuine | ai_deceptive)  •  Dual Probability Bars\n"
            "Offset-Based Inline Token/Sentence Highlighter (+ AI/Deceptive, − Human/Genuine)  •  Domain-Scope & AI-Deception Warnings"
        ),
        facecolor="#eff6ff",
        edgecolor="#2563eb",
    )

    _draw_arrow(ax, 0.50, 0.768, 0.50, 0.732, "HTTP POST /analyze, GET /health, /ready, /version")

    # Layer 2: API & Guardrails
    _draw_box(
        ax,
        x=0.06,
        y=0.595,
        w=0.88,
        h=0.125,
        badge="LAYER 2 · API",
        title="API & Guardrails — Python FastAPI Service (api/app/main.py)",
        body=(
            "Endpoints: POST /analyze (20–3,000 chars), GET /health, GET /ready (503 until loaded), GET /version (SHA-256 digests)\n"
            "Shared clean_text() (ml/src/data/cleaning.py)  •  Per-IP Rate Limiter (20/min)  •  60s Timeout (504)  •  Metadata-Only JSON Logs"
        ),
        facecolor="#f0fdf4",
        edgecolor="#16a34a",
    )

    _draw_arrow(ax, 0.27, 0.583, 0.27, 0.547)
    _draw_arrow(ax, 0.73, 0.583, 0.73, 0.547)

    # Layer 3: Dual-Axis Inference (2 side-by-side boxes)
    _draw_box(
        ax,
        x=0.06,
        y=0.410,
        w=0.42,
        h=0.125,
        badge="LAYER 3A",
        title="Authorship Axis -> P(AI)",
        body=(
            "DistilBERT (distilbert-base-uncased, full_train)\n"
            "max_length=256, CPU inference, lru_cache(256)\n"
            "Val Macro F1: 0.9713 | Salminen: 0.9767 | RAID: 0.8833"
        ),
        facecolor="#fff7ed",
        edgecolor="#ea580c",
    )
    _draw_box(
        ax,
        x=0.52,
        y=0.410,
        w=0.42,
        h=0.125,
        badge="LAYER 3B",
        title="Deception Axis -> P(Deceptive)",
        body=(
            "30-Term Entity-Masked TF-IDF + Logistic Regression\n"
            "mask_entities() replaces Chicago hotel names -> [ENTITY]\n"
            "Ott 5-Fold CV Macro F1: 0.8935 | Exact Linear Logit"
        ),
        facecolor="#fefce8",
        edgecolor="#ca8a04",
    )

    _draw_arrow(ax, 0.27, 0.398, 0.27, 0.362)
    _draw_arrow(ax, 0.73, 0.398, 0.73, 0.362)

    # Layer 4: Combiner & Explainability
    _draw_box(
        ax,
        x=0.06,
        y=0.225,
        w=0.88,
        h=0.125,
        badge="LAYER 4 · XAI",
        title="Combiner & Explainability — Orthogonal Matrix + Dual Attribution (api/app/services/)",
        body=(
            "Independent Threshold Combiner (P >= 0.5 per axis, no conflation) + 3rd Warning when P(AI) >= 0.5 (plus automatic stub fallback)\n"
            "Authorship: Batched Word Occlusion (<=60 words) or Sentence Occlusion (>60 words / >5s)  |  Deception: Additive Linear Token Weights"
        ),
        facecolor="#faf5ff",
        edgecolor="#9333ea",
    )

    _draw_arrow(ax, 0.50, 0.177, 0.50, 0.213, "Loads artifacts at startup (lifespan)")

    # Layer 5: Model Artifacts & Offline Training
    _draw_box(
        ax,
        x=0.06,
        y=0.030,
        w=0.88,
        h=0.135,
        badge="LAYER 5 · ML",
        title="Model Artifacts & Offline Training — api/models/ & ml/src/ (Seed 42, ADR 001–010)",
        body=(
            "Artifacts: authorship_distilbert_v2/ (PyTorch FP32 kept over INT8) + deception_masked_lr_v2.joblib + *_metadata.json\n"
            "Authorship Corpora (source_id-grouped): Salminen (32,324 train / 4,040 val / 4,041 test) + RAID reviews (2,207 / 325 / 297)\n"
            "Deception Corpus (Ott et al., 5-Fold CV): 1,596 hotel rows (held out from authorship training; + OOD & AI-polish stress tests)"
        ),
        facecolor="#f1f5f9",
        edgecolor="#475569",
    )

    png_path = DOCS_DIR / "layered_architecture.png"
    svg_path = DOCS_DIR / "layered_architecture.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")
    return png_path, svg_path


if __name__ == "__main__":
    generate_diagram()
