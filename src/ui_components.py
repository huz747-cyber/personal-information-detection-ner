"""
UI Presentation, Entity Highlighting, and HTML Rendering Components (Phase 7).

Generates color-coded, accessible HTML markup for entity highlighting,
confidence score chips, and offset metadata display.

Author: AI/ML Club
License: MIT
"""

import html
from typing import Any, Dict, List
import pandas as pd


# Entity Category Color Palette (Accessible, High-Contrast)
ENTITY_PALETTE: Dict[str, Dict[str, str]] = {
    "PERSON": {
        "bg": "#E3F2FD",
        "color": "#0D47A1",
        "border": "#90CAF9",
        "badge_bg": "#1976D2",
        "badge_color": "#FFFFFF",
        "icon": "👤",
    },
    "ORGANIZATION": {
        "bg": "#FFF3E0",
        "color": "#E65100",
        "border": "#FFB74D",
        "badge_bg": "#F57C00",
        "badge_color": "#FFFFFF",
        "icon": "🏢",
    },
    "LOCATION": {
        "bg": "#E8F5E9",
        "color": "#1B5E20",
        "border": "#81C784",
        "badge_bg": "#388E3C",
        "badge_color": "#FFFFFF",
        "icon": "📍",
    },
    "MYKAD": {
        "bg": "#F3E5F5",
        "color": "#4A148C",
        "border": "#BA68C8",
        "badge_bg": "#7B1FA2",
        "badge_color": "#FFFFFF",
        "icon": "🪪",
    },
    "PHONE": {
        "bg": "#E0F2F1",
        "color": "#004D40",
        "border": "#4DB6AC",
        "badge_bg": "#00796B",
        "badge_color": "#FFFFFF",
        "icon": "📞",
    },
    "POSTCODE": {
        "bg": "#EDE7F6",
        "color": "#311B92",
        "border": "#9575CD",
        "badge_bg": "#512DA8",
        "badge_color": "#FFFFFF",
        "icon": "📮",
    },
}

# Compatibility alias
ENTITY_COLORS = ENTITY_PALETTE

DEFAULT_STYLE = {
    "bg": "#F5F5F5",
    "color": "#212121",
    "border": "#E0E0E0",
    "badge_bg": "#616161",
    "badge_color": "#FFFFFF",
    "icon": "🏷️",
}


def render_highlighted_html(
    text: str,
    entities: List[Dict[str, Any]],
    show_scores: bool = True,
    show_offsets: bool = False,
) -> str:
    """Renders text with inline, color-coded entity badges, confidence chips, and offsets.

    Args:
        text: Raw input text string.
        entities: List of entity dictionaries with 'start', 'end', 'label', and 'score'.
        show_scores: Whether to display prediction confidence percentage chips.
        show_offsets: Whether to display character offset spans [start:end].

    Returns:
        HTML snippet suitable for Streamlit st.markdown(..., unsafe_allow_html=True).
    """
    if not text:
        return "<p style='color: #888; font-style: italic;'>No text provided.</p>"

    if not entities:
        return (
            "<div style='font-family: inherit; font-size: 1.05rem; line-height: 1.8; "
            "padding: 18px; background: #FAFAFA; border: 1px solid #EEEEEE; "
            "border-radius: 8px; white-space: pre-wrap;'>"
            f"{html.escape(text)}"
            "</div>"
        )

    # Sort entities strictly by start offset ascending
    sorted_ents = sorted(entities, key=lambda x: (x["start"], x["end"]))

    # Filter out overlapping entities (in case raw un-arbitrated entities are passed)
    non_overlapping: List[Dict[str, Any]] = []
    last_end = 0
    for ent in sorted_ents:
        if ent["start"] >= last_end:
            non_overlapping.append(ent)
            last_end = ent["end"]

    html_parts: List[str] = []
    cursor = 0

    for ent in non_overlapping:
        start, end = ent["start"], ent["end"]
        label = ent.get("label", "ENTITY").upper()
        score = ent.get("score", 0.0)

        # Append plain text preceding the entity
        if start > cursor:
            html_parts.append(html.escape(text[cursor:start]))

        style = ENTITY_PALETTE.get(label, DEFAULT_STYLE)
        ent_text = html.escape(text[start:end])

        # Build meta chips
        meta_chips = []
        if show_scores and score > 0:
            meta_chips.append(f"<span style='opacity: 0.85; font-size: 0.72rem; margin-left: 4px;'>{score*100:.1f}%</span>")
        if show_offsets:
            meta_chips.append(f"<span style='opacity: 0.75; font-size: 0.68rem; margin-left: 3px;'>[{start}:{end}]</span>")

        meta_html = "".join(meta_chips)

        # Render styled entity badge
        badge_html = (
            f"<mark style='background-color: {style['bg']}; color: {style['color']}; "
            f"border: 1px solid {style['border']}; border-radius: 6px; padding: 2px 6px; "
            f"margin: 0 2px; font-weight: 500; display: inline-flex; align-items: center; "
            f"vertical-align: middle; line-height: 1.5; font-size: 0.95rem;'>"
            f"<span>{ent_text}</span>"
            f"<span style='background-color: {style['badge_bg']}; color: {style['badge_color']}; "
            f"font-size: 0.68rem; font-weight: 700; border-radius: 4px; padding: 1px 5px; "
            f"margin-left: 6px; text-transform: uppercase; letter-spacing: 0.5px; display: inline-flex; align-items: center;'>"
            f"{style['icon']} {label}{meta_html}"
            f"</span>"
            f"</mark>"
        )

        html_parts.append(badge_html)
        cursor = end

    # Append remaining trailing text
    if cursor < len(text):
        html_parts.append(html.escape(text[cursor:]))

    container_html = (
        "<div style='font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif; "
        "font-size: 1.05rem; line-height: 2.1; padding: 20px; background: #FFFFFF; "
        "border: 1px solid #E0E0E0; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); "
        "white-space: pre-wrap;'>"
        f"{''.join(html_parts)}"
        "</div>"
    )

    return container_html


def entities_to_dataframe(entities: List[Dict[str, Any]]) -> pd.DataFrame:
    """Converts entity dictionary list into a clean pandas DataFrame for display."""
    if not entities:
        return pd.DataFrame(columns=["Entity Text", "Category", "Confidence", "Offsets", "Length"])

    rows = []
    for ent in entities:
        score_val = ent.get("score", 0.0)
        rows.append({
            "Entity Text": ent.get("text", ""),
            "Category": ent.get("label", ""),
            "Confidence": f"{score_val * 100:.2f}%" if score_val > 0 else "Deterministic",
            "Offsets": f"[{ent.get('start', 0)}:{ent.get('end', 0)}]",
            "Length": ent.get("end", 0) - ent.get("start", 0),
        })

    return pd.DataFrame(rows)


def summarize_entity_metrics(entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generates categorical counts and average confidence metrics."""
    counts: Dict[str, int] = {
        "TOTAL": len(entities),
        "PERSON": 0,
        "ORGANIZATION": 0,
        "LOCATION": 0,
        "MYKAD": 0,
        "PHONE": 0,
        "POSTCODE": 0,
    }
    total_score = 0.0
    scored_count = 0

    for ent in entities:
        lbl = ent.get("label", "").upper()
        if lbl in counts:
            counts[lbl] += 1
        score = ent.get("score", 0.0)
        if score > 0:
            total_score += score
            scored_count += 1

    counts["AVG_CONFIDENCE"] = (
        round((total_score / scored_count) * 100, 2) if scored_count > 0 else 0.0
    )
    return counts
