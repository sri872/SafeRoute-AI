"""Shared UI and formatting helpers for SafeRoute AI."""
from __future__ import annotations

import streamlit as st

from config import APP_SUBTITLE, APP_TITLE, SEVERITY_COLORS


def inject_custom_css() -> None:
    """Apply dark-navy transportation safety styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #F1F5F9;
        }
        .sr-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border-left: 5px solid #22C55E;
            padding: 1rem 1.25rem;
            border-radius: 0.6rem;
            margin-bottom: 1.25rem;
        }
        .sr-header h1 {
            margin: 0;
            font-size: 1.65rem;
            letter-spacing: 0.04em;
            color: #F8FAFC;
        }
        .sr-header p {
            margin: 0.25rem 0 0 0;
            font-size: 0.85rem;
            color: #94A3B8;
            letter-spacing: 0.06em;
        }
        .sr-card {
            background-color: #131C31;
            border: 1px solid #1E293B;
            border-radius: 0.65rem;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        .sr-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #0B1120;
        }
        .sr-demo-banner {
            background-color: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #FCD34D;
            padding: 0.55rem 0.9rem;
            border-radius: 0.5rem;
            font-size: 0.85rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(page_title: str, subtitle: str = APP_SUBTITLE) -> None:
    """Render consistent SafeRoute AI banner."""
    st.markdown(
        f"""
        <div class="sr-header">
            <h1>{APP_TITLE} — {page_title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str) -> str:
    color = SEVERITY_COLORS.get(severity, "#94A3B8")
    return f'<span class="sr-badge" style="background-color:{color};">{severity.upper()}</span>'
