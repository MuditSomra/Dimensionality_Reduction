"""
components.py

Clean, modern UI cards, contextual explanation components,
and visual styling for the Biomedical PCA Lab application.
"""

from typing import List, Optional
import streamlit as st


def inject_custom_css():
    """Injects a modern, light, presentation-ready theme."""
    st.markdown("""
    <style>
        /* Base typography and background */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #F8FAFC !important;
            color: #0F172A;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        /* Page header container */
        .page-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }
        .header-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #2563EB;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.55rem;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
            border: 1px solid #DBEAFE;
        }
        .header-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0;
            line-height: 1.25;
        }
        .header-subtitle {
            font-size: 0.92rem;
            color: #64748B;
            margin-top: 0.3rem;
            margin-bottom: 0;
            font-weight: 400;
        }

        /* Standard card container */
        .lab-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
        }

        /* Metric cards */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            text-align: left;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
            border-top: 3px solid #2563EB;
        }
        .metric-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .metric-num {
            font-size: 1.6rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.78rem;
            color: #0D9488;
            font-weight: 500;
            margin-top: 0.2rem;
        }

        /* Contextual 'Why?' callout box */
        .why-container {
            background-color: #F8FAFC;
            border-left: 4px solid #2563EB;
            border-radius: 0 6px 6px 0;
            padding: 0.9rem 1.15rem;
            margin: 0.9rem 0;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
        }
        .why-title {
            font-size: 0.86rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.3rem;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .why-body {
            font-size: 0.9rem;
            color: #334155;
            line-height: 1.5;
            margin: 0;
        }

        /* Graph explanation container */
        .graph-guide-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-top: 0.75rem;
            margin-bottom: 1.1rem;
        }
        .guide-section-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #1E293B;
            margin-top: 0.6rem;
            margin-bottom: 0.2rem;
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .guide-section-body {
            font-size: 0.89rem;
            color: #334155;
            line-height: 1.52;
            margin-bottom: 0.5rem;
        }

        /* Clean tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #E2E8F0;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 16px;
            font-weight: 600;
            font-size: 0.9rem;
            border-radius: 6px 6px 0 0;
            color: #64748B;
        }
        .stTabs [aria-selected="true"] {
            color: #2563EB !important;
            border-bottom: 2px solid #2563EB !important;
        }

        /* Button styling */
        .stButton button {
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.88rem;
            border: 1px solid #CBD5E1;
            transition: all 0.15s ease-in-out;
        }
        .stButton button:hover {
            border-color: #2563EB;
            color: #2563EB;
        }
    </style>
    """, unsafe_allow_html=True)


def render_header(title: str, subtitle: str, badge: str = "Biomedical PCA Lab"):
    """Renders a clean, compact, professional page header."""
    st.markdown(f"""
    <div class="page-header">
        <div class="header-badge">{badge}</div>
        <h1 class="header-title">{title}</h1>
        <p class="header-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(title: str, value: str, subtext: str = ""):
    """Renders a standardized metric card."""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{title}</div>
        <div class="metric-num">{value}</div>
        <div class="metric-sub">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)


def render_why_card(question: str, answer: str, technical_detail: Optional[str] = None):
    """Renders a concise contextual 'Why?' card with optional technical details."""
    st.markdown(f"""
    <div class="why-container">
        <div class="why-title">💡 Why? — {question}</div>
        <p class="why-body">{answer}</p>
    </div>
    """, unsafe_allow_html=True)
    if technical_detail:
        with st.expander("Technical Mathematical Note", expanded=False):
            st.markdown(technical_detail)


def render_graph_explanation_card(
    what_it_shows: str,
    how_to_read: str,
    project_result: str,
    why_it_matters: str,
    technical_note: Optional[str] = None,
    mode: str = "Simple (Intuitive)"
):
    """
    Renders the structured educational guide for a graph:
    1. What the graph shows
    2. How to read its axes, colors, and values
    3. What the actual project result means
    4. Why it matters
    """
    is_tech = ("Technical" in mode)
    with st.expander("📖 How to Read & Understand This Graph", expanded=True):
        st.markdown(f"""
        <div class="graph-guide-card">
            <div class="guide-section-title">🔍 1. What the graph shows</div>
            <div class="guide-section-body">{what_it_shows}</div>
            
            <div class="guide-section-title">📊 2. How to read axes, colors & values</div>
            <div class="guide-section-body">{how_to_read}</div>
            
            <div class="guide-section-title">💡 3. What the project result means</div>
            <div class="guide-section-body">{project_result}</div>
            
            <div class="guide-section-title">🎯 4. Why it matters</div>
            <div class="guide-section-body">{why_it_matters}</div>
        </div>
        """, unsafe_allow_html=True)

        if is_tech and technical_note:
            st.info(f"**Technical Detail & Formulation:** {technical_note}")
