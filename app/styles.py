"""
================================================================================
app/styles.py
Design System ala Laravel Dashboard (Filament / Breeze / Nova inspired).
Menggunakan palet Slate & Laravel Red (#ef4444), tipografi Figtree,
dark slate sidebar, kartu putih bersih, badge status aksesibel, dan
layout responsif berbasis CSS Grid & Flexbox modern.
================================================================================
"""

import streamlit as st

CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --lv-bg: #f4f6f9;
        --lv-surface: #ffffff;
        --lv-sidebar: #111827;
        --lv-sidebar-hover: #1f2937;
        --lv-sidebar-border: #1f2937;
        --lv-text: #0f172a;
        --lv-text-muted: #475569;
        --lv-border: #e2e8f0;
        --lv-border-strong: #cbd5e1;
        --lv-primary: #ef4444;
        --lv-primary-dark: #dc2626;
        --lv-primary-soft: #fef2f2;
        --lv-success: #15803d;
        --lv-success-bg: #f0fdf4;
        --lv-success-border: #86efac;
        --lv-warning: #b45309;
        --lv-warning-bg: #fffbeb;
        --lv-warning-border: #fcd34d;
        --lv-danger: #b91c1c;
        --lv-danger-bg: #fef2f2;
        --lv-danger-border: #fca5a5;
        --lv-info: #1d4ed8;
        --lv-info-bg: #eff6ff;
        --lv-info-border: #93c5fd;
        --lv-radius: 12px;
        --lv-shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
        --lv-shadow: 0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    /* ── Global Typography & Canvas ─────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Figtree', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: var(--lv-text);
    }

    .stApp {
        background-color: var(--lv-bg) !important;
    }

    /* Sembunyikan chrome default Streamlit agar tidak menimpa baris atas konten */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    div[data-testid="stDeployButton"] { display: none !important; }
    header[data-testid="stHeader"] {
        background: transparent !important;
        border-block-end: none !important;
        height: 2.4rem !important;
        pointer-events: none;
    }
    header[data-testid="stHeader"] button {
        pointer-events: auto;
    }

    .block-container {
        padding-block-start: 2.6rem !important;
        padding-block-end: 1.25rem !important;
        padding-inline: 2rem !important;
        max-inline-size: 1360px;
    }

    /* ── Laravel Dark Slate Sidebar (Fixed, Tanpa Dongle Collapse) ──────── */
    div[data-testid="stSidebarHeader"],
    div[data-testid="stSidebarCollapseButton"],
    div[data-testid="collapsedControl"],
    button[data-testid="stExpandSidebarButton"] {
        display: none !important;
    }

    section[data-testid="stSidebar"] {
        background-color: var(--lv-sidebar) !important;
        border-inline-end: 1px solid var(--lv-sidebar-border);
        overscroll-behavior: contain;
        scrollbar-gutter: stable;
    }

    section[data-testid="stSidebar"] > div:first-child,
    div[data-testid="stSidebarContent"] {
        padding-block-start: 0 !important;
    }

    div[data-testid="stSidebarUserContent"] {
        padding-block: 1rem 1.25rem !important;
        padding-inline: 1rem !important;
    }

    div[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
        gap: 0.4rem !important;
    }

    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    .lv-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding-block: 0.1rem 0.9rem;
        padding-inline: 0.15rem;
        margin: 0;
        border-block-end: 1px solid #1f2937;
    }

    .lv-brand-logo {
        inline-size: 36px;
        block-size: 36px;
        border-radius: 9px;
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        display: grid;
        place-items: center;
        font-size: 1.05rem;
        font-weight: 800;
        color: #ffffff !important;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.35);
    }

    .lv-brand-title {
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff !important;
        line-height: 1.2;
    }

    .lv-brand-sub {
        font-size: 0.72rem;
        color: #94a3b8 !important;
        font-weight: 500;
    }

    .lv-nav-section {
        display: block;
        font-size: 0.68rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b !important;
        padding-block: 0.65rem 0.15rem !important;
        padding-inline: 0.25rem !important;
        margin: 0 !important;
        line-height: 1.2 !important;
    }

    /* Styling tombol navigasi sidebar — rata kiri penuh untuk semua status */
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"],
    section[data-testid="stSidebar"] .stButton > button {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        inline-size: 100% !important;
        min-block-size: 2.35rem !important;
        padding-block: 0.45rem !important;
        padding-inline: 0.75rem !important;
        border-radius: 8px !important;
        font-size: 0.88rem !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }

    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] > div,
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] p,
    section[data-testid="stSidebar"] .stButton > button > div,
    section[data-testid="stSidebar"] .stButton > button p {
        display: block !important;
        inline-size: 100% !important;
        text-align: left !important;
        margin: 0 !important;
    }

    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        color: #cbd5e1 !important;
        border: 1px solid transparent !important;
        font-weight: 500 !important;
    }

    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: var(--lv-sidebar-hover) !important;
        color: #ffffff !important;
        border-color: #334155 !important;
    }

    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: rgba(239, 68, 68, 0.18) !important;
        color: #ffffff !important;
        border: 1px solid rgba(239, 68, 68, 0.45) !important;
        border-inline-start: 3px solid #ef4444 !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: rgba(239, 68, 68, 0.28) !important;
        color: #ffffff !important;
    }

    /* Kartu Panduan Singkat di Sidebar */
    .lv-sidebar-guide {
        background: rgba(30, 41, 59, 0.78);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.85rem 0.9rem;
        margin-block-start: 0.65rem;
    }

    .lv-sg-title {
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #f8fafc !important;
        margin-block-end: 0.55rem;
    }

    .lv-sg-list {
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
    }

    .lv-sg-item {
        display: flex;
        align-items: flex-start;
        gap: 0.55rem;
        font-size: 0.77rem !important;
        line-height: 1.45 !important;
        color: #cbd5e1 !important;
    }

    .lv-sg-num {
        inline-size: 19px;
        block-size: 19px;
        border-radius: 999px;
        background: rgba(239, 68, 68, 0.22);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #fca5a5 !important;
        font-size: 0.68rem !important;
        font-weight: 800 !important;
        display: grid;
        place-items: center;
        flex-shrink: 0;
        margin-block-start: 1px;
    }

    .lv-sg-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem 0.65rem;
        margin-block-start: 0.65rem;
        padding-block-start: 0.55rem;
        border-block-start: 1px solid #334155;
        font-size: 0.7rem !important;
        color: #94a3b8 !important;
    }

    .lv-dot {
        display: inline-block;
        inline-size: 7px;
        block-size: 7px;
        border-radius: 999px;
        margin-inline-end: 4px;
    }
    .lv-dot-green { background: #22c55e; }
    .lv-dot-amber { background: #f59e0b; }
    .lv-dot-red   { background: #ef4444; }

    /* ── Top Page Header & Breadcrumb (Laravel Filament Style) ──────────── */
    .lv-topbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: var(--lv-radius);
        padding: 1.15rem 1.5rem;
        margin-block-end: 1.4rem;
        box-shadow: var(--lv-shadow-sm);
    }

    .lv-breadcrumb {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--lv-text-muted);
        margin-block-end: 0.25rem;
    }

    .lv-breadcrumb span {
        color: var(--lv-primary);
    }

    h1.lv-page-title, .lv-page-title {
        font-size: 1.5rem !important;
        font-weight: 800 !important;
        color: var(--lv-text) !important;
        letter-spacing: -0.025em;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.25 !important;
    }

    .lv-page-sub {
        font-size: 0.88rem;
        color: var(--lv-text-muted);
        margin: 0.25rem 0 0 0;
    }

    .lv-topbar-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }

    .lv-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--lv-border);
        background: #f8fafc;
        color: #334155;
        font-family: 'JetBrains Mono', monospace;
    }

    .lv-pill-red {
        background: var(--lv-primary-soft);
        border-color: var(--lv-danger-border);
        color: var(--lv-danger);
    }

    .lv-pill-green {
        background: var(--lv-success-bg);
        border-color: var(--lv-success-border);
        color: var(--lv-success);
    }

    /* ── KPI Stat Grid (Laravel Filament Stats Overview) ────────────────── */
    .lv-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 1rem;
        margin-block-end: 1.4rem;
    }

    article.lv-kpi-card {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: var(--lv-radius);
        padding: 1.15rem 1.25rem;
        box-shadow: var(--lv-shadow-sm);
        display: flex;
        flex-direction: column;
        gap: 0.45rem;
        position: relative;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    article.lv-kpi-card:hover {
        border-color: var(--lv-border-strong);
        box-shadow: var(--lv-shadow);
    }

    .lv-kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
    }

    .lv-kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--lv-text-muted);
    }

    .lv-kpi-icon {
        inline-size: 34px;
        block-size: 34px;
        border-radius: 9px;
        display: grid;
        place-items: center;
        font-size: 1rem;
        flex-shrink: 0;
    }

    .lv-icon-slate  { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
    .lv-icon-red    { background: #fef2f2; color: #b91c1c; border: 1px solid #fca5a5; }
    .lv-icon-amber  { background: #fffbeb; color: #b45309; border: 1px solid #fcd34d; }
    .lv-icon-green  { background: #f0fdf4; color: #15803d; border: 1px solid #86efac; }

    .lv-kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--lv-text);
        letter-spacing: -0.03em;
        line-height: 1.1;
    }

    .lv-kpi-foot {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--lv-text-muted);
    }

    /* ── Panel / Section Card Container ─────────────────────────────────── */
    .lv-panel {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: var(--lv-radius);
        padding: 1.25rem 1.4rem;
        margin-block-end: 1.2rem;
        box-shadow: var(--lv-shadow-sm);
    }

    .lv-panel-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        padding-block-end: 0.85rem;
        margin-block-end: 1rem;
        border-block-end: 1px solid var(--lv-border);
    }

    h2.lv-panel-title, .lv-panel-title {
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        color: var(--lv-text) !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    .lv-panel-desc {
        font-size: 0.83rem;
        color: var(--lv-text-muted);
        margin: 0.15rem 0 0 0;
    }

    /* ── Risk Status Banners & Badges (Accessible Contrast >= 4.5:1) ────── */
    .risk-HIGH {
        background: var(--lv-danger-bg);
        border: 1px solid var(--lv-danger-border);
        border-inline-start: 5px solid #dc2626;
        color: #991b1b;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        font-size: 1.08rem;
        font-weight: 800;
        text-align: center;
    }

    .risk-MEDIUM {
        background: var(--lv-warning-bg);
        border: 1px solid var(--lv-warning-border);
        border-inline-start: 5px solid #d97706;
        color: #92400e;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        font-size: 1.08rem;
        font-weight: 800;
        text-align: center;
    }

    .risk-LOW {
        background: var(--lv-success-bg);
        border: 1px solid var(--lv-success-border);
        border-inline-start: 5px solid #16a34a;
        color: #166534;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        font-size: 1.08rem;
        font-weight: 800;
        text-align: center;
    }

    /* ── Kartu SHAP (Crisp White Card ala Filament) ─────────────────────── */
    article.shap-positive {
        background: var(--lv-surface);
        border: 1px solid var(--lv-danger-border);
        border-inline-start: 5px solid #dc2626;
        color: var(--lv-text);
        padding: 1rem 1.15rem;
        border-radius: 10px;
        box-shadow: var(--lv-shadow-sm);
        block-size: 100%;
    }
    article.shap-positive .shap-title {
        color: #991b1b;
        font-weight: 700;
        font-size: 0.94rem;
        margin-block-end: 0.35rem;
    }
    article.shap-positive .shap-meta,
    article.shap-negative .shap-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #334155;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 0.28rem 0.55rem;
        display: inline-block;
        margin-block: 0.25rem 0.45rem;
    }
    article.shap-positive .shap-dir,
    article.shap-negative .shap-dir {
        font-size: 0.8rem;
        color: var(--lv-text-muted);
    }

    article.shap-negative {
        background: var(--lv-surface);
        border: 1px solid var(--lv-success-border);
        border-inline-start: 5px solid #16a34a;
        color: var(--lv-text);
        padding: 1rem 1.15rem;
        border-radius: 10px;
        box-shadow: var(--lv-shadow-sm);
        block-size: 100%;
    }
    article.shap-negative .shap-title {
        color: #166534;
        font-weight: 700;
        font-size: 0.94rem;
        margin-block-end: 0.35rem;
    }

    /* ── Kartu Rekomendasi (Laravel Callout Style) ──────────────────────── */
    article.rec-card {
        background: var(--lv-info-bg);
        border: 1px solid var(--lv-info-border);
        border-inline-start: 5px solid #2563eb;
        color: #1e3a8a;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-block: 0.5rem;
        font-size: 0.93rem;
        line-height: 1.55;
    }
    article.rec-card strong {
        color: #1e40af;
    }

    /* ── Native Streamlit Widget Polish (Laravel Card Feel) ─────────────── */
    div[data-testid="stMetric"] {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: var(--lv-shadow-sm);
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: var(--lv-text-muted) !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 800 !important;
        color: var(--lv-text) !important;
    }

    div[data-testid="stExpander"] {
        background: var(--lv-surface) !important;
        border: 1px solid var(--lv-border) !important;
        border-radius: 10px !important;
        box-shadow: var(--lv-shadow-sm);
    }

    div[data-testid="stForm"] {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: var(--lv-radius);
        padding: 1.35rem 1.5rem;
        box-shadow: var(--lv-shadow-sm);
    }

    /* Primary Button = Laravel Red (hanya di area konten utama, bukan sidebar) */
    section[data-testid="stMain"] .stButton > button[kind="primary"],
    section[data-testid="stMain"] button[data-testid="stBaseButton-primary"],
    section.main .stButton > button[kind="primary"],
    section.main button[data-testid="stBaseButton-primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primaryFormSubmit"] {
        background: linear-gradient(180deg, #ef4444 0%, #dc2626 100%) !important;
        border: 1px solid #b91c1c !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border-radius: 9px !important;
        box-shadow: 0 1px 2px rgba(185, 28, 28, 0.25);
    }

    section[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
    section[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
    section.main .stButton > button[kind="primary"]:hover,
    section.main button[data-testid="stBaseButton-primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background: linear-gradient(180deg, #dc2626 0%, #b91c1c 100%) !important;
    }

    section[data-testid="stMain"] .stButton > button[kind="secondary"],
    section[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
    section.main .stButton > button[kind="secondary"],
    section.main button[data-testid="stBaseButton-secondary"] {
        background: var(--lv-surface) !important;
        border: 1px solid var(--lv-border-strong) !important;
        color: var(--lv-text) !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
    }

    section[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
    section[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover,
    section.main .stButton > button[kind="secondary"]:hover,
    section.main button[data-testid="stBaseButton-secondary"]:hover {
        background: #f1f5f9 !important;
        border-color: #94a3b8 !important;
    }

    /* DataFrame border polish */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--lv-border);
        border-radius: 10px;
        overflow: clip;
        background: var(--lv-surface);
    }

    /* ── Compact Single-Screen Evaluation Card (Menu Utama Dosen) ───────── */
    article.lv-eval-card {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: 14px;
        box-shadow: var(--lv-shadow);
        overflow: clip;
        container-type: inline-size;
        margin-block: 0.45rem 0.9rem;
    }

    .lv-eval-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
        padding: 1rem 1.35rem;
        background: #ffffff;
        border-block-end: 1px solid var(--lv-border);
    }

    .lv-eval-identity {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        min-inline-size: 0;
    }

    .lv-eval-avatar {
        inline-size: 46px;
        block-size: 46px;
        border-radius: 12px;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        color: #0f172a;
        font-weight: 800;
        font-size: 1.05rem;
        display: grid;
        place-items: center;
        flex-shrink: 0;
    }

    h2.lv-eval-name, .lv-eval-name {
        font-size: 1.22rem !important;
        font-weight: 800 !important;
        color: var(--lv-text) !important;
        letter-spacing: -0.02em;
        line-height: 1.2 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    .lv-eval-meta {
        font-size: 0.82rem;
        color: var(--lv-text-muted);
        margin-block-start: 0.2rem;
    }

    .lv-eval-meta code {
        font-family: 'JetBrains Mono', monospace;
        background: #f1f5f9;
        color: #0f172a;
        padding: 0.1rem 0.4rem;
        border-radius: 5px;
        font-size: 0.78rem;
    }

    .lv-eval-risk-box {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        flex-wrap: wrap;
    }

    .lv-status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        font-size: 0.86rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }
    .lv-status-HIGH   { background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; }
    .lv-status-MEDIUM { background: #fffbeb; color: #92400e; border: 1px solid #fcd34d; }
    .lv-status-LOW    { background: #f0fdf4; color: #166534; border: 1px solid #86efac; }

    .lv-score-wrap {
        min-inline-size: 165px;
    }

    .lv-score-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.76rem;
        font-weight: 700;
        color: var(--lv-text-muted);
        margin-block-end: 0.25rem;
    }

    .lv-score-bar {
        block-size: 8px;
        inline-size: 100%;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: clip;
    }

    .lv-score-fill {
        block-size: 100%;
        border-radius: 999px;
    }

    /* Strip 4 indikator akademik & finansial ringkas */
    .lv-stat-strip {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        background: #f8fafc;
        border-block-end: 1px solid var(--lv-border);
    }

    .lv-stat-cell {
        padding: 0.65rem 1.15rem;
        border-inline-end: 1px solid var(--lv-border);
    }
    .lv-stat-cell:last-child { border-inline-end: none; }

    .lv-stat-k {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--lv-text-muted);
    }

    .lv-stat-v {
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--lv-text);
        margin-block-start: 0.15rem;
    }

    /* Body 2 kolom di dalam 1 kartu evaluasi */
    .lv-eval-body {
        display: grid;
        grid-template-columns: 1fr 1.15fr;
        gap: 0;
    }

    @container (inline-size < 740px) {
        .lv-eval-body {
            grid-template-columns: 1fr;
        }
        .lv-eval-col-left {
            border-inline-end: none !important;
            border-block-end: 1px solid var(--lv-border);
        }
    }

    .lv-eval-col-left {
        padding: 1rem 1.3rem;
        border-inline-end: 1px solid var(--lv-border);
    }

    .lv-eval-col-right {
        padding: 1rem 1.3rem;
        background: #fcfdff;
    }

    h3.lv-col-heading, .lv-col-heading {
        font-size: 0.8rem !important;
        font-weight: 800 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #334155 !important;
        margin: 0 0 0.65rem 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
    }

    .lv-factor-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.65rem;
        padding: 0.52rem 0.75rem;
        border-radius: 9px;
        border: 1px solid var(--lv-border);
        background: #ffffff;
        margin-block-end: 0.45rem;
        font-size: 0.85rem;
    }
    .lv-factor-row:last-child { margin-block-end: 0; }
    .lv-factor-risk { border-inline-start: 4px solid #dc2626; }
    .lv-factor-safe { border-inline-start: 4px solid #16a34a; }

    .lv-factor-text {
        font-weight: 600;
        color: var(--lv-text);
    }

    .lv-tag-risk {
        font-size: 0.71rem;
        font-weight: 700;
        padding: 0.16rem 0.5rem;
        border-radius: 999px;
        background: #fef2f2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        white-space: nowrap;
    }

    .lv-tag-safe {
        font-size: 0.71rem;
        font-weight: 700;
        padding: 0.16rem 0.5rem;
        border-radius: 999px;
        background: #f0fdf4;
        color: #166534;
        border: 1px solid #86efac;
        white-space: nowrap;
    }

    .lv-rec-list {
        list-style: none;
        margin: 0;
        padding: 0;
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
    }

    .lv-rec-item {
        display: flex;
        align-items: flex-start;
        gap: 0.55rem;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-inline-start: 4px solid #2563eb;
        border-radius: 9px;
        padding: 0.58rem 0.8rem;
        font-size: 0.85rem;
        line-height: 1.45;
        color: #1e3a8a;
    }

    .lv-rec-item-ok {
        background: #f0fdf4;
        border-color: #bbf7d0;
        border-inline-start-color: #16a34a;
        color: #166534;
    }

    /* ── Compact Bottom Usage Guide Strip ───────────────────────────────── */
    section.lv-guide-strip {
        background: var(--lv-surface);
        border: 1px solid var(--lv-border);
        border-radius: 12px;
        padding: 0.85rem 1.25rem;
        box-shadow: var(--lv-shadow-sm);
    }

    .lv-guide-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-block-end: 0.6rem;
    }

    h3.lv-guide-title, .lv-guide-title {
        font-size: 0.9rem !important;
        font-weight: 800 !important;
        color: var(--lv-text) !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
    }

    article.lv-eval-card h2 a,
    article.lv-eval-card h3 a,
    section.lv-guide-strip h3 a,
    .lv-panel h2 a,
    header.lv-topbar h1 a {
        display: none !important;
    }

    .lv-guide-legend {
        font-size: 0.76rem;
        color: var(--lv-text-muted);
        font-weight: 600;
    }

    .lv-guide-steps {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 0.75rem;
    }

    .lv-guide-step {
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        background: #f8fafc;
        border: 1px solid var(--lv-border);
        border-radius: 9px;
        padding: 0.6rem 0.75rem;
        font-size: 0.8rem;
        line-height: 1.4;
        color: #334155;
    }

    .lv-step-num {
        inline-size: 22px;
        block-size: 22px;
        border-radius: 999px;
        background: #ef4444;
        color: #ffffff;
        font-weight: 800;
        font-size: 0.74rem;
        display: grid;
        place-items: center;
        flex-shrink: 0;
        margin-block-start: 1px;
    }

    /* Forced Colors Mode Fallback (Accessibility) */
    @media (forced-colors: active) {
        article.lv-kpi-card,
        article.lv-eval-card,
        section.lv-guide-strip,
        .lv-panel,
        .lv-topbar,
        article.shap-positive,
        article.shap-negative,
        article.rec-card {
            border: 2px solid CanvasText;
            box-shadow: none;
        }
    }
</style>
"""


def apply_styles():
    """Inject seluruh Laravel Dashboard CSS ke halaman Streamlit."""
    st.markdown(CSS, unsafe_allow_html=True)


def render_page_header(breadcrumb: str, title: str, subtitle: str, badges: list | None = None):
    """Render topbar + breadcrumb ala Laravel Filament/Nova."""
    badges_html = ""
    if badges:
        pills = []
        for text, variant in badges:
            cls = f"lv-pill lv-pill-{variant}" if variant else "lv-pill"
            pills.append(f'<span class="{cls}">{text}</span>')
        badges_html = f'<div class="lv-topbar-badges">{"".join(pills)}</div>'

    st.markdown(
        f"""
        <header class="lv-topbar">
            <div>
                <div class="lv-breadcrumb">EduGuard Panel &nbsp;/&nbsp; <span>{breadcrumb}</span></div>
                <h1 class="lv-page-title">{title}</h1>
                <p class="lv-page-sub">{subtitle}</p>
            </div>
            {badges_html}
        </header>
        """,
        unsafe_allow_html=True,
    )
