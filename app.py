"""
================================================================================
app.py  –  Entry Point Aplikasi Streamlit (Portal Evaluasi Dosen ala Laravel)

Struktur Halaman:
  Menu Dosen (Utama, Non-Teknis):
    1. Evaluasi Mahasiswa   -> 1 layar padat: pilih mahasiswa, cek risiko,
                               3 faktor utama, rekomendasi peningkatan + panduan
    2. Daftar Mahasiswa     -> tabel pantauan seluruh mahasiswa + filter status
    3. Tambah Mahasiswa Baru -> formulir pendaftaran jika mahasiswa belum ada
  Lainnya (Opsional / Presentasi Teknis):
    4. Info Teknis Model    -> metrik evaluasi Decision Tree vs Random Forest & SHAP
================================================================================
"""

import os
import sys

import streamlit as st

# Pastikan working directory = folder project agar path model & database terbaca
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predictor import DropoutPrescriptivePredictor
from app.database import get_all_students, init_db
from app.styles import apply_styles
from app.pages.tab_evaluasi import render_tab_evaluasi
from app.pages.tab_dashboard import render_tab_dashboard
from app.pages.tab_prediksi import render_tab_tambah
from app.pages.tab_performa import render_tab_performa

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="EduGuard — Portal Evaluasi Mahasiswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Laravel Dashboard CSS & pastikan database mahasiswa siap
apply_styles()
init_db()

# ==============================================================================
# LOAD MODEL (cached agar tidak reload setiap interaksi user)
# ==============================================================================
@st.cache_resource(show_spinner="⏳ Menyiapkan sistem evaluasi...")
def load_predictor():
    return DropoutPrescriptivePredictor(
        model_path="model/random_forest_dropout.joblib",
        preprocessor_path="processed_data/2_encoded/preprocessor.joblib",
    )


try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"❌ Sistem gagal dimuat: {e}")
    st.stop()

# ==============================================================================
# NAVIGASI SIDEBAR ALA LARAVEL DASHBOARD
# ==============================================================================
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Evaluasi Mahasiswa"

NAV_DOSEN = [
    ("Evaluasi Mahasiswa",    "Evaluasi Mahasiswa"),
    ("Daftar Mahasiswa",      "Daftar Mahasiswa"),
    ("Tambah Mahasiswa Baru", "Tambah Mahasiswa Baru"),
]

NAV_EXTRA = [
    ("Info Teknis Model",     "Info Teknis Model"),
]

total_students = len(get_all_students())

with st.sidebar:
    # Brand Block (paling atas, bersih tanpa dongle collapse)
    st.markdown(
        f"""
        <div class="lv-brand">
            <div class="lv-brand-logo" aria-hidden="true">E</div>
            <div>
                <div class="lv-brand-title">EduGuard</div>
                <div class="lv-brand-sub">Portal Dosen PA · {total_students} Mahasiswa</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Menu Utama Dosen (tanpa ikon)
    st.markdown('<div class="lv-nav-section">Menu Dosen</div>', unsafe_allow_html=True)
    for page_key, label in NAV_DOSEN:
        is_active = st.session_state["active_page"] == page_key
        if st.button(
            label,
            key=f"nav_{page_key}",
            width="stretch",
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

    # Menu Tambahan (tanpa ikon)
    st.markdown('<div class="lv-nav-section">Lainnya</div>', unsafe_allow_html=True)
    for page_key, label in NAV_EXTRA:
        is_active = st.session_state["active_page"] == page_key
        if st.button(
            label,
            key=f"nav_{page_key}",
            width="stretch",
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

    # Panduan Singkat Penggunaan (dipindahkan ke sidebar, pakai div agar tidak terindent ul bawaan)
    st.markdown(
        """
        <div class="lv-sidebar-guide">
            <div class="lv-sg-title">Panduan Singkat</div>
            <div class="lv-sg-list">
                <div class="lv-sg-item">
                    <span class="lv-sg-num">1</span>
                    <span>Pilih mahasiswa di kotak atas, atau klik <b>Tambah</b> jika belum terdaftar.</span>
                </div>
                <div class="lv-sg-item">
                    <span class="lv-sg-num">2</span>
                    <span>Cek status risiko, UKT &amp; nilai, serta 3 faktor utama di sisi kiri kartu.</span>
                </div>
                <div class="lv-sg-item">
                    <span class="lv-sg-num">3</span>
                    <span>Gunakan poin evaluasi di sisi kanan sebagai acuan bimbingan PA.</span>
                </div>
            </div>
            <div class="lv-sg-legend">
                <span><span class="lv-dot lv-dot-green"></span>Aman &lt;40%</span>
                <span><span class="lv-dot lv-dot-amber"></span>Perhatian 40–69%</span>
                <span><span class="lv-dot lv-dot-red"></span>Tinggi ≥70%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# ROUTING HALAMAN UTAMA
# ==============================================================================
active = st.session_state["active_page"]

if active == "Evaluasi Mahasiswa":
    render_tab_evaluasi(predictor)
elif active == "Daftar Mahasiswa":
    render_tab_dashboard(predictor)
elif active == "Tambah Mahasiswa Baru":
    render_tab_tambah(predictor)
elif active == "Info Teknis Model":
    render_tab_performa()
