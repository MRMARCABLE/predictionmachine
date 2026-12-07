"""
================================================================================
pages/tab_prediksi.py
Halaman Tambah Mahasiswa Baru (jika mahasiswa belum terdaftar di database).
Menyimpan data lengkap mahasiswa lalu langsung mengarahkan ke Kartu Evaluasi.
================================================================================
"""

import streamlit as st

from app.database import add_student
from app.presets import HIGH_RISK_PRESET, LOW_RISK_PRESET
from app.sections.demografi import render_demografi
from app.sections.finansial import render_finansial
from app.sections.admisi import render_admisi
from app.sections.akademik_sem1 import render_akademik_sem1
from app.sections.akademik_sem2 import render_akademik_sem2
from app.styles import render_page_header


def _render_preset_buttons():
    """Tombol isi otomatis data contoh untuk demo pendaftaran mahasiswa."""
    if "preset_data" not in st.session_state:
        st.session_state["preset_data"] = {}

    st.markdown("**⚡ Isi Otomatis Contoh Data (untuk Demo Cepat):**")
    col1, col2, col3 = st.columns([1.3, 1.3, 1.4])

    with col1:
        if st.button("🔴 Contoh: Risiko Tinggi", width="stretch", key="btn_preset_hi"):
            st.session_state["preset_data"] = HIGH_RISK_PRESET
            st.rerun()
    with col2:
        if st.button("🟢 Contoh: Kondisi Aman", width="stretch", key="btn_preset_lo"):
            st.session_state["preset_data"] = LOW_RISK_PRESET
            st.rerun()
    with col3:
        if st.session_state["preset_data"]:
            if st.button("🗑️ Reset Default Form", width="stretch", key="btn_preset_reset"):
                st.session_state["preset_data"] = {}
                st.rerun()

    p = st.session_state["preset_data"]
    if p:
        label = (
            "🔴 Contoh Mahasiswa Berisiko Tinggi"
            if p.get("debtor") == 1
            else "🟢 Contoh Mahasiswa Kondisi Aman"
        )
        st.success(f"✅ Data contoh terisi: **{label}** — cukup lengkapi NIM & Nama lalu klik Simpan.")


def render_tab_tambah(predictor):
    """Halaman Pendaftaran Mahasiswa Baru."""
    render_page_header(
        breadcrumb="Tambah Mahasiswa Baru",
        title="Pendaftaran Data Mahasiswa Baru",
        subtitle="Tambahkan mahasiswa yang belum terdaftar agar langsung muncul di menu Evaluasi Mahasiswa.",
        badges=[("Data Akademik & Finansial", "")],
    )

    _render_preset_buttons()
    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    p = st.session_state.get("preset_data", {})

    with st.form("add_student_form"):
        st.markdown("#### 🆔 Identitas Mahasiswa")
        id_col1, id_col2, id_col3 = st.columns([1.2, 2.2, 0.8])
        with id_col1:
            nim = st.text_input("NIM *", placeholder="Contoh: 202401099")
        with id_col2:
            nama = st.text_input("Nama Lengkap Mahasiswa *", placeholder="Contoh: Andi Saputra")
        with id_col3:
            angkatan = st.number_input("Angkatan *", min_value=2018, max_value=2030, value=2024, step=1)

        st.markdown("#### 📋 Data Finansial, Akademik & Latar Belakang")
        st.caption(
            "Bagian penting (Finansial & Akademik Semester 1–2) terbuka otomatis. "
            "Bagian Demografi & Admisi sudah terisi nilai standar dan dapat dibuka bila perlu diubah."
        )
        data_finansial = render_finansial(p, expanded=True)
        data_sem1      = render_akademik_sem1(p, expanded=True)
        data_sem2      = render_akademik_sem2(p, expanded=True)
        data_demografi = render_demografi(p, expanded=False)
        data_admisi    = render_admisi(p, expanded=False)

        st.markdown("---")
        submitted = st.form_submit_button(
            "💾 Simpan & Buka Kartu Evaluasi Mahasiswa",
            width="stretch",
            type="primary",
        )

    if submitted:
        student_data = {
            **data_demografi,
            **data_finansial,
            **data_admisi,
            **data_sem1,
            **data_sem2,
        }

        ok, msg = add_student(nim=nim, nama=nama, angkatan=int(angkatan), features=student_data)
        if not ok:
            st.error(f"❌ {msg}")
            return

        st.session_state.pop("eval_cache", None)
        st.session_state["selected_student_nim"] = nim.strip()
        st.session_state["active_page"] = "Evaluasi Mahasiswa"
        st.rerun()
