"""
================================================================================
sections/demografi.py
Bagian A Form: Data Demografi Mahasiswa
Berisi 6 fitur: status pernikahan, kewarganegaraan, jenis kelamin,
usia saat mendaftar, mahasiswa rantau, mahasiswa internasional.
================================================================================
"""

import streamlit as st
from app.constants import MARITAL_STATUS, NATIONALITY, get_idx


def render_demografi(p: dict, expanded: bool = False) -> dict:
    """
    Render expander 'Data Demografi' dan kembalikan nilai yang diisi user.

    Parameters:
        p (dict): Data preset (kosong {} jika tidak ada preset aktif)
        expanded (bool): Apakah expander terbuka secara default

    Returns:
        dict: 6 nilai fitur demografi yang sudah diisi
    """
    with st.expander("👤 A. Data Demografi (6 Fitur)", expanded=expanded):
        st.caption("Informasi dasar identitas mahasiswa (nilai default sudah terisi wajar).")
        col1, col2, col3 = st.columns(3)

        with col1:
            marital_status = st.selectbox(
                "Status Pernikahan",
                options=list(MARITAL_STATUS.keys()),
                format_func=lambda x: f"{x} – {MARITAL_STATUS[x]}",
                index=get_idx(MARITAL_STATUS.keys(), p.get("marital_status", 1)),
                help="Status pernikahan mahasiswa saat mendaftar.",
            )
            gender = st.selectbox(
                "Jenis Kelamin",
                options=[1, 0],
                format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan",
                index=[1, 0].index(int(p.get("gender", 1))),
            )

        with col2:
            nationality = st.selectbox(
                "Kewarganegaraan",
                options=list(NATIONALITY.keys()),
                format_func=lambda x: f"{x} – {NATIONALITY[x]}",
                index=get_idx(NATIONALITY.keys(), p.get("nationality", 1)),
            )
            age_at_enrollment = st.number_input(
                "Usia Saat Mendaftar",
                min_value=15, max_value=70,
                value=int(p.get("age_at_enrollment", 19)),
                help="Mahasiswa usia > 23 tahun cenderung memiliki risiko dropout lebih tinggi.",
            )

        with col3:
            displaced = st.selectbox(
                "Mahasiswa Rantau?",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
                index=[0, 1].index(int(p.get("displaced", 0))),
                help="Displaced = mahasiswa yang tinggal jauh dari kampung halaman.",
            )
            international = st.selectbox(
                "Mahasiswa Internasional?",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
                index=[0, 1].index(int(p.get("international", 0))),
            )

    return {
        "Marital status":    float(marital_status),
        "Nacionality":       float(nationality),
        "Gender":            float(gender),
        "Age at enrollment": float(age_at_enrollment),
        "Displaced":         float(displaced),
        "International":     float(international),
    }
