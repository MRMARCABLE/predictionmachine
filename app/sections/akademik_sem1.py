"""
================================================================================
sections/akademik_sem1.py
Bagian D1 Form: Data Akademik Semester 1
Berisi 6 fitur kinerja akademik pada semester pertama mahasiswa.
================================================================================
"""

import streamlit as st


def render_akademik_sem1(p: dict, expanded: bool = True) -> dict:
    """
    Render expander 'Akademik Semester 1' dan kembalikan nilai yang diisi user.

    Parameters:
        p (dict): Data preset (kosong {} jika tidak ada preset aktif)
        expanded (bool): Apakah expander terbuka secara default

    Returns:
        dict: 6 nilai fitur akademik semester 1
    """
    with st.expander("📚 D1. Akademik Semester 1 (6 Fitur)", expanded=expanded):
        st.caption(
            "Kinerja akademik pada semester pertama. "
            "**Jumlah MK lulus** dan **rata-rata nilai** adalah faktor SHAP yang sangat penting."
        )
        col1, col2, col3 = st.columns(3)

        with col1:
            cu1_credited = st.number_input(
                "SKS Diakui/Konversi Sem 1",
                min_value=0, max_value=20,
                value=int(p.get("cu1_credited", 0)),
                help="Jumlah SKS yang diakui dari pendidikan sebelumnya (transfer kredit).",
            )
            cu1_enrolled = st.number_input(
                "SKS Diambil Sem 1",
                min_value=0, max_value=30,
                value=int(p.get("cu1_enrolled", 6)),
                help="Total SKS/mata kuliah yang diambil di semester 1.",
            )

        with col2:
            cu1_evaluations = st.number_input(
                "Jumlah Evaluasi/Ujian Sem 1",
                min_value=0, max_value=50,
                value=int(p.get("cu1_evaluations", 6)),
                help="Total ujian/evaluasi yang diikuti mahasiswa di semester 1.",
            )
            cu1_approved = st.number_input(
                "Mata Kuliah Lulus Sem 1",
                min_value=0, max_value=30,
                value=int(p.get("cu1_approved", 6)),
                help="⚠️ Faktor SHAP penting! Jika lulus < 3 MK, risiko dropout sangat tinggi.",
            )

        with col3:
            cu1_grade = st.number_input(
                "Rata-rata Nilai Sem 1 (0–20)",
                min_value=0.0, max_value=20.0,
                value=float(p.get("cu1_grade", 13.17)),
                step=0.01,
                help="Rata-rata nilai semua MK di semester 1. Nilai < 11.0 dianggap berisiko.",
            )
            cu1_no_eval = st.number_input(
                "MK Tanpa Evaluasi Sem 1",
                min_value=0, max_value=20,
                value=int(p.get("cu1_no_eval", 0)),
                help="Jumlah MK yang tidak diikuti ujiannya (absen ujian).",
            )

    return {
        "Curricular units 1st sem (credited)":            float(cu1_credited),
        "Curricular units 1st sem (enrolled)":            float(cu1_enrolled),
        "Curricular units 1st sem (evaluations)":         float(cu1_evaluations),
        "Curricular units 1st sem (approved)":            float(cu1_approved),
        "Curricular units 1st sem (grade)":               float(cu1_grade),
        "Curricular units 1st sem (without evaluations)": float(cu1_no_eval),
    }
