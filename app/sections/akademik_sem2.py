"""
================================================================================
sections/akademik_sem2.py
Bagian D2 Form: Data Akademik Semester 2
Berisi 6 fitur kinerja akademik pada semester kedua mahasiswa.
Semester 2 cenderung lebih prediktif karena menunjukkan tren performa.
================================================================================
"""

import streamlit as st


def render_akademik_sem2(p: dict, expanded: bool = True) -> dict:
    """
    Render expander 'Akademik Semester 2' dan kembalikan nilai yang diisi user.

    Parameters:
        p (dict): Data preset (kosong {} jika tidak ada preset aktif)
        expanded (bool): Apakah expander terbuka secara default

    Returns:
        dict: 6 nilai fitur akademik semester 2
    """
    with st.expander("📚 D2. Akademik Semester 2 (6 Fitur)", expanded=expanded):
        st.caption(
            "Kinerja akademik pada semester kedua. "
            "**Semester 2 adalah prediktor terkuat** karena menunjukkan tren keberlanjutan mahasiswa."
        )
        col1, col2, col3 = st.columns(3)

        with col1:
            cu2_credited = st.number_input(
                "SKS Diakui/Konversi Sem 2",
                min_value=0, max_value=20,
                value=int(p.get("cu2_credited", 0)),
                help="Jumlah SKS yang diakui dari konversi/transfer di semester 2.",
            )
            cu2_enrolled = st.number_input(
                "SKS Diambil Sem 2",
                min_value=0, max_value=30,
                value=int(p.get("cu2_enrolled", 6)),
                help="Total SKS/mata kuliah yang diambil di semester 2.",
            )

        with col2:
            cu2_evaluations = st.number_input(
                "Jumlah Evaluasi/Ujian Sem 2",
                min_value=0, max_value=50,
                value=int(p.get("cu2_evaluations", 6)),
                help="Total ujian/evaluasi yang diikuti mahasiswa di semester 2.",
            )
            cu2_approved = st.number_input(
                "Mata Kuliah Lulus Sem 2",
                min_value=0, max_value=30,
                value=int(p.get("cu2_approved", 6)),
                help="⚠️ Faktor SHAP #3 tertinggi! Sangat berpengaruh pada prediksi akhir.",
            )

        with col3:
            cu2_grade = st.number_input(
                "Rata-rata Nilai Sem 2 (0–20)",
                min_value=0.0, max_value=20.0,
                value=float(p.get("cu2_grade", 13.0)),
                step=0.01,
                help="Rata-rata nilai semua MK di semester 2. Nilai < 11.0 sangat berisiko.",
            )
            cu2_no_eval = st.number_input(
                "MK Tanpa Evaluasi Sem 2",
                min_value=0, max_value=20,
                value=int(p.get("cu2_no_eval", 0)),
                help="Jumlah MK yang tidak diikuti ujiannya (absen ujian) di semester 2.",
            )

    return {
        "Curricular units 2nd sem (credited)":            float(cu2_credited),
        "Curricular units 2nd sem (enrolled)":            float(cu2_enrolled),
        "Curricular units 2nd sem (evaluations)":         float(cu2_evaluations),
        "Curricular units 2nd sem (approved)":            float(cu2_approved),
        "Curricular units 2nd sem (grade)":               float(cu2_grade),
        "Curricular units 2nd sem (without evaluations)": float(cu2_no_eval),
    }
