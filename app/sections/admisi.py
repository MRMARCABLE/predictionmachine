"""
================================================================================
sections/admisi.py
Bagian C Form: Data Admisi & Akademik Awal
Berisi 7 fitur: jalur pendaftaran, program studi, waktu kuliah,
kualifikasi & nilai sebelumnya, nilai ujian masuk.
================================================================================
"""

import streamlit as st
from app.constants import APPLICATION_MODE, COURSE, PREV_QUALIFICATION, get_idx


def render_admisi(p: dict, expanded: bool = False) -> dict:
    """
    Render expander 'Data Admisi & Akademik Awal' dan kembalikan nilai yang diisi user.

    Parameters:
        p (dict): Data preset (kosong {} jika tidak ada preset aktif)
        expanded (bool): Apakah expander terbuka secara default

    Returns:
        dict: 7 nilai fitur admisi
    """
    with st.expander("🏫 C. Data Admisi & Akademik Awal (7 Fitur)", expanded=expanded):
        st.caption("Informasi saat mahasiswa pertama kali masuk ke perguruan tinggi.")
        col1, col2, col3 = st.columns(3)

        with col1:
            application_mode = st.selectbox(
                "Jalur Pendaftaran",
                options=list(APPLICATION_MODE.keys()),
                format_func=lambda x: f"{x} – {APPLICATION_MODE[x][:40]}",
                index=get_idx(APPLICATION_MODE.keys(), p.get("application_mode", 1)),
                help="Jalur masuk yang digunakan mahasiswa untuk mendaftar.",
            )
            course = st.selectbox(
                "Program Studi",
                options=list(COURSE.keys()),
                format_func=lambda x: f"{x} – {COURSE[x]}",
                index=get_idx(COURSE.keys(), p.get("course", 9119)),
                help="Program studi yang sedang ditempuh mahasiswa.",
            )
            prev_qualification = st.selectbox(
                "Kualifikasi Pendidikan Sebelumnya",
                options=list(PREV_QUALIFICATION.keys()),
                format_func=lambda x: f"{x} – {PREV_QUALIFICATION[x]}",
                index=get_idx(PREV_QUALIFICATION.keys(), p.get("prev_qualification", 1)),
            )

        with col2:
            application_order = st.number_input(
                "Urutan Pilihan Program Studi",
                min_value=0, max_value=9,
                value=int(p.get("application_order", 1)),
                help="1 = pilihan utama, 9 = pilihan terakhir.",
            )
            daytime_attendance = st.selectbox(
                "Waktu Perkuliahan",
                options=[1, 0],
                format_func=lambda x: "🌅 Pagi (Daytime)" if x == 1 else "🌙 Malam (Evening)",
                index=[1, 0].index(int(p.get("daytime_attendance", 1))),
            )
            prev_qual_grade = st.number_input(
                "Nilai Pendidikan Sebelumnya (0–200)",
                min_value=0.0, max_value=200.0,
                value=float(p.get("prev_qual_grade", 140.0)),
                step=0.5,
                help="Nilai akhir dari jenjang pendidikan sebelumnya (skala 0–200).",
            )

        with col3:
            admission_grade = st.number_input(
                "Nilai Ujian Masuk (0–200)",
                min_value=0.0, max_value=200.0,
                value=float(p.get("admission_grade", 140.0)),
                step=0.1,
                help="Nilai seleksi masuk perguruan tinggi (skala 0–200).",
            )

    return {
        "Application mode":               float(application_mode),
        "Application order":              float(application_order),
        "Course":                         float(course),
        "Daytime/evening attendance":     float(daytime_attendance),
        "Previous qualification":         float(prev_qualification),
        "Previous qualification (grade)": float(prev_qual_grade),
        "Admission grade":                float(admission_grade),
    }
