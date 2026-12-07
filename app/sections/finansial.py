"""
================================================================================
sections/finansial.py
Bagian B Form: Data Sosial-Ekonomi & Finansial
Berisi 11 fitur: pendidikan & pekerjaan orang tua, status finansial
mahasiswa (debtor, UKT, beasiswa), dan indikator makroekonomi.
================================================================================
"""

import streamlit as st
from app.constants import QUALIFICATION_LEVEL, OCCUPATION, get_idx


def render_finansial(p: dict, expanded: bool = True) -> dict:
    """
    Render expander 'Sosial-Ekonomi & Finansial' dan kembalikan nilai yang diisi user.

    Parameters:
        p (dict): Data preset (kosong {} jika tidak ada preset aktif)
        expanded (bool): Apakah expander terbuka secara default

    Returns:
        dict: 11 nilai fitur finansial & sosial-ekonomi
    """
    with st.expander("💰 B. Sosial-Ekonomi & Finansial (11 Fitur)", expanded=expanded):
        st.caption(
            "⚠️ **Bagian ini paling berpengaruh terhadap prediksi!** "
            "Status UKT dan hutang adalah faktor SHAP tertinggi. Kolom makro & orang tua sudah terisi default."
        )
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Status Finansial Mahasiswa (Utama)**")
            debtor = st.selectbox(
                "Memiliki Tunggakan/Hutang?",
                options=[0, 1],
                format_func=lambda x: "🔴 Ya (Debtor)" if x == 1 else "✅ Tidak",
                index=[0, 1].index(int(p.get("debtor", 0))),
                help="Faktor SHAP #2 tertinggi. Debtor = 1 mendorong risiko dropout.",
            )
            tuition_fees = st.selectbox(
                "Pembayaran UKT/SPP Tepat Waktu?",
                options=[1, 0],
                format_func=lambda x: "✅ Ya (Lunas)" if x == 1 else "🔴 Tidak (Menunggak)",
                index=[1, 0].index(int(p.get("tuition_fees", 1))),
                help="Faktor SHAP #1 tertinggi! Menunggak UKT adalah indikator risiko terbesar.",
            )
            scholarship_holder = st.selectbox(
                "Penerima Beasiswa?",
                options=[0, 1],
                format_func=lambda x: "✅ Ya" if x == 1 else "Tidak",
                index=[0, 1].index(int(p.get("scholarship_holder", 0))),
            )

            st.markdown("**Latar Belakang Orang Tua & Kebutuhan Khusus**")
            mothers_qual = st.selectbox(
                "Pendidikan Ibu",
                options=list(QUALIFICATION_LEVEL.keys()),
                format_func=lambda x: f"{x} – {QUALIFICATION_LEVEL[x]}",
                index=get_idx(QUALIFICATION_LEVEL.keys(), p.get("mothers_qual", 1)),
            )
            mothers_occ = st.selectbox(
                "Pekerjaan Ibu",
                options=list(OCCUPATION.keys()),
                format_func=lambda x: f"{x} – {OCCUPATION[x]}",
                index=get_idx(OCCUPATION.keys(), p.get("mothers_occ", 0)),
            )
            educational_special_needs = st.selectbox(
                "Kebutuhan Khusus Pendidikan?",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
                index=[0, 1].index(int(p.get("educational_special_needs", 0))),
            )

        with col2:
            st.markdown("**Latar Belakang Orang Tua (Ayah)**")
            fathers_qual = st.selectbox(
                "Pendidikan Ayah",
                options=list(QUALIFICATION_LEVEL.keys()),
                format_func=lambda x: f"{x} – {QUALIFICATION_LEVEL[x]}",
                index=get_idx(QUALIFICATION_LEVEL.keys(), p.get("fathers_qual", 3)),
            )
            fathers_occ = st.selectbox(
                "Pekerjaan Ayah",
                options=list(OCCUPATION.keys()),
                format_func=lambda x: f"{x} – {OCCUPATION[x]}",
                index=get_idx(OCCUPATION.keys(), p.get("fathers_occ", 1)),
            )

            st.markdown("**Indikator Makroekonomi (Default Tersedia)**")
            st.caption("Data kondisi ekonomi makro saat mahasiswa mendaftar.")
            unemployment_rate = st.number_input(
                "Tingkat Pengangguran (%)",
                min_value=0.0, max_value=30.0,
                value=float(p.get("unemployment_rate", 10.8)),
                step=0.1, format="%.1f",
            )
            col_inf, col_gdp = st.columns(2)
            with col_inf:
                inflation_rate = st.number_input(
                    "Inflasi (%)",
                    min_value=-5.0, max_value=20.0,
                    value=float(p.get("inflation_rate", 1.4)),
                    step=0.1, format="%.1f",
                )
            with col_gdp:
                gdp = st.number_input(
                    "GDP Growth (%)",
                    min_value=-10.0, max_value=15.0,
                    value=float(p.get("gdp", 1.74)),
                    step=0.01, format="%.2f",
                )

    return {
        "Mother's qualification":    float(mothers_qual),
        "Father's qualification":    float(fathers_qual),
        "Mother's occupation":       float(mothers_occ),
        "Father's occupation":       float(fathers_occ),
        "Educational special needs": float(educational_special_needs),
        "Debtor":                    float(debtor),
        "Tuition fees up to date":   float(tuition_fees),
        "Scholarship holder":        float(scholarship_holder),
        "Unemployment rate":         float(unemployment_rate),
        "Inflation rate":            float(inflation_rate),
        "GDP":                       float(gdp),
    }
