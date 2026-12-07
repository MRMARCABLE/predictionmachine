"""
================================================================================
pages/tab_panduan.py
Halaman Panduan Penggunaan Sistem (Laravel Dashboard Style).
================================================================================
"""

import streamlit as st

from app.styles import render_page_header


def render_tab_panduan():
    """Render halaman Panduan Penggunaan."""
    render_page_header(
        breadcrumb="Panduan Sistem",
        title="Panduan Penggunaan & Arsitektur Sistem",
        subtitle="Alur kerja Dosen Pembimbing Akademik (PA), interpretasi skor SHAP, dan spesifikasi teknis model 36 fitur.",
        badges=[
            ("Versi 2.0", "red"),
            ("36 Fitur · SQLite", ""),
        ],
    )

    col_left, col_right = st.columns([1.3, 1.0], gap="large")

    with col_left:
        st.markdown(
            """
            <div class="lv-panel">
                <div class="lv-panel-header">
                    <div>
                        <h2 class="lv-panel-title">🔄 Alur Kerja Dosen di Dashboard</h2>
                        <p class="lv-panel-desc">Dirancang menyerupai panel admin kampus (SIAKAD) agar cepat dipakai.</p>
                    </div>
                </div>
                <ol style="margin:0;padding-inline-start:1.25rem;line-height:1.8;color:#334155;">
                    <li><b>Dashboard Overview:</b> Pantau ringkasan jumlah mahasiswa <i>HIGH / MEDIUM / LOW risk</i>, filter tabel risiko, lalu klik <b>Lihat Analisis SHAP</b> untuk langsung memeriksa mahasiswa prioritas.</li>
                    <li><b>Analisis & Prediksi:</b> Pilih mahasiswa terdaftar dari database SQLite (<code>data/students.db</code>) yang sudah menyimpan 36 fitur lengkap, lalu jalankan prediksi + SHAP + rekomendasi intervensi dalam 1 klik.</li>
                    <li><b>Tambah Mahasiswa:</b> Jika mahasiswa belum terdaftar, masukkan identitas (NIM, Nama, Angkatan) beserta form 36 fitur (atau gunakan tombol preset demo) untuk menyimpannya permanen ke database.</li>
                    <li><b>Performa & SHAP Model:</b> Tinjau evaluasi Decision Tree vs Random Forest, Confusion Matrix, dan grafik SHAP global.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="lv-panel">
                <div class="lv-panel-header">
                    <div>
                        <h2 class="lv-panel-title">🧠 Cara Membaca SHAP Explainability</h2>
                        <p class="lv-panel-desc">Transparansi keputusan AI untuk setiap individu mahasiswa.</p>
                    </div>
                </div>
                <ul style="margin:0;padding-inline-start:1.2rem;line-height:1.75;color:#334155;">
                    <li><b>🔺 SHAP Positif (+):</b> Fitur tersebut <b>mendorong</b> risiko Drop-Out (contoh: UKT menunggak, memiliki hutang/debtor, sedikit MK lulus).</li>
                    <li><b>🔻 SHAP Negatif (-):</b> Fitur tersebut <b>menahan</b> risiko / mendorong kelulusan (contoh: nilai rata-rata tinggi, penerima beasiswa, lulus semua MK).</li>
                    <li><b>Nilai Absolut |SHAP|:</b> Menunjukkan besar pengaruh fitur terhadap skor akhir mahasiswa tersebut.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="lv-panel">
                <div class="lv-panel-header">
                    <div>
                        <h2 class="lv-panel-title">🚦 Kategori Tingkat Risiko</h2>
                        <p class="lv-panel-desc">Ambang batas probabilitas untuk intervensi kampus.</p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(
            [
                {"Level": "🟢 LOW",    "Prob. DO": "< 40%",    "Tindakan": "Pantau rutin berkala"},
                {"Level": "🟡 MEDIUM", "Prob. DO": "40% – 69%", "Tindakan": "Konseling preventif PA"},
                {"Level": "🔴 HIGH",   "Prob. DO": "≥ 70%",    "Tindakan": "Intervensi segera"},
            ],
            width="stretch",
            hide_index=True,
        )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="lv-panel">
                <div class="lv-panel-header">
                    <div>
                        <h2 class="lv-panel-title">🗂️ 5 Domain (36 Fitur Lengkap)</h2>
                        <p class="lv-panel-desc">Seluruh fitur UCI dataset dipertahankan utuh.</p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(
            [
                {"Domain": "👤 A. Demografi",     "Fitur": 6,  "Contoh": "Usia, gender, status nikah, rantau"},
                {"Domain": "💰 B. Finansial",     "Fitur": 11, "Contoh": "UKT, debtor, beasiswa, ortu, GDP"},
                {"Domain": "🏫 C. Admisi",        "Fitur": 7,  "Contoh": "Jalur masuk, prodi, nilai masuk"},
                {"Domain": "📚 D1. Akademik S1",  "Fitur": 6,  "Contoh": "SKS diambil, MK lulus, nilai S1"},
                {"Domain": "📚 D2. Akademik S2",  "Fitur": 6,  "Contoh": "SKS diambil, MK lulus, nilai S2"},
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown(
        """
        <div class="lv-panel">
            <div class="lv-panel-header">
                <div>
                    <h2 class="lv-panel-title">📌 Spesifikasi Teknis Pipeline</h2>
                    <p class="lv-panel-desc">Arsitektur Machine Learning bebas data leakage.</p>
                </div>
            </div>
            <p style="margin:0;color:#334155;line-height:1.75;font-size:0.9rem;">
                <b>Algoritma:</b> Random Forest Classifier (300 trees, GridSearchCV 5-Fold Stratified CV) &nbsp;|&nbsp;
                <b>Preprocessing:</b> One-Hot Encoding + StandardScaler + SMOTE 50:50 (khusus data latih) &nbsp;|&nbsp;
                <b>Dimensi:</b> 36 fitur asli → 227 fitur terenkode &nbsp;|&nbsp;
                <b>Evaluasi Test Set Murni:</b> Accuracy <b>92.3%</b> · Precision <b>91.3%</b> · Recall <b>88.7%</b> · F1 <b>90.0%</b> · ROC-AUC <b>0.972</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
