"""
================================================================================
APLIKASI STREAMLIT - SISTEM DETEKSI DINI RISIKO DROP-OUT MAHASISWA
Menggunakan Random Forest + SHAP Explainability
================================================================================
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

# Pastikan working directory benar agar path model/preprocessor terbaca
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predictor import DropoutPrescriptivePredictor

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="🎓 Prediksi Risiko Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Mapping label kategorikal agar form lebih user-friendly
MARITAL_STATUS = {1: "Lajang", 2: "Menikah", 3: "Duda/Janda", 4: "Cerai", 5: "Facto Union", 6: "Legal Separation"}
APPLICATION_MODE = {
    1: "1st phase – general contingent", 2: "Ordinance No. 612/93",
    5: "1st phase – special contingent (Azores Island)", 7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
    16: "1st phase – special contingent (Madeira Island)", 17: "2nd phase – general contingent",
    18: "3rd phase – general contingent", 26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
    27: "Ordinance No. 533-A/99, item b3 (Other Institution)", 39: "Over 23 years old",
    42: "Transfer", 43: "Change of course", 44: "Technological specialization diploma holders",
    51: "Change of institution/course", 53: "Short cycle diploma holders",
    57: "Change of institution/course (International)",
}
COURSE = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening attendance)", 9003: "Agronomy",
    9070: "Communication Design", 9085: "Veterinary Nursing",
    9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service",
    9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management (evening attendance)",
}
PREV_QUALIFICATION = {
    1: "Secondary education", 2: "Higher education – bachelor's degree",
    3: "Higher education – degree", 4: "Higher education – master's",
    5: "Higher education – doctorate", 6: "Frequency of higher education",
    9: "12th year – not completed", 10: "11th year – not completed",
    12: "Other – 11th year", 14: "10th year",
    15: "10th year – not completed", 19: "Basic education 3rd cycle",
    38: "Basic education 2nd cycle", 39: "Technological specialization",
    40: "Higher education – degree (1st cycle)", 42: "Professional higher tech course",
    43: "Higher education – master (2nd cycle)",
}
NATIONALITY = {
    1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian", 13: "Dutch",
    14: "English", 17: "Lithuanian", 21: "Angolan", 22: "Cape Verdean",
    24: "Guinean", 25: "Mozambican", 26: "Santomean", 32: "Turkish",
    41: "Brazilian", 62: "Romanian", 100: "Moldova", 101: "Mexican",
    103: "Ukrainian", 105: "Russian", 108: "Cuban", 109: "Colombian",
}
QUALIFICATION_LEVEL = {
    1: "Secondary Education", 2: "Higher Ed. – Bachelor", 3: "Higher Ed. – Degree",
    4: "Higher Ed. – Master", 5: "Higher Ed. – Doctorate",
    6: "Frequency of Higher Ed.", 9: "12th Year (not completed)",
    10: "11th Year (not completed)", 11: "7th Year (Old)", 12: "Other – 11th Year",
    14: "10th Year", 18: "General Commerce Course", 19: "Basic Ed. 3rd Cycle",
    22: "Technical-Professional Course", 26: "7th Year of Schooling",
    27: "2nd Cycle of Basic Ed.", 29: "9th Year – not completed",
    30: "8th Year", 34: "Unknown", 35: "Can't Read or Write",
    36: "Can Read Without 4th Year", 37: "Basic Ed. 1st Cycle (4th Year)",
    38: "Basic Ed. 2nd Cycle (6th Year)", 39: "Tech. Specialization",
    40: "Higher Ed. 1st Cycle", 41: "Specialized Higher Studies",
    42: "Professional Higher Tech.", 43: "Higher Ed. Master (2nd Cycle)",
    44: "Higher Ed. Doctorate (3rd Cycle)",
}
OCCUPATION = {
    0: "Student", 1: "Legislative/Executive Rep.", 2: "Intellectual & Scientific",
    3: "Intermediate Technician", 4: "Administrative staff",
    5: "Personal Services & Security", 6: "Farmers & Fishers",
    7: "Industry & Construction Workers", 8: "Machine Operators",
    9: "Unskilled Workers", 10: "Armed Forces", 90: "Other",
    99: "Blank", 122: "Health professionals", 123: "Teachers",
    125: "ICT Specialists", 131: "Mid-level science & engineering",
    132: "Mid-level health tech.", 134: "Mid-level legal & social",
    141: "Secretaries & data processing", 143: "Finance & accounting",
    144: "Other administrative support", 151: "Personal service workers",
    152: "Sellers", 153: "Personal care workers", 171: "Skilled construction",
    173: "Skilled manufacturing", 175: "Skilled food processing",
    191: "Cleaning workers", 192: "Unskilled agriculture",
    193: "Unskilled manufacturing & transport", 194: "Meal preparation",
}


# ==============================================================================
# INISIALISASI MODEL (cached agar tidak reload setiap interaksi)
# ==============================================================================
@st.cache_resource(show_spinner="⏳ Memuat model AI, harap tunggu...")
def load_predictor():
    return DropoutPrescriptivePredictor(
        model_path="model/random_forest_dropout.joblib",
        preprocessor_path="processed_data/2_encoded/preprocessor.joblib",
    )


@st.cache_data
def load_evaluation_metrics():
    with open("model/evaluation_metrics.json", "r") as f:
        return json.load(f)


# ==============================================================================
# CUSTOM CSS
# ==============================================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
        color: white;
    }
    .metric-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .risk-HIGH {
        background: linear-gradient(135deg, #ff4757, #c0392b);
        color: white;
        padding: 1rem 2rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: bold;
        text-align: center;
    }
    .risk-MEDIUM {
        background: linear-gradient(135deg, #ffa502, #e67e22);
        color: white;
        padding: 1rem 2rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: bold;
        text-align: center;
    }
    .risk-LOW {
        background: linear-gradient(135deg, #2ed573, #27ae60);
        color: white;
        padding: 1rem 2rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: bold;
        text-align: center;
    }
    .shap-positive {
        background: #fff5f5;
        border-left: 4px solid #ff4757;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.4rem 0;
    }
    .shap-negative {
        background: #f0fff4;
        border-left: 4px solid #2ed573;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.4rem 0;
    }
    .rec-card {
        background: #f8f9ff;
        border: 1px solid #c3cfe2;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        border-left: 4px solid #4a90d9;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HEADER
# ==============================================================================
st.markdown("""
<div class="main-header">
    <h1>🎓 Sistem Deteksi Dini Risiko Drop-Out Mahasiswa</h1>
    <p style="font-size:1.1rem; opacity:0.85; margin:0;">
        Powered by <strong>Random Forest + SHAP Explainability</strong> &nbsp;|&nbsp;
        Akurasi <strong>92.3%</strong> &nbsp;|&nbsp; ROC-AUC <strong>0.972</strong>
    </p>
</div>
""", unsafe_allow_html=True)

# Load model
try:
    predictor = load_predictor()
    metrics = load_evaluation_metrics()
except Exception as e:
    st.error(f"❌ Gagal memuat model: {e}")
    st.stop()

# ==============================================================================
# NAVIGASI TAB
# ==============================================================================
tab1, tab2, tab3 = st.tabs(["🔍 Prediksi Mahasiswa", "📊 Performa Model", "📖 Panduan Penggunaan"])

# ==============================================================================
# TAB 1: PREDIKSI
# ==============================================================================
with tab1:
    st.markdown("### 📋 Input Data Mahasiswa")
    st.info("Isi seluruh data mahasiswa di bawah ini, lalu klik **Prediksi Risiko** untuk melihat hasilnya.")

    with st.form("prediction_form"):
        # ── BAGIAN A: DEMOGRAFI ───────────────────────────────────────────────
        with st.expander("👤 A. Data Demografi", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                marital_status = st.selectbox(
                    "Status Pernikahan",
                    options=list(MARITAL_STATUS.keys()),
                    format_func=lambda x: f"{x} – {MARITAL_STATUS[x]}",
                    index=0,
                )
                gender = st.selectbox("Jenis Kelamin", options=[1, 0],
                                      format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan")
            with col2:
                nationality = st.selectbox(
                    "Kewarganegaraan",
                    options=list(NATIONALITY.keys()),
                    format_func=lambda x: f"{x} – {NATIONALITY[x]}",
                    index=0,
                )
                age_at_enrollment = st.number_input("Usia Saat Mendaftar", min_value=15, max_value=70, value=19)
            with col3:
                displaced = st.selectbox("Mahasiswa Rantau?", options=[0, 1],
                                         format_func=lambda x: "Ya" if x == 1 else "Tidak")
                international = st.selectbox("Mahasiswa Internasional?", options=[0, 1],
                                             format_func=lambda x: "Ya" if x == 1 else "Tidak")

        # ── BAGIAN B: SOSIAL-EKONOMI & FINANSIAL ─────────────────────────────
        with st.expander("💰 B. Sosial-Ekonomi & Finansial", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                mothers_qual = st.selectbox(
                    "Pendidikan Ibu",
                    options=list(QUALIFICATION_LEVEL.keys()),
                    format_func=lambda x: f"{x} – {QUALIFICATION_LEVEL[x]}",
                    index=0,
                )
                mothers_occ = st.selectbox(
                    "Pekerjaan Ibu",
                    options=list(OCCUPATION.keys()),
                    format_func=lambda x: f"{x} – {OCCUPATION[x]}",
                    index=0,
                )
                debtor = st.selectbox("Memiliki Tunggakan/Hutang?", options=[0, 1],
                                      format_func=lambda x: "Ya (Debtor)" if x == 1 else "Tidak")
                scholarship_holder = st.selectbox("Penerima Beasiswa?", options=[0, 1],
                                                  format_func=lambda x: "Ya" if x == 1 else "Tidak")
                educational_special_needs = st.selectbox("Kebutuhan Khusus Pendidikan?", options=[0, 1],
                                                         format_func=lambda x: "Ya" if x == 1 else "Tidak")
            with col2:
                fathers_qual = st.selectbox(
                    "Pendidikan Ayah",
                    options=list(QUALIFICATION_LEVEL.keys()),
                    format_func=lambda x: f"{x} – {QUALIFICATION_LEVEL[x]}",
                    index=2,
                )
                fathers_occ = st.selectbox(
                    "Pekerjaan Ayah",
                    options=list(OCCUPATION.keys()),
                    format_func=lambda x: f"{x} – {OCCUPATION[x]}",
                    index=1,
                )
                tuition_fees = st.selectbox("Pembayaran UKT/SPP Tepat Waktu?", options=[1, 0],
                                            format_func=lambda x: "Ya (Lunas)" if x == 1 else "Tidak (Menunggak)")
                unemployment_rate = st.number_input("Tingkat Pengangguran (%)", min_value=0.0, max_value=30.0,
                                                    value=10.8, step=0.1, format="%.1f")
                col_inf, col_gdp = st.columns(2)
                with col_inf:
                    inflation_rate = st.number_input("Inflasi (%)", min_value=-5.0, max_value=20.0,
                                                     value=1.4, step=0.1, format="%.1f")
                with col_gdp:
                    gdp = st.number_input("GDP Growth (%)", min_value=-10.0, max_value=15.0,
                                          value=1.74, step=0.01, format="%.2f")

        # ── BAGIAN C: ADMISI ──────────────────────────────────────────────────
        with st.expander("🏫 C. Data Admisi & Akademik Awal", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                application_mode = st.selectbox(
                    "Jalur Pendaftaran",
                    options=list(APPLICATION_MODE.keys()),
                    format_func=lambda x: f"{x} – {APPLICATION_MODE[x][:40]}",
                    index=0,
                )
                course = st.selectbox(
                    "Program Studi",
                    options=list(COURSE.keys()),
                    format_func=lambda x: f"{x} – {COURSE[x]}",
                    index=0,
                )
                prev_qualification = st.selectbox(
                    "Kualifikasi Pendidikan Sebelumnya",
                    options=list(PREV_QUALIFICATION.keys()),
                    format_func=lambda x: f"{x} – {PREV_QUALIFICATION[x]}",
                    index=0,
                )
            with col2:
                application_order = st.number_input("Urutan Pilihan Program Studi", min_value=0, max_value=9, value=1)
                daytime_attendance = st.selectbox("Waktu Perkuliahan", options=[1, 0],
                                                  format_func=lambda x: "Pagi (Daytime)" if x == 1 else "Malam (Evening)")
                prev_qual_grade = st.number_input("Nilai Pendidikan Sebelumnya (0–200)",
                                                  min_value=0.0, max_value=200.0, value=140.0, step=0.5)
            with col3:
                admission_grade = st.number_input("Nilai Ujian Masuk (0–200)",
                                                  min_value=0.0, max_value=200.0, value=140.7, step=0.1)

        # ── BAGIAN D1: AKADEMIK SEMESTER 1 ───────────────────────────────────
        with st.expander("📚 D1. Akademik Semester 1", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                cu1_credited = st.number_input("SKS Diakui/Konversi Sem 1", min_value=0, max_value=20, value=0)
                cu1_enrolled = st.number_input("SKS Diambil Sem 1", min_value=0, max_value=30, value=6)
            with col2:
                cu1_evaluations = st.number_input("Jumlah Evaluasi/Ujian Sem 1", min_value=0, max_value=50, value=6)
                cu1_approved = st.number_input("Mata Kuliah Lulus Sem 1", min_value=0, max_value=30, value=6)
            with col3:
                cu1_grade = st.number_input("Rata-rata Nilai Sem 1 (0–20)",
                                            min_value=0.0, max_value=20.0, value=13.17, step=0.01)
                cu1_no_eval = st.number_input("MK Tanpa Evaluasi Sem 1", min_value=0, max_value=20, value=0)

        # ── BAGIAN D2: AKADEMIK SEMESTER 2 ───────────────────────────────────
        with st.expander("📚 D2. Akademik Semester 2", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                cu2_credited = st.number_input("SKS Diakui/Konversi Sem 2", min_value=0, max_value=20, value=0)
                cu2_enrolled = st.number_input("SKS Diambil Sem 2", min_value=0, max_value=30, value=6)
            with col2:
                cu2_evaluations = st.number_input("Jumlah Evaluasi/Ujian Sem 2", min_value=0, max_value=50, value=6)
                cu2_approved = st.number_input("Mata Kuliah Lulus Sem 2", min_value=0, max_value=30, value=6)
            with col3:
                cu2_grade = st.number_input("Rata-rata Nilai Sem 2 (0–20)",
                                            min_value=0.0, max_value=20.0, value=13.0, step=0.01)
                cu2_no_eval = st.number_input("MK Tanpa Evaluasi Sem 2", min_value=0, max_value=20, value=0)

        # ── TOMBOL SUBMIT ─────────────────────────────────────────────────────
        st.markdown("---")
        submitted = st.form_submit_button(
            "🔮 Prediksi Risiko Dropout",
            use_container_width=True,
            type="primary",
        )

    # ===========================================================================
    # OUTPUT HASIL PREDIKSI
    # ===========================================================================
    if submitted:
        student_data = {
            "Marital status": float(marital_status),
            "Application mode": float(application_mode),
            "Application order": float(application_order),
            "Course": float(course),
            "Daytime/evening attendance": float(daytime_attendance),
            "Previous qualification": float(prev_qualification),
            "Previous qualification (grade)": float(prev_qual_grade),
            "Nacionality": float(nationality),
            "Mother's qualification": float(mothers_qual),
            "Father's qualification": float(fathers_qual),
            "Mother's occupation": float(mothers_occ),
            "Father's occupation": float(fathers_occ),
            "Admission grade": float(admission_grade),
            "Displaced": float(displaced),
            "Educational special needs": float(educational_special_needs),
            "Debtor": float(debtor),
            "Tuition fees up to date": float(tuition_fees),
            "Gender": float(gender),
            "Scholarship holder": float(scholarship_holder),
            "Age at enrollment": float(age_at_enrollment),
            "International": float(international),
            "Curricular units 1st sem (credited)": float(cu1_credited),
            "Curricular units 1st sem (enrolled)": float(cu1_enrolled),
            "Curricular units 1st sem (evaluations)": float(cu1_evaluations),
            "Curricular units 1st sem (approved)": float(cu1_approved),
            "Curricular units 1st sem (grade)": float(cu1_grade),
            "Curricular units 1st sem (without evaluations)": float(cu1_no_eval),
            "Curricular units 2nd sem (credited)": float(cu2_credited),
            "Curricular units 2nd sem (enrolled)": float(cu2_enrolled),
            "Curricular units 2nd sem (evaluations)": float(cu2_evaluations),
            "Curricular units 2nd sem (approved)": float(cu2_approved),
            "Curricular units 2nd sem (grade)": float(cu2_grade),
            "Curricular units 2nd sem (without evaluations)": float(cu2_no_eval),
            "Unemployment rate": float(unemployment_rate),
            "Inflation rate": float(inflation_rate),
            "GDP": float(gdp),
        }

        with st.spinner("🤖 Model sedang menganalisis data mahasiswa..."):
            try:
                result = predictor.explain_single_student(student_data)
            except Exception as e:
                st.error(f"❌ Error saat prediksi: {e}")
                st.stop()

        pred = result["prediction"]
        risk_key = pred["risk_level"].split(" ")[0]  # "HIGH", "MEDIUM", or "LOW"

        st.markdown("---")
        st.markdown("## 🎯 Hasil Prediksi")

        # ── RISK BADGE ────────────────────────────────────────────────────────
        col_badge, col_prob = st.columns([1, 2])
        with col_badge:
            emoji_map = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
            st.markdown(
                f'<div class="risk-{risk_key}">'
                f'{emoji_map.get(risk_key, "⚪")} {pred["risk_level"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            status_icon = "⛔" if pred["label"] == "Dropout" else "✅"
            st.markdown(
                f'<div style="text-align:center; font-size:1.2rem; font-weight:bold;">'
                f'Prediksi: {status_icon} <strong>{pred["label"]}</strong></div>',
                unsafe_allow_html=True,
            )

        with col_prob:
            st.markdown("**Distribusi Probabilitas:**")
            prob_do = pred["probability_dropout_pct"]
            prob_gr = pred["probability_graduate_pct"]

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.metric(
                    label="⛔ Probabilitas Dropout",
                    value=f"{prob_do:.1f}%",
                    delta=f"{'▲ Berbahaya' if prob_do >= 70 else ('⚠ Waspada' if prob_do >= 40 else '✓ Aman')}",
                    delta_color="inverse" if prob_do >= 50 else "normal",
                )
            with col_p2:
                st.metric(
                    label="✅ Probabilitas Graduate",
                    value=f"{prob_gr:.1f}%",
                    delta=f"{'✓ Aman' if prob_gr >= 60 else ('⚠ Perlu Pantau' if prob_gr >= 40 else '▲ Risiko Tinggi')}",
                    delta_color="normal" if prob_gr >= 50 else "inverse",
                )

            st.markdown("**Progress Bar Risiko:**")
            st.progress(
                pred["probability_dropout"],
                text=f"Risiko Dropout: {prob_do:.1f}%"
            )

        st.markdown("---")

        # ── TOP 3 SHAP FEATURES ───────────────────────────────────────────────
        st.markdown("### 🧠 Top 3 Faktor Penyebab Utama (SHAP Explainability)")
        st.caption("Faktor-faktor berikut adalah yang paling mempengaruhi prediksi model untuk mahasiswa ini.")

        shap_col1, shap_col2, shap_col3 = st.columns(3)
        cols = [shap_col1, shap_col2, shap_col3]

        for i, feat in enumerate(result["top_3_shap_features"]):
            is_risk = feat["shap_value"] > 0
            card_class = "shap-positive" if is_risk else "shap-negative"
            arrow = "🔺" if is_risk else "🔻"
            with cols[i]:
                st.markdown(
                    f'<div class="{card_class}">'
                    f'<strong>#{feat["rank"]} {arrow} {feat["feature_label_id"]}</strong><br>'
                    f'<small><b>Nilai:</b> {feat["raw_value"]} &nbsp;|&nbsp; '
                    f'<b>SHAP:</b> {feat["shap_value"]:+.4f}</small><br>'
                    f'<small style="font-style:italic;">{feat["impact_direction"]}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # ── REKOMENDASI INTERVENSI ────────────────────────────────────────────
        st.markdown("### 💡 Rekomendasi Intervensi (Rule-Engine)")
        st.caption("Langkah aksi yang disarankan berdasarkan analisis faktor risiko di atas.")

        for i, rec in enumerate(result["recommendations"], 1):
            # Hapus prefix "Rekomendasi: " kalau ada
            clean_rec = rec.replace("Rekomendasi: ", "")
            st.markdown(
                f'<div class="rec-card">📌 <strong>Rekomendasi {i}:</strong> {clean_rec}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ── EKSPANDER: DATA LENGKAP JSON ──────────────────────────────────────
        with st.expander("🔎 Lihat Payload JSON Lengkap (untuk debugging/integrasi API)"):
            st.json(result)


# ==============================================================================
# TAB 2: PERFORMA MODEL
# ==============================================================================
with tab2:
    st.markdown("## 📊 Perbandingan Performa Model")
    st.markdown("Berikut adalah hasil evaluasi dua model yang telah dilatih dan dibandingkan pada **test set murni (20%)**.")

    comparison = metrics.get("comparison_on_pure_test_set", {})

    # ── TABEL PERBANDINGAN ────────────────────────────────────────────────────
    model_data = []
    for key, m in comparison.items():
        model_data.append({
            "Model": m["model_name"],
            "Akurasi Test": f"{m['test_accuracy']*100:.2f}%",
            "F1-Score Dropout": f"{m['test_f1_dropout']*100:.2f}%",
            "F1-Score Macro": f"{m['test_f1_macro']*100:.2f}%",
            "Precision Dropout": f"{m['test_precision_dropout']*100:.2f}%",
            "Recall Dropout": f"{m['test_recall_dropout']*100:.2f}%",
            "ROC-AUC": f"{m['test_roc_auc']:.4f}",
        })

    df_perf = pd.DataFrame(model_data)
    st.dataframe(df_perf, use_container_width=True, hide_index=True)

    # ── METRIK HIGHLIGHT ──────────────────────────────────────────────────────
    st.markdown("### 🏆 Model Terbaik: Random Forest (Optimal Tuned)")
    rf = comparison.get("RandomForest_Optimal", {})
    dt = comparison.get("DecisionTree_Baseline", {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Akurasi", f"{rf['test_accuracy']*100:.1f}%",
                  delta=f"+{(rf['test_accuracy']-dt['test_accuracy'])*100:.1f}% vs Baseline")
    with col2:
        st.metric("📈 F1 Dropout", f"{rf['test_f1_dropout']*100:.1f}%",
                  delta=f"+{(rf['test_f1_dropout']-dt['test_f1_dropout'])*100:.1f}% vs Baseline")
    with col3:
        st.metric("🔍 ROC-AUC", f"{rf['test_roc_auc']:.4f}",
                  delta=f"+{rf['test_roc_auc']-dt['test_roc_auc']:.4f} vs Baseline")
    with col4:
        st.metric("⚙️ Estimators", metrics.get("best_hyperparameters", {}).get("n_estimators", "N/A"))

    # ── CONFUSION MATRIX ──────────────────────────────────────────────────────
    st.markdown("### 🔢 Confusion Matrix")
    cm_col1, cm_col2 = st.columns(2)

    for col_ui, (model_key, model_name) in zip(
        [cm_col1, cm_col2],
        [("DecisionTree_Baseline", "Decision Tree (Baseline)"),
         ("RandomForest_Optimal", "Random Forest (Optimal)")],
    ):
        cm = comparison[model_key]["confusion_matrix"]
        with col_ui:
            st.markdown(f"**{model_name}**")
            cm_df = pd.DataFrame(
                cm,
                index=["Aktual: Graduate", "Aktual: Dropout"],
                columns=["Pred: Graduate", "Pred: Dropout"],
            )
            st.dataframe(cm_df, use_container_width=True)
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            total = tn + fp + fn + tp
            st.caption(f"TP={tp} | FP={fp} | FN={fn} | TN={tn} | Total={total}")

    # ── GRAFIK MODEL COMPARISON ───────────────────────────────────────────────
    model_img = "model/model_comparison.png"
    if os.path.exists(model_img):
        st.markdown("### 📉 Grafik Perbandingan Model")
        st.image(model_img, use_container_width=True)

    # ── SHAP GLOBAL PLOTS ─────────────────────────────────────────────────────
    st.markdown("### 🌐 SHAP Global Feature Importance")
    shap_imgs = {
        "SHAP – Individual Sample #117": "model/shap_table_1_individual_117.png",
        "SHAP – Domain Summary": "model/shap_table_2_domain_summary.png",
        "SHAP – All 36 Features": "model/shap_table_3_all_36_features.png",
    }
    for caption, path in shap_imgs.items():
        if os.path.exists(path):
            st.markdown(f"**{caption}**")
            st.image(path, use_container_width=True)
            st.markdown("---")

    # ── HYPERPARAMETER INFO ───────────────────────────────────────────────────
    with st.expander("⚙️ Hyperparameter Terbaik (GridSearchCV)"):
        hp = metrics.get("best_hyperparameters", {})
        st.json(hp)
        st.caption(f"CV F1-Score (Best): {metrics.get('cv_best_f1_score', 'N/A'):.4f}")


# ==============================================================================
# TAB 3: PANDUAN
# ==============================================================================
with tab3:
    st.markdown("## 📖 Panduan Penggunaan Aplikasi")
    st.markdown("""
### 🎯 Tujuan Aplikasi
Aplikasi ini dirancang untuk **mendeteksi dini mahasiswa yang berisiko dropout** menggunakan
model **Random Forest** yang telah dilatih dengan dataset UCI *Students' Dropout and Academic Success*.

---

### 🔄 Cara Menggunakan
1. **Buka tab "🔍 Prediksi Mahasiswa"**
2. **Isi seluruh data mahasiswa** pada form yang tersedia:
   - 👤 Data Demografi (status pernikahan, usia, jenis kelamin, dll.)
   - 💰 Sosial-Ekonomi & Finansial (tunggakan UKT, beasiswa, pendidikan orang tua)
   - 🏫 Data Admisi (jalur masuk, program studi, nilai ujian masuk)
   - 📚 Data Akademik Semester 1 & Semester 2 (SKS, nilai, kelulusan MK)
3. **Klik tombol "🔮 Prediksi Risiko Dropout"**
4. **Lihat hasil prediksi**, meliputi:
   - 🔴/🟡/🟢 Level risiko (HIGH/MEDIUM/LOW)
   - Probabilitas Dropout vs Graduate
   - Top 3 faktor penyebab (SHAP)
   - Rekomendasi intervensi yang dipersonalisasi

---

### 📊 Interpretasi Hasil

| Level Risiko | Probabilitas Dropout | Makna | Tindakan |
|---|---|---|---|
| 🟢 **LOW** | < 40% | Mahasiswa aman | Pantau rutin |
| 🟡 **MEDIUM** | 40% – 69% | Perlu waspada | Konseling preventif |
| 🔴 **HIGH** | ≥ 70% | Risiko sangat tinggi | Intervensi segera |

---

### 🧠 Tentang SHAP Explainability
**SHAP (SHapley Additive exPlanations)** menjelaskan *mengapa* model membuat prediksi tertentu:
- 🔺 **SHAP positif** → fitur tersebut **mendorong** prediksi Dropout
- 🔻 **SHAP negatif** → fitur tersebut **menahan** risiko (mendorong Graduate)
- Nilai absolut SHAP menunjukkan seberapa besar pengaruh fitur tersebut

---

### 📌 Catatan Teknis
- **Model:** Random Forest (300 estimators, tuned via GridSearchCV)
- **Preprocessing:** One-Hot Encoding + StandardScaler + SMOTE balancing
- **Dataset:** 36 fitur → 227 fitur terenkode
- **Test Accuracy:** 92.3% | **ROC-AUC:** 0.972
- **Target:** Binary classification — Dropout (1) vs Graduate (0)
""")

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#888; font-size:0.85rem; padding: 0.5rem 0 1rem 0;">
        🎓 Sistem Prediksi Performa Akademik Mahasiswa &nbsp;|&nbsp;
        Random Forest + SHAP &nbsp;|&nbsp;
        Semester 3 – AI Course &nbsp;|&nbsp;
        2026
    </div>
    """,
    unsafe_allow_html=True,
)
