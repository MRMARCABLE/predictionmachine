"""
================================================================================
app/pages/tab_evaluasi.py
MENU UTAMA KHUSUS DOSEN: Evaluasi & Pemantauan Mahasiswa (1 Layar Padat)

Dirancang non-teknis, terpusat dalam 1 kartu evaluasi statis (tanpa perlu
scroll untuk melihat kondisi 1 mahasiswa), langsung menampilkan:
  - Status risiko & persentase risiko putus kuliah
  - Ringkasan kondisi finansial & akademik Semester 1–2
  - 3 faktor utama yang memengaruhi (bahasa awam dosen, tanpa jargon ML/SHAP)
  - Rekomendasi evaluasi konkret tentang hal yang perlu ditingkatkan
  - Panduan singkat 3 langkah cara menggunakan aplikasi di bagian bawah
================================================================================
"""

import html
import json
from typing import Any, Dict, List

import streamlit as st

from app.constants import COURSE
from app.database import get_all_students, reset_dummy_database
from predictor import FEATURE_LABELS_ID


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "M"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _format_factor_human(feat: Dict[str, Any]) -> str:
    """Ubah nama fitur + nilai mentah menjadi kalimat akademik yang mudah dipahami dosen."""
    name = feat["feature_name"]
    val = feat["raw_value"]

    try:
        num_val = float(val)
    except (TypeError, ValueError):
        num_val = 0.0

    if name == "Tuition fees up to date":
        return "Pembayaran UKT/SPP lancar" if int(round(num_val)) == 1 else "Pembayaran UKT/SPP menunggak"
    if name == "Debtor":
        return "Memiliki tunggakan biaya kuliah" if int(round(num_val)) == 1 else "Tidak memiliki tunggakan biaya"
    if name == "Scholarship holder":
        return "Penerima beasiswa aktif" if int(round(num_val)) == 1 else "Bukan penerima beasiswa"
    if name == "Curricular units 2nd sem (approved)":
        return f"Kelulusan Semester 2: {int(round(num_val))} mata kuliah"
    if name == "Curricular units 1st sem (approved)":
        return f"Kelulusan Semester 1: {int(round(num_val))} mata kuliah"
    if name == "Curricular units 2nd sem (grade)":
        return f"Rata-rata nilai Semester 2: {num_val:.2f} / 20"
    if name == "Curricular units 1st sem (grade)":
        return f"Rata-rata nilai Semester 1: {num_val:.2f} / 20"
    if name == "Curricular units 2nd sem (enrolled)":
        return f"Beban studi Semester 2: {int(round(num_val))} MK diambil"
    if name == "Curricular units 1st sem (enrolled)":
        return f"Beban studi Semester 1: {int(round(num_val))} MK diambil"
    if name == "Curricular units 2nd sem (evaluations)":
        return f"Keikutsertaan ujian Semester 2: {int(round(num_val))} evaluasi"
    if name == "Curricular units 1st sem (evaluations)":
        return f"Keikutsertaan ujian Semester 1: {int(round(num_val))} evaluasi"
    if name == "Curricular units 2nd sem (without evaluations)":
        return f"MK tanpa ujian Semester 2: {int(round(num_val))} MK"
    if name == "Curricular units 1st sem (without evaluations)":
        return f"MK tanpa ujian Semester 1: {int(round(num_val))} MK"
    if name == "Age at enrollment":
        return f"Usia saat masuk kuliah: {int(round(num_val))} tahun"
    if name == "Course":
        prodi = COURSE.get(int(round(num_val)), "Program Studi terkait")
        return f"Program studi: {prodi}"
    if name == "Admission grade":
        return f"Nilai seleksi masuk: {num_val:.1f} / 200"
    if name == "Previous qualification (grade)":
        return f"Nilai pendidikan sebelumnya: {num_val:.1f} / 200"
    if name == "Gender":
        return "Jenis kelamin: Laki-laki" if int(round(num_val)) == 1 else "Jenis kelamin: Perempuan"
    if name == "Displaced":
        return "Tinggal jauh dari rumah (perantau)" if int(round(num_val)) == 1 else "Tinggal bersama keluarga / lokal"
    if name == "Daytime/evening attendance":
        return "Jadwal kuliah: Kelas Pagi" if int(round(num_val)) == 1 else "Jadwal kuliah: Kelas Malam"
    if name == "Application mode":
        return "Jalur masuk pendaftaran"
    if name == "Mother's occupation":
        return "Latar belakang pekerjaan ibu"
    if name == "Father's occupation":
        return "Latar belakang pekerjaan ayah"
    if name == "Mother's qualification":
        return "Latar belakang pendidikan ibu"
    if name == "Father's qualification":
        return "Latar belakang pendidikan ayah"
    if name in ("Unemployment rate", "Inflation rate", "GDP"):
        return "Kondisi ekonomi umum saat mendaftar"

    return FEATURE_LABELS_ID.get(name, name)


def _build_evaluation_points(result: Dict[str, Any], features: Dict[str, Any]) -> List[str]:
    """
    Susun 2–3 poin rekomendasi evaluasi yang padat, non-teknis, dan fokus pada
    hal konkret yang perlu ditingkatkan mahasiswa & ditindaklanjuti Dosen PA.
    """
    prob_do = result["prediction"]["probability_dropout"]
    points: List[str] = []

    # 1. Bersihkan kalimat rekomendasi dari engine (hapus kata teknis 'SHAP' jika ada)
    for raw_rec in result.get("recommendations", []):
        clean = raw_rec.replace("Rekomendasi: ", "").strip()
        clean = clean.replace(" dari analisis SHAP", "")
        if clean and clean not in points:
            points.append(clean)

    # 2. Lengkapi poin peningkatan konkret berdasarkan kondisi aktual akademik/finansial
    s2_enr = int(round(float(features.get("Curricular units 2nd sem (enrolled)", 0))))
    s2_app = int(round(float(features.get("Curricular units 2nd sem (approved)", 0))))
    s2_grd = float(features.get("Curricular units 2nd sem (grade)", 0.0))
    s1_app = int(round(float(features.get("Curricular units 1st sem (approved)", 0))))
    ukt_ok = int(round(float(features.get("Tuition fees up to date", 1)))) == 1
    debtor = int(round(float(features.get("Debtor", 0)))) == 1

    if prob_do >= 0.40:
        if (not ukt_ok or debtor) and not any("keuangan" in p.lower() or "ukt" in p.lower() for p in points):
            points.append(
                "Tindak lanjuti kendala biaya: koordinasikan keringanan/cicilan UKT atau opsi beasiswa bantuan dengan bagian keuangan."
            )
        if s2_enr > 0 and s2_app < s2_enr and not any("kelulusan" in p.lower() or "sks" in p.lower() for p in points):
            points.append(
                f"Tingkatkan kelulusan mata kuliah Semester 2 (saat ini lulus {s2_app} dari {s2_enr} MK) melalui evaluasi beban KRS bersama Dosen PA."
            )
        if s2_grd < 12.0 and not any("nilai" in p.lower() or "mentoring" in p.lower() for p in points):
            points.append(
                f"Perbaiki capaian nilai rata-rata Semester 2 ({s2_grd:.2f}/20) lewat bimbingan belajar terarah atau tutorial sebaya."
            )
        if s1_app <= 3 and len(points) < 3 and not any("semester 1" in p.lower() for p in points):
            points.append(
                f"Tinjau ulang mata kuliah yang belum lulus sejak Semester 1 (baru lulus {s1_app} MK) agar tidak menumpuk di semester berikutnya."
            )
    else:
        # Mahasiswa AMAN -> tetap beri arahan pengembangan singkat
        if len(points) < 2:
            if s2_grd >= 13.5:
                points.append(
                    "Dorong mahasiswa mempertahankan konsistensi nilai dan mengikuti program pengembangan prestasi, asisten praktikum, atau beasiswa."
                )
            else:
                points.append(
                    f"Lakukan pemantauan rutin setiap akhir semester dan bantu tingkatkan nilai rata-rata ({s2_grd:.2f}/20) agar tetap stabil."
                )

    return points[:3]


def _get_cached_evaluation(predictor, student: Dict[str, Any]) -> Dict[str, Any]:
    """Cache evaluasi per mahasiswa di session_state agar perpindahan mahasiswa instan."""
    if "eval_cache" not in st.session_state:
        st.session_state["eval_cache"] = {}

    cache_key = f"{student['nim']}::{json.dumps(student['features'], sort_keys=True)}"
    if cache_key not in st.session_state["eval_cache"]:
        st.session_state["eval_cache"][cache_key] = predictor.explain_single_student(student["features"])
    return st.session_state["eval_cache"][cache_key]


def render_tab_evaluasi(predictor):
    """Render Menu Utama Dosen: 1 layar padat untuk cek & evaluasi mahasiswa + panduan bawah."""
    students = get_all_students()

    if not students:
        st.warning("Belum ada data mahasiswa terdaftar. Silakan muat data contoh atau tambah mahasiswa baru.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🔄 Muat 15 Data Contoh Mahasiswa", type="primary", width="stretch"):
                reset_dummy_database()
                st.rerun()
        with c2:
            if st.button("➕ Tambah Mahasiswa Baru", width="stretch"):
                st.session_state["active_page"] = "Tambah Mahasiswa Baru"
                st.rerun()
        return

    nim_list = [s["nim"] for s in students]
    student_by_nim = {s["nim"]: s for s in students}

    default_nim = st.session_state.get("selected_student_nim", nim_list[0])
    if default_nim not in nim_list:
        default_nim = nim_list[0]

    # ── Baris Atas Ringkas: Judul + Pemilih Mahasiswa + Aksi Cepat ────────────
    head_col, sel_col, btn_add_col, btn_list_col = st.columns(
        [1.45, 2.25, 0.72, 0.72],
        gap="small",
        vertical_alignment="center",
    )

    with head_col:
        st.markdown(
            """
            <div style="padding-block-start:0.15rem;">
                <div style="font-size:0.72rem;font-weight:700;color:#ef4444;text-transform:uppercase;letter-spacing:0.06em;">Menu Utama Dosen</div>
                <div style="font-size:1.3rem;font-weight:800;color:#0f172a;letter-spacing:-0.02em;line-height:1.15;">Evaluasi Mahasiswa</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sel_col:
        selected_nim = st.selectbox(
            "Pilih Mahasiswa",
            options=nim_list,
            index=nim_list.index(default_nim),
            format_func=lambda nim: f"{nim} — {student_by_nim[nim]['nama']} ({student_by_nim[nim]['prodi_label']})",
            label_visibility="collapsed",
            key="main_student_selector",
        )
        st.session_state["selected_student_nim"] = selected_nim

    with btn_add_col:
        if st.button("➕ Tambah", width="stretch", key="main_go_add", help="Tambah mahasiswa yang belum terdaftar"):
            st.session_state["active_page"] = "Tambah Mahasiswa Baru"
            st.rerun()

    with btn_list_col:
        if st.button("📋 Daftar", width="stretch", key="main_go_list", help="Lihat tabel seluruh mahasiswa"):
            st.session_state["active_page"] = "Daftar Mahasiswa"
            st.rerun()

    student = student_by_nim[selected_nim]
    f = student["features"]

    # ── Evaluasi Instan (Cached) ──────────────────────────────────────────────
    with st.spinner("Mengevaluasi kondisi mahasiswa..."):
        result = _get_cached_evaluation(predictor, student)

    pred = result["prediction"]
    risk_key = pred["risk_level"].split(" ")[0]  # HIGH / MEDIUM / LOW
    prob_do = pred["probability_dropout_pct"]

    status_meta = {
        "HIGH":   ("🚨 Risiko Tinggi",    "#dc2626"),
        "MEDIUM": ("⚠️ Perlu Perhatian",  "#d97706"),
        "LOW":    ("✅ Kondisi Aman",      "#16a34a"),
    }
    badge_text, bar_color = status_meta.get(risk_key, ("⚪ Terpantau", "#475569"))

    # Data ringkas untuk strip indikator
    ukt_text = "✅ Lunas" if int(round(float(f["Tuition fees up to date"]))) == 1 else "🔴 Menunggak"
    debtor_text = "🔴 Ada Tunggakan" if int(round(float(f["Debtor"]))) == 1 else "✅ Tidak Ada"
    s1_txt = f"{int(round(float(f['Curricular units 1st sem (approved)'])))}/{int(round(float(f['Curricular units 1st sem (enrolled)'])))} MK · Nilai {float(f['Curricular units 1st sem (grade)']):.1f}"
    s2_txt = f"{int(round(float(f['Curricular units 2nd sem (approved)'])))}/{int(round(float(f['Curricular units 2nd sem (enrolled)'])))} MK · Nilai {float(f['Curricular units 2nd sem (grade)']):.1f}"

    # 3 Faktor utama (bahasa dosen non-teknis)
    factors_html_parts = []
    for feat in result["top_3_shap_features"]:
        is_risk = feat["shap_value"] > 0
        row_cls = "lv-factor-risk" if is_risk else "lv-factor-safe"
        tag_cls = "lv-tag-risk" if is_risk else "lv-tag-safe"
        tag_lbl = "Perlu Perhatian" if is_risk else "Mendukung"
        desc = html.escape(_format_factor_human(feat))
        factors_html_parts.append(
            f'<div class="lv-factor-row {row_cls}">'
            f'<span class="lv-factor-text">{desc}</span>'
            f'<span class="{tag_cls}">{tag_lbl}</span>'
            f'</div>'
        )
    factors_html = "".join(factors_html_parts)

    # Poin rekomendasi evaluasi & peningkatan
    eval_points = _build_evaluation_points(result, f)
    rec_cls = "lv-rec-item lv-rec-item-ok" if risk_key == "LOW" else "lv-rec-item"
    rec_icon = "✅" if risk_key == "LOW" else "📌"
    recs_html = "".join(
        f'<li class="{rec_cls}"><span aria-hidden="true">{rec_icon}</span><span>{html.escape(pt)}</span></li>'
        for pt in eval_points
    )

    safe_name = html.escape(student["nama"])
    safe_nim = html.escape(student["nim"])
    safe_prodi = html.escape(student["prodi_label"])
    safe_init = html.escape(_initials(student["nama"]))
    age_yr = int(round(float(f["Age at enrollment"])))
    scholar_txt = "Penerima Beasiswa" if int(round(float(f["Scholarship holder"]))) == 1 else "Non-Beasiswa"

    # ── KARTU EVALUASI TUNGGAL (1 LAYAR PADAT, TANPA SCROLL) ──────────────────
    st.markdown(
        f"""
        <article class="lv-eval-card" aria-label="Kartu Evaluasi Mahasiswa">
            <div class="lv-eval-head">
                <div class="lv-eval-identity">
                    <div class="lv-eval-avatar" aria-hidden="true">{safe_init}</div>
                    <div>
                        <h2 class="lv-eval-name">{safe_name}</h2>
                        <div class="lv-eval-meta">
                            <code>{safe_nim}</code> &nbsp;·&nbsp; {safe_prodi} &nbsp;·&nbsp; Angkatan {int(student['angkatan'])} &nbsp;·&nbsp; Usia {age_yr} th &nbsp;·&nbsp; {scholar_txt}
                        </div>
                    </div>
                </div>
                <div class="lv-eval-risk-box">
                    <span class="lv-status-badge lv-status-{risk_key}">{badge_text}</span>
                    <div class="lv-score-wrap">
                        <div class="lv-score-label">
                            <span>Risiko Putus Kuliah</span>
                            <span style="color:{bar_color};">{prob_do:.1f}%</span>
                        </div>
                        <div class="lv-score-bar">
                            <div class="lv-score-fill" style="inline-size:{min(max(prob_do, 3.0), 100.0):.1f}%;background:{bar_color};"></div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="lv-stat-strip">
                <div class="lv-stat-cell">
                    <div class="lv-stat-k">Pembayaran UKT</div>
                    <div class="lv-stat-v">{ukt_text}</div>
                </div>
                <div class="lv-stat-cell">
                    <div class="lv-stat-k">Tunggakan Biaya</div>
                    <div class="lv-stat-v">{debtor_text}</div>
                </div>
                <div class="lv-stat-cell">
                    <div class="lv-stat-k">Akademik Semester 1</div>
                    <div class="lv-stat-v">{s1_txt}</div>
                </div>
                <div class="lv-stat-cell">
                    <div class="lv-stat-k">Akademik Semester 2</div>
                    <div class="lv-stat-v">{s2_txt}</div>
                </div>
            </div>
            <div class="lv-eval-body">
                <div class="lv-eval-col-left">
                    <h3 class="lv-col-heading">🔎 Faktor Utama yang Memengaruhi</h3>
                    {factors_html}
                </div>
                <div class="lv-eval-col-right">
                    <h3 class="lv-col-heading">💡 Evaluasi &amp; Hal yang Perlu Ditingkatkan</h3>
                    <ul class="lv-rec-list">
                        {recs_html}
                    </ul>
                </div>
            </div>
        </article>
        """,
        unsafe_allow_html=True,
    )
