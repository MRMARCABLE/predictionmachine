"""
================================================================================
app/pages/tab_dashboard.py
Halaman Daftar & Monitoring Seluruh Mahasiswa (Bahasa Dosen Non-Teknis):
  - 4 KPI Stat Cards (Total, Risiko Tinggi, Perlu Perhatian, Aman)
  - Tabel pencarian & filter status risiko seluruh mahasiswa bimbingan
  - Tombol 1-klik untuk langsung membuka Kartu Evaluasi Mahasiswa di Menu Utama
================================================================================
"""

import pandas as pd
import streamlit as st

from app.database import delete_student, get_all_students, reset_dummy_database
from app.styles import render_page_header


def _score_all_students(predictor, students: list) -> pd.DataFrame:
    """Hitung persentase risiko putus kuliah secara batch untuk seluruh mahasiswa."""
    if not students:
        return pd.DataFrame()

    feature_rows = [s["features"] for s in students]
    df_raw = pd.DataFrame(feature_rows)
    X_enc = pd.DataFrame(
        predictor.preprocessor.transform(df_raw),
        columns=predictor.encoded_feature_names,
    )
    probs = predictor.model.predict_proba(X_enc)[:, 1]

    records = []
    for s, prob_do in zip(students, probs):
        f = s["features"]
        pct = round(float(prob_do) * 100, 1)
        if prob_do >= 0.70:
            risk_code, risk_badge = "HIGH", "🔴 Risiko Tinggi"
        elif prob_do >= 0.40:
            risk_code, risk_badge = "MEDIUM", "🟡 Perlu Perhatian"
        else:
            risk_code, risk_badge = "LOW", "🟢 Aman"

        records.append(
            {
                "NIM": s["nim"],
                "Nama Mahasiswa": s["nama"],
                "Angkatan": int(s["angkatan"]),
                "Program Studi": s["prodi_label"],
                "UKT": "Lunas" if int(f["Tuition fees up to date"]) == 1 else "Menunggak",
                "MK Lulus S2": int(f["Curricular units 2nd sem (approved)"]),
                "Risiko (%)": pct,
                "Status": risk_badge,
                "_risk_code": risk_code,
            }
        )

    return pd.DataFrame(records).sort_values("Risiko (%)", ascending=False).reset_index(drop=True)


def render_tab_dashboard(predictor):
    """Render halaman Daftar & Monitoring Mahasiswa."""
    students = get_all_students()

    render_page_header(
        breadcrumb="Daftar Mahasiswa",
        title="Daftar & Monitoring Risiko Mahasiswa",
        subtitle="Pantau seluruh mahasiswa bimbingan sekaligus, filter berdasarkan status, lalu buka evaluasi detailnya.",
        badges=[(f"{len(students)} Mahasiswa Terdaftar", "")],
    )

    if not students:
        st.warning("Belum ada data mahasiswa. Muat data contoh atau tambahkan mahasiswa baru.")
        if st.button("🔄 Muat 15 Data Contoh Mahasiswa", type="primary"):
            reset_dummy_database()
            st.rerun()
        return

    df_scores = _score_all_students(predictor, students)
    total = len(df_scores)
    n_high = int((df_scores["_risk_code"] == "HIGH").sum())
    n_med = int((df_scores["_risk_code"] == "MEDIUM").sum())
    n_low = int((df_scores["_risk_code"] == "LOW").sum())

    # ── 4 KPI Stat Cards ──────────────────────────────────────────────────────
    st.markdown(
        f"""
        <section class="lv-kpi-grid" aria-label="Ringkasan Kondisi Mahasiswa">
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Total Mahasiswa</span>
                    <span class="lv-kpi-icon lv-icon-slate" aria-hidden="true">👥</span>
                </div>
                <div class="lv-kpi-value">{total}</div>
                <div class="lv-kpi-foot">Mahasiswa aktif terpantau</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Risiko Tinggi</span>
                    <span class="lv-kpi-icon lv-icon-red" aria-hidden="true">🚨</span>
                </div>
                <div class="lv-kpi-value" style="color:#b91c1c;">{n_high}</div>
                <div class="lv-kpi-foot">{(n_high / total * 100):.1f}% · Prioritas bimbingan segera</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Perlu Perhatian</span>
                    <span class="lv-kpi-icon lv-icon-amber" aria-hidden="true">⚠️</span>
                </div>
                <div class="lv-kpi-value" style="color:#b45309;">{n_med}</div>
                <div class="lv-kpi-foot">{(n_med / total * 100):.1f}% · Perlu konseling preventif</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Kondisi Aman</span>
                    <span class="lv-kpi-icon lv-icon-green" aria-hidden="true">✅</span>
                </div>
                <div class="lv-kpi-value" style="color:#15803d;">{n_low}</div>
                <div class="lv-kpi-foot">{(n_low / total * 100):.1f}% · Pantauan rutin berkala</div>
            </article>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # ── Filter & Tabel Mahasiswa ──────────────────────────────────────────────
    f_col1, f_col2, f_col3 = st.columns([1.8, 1.1, 0.9])
    with f_col1:
        search_q = st.text_input(
            "Cari NIM / Nama / Prodi",
            placeholder="🔎 Cari berdasarkan NIM, nama mahasiswa, atau program studi...",
            label_visibility="collapsed",
        )
    with f_col2:
        filter_risk = st.selectbox(
            "Filter Status",
            options=["Semua", "HIGH", "MEDIUM", "LOW"],
            format_func=lambda x: {
                "Semua": "🏷️ Semua Status",
                "HIGH": "🔴 Risiko Tinggi",
                "MEDIUM": "🟡 Perlu Perhatian",
                "LOW": "🟢 Kondisi Aman",
            }[x],
            label_visibility="collapsed",
        )
    with f_col3:
        if st.button("➕ Tambah Baru", width="stretch", key="list_add_btn"):
            st.session_state["active_page"] = "Tambah Mahasiswa Baru"
            st.rerun()

    filtered = df_scores.copy()
    if filter_risk != "Semua":
        filtered = filtered[filtered["_risk_code"] == filter_risk]
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            filtered["NIM"].str.lower().str.contains(q)
            | filtered["Nama Mahasiswa"].str.lower().str.contains(q)
            | filtered["Program Studi"].str.lower().str.contains(q)
        )
        filtered = filtered[mask]

    display_cols = ["NIM", "Nama Mahasiswa", "Program Studi", "UKT", "MK Lulus S2", "Risiko (%)", "Status"]
    st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "Risiko (%)": st.column_config.ProgressColumn(
                "Risiko Putus Kuliah",
                format="%.1f%%",
                min_value=0.0,
                max_value=100.0,
            ),
        },
    )

    # ── Aksi Cepat: Buka Evaluasi Mahasiswa ───────────────────────────────────
    q_col1, q_col2 = st.columns([2.8, 1.2])
    jump_nims = list(filtered["NIM"]) if len(filtered) > 0 else list(df_scores["NIM"])
    name_map = dict(zip(df_scores["NIM"], df_scores["Nama Mahasiswa"]))
    prob_map = dict(zip(df_scores["NIM"], df_scores["Risiko (%)"]))

    with q_col1:
        jump_nim = st.selectbox(
            "Pilih mahasiswa untuk dilihat evaluasinya",
            options=jump_nims,
            format_func=lambda nim: f"{nim} — {name_map[nim]} (Risiko {prob_map[nim]:.1f}%)",
            label_visibility="collapsed",
            key="dash_jump_select",
        )
    with q_col2:
        if st.button("🎓 Buka Kartu Evaluasi", width="stretch", type="primary", key="dash_jump_btn"):
            st.session_state["selected_student_nim"] = jump_nim
            st.session_state["active_page"] = "Evaluasi Mahasiswa"
            st.rerun()

    # Kelola data (hapus / reset) tersimpan rapi di bawah
    with st.expander("⚙️ Kelola Data Mahasiswa (Hapus / Reset Data Contoh)"):
        del_col1, del_col2, del_col3 = st.columns([2.2, 1.0, 1.2])
        with del_col1:
            del_nim = st.selectbox(
                "Pilih mahasiswa untuk dihapus",
                options=list(df_scores["NIM"]),
                format_func=lambda nim: f"{nim} — {name_map[nim]}",
                label_visibility="collapsed",
                key="del_select_nim",
            )
        with del_col2:
            if st.button("🗑️ Hapus Data", width="stretch", key="btn_delete_from_list"):
                ok, msg = delete_student(del_nim)
                if ok:
                    st.session_state.pop("eval_cache", None)
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        with del_col3:
            if st.button("🔄 Reset 15 Data Contoh", width="stretch", key="btn_reset_from_list"):
                reset_dummy_database()
                st.session_state.pop("eval_cache", None)
                st.success("✅ Data mahasiswa dikembalikan ke 15 data contoh awal.")
                st.rerun()
