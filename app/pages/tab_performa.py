"""
================================================================================
pages/tab_performa.py
Halaman Performa & Perbandingan Model (Laravel Dashboard Style).
Menampilkan KPI model, tabel evaluasi, confusion matrix, grafik perbandingan,
dan visualisasi SHAP global untuk model 36 fitur.
================================================================================
"""

import json
import os

import pandas as pd
import streamlit as st

from app.styles import render_page_header


def render_tab_performa():
    """Render halaman Performa & SHAP Model."""
    try:
        with open("model/evaluation_metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        st.error("❌ File model/evaluation_metrics.json tidak ditemukan.")
        return

    comparison = metrics.get("comparison_on_pure_test_set", {})
    rf = comparison.get("RandomForest_Optimal", {})
    dt = comparison.get("DecisionTree_Baseline", {})

    render_page_header(
        breadcrumb="Performa & SHAP Model",
        title="Evaluasi Model & SHAP Global",
        subtitle="Perbandingan Decision Tree (Baseline) vs Random Forest (Optimal Tuned) pada test set murni 20% (726 mahasiswa).",
        badges=[
            ("5-Fold Stratified CV", ""),
            (f"CV F1: {metrics.get('cv_best_f1_score', 0):.4f}", "green"),
        ],
    )

    # ── 4 KPI Highlight Cards ─────────────────────────────────────────────────
    n_trees = metrics.get("best_hyperparameters", {}).get("n_estimators", 300)
    st.markdown(
        f"""
        <section class="lv-kpi-grid" aria-label="Metrik Utama Model Random Forest">
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Test Accuracy (RF)</span>
                    <span class="lv-kpi-icon lv-icon-green" aria-hidden="true">🎯</span>
                </div>
                <div class="lv-kpi-value">{rf['test_accuracy']*100:.2f}%</div>
                <div class="lv-kpi-foot">+{(rf['test_accuracy']-dt['test_accuracy'])*100:.2f}% vs Decision Tree</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">Precision (Dropout)</span>
                    <span class="lv-kpi-icon lv-icon-slate" aria-hidden="true">📌</span>
                </div>
                <div class="lv-kpi-value">{rf['test_precision_dropout']*100:.2f}%</div>
                <div class="lv-kpi-foot">+{(rf['test_precision_dropout']-dt['test_precision_dropout'])*100:.2f}% vs Baseline</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">F1-Score (Dropout)</span>
                    <span class="lv-kpi-icon lv-icon-amber" aria-hidden="true">📈</span>
                </div>
                <div class="lv-kpi-value">{rf['test_f1_dropout']*100:.2f}%</div>
                <div class="lv-kpi-foot">Recall Dropout: {rf['test_recall_dropout']*100:.2f}%</div>
            </article>
            <article class="lv-kpi-card">
                <div class="lv-kpi-top">
                    <span class="lv-kpi-label">ROC-AUC Score</span>
                    <span class="lv-kpi-icon lv-icon-red" aria-hidden="true">🔍</span>
                </div>
                <div class="lv-kpi-value">{rf['test_roc_auc']:.4f}</div>
                <div class="lv-kpi-foot">{n_trees} Decision Trees · 36 Fitur</div>
            </article>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # ── Tabel Perbandingan ────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="lv-panel" style="margin-block-end:0.75rem;">
            <div class="lv-panel-header" style="border-block-end:none;margin-block-end:0;padding-block-end:0;">
                <div>
                    <h2 class="lv-panel-title">📋 Tabel Komparasi Metrik (Test Set Murni)</h2>
                    <p class="lv-panel-desc">Evaluasi anti-data leakage: test set 100% asli tanpa SMOTE.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_data = []
    for _, m in comparison.items():
        model_data.append({
            "Model":             m["model_name"],
            "Akurasi Test":      f"{m['test_accuracy']*100:.2f}%",
            "Precision Dropout": f"{m['test_precision_dropout']*100:.2f}%",
            "Recall Dropout":    f"{m['test_recall_dropout']*100:.2f}%",
            "F1-Score Dropout":  f"{m['test_f1_dropout']*100:.2f}%",
            "F1-Score Macro":    f"{m['test_f1_macro']*100:.2f}%",
            "ROC-AUC":           f"{m['test_roc_auc']:.4f}",
        })
    st.dataframe(pd.DataFrame(model_data), width="stretch", hide_index=True)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    st.markdown("#### 🔢 Confusion Matrix")
    st.caption(
        "TP = benar prediksi Dropout | TN = benar prediksi Graduate | "
        "FP = salah duga Dropout | FN = miss (Dropout tidak terdeteksi)"
    )
    cm_col1, cm_col2 = st.columns(2, gap="medium")
    for col_ui, (model_key, model_name) in zip(
        [cm_col1, cm_col2],
        [
            ("DecisionTree_Baseline", "🌳 Decision Tree (Baseline)"),
            ("RandomForest_Optimal",  "🌲 Random Forest (Optimal)"),
        ],
    ):
        cm = comparison[model_key]["confusion_matrix"]
        with col_ui:
            st.markdown(f"**{model_name}**")
            cm_df = pd.DataFrame(
                cm,
                index=["Aktual: Graduate", "Aktual: Dropout"],
                columns=["Pred: Graduate", "Pred: Dropout"],
            )
            st.dataframe(cm_df, width="stretch")
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            st.caption(f"TP={tp} | FP={fp} | FN={fn} | TN={tn} | Total={tn+fp+fn+tp}")

    # ── Grafik Perbandingan ───────────────────────────────────────────────────
    if os.path.exists("model/model_comparison.png"):
        st.markdown("#### 📉 Grafik Perbandingan Model")
        st.image("model/model_comparison.png", width="stretch")

    # ── SHAP Global Plots ─────────────────────────────────────────────────────
    st.markdown("#### 🌐 Visualisasi SHAP Global Feature Importance")
    st.caption("Kontribusi 36 fitur secara global dan per domain terhadap prediksi model.")
    shap_imgs = {
        "SHAP – Individual Sample #117 (Mahasiswa Berisiko Tinggi)": "model/shap_table_1_individual_117.png",
        "SHAP – Ringkasan per Domain Fitur":                          "model/shap_table_2_domain_summary.png",
        "SHAP – Semua 36 Fitur (Urut Kepentingan)":                  "model/shap_table_3_all_36_features.png",
    }
    for caption, path in shap_imgs.items():
        if os.path.exists(path):
            with st.expander(f"📊 {caption}", expanded=(path.endswith("domain_summary.png"))):
                st.image(path, width="stretch")

    with st.expander("⚙️ Hyperparameter Terbaik (GridSearchCV)"):
        hp = metrics.get("best_hyperparameters", {})
        st.json(hp)
        st.caption(f"CV F1-Score (Best): {metrics.get('cv_best_f1_score', 'N/A'):.4f}")
