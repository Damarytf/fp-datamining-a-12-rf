from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Tingkat Obesitas - Random Forest",
    page_icon="📊",
    layout="wide",
)

# ========================= TEMA & STYLE (INDIGO + CORAL) =========================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #0f172a;
}
.stApp {
    background:
      radial-gradient(circle at 10% 0%, rgba(249, 115, 22, .10), transparent 28%),
      radial-gradient(circle at 90% 10%, rgba(79, 70, 229, .09), transparent 30%),
      linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
}
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
}
[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-bottom: .4rem;
}
.hero {
    padding: 2rem 2.2rem;
    border-radius: 24px;
    color: #ffffff;
    background: linear-gradient(115deg, #1e1b4b 0%, #4338ca 55%, #ea580c 100%);
    box-shadow: 0 14px 35px rgba(30, 27, 75, .20);
    margin-bottom: 1.5rem;
}
.hero .eyebrow {
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: .74rem;
    font-weight: 700;
    color: #fed7aa;
}
.hero h1 {
    color: #ffffff !important;
    font-size: clamp(1.65rem, 3vw, 2.5rem) !important;
    line-height: 1.18;
    margin: .55rem 0 .6rem 0;
}
.hero p {
    color: #f1f5f9;
    margin: 0;
    font-size: .98rem;
}
.section-heading {
    font-size: 1.2rem;
    font-weight: 800;
    color: #1e1b4b;
    margin: 1.2rem 0 .25rem 0;
}
.section-subtitle {
    color: #334155;
    font-size: .9rem;
    margin-bottom: .8rem;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #c7d2fe;
    border-left: 5px solid #4f46e5;
    border-radius: 16px;
    padding: 1rem 1.1rem;
    box-shadow: 0 6px 18px rgba(30, 27, 75, .06);
}
div[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-weight: 700;
}
div[data-testid="stMetricValue"] {
    color: #312e81 !important;
    font-weight: 800;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #e0e7ff;
    padding: 7px;
    border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    height: 46px;
    border-radius: 10px;
    padding: 0 18px;
    color: #1e293b !important;
    font-weight: 700;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #c2410c !important;
    box-shadow: 0 4px 12px rgba(30, 27, 75, .10);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    overflow: hidden;
}
.stButton > button, .stFormSubmitButton > button {
    border: 0;
    border-radius: 12px;
    background: linear-gradient(100deg, #4338ca, #ea580c);
    color: #ffffff !important;
    font-weight: 700;
    padding: .65rem 1.2rem;
    transition: all .2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    color: #ffffff !important;
    border: 0;
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(234, 88, 12, .28);
}
div[data-testid="stAlert"] {
    border-radius: 14px;
}
hr {
    border-color: #cbd5e1;
}
footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)

# ========================= HEADER UTAMA =========================
st.markdown(
    """
<div class="hero">
  <div class="eyebrow">Machine Learning Dashboard · Random Forest</div>
  <h1>Obesity Level Classification</h1>
  <p>Dashboard eksplorasi data, evaluasi model, dan simulasi prediksi tingkat obesitas.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(
    "Dataset: Estimation of Obesity Levels Based on Eating Habits and Physical "
    "Condition · UCI Repository"
)

tab1, tab2, tab3 = st.tabs(
    ["📊 Eksplorasi Data", "🎯 Evaluasi Model", "🧪 Simulasi Prediksi"]
)

# ---------------- TAB 1: EKSPLORASI DATA ----------------
with tab1:
  st.markdown(
      '<div class="section-heading">Ringkasan Dataset</div><div'
      ' class="section-subtitle">Kenali kondisi data sebelum digunakan dalam'
      " proses pemodelan.</div>",
      unsafe_allow_html=True,
  )
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Baris Mentah", f"{res['total_raw']:,}")
  c2.metric("Missing Value", f"{res['missing_total']}")
  c3.metric("Baris Duplikat", f"{res['dup_count']}")
  c4.metric("Baris Bersih", f"{len(res['df_clean']):,}")

  st.subheader("Cuplikan Dataset Mentah")
  st.dataframe(df_raw.head(10), use_container_width=True)

  col_left, col_right = st.columns(2)

  with col_left:
    st.subheader("Distribusi Kelas Target (NObeyesdad)")
    order = res["df_clean"]["NObeyesdad"].value_counts().index
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(
        data=res["df_clean"],
        y="NObeyesdad",
        order=order,
        palette="viridis",
        ax=ax,
    )
    ax.set_xlabel("Jumlah Data")
    ax.set_ylabel("Kategori Tingkat Obesitas")
    for container in ax.containers:
      ax.bar_label(container, padding=3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

  with col_right:
    st.subheader("Distribusi Fitur Numerik")
    selected_num = st.selectbox("Pilih fitur numerik:", res["num_cols"])
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    sns.histplot(
        data=res["df_clean"],
        x=selected_num,
        bins=20,
        kde=True,
        color="#2b7bba",
        ax=ax2,
    )
    ax2.set_title(f"Distribusi {selected_num}")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

  st.subheader("Perbandingan Fitur Kategorikal Berdasarkan Kategori Obesitas")
  selected_cat = st.selectbox("Pilih fitur kategorikal:", res["cat_cols"])
  fig3, ax3 = plt.subplots(figsize=(10, 4.5))
  ct_prop = pd.crosstab(
      res["df_clean"]["NObeyesdad"],
      res["df_clean"][selected_cat],
      normalize="index",
  )
  ct_prop.plot(kind="barh", stacked=True, ax=ax3, colormap="Set2")
  ax3.set_title(f"Proporsi {selected_cat} per Kategori Tingkat Obesitas")
  ax3.set_xlabel("Proporsi")
  ax3.set_ylabel("Kategori Tingkat Obesitas")
  ax3.legend(title=selected_cat, bbox_to_anchor=(1.02, 1), loc="upper left")
  plt.tight_layout()
  st.pyplot(fig3)
  plt.close(fig3)

# ---------------- TAB 2: EVALUASI MODEL ----------------
with tab2:
  st.markdown(
      '<div class="section-heading">Performa dan Validasi Model</div><div'
      ' class="section-subtitle">Evaluasi kemampuan Random Forest dalam'
      " mengklasifikasikan kategori tingkat obesitas.</div>",
      unsafe_allow_html=True,
  )
  depth_label = str(max_depth) if max_depth is not None else "Tidak dibatasi"
  st.info(
      f"Pembagian data stratified 80:20 menghasilkan **{res['train_size']}**"
      f" data latih dan **{res['test_size']}** data uji (31 fitur hasil"
      f" StandardScaler + OneHotEncoder | `n_estimators={n_estimators}`,"
      f" `max_depth={depth_label}`)."
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Test Accuracy", f"{res['test_acc']:.4f}")
  m2.metric("Train Accuracy", f"{res['train_acc']:.4f}")
  m3.metric(
      "5-Fold CV Accuracy",
      f"{res['cv_acc_mean']:.4f} ± {res['cv_acc_std']:.4f}",
  )
  m4.metric("Test Macro F1", f"{res['f1_macro']:.4f}")

  gap = res["train_acc"] - res["test_acc"]
  st.caption(
      f"Test Weighted F1-Score: {res['f1_weighted']:.4f} | Selisih Akurasi"
      f" Train-Test: {gap:.4f}"
  )

  c_cm1, c_cm2 = st.columns(2)
  with c_cm1:
    st.subheader("Confusion Matrix (Jumlah)")
    fig_cm, ax_cm = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        res["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=res["le"].classes_,
        yticklabels=res["le"].classes_,
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Prediksi Model")
    ax_cm.set_ylabel("Kelas Aktual")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

  with c_cm2:
    st.subheader("Normalized Confusion Matrix (Proporsi)")
    fig_cmn, ax_cmn = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        res["cm_norm"],
        annot=True,
        fmt=".2f",
        cmap="Greens",
        xticklabels=res["le"].classes_,
        yticklabels=res["le"].classes_,
        ax=ax_cmn,
    )
    ax_cmn.set_xlabel("Prediksi Model")
    ax_cmn.set_ylabel("Kelas Aktual")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    st.pyplot(fig_cmn)
    plt.close(fig_cmn)

  st.subheader("Classification Report per Kelas (Data Uji)")
  st.dataframe(res["report_df"].round(4), use_container_width=True)

  st.subheader("Top 15 Feature Importances")
  top15 = res["importances"].head(15).sort_values(ascending=True)
  fig_fi, ax_fi = plt.subplots(figsize=(9, 5))
  ax_fi.barh(top15.index, top15.values, color="#2b7bba")
  ax_fi.set_xlabel("Feature Importance Score")
  ax_fi.set_ylabel("Fitur")
  plt.tight_layout()
  st.pyplot(fig_fi)
  plt.close(fig_fi)

# ---------------- TAB 3: SIMULASI PREDIKSI ----------------
with tab3:
  st.markdown(
      '<div class="section-heading">Coba Prediksi Tingkat Obesitas</div><div'
      ' class="section-subtitle">Masukkan karakteristik dan kebiasaan untuk'
      " melihat hasil prediksi model. Hasil ini hanya simulasi model, bukan"
      " diagnosis medis.</div>",
      unsafe_allow_html=True,
  )
  X_ref = res["X"]

  with st.form("pred_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
      gender = st.selectbox("Gender", sorted(X_ref["Gender"].unique()))
      age = st.slider(
          "Age (tahun)",
          float(X_ref["Age"].min()),
          float(X_ref["Age"].max()),
          float(X_ref["Age"].median()),
      )
      height = st.slider(
          "Height (m)",
          float(X_ref["Height"].min()),
          float(X_ref["Height"].max()),
          float(X_ref["Height"].median()),
      )
      weight = st.slider(
          "Weight (kg)",
          float(X_ref["Weight"].min()),
          float(X_ref["Weight"].max()),
          float(X_ref["Weight"].median()),
      )
      fam_hist = st.selectbox(
          "family_history_with_overweight",
          sorted(X_ref["family_history_with_overweight"].unique()),
      )
      favc = st.selectbox("FAVC", sorted(X_ref["FAVC"].unique()))

    with col2:
      fcvc = st.slider(
          "FCVC (frekuensi sayur)",
          float(X_ref["FCVC"].min()),
          float(X_ref["FCVC"].max()),
          float(X_ref["FCVC"].median()),
      )
      ncp = st.slider(
          "NCP (jumlah makan utama)",
          float(X_ref["NCP"].min()),
          float(X_ref["NCP"].max()),
          float(X_ref["NCP"].median()),
      )
      caec = st.selectbox("CAEC", sorted(X_ref["CAEC"].unique()))
      smoke = st.selectbox("SMOKE", sorted(X_ref["SMOKE"].unique()))
      ch2o = st.slider(
          "CH2O (konsumsi air)",
          float(X_ref["CH2O"].min()),
          float(X_ref["CH2O"].max()),
          float(X_ref["CH2O"].median()),
      )

    with col3:
      scc = st.selectbox("SCC", sorted(X_ref["SCC"].unique()))
      faf = st.slider(
          "FAF (aktivitas fisik)",
          float(X_ref["FAF"].min()),
          float(X_ref["FAF"].max()),
          float(X_ref["FAF"].median()),
      )
      tue = st.slider(
          "TUE (waktu gawai/teknologi)",
          float(X_ref["TUE"].min()),
          float(X_ref["TUE"].max()),
          float(X_ref["TUE"].median()),
      )
      calc = st.selectbox("CALC", sorted(X_ref["CALC"].unique()))
      mtrans = st.selectbox("MTRANS", sorted(X_ref["MTRANS"].unique()))

    submitted = st.form_submit_button("Prediksi Kategori Obesitas")

  if submitted:
    input_df = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "family_history_with_overweight": fam_hist,
        "FAVC": favc,
        "FCVC": fcvc,
        "NCP": ncp,
        "CAEC": caec,
        "SMOKE": smoke,
        "CH2O": ch2o,
        "SCC": scc,
        "FAF": faf,
        "TUE": tue,
        "CALC": calc,
        "MTRANS": mtrans,
    }])

    input_prep = res["preprocessor"].transform(input_df)
    pred_idx = res["model"].predict(input_prep)[0]
    pred_proba = res["model"].predict_proba(input_prep)[0]
    pred_label = res["le"].inverse_transform([pred_idx])[0]
    bmi_simulasi = weight / (height**2)

    st.success(
        f"Prediksi kategori: **{pred_label}**  ·  BMI simulasi:"
        f" **{bmi_simulasi:.2f} kg/m²**"
    )
    st.caption(
        "Catatan: hasil klasifikasi merupakan keluaran model machine learning"
        " berdasarkan dataset, bukan pengganti pemeriksaan atau diagnosis"
        " tenaga kesehatan."
    )

    proba_df = pd.DataFrame({
        "Kategori": res["le"].classes_,
        "Probabilitas": np.round(pred_proba, 4),
    }).sort_values("Probabilitas", ascending=False)

    p_col1, p_col2 = st.columns([1.1, 1])
    with p_col1:
      st.dataframe(proba_df, use_container_width=True, hide_index=True)
    with p_col2:
      fig_p, ax_p = plt.subplots(figsize=(7, 3.8))
      p_sorted = proba_df.sort_values("Probabilitas", ascending=True)
      ax_p.barh(p_sorted["Kategori"], p_sorted["Probabilitas"], color="#2b7bba")
      ax_p.set_xlim(0, 1)
      ax_p.set_xlabel("Probabilitas Prediksi")
      plt.tight_layout()
      st.pyplot(fig_p)
      plt.close(fig_p)
