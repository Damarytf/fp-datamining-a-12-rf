from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Klasifikasi Tingkat Obesitas - Random Forest",
    page_icon="📊",
    layout="wide",
)

# ==================== TEMA & CUSTOM CSS ====================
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
      radial-gradient(circle at 8% 0%, rgba(234, 88, 12, 0.08), transparent 28%),
      radial-gradient(circle at 92% 8%, rgba(79, 70, 229, 0.09), transparent 30%),
      linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
}

.block-container {
    max-width: 1400px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

/* Sidebar modern gelap */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #f8fafc !important;
}

/* Hero Banner */
.hero {
    padding: 1.9rem 2.2rem;
    border-radius: 22px;
    color: #ffffff;
    background: linear-gradient(115deg, #1e1b4b 0%, #4338ca 55%, #ea580c 100%);
    box-shadow: 0 14px 32px rgba(30, 27, 75, 0.18);
    margin-bottom: 1.4rem;
}
.hero .eyebrow {
    text-transform: uppercase;
    letter-spacing: 1.8px;
    font-size: 0.75rem;
    font-weight: 700;
    color: #fed7aa;
}
.hero h1 {
    color: #ffffff !important;
    font-size: clamp(1.55rem, 2.8vw, 2.35rem) !important;
    font-weight: 800;
    line-height: 1.2;
    margin: 0.45rem 0 0.5rem 0;
}
.hero p {
    color: #f1f5f9;
    margin: 0;
    font-size: 0.96rem;
}

/* Subjudul tiap bagian */
.section-heading {
    font-size: 1.18rem;
    font-weight: 800;
    color: #1e1b4b;
    margin: 1.1rem 0 0.2rem 0;
}
.section-subtitle {
    color: #475569;
    font-size: 0.9rem;
    margin-bottom: 0.85rem;
}

/* Kartu Metrik */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #c7d2fe;
    border-left: 5px solid #4f46e5;
    border-radius: 16px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 6px 18px rgba(30, 27, 75, 0.06);
}
div[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-weight: 700;
}
div[data-testid="stMetricValue"] {
    color: #312e81 !important;
    font-weight: 800;
}

/* Navigasi Tab */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #e0e7ff;
    padding: 6px;
    border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    height: 44px;
    border-radius: 10px;
    padding: 0 18px;
    color: #1e293b !important;
    font-weight: 700;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #c2410c !important;
    box-shadow: 0 4px 12px rgba(30, 27, 75, 0.10);
}

/* Tabel & Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    overflow: hidden;
    background: #ffffff;
}

/* Tombol Form */
.stButton > button, .stFormSubmitButton > button {
    border: 0;
    border-radius: 12px;
    background: linear-gradient(100deg, #4338ca, #ea580c);
    color: #ffffff !important;
    font-weight: 700;
    padding: 0.65rem 1.4rem;
    transition: all 0.2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    color: #ffffff !important;
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(234, 88, 12, 0.28);
}

footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ==================== LOAD DATA & PIPELINE ====================
@st.cache_data
def load_data(file_name: str) -> pd.DataFrame:
  file_path = Path(__file__).parent / file_name
  if not file_path.exists():
    raise FileNotFoundError(
        f"File '{file_name}' tidak ditemukan di folder utama repositori."
    )
  return pd.read_csv(file_path)


@st.cache_resource
def run_pipeline(df_raw: pd.DataFrame, n_estimators: int, max_depth):
  total_raw = len(df_raw)
  duplicates_removed = int(df_raw.duplicated().sum())
  df_clean = df_raw.drop_duplicates().reset_index(drop=True)
  total_clean = len(df_clean)

  X = df_clean.drop(columns=["NObeyesdad"])
  y = df_clean["NObeyesdad"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
  cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

  preprocessor = ColumnTransformer(
      transformers=[
          ("num", StandardScaler(), num_cols),
          (
              "cat",
              OneHotEncoder(handle_unknown="ignore", sparse_output=False),
              cat_cols,
          ),
      ]
  )
  X_train_prep = preprocessor.fit_transform(X_train)
  X_test_prep = preprocessor.transform(X_test)
  feature_names = preprocessor.get_feature_names_out()

  le = LabelEncoder()
  y_train_enc = le.fit_transform(y_train)
  y_test_enc = le.transform(y_test)

  # Model utama & pembanding
  dummy_model = DummyClassifier(strategy="most_frequent", random_state=42)
  dt_model = DecisionTreeClassifier(random_state=42)
  rf_model = RandomForestClassifier(
      n_estimators=n_estimators,
      max_depth=max_depth,
      random_state=42,
      n_jobs=-1,
  )

  dummy_model.fit(X_train_prep, y_train_enc)
  dt_model.fit(X_train_prep, y_train_enc)
  rf_model.fit(X_train_prep, y_train_enc)

  # Evaluasi & Stratified 5-Fold CV
  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  candidates = {
      "Baseline (Dummy)": dummy_model,
      "Decision Tree": dt_model,
      f"Random Forest (n={n_estimators})": rf_model,
  }

  comp_rows = []
  cv_rows = []
  for name, clf in candidates.items():
    y_tr_pred = clf.predict(X_train_prep)
    y_te_pred = clf.predict(X_test_prep)

    tr_acc = accuracy_score(y_train_enc, y_tr_pred)
    te_acc = accuracy_score(y_test_enc, y_te_pred)
    prec, rec, f1_m, _ = precision_recall_fscore_support(
        y_test_enc, y_te_pred, average="macro", zero_division=0
    )

    comp_rows.append({
        "Model": name,
        "Train Acc": round(tr_acc, 4),
        "Test Acc": round(te_acc, 4),
        "Gap (Train-Test)": round(tr_acc - te_acc, 4),
        "Macro Precision": round(prec, 4),
        "Macro Recall": round(rec, 4),
        "Macro F1 (Test)": round(f1_m, 4),
    })

    cv_out = cross_validate(
        clf,
        X_train_prep,
        y_train_enc,
        cv=skf,
        scoring=["accuracy", "f1_macro"],
        return_train_score=True,
    )
    cv_rows.append({
        "Model": name,
        "CV Train Acc Mean": round(cv_out["train_accuracy"].mean(), 4),
        "CV Val Acc Mean": round(cv_out["test_accuracy"].mean(), 4),
        "CV Val Acc Std": round(cv_out["test_accuracy"].std(), 4),
        "CV Val F1 Macro Mean": round(cv_out["test_f1_macro"].mean(), 4),
    })

  y_test_pred_rf = rf_model.predict(X_test_prep)
  rf_train_acc = accuracy_score(y_train_enc, rf_model.predict(X_train_prep))
  rf_test_acc = accuracy_score(y_test_enc, y_test_pred_rf)
  rf_f1_macro = f1_score(
      y_test_enc, y_test_pred_rf, average="macro", zero_division=0
  )

  report_dict = classification_report(
      y_test_enc,
      y_test_pred_rf,
      target_names=le.classes_,
      output_dict=True,
      zero_division=0,
  )
  report_df = pd.DataFrame(report_dict).T.round(4)
  cm = confusion_matrix(y_test_enc, y_test_pred_rf)

  importances = pd.Series(
      rf_model.feature_importances_, index=feature_names
  ).sort_values(ascending=False)

  return {
      "total_raw": total_raw,
      "duplicates_removed": duplicates_removed,
      "total_clean": total_clean,
      "df_clean": df_clean,
      "num_cols": num_cols,
      "cat_cols": cat_cols,
      "preprocessor": preprocessor,
      "le": le,
      "rf_model": rf_model,
      "df_comparison": pd.DataFrame(comp_rows),
      "df_cv": pd.DataFrame(cv_rows),
      "rf_test_acc": rf_test_acc,
      "rf_f1_macro": rf_f1_macro,
      "rf_gap": rf_train_acc - rf_test_acc,
      "report_df": report_df,
      "cm": cm,
      "importances": importances,
  }


# ==================== HERO HEADER ====================
st.markdown(
    """
<div class="hero">
    <div class="eyebrow">Data Mining Project · Random Forest Classifier</div>
    <h1>Klasifikasi Tingkat Obesitas Berdasarkan Pola Makan & Aktivitas Fisik</h1>
    <p>Eksplorasi dataset FP-DM-A-12-DATASET.csv, perbandingan performa model, evaluasi validasi silang, dan simulasi prediksi interaktif.</p>
</div>
""",
    unsafe_allow_html=True,
)

df_raw = load_data("FP-DM-A-12-DATASET.csv")

# ==================== SIDEBAR ====================
st.sidebar.header("⚙️ Konfigurasi Model")
st.sidebar.write("Atur hyperparameter Random Forest untuk melihat dampaknya pada akurasi dan overfitting.")
n_estimators = st.sidebar.slider("Jumlah Pohon (n_estimators)", 50, 300, 100, 50)
limit_depth = st.sidebar.checkbox("Batasi Kedalaman Pohon (max_depth)", False)
max_depth = (
    st.sidebar.slider("max_depth", 3, 25, 10, 1) if limit_depth else None
)
st.sidebar.markdown("---")
st.sidebar.caption("Split Data: 80% Train / 20% Test (Stratified) · Random State: 42")

res = run_pipeline(df_raw, n_estimators=n_estimators, max_depth=max_depth)

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(
    ["📊 Eksplorasi Data", "🎯 Pemodelan & Evaluasi", "🧪 Simulasi Prediksi"]
)

# -------------------- TAB 1: EKSPLORASI DATA --------------------
with tab1:
  st.markdown(
      '<div class="section-heading">Ringkasan Kualitas Dataset</div>'
      '<div class="section-subtitle">Kondisi dataset sebelum dan sesudah pembersihan baris duplikat.</div>',
      unsafe_allow_html=True,
  )
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Baris Mentah", f"{res['total_raw']:,}")
  c2.metric("Duplikat Dihapus", f"{res['duplicates_removed']:,}")
  c3.metric("Baris Bersih", f"{res['total_clean']:,}")
  c4.metric(
      "Total Fitur Input", f"{len(res['num_cols']) + len(res['cat_cols'])}"
  )

  st.markdown("---")
  col_eda1, col_eda2 = st.columns(2)

  with col_eda1:
    st.markdown(
        '<div class="section-heading">Distribusi Kelas Target (NObeyesdad)</div>'
        '<div class="section-subtitle">Proporsi sampel pada ketujuh kategori tingkat obesitas.</div>',
        unsafe_allow_html=True,
    )
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.6))
    order = res["df_clean"]["NObeyesdad"].value_counts().index
    sns.countplot(
        data=res["df_clean"],
        y="NObeyesdad",
        order=order,
        palette="viridis",
        ax=ax1,
    )
    ax1.set_xlabel("Jumlah Sampel")
    ax1.set_ylabel("")
    sns.despine(top=True, right=True)
    for container in ax1.containers:
      ax1.bar_label(container, padding=4, fontsize=9, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

  with col_eda2:
    st.markdown(
        '<div class="section-heading">Pola Kebiasaan per Tingkat Obesitas</div>'
        '<div class="section-subtitle">Pilih fitur kategorikal untuk melihat proporsinya di tiap kelas.</div>',
        unsafe_allow_html=True,
    )
    selected_cat = st.selectbox(
        "Pilih Fitur Kategorikal:",
        res["cat_cols"],
        index=res["cat_cols"].index("FAVC") if "FAVC" in res["cat_cols"] else 0,
    )
    ctab = pd.crosstab(
        res["df_clean"]["NObeyesdad"],
        res["df_clean"][selected_cat],
        normalize="index",
    ) * 100
    fig_cat, ax_cat = plt.subplots(figsize=(7.5, 4.0))
    ctab.plot(kind="barh", stacked=True, colormap="Set2", ax=ax_cat)
    ax_cat.set_xlabel("Persentase (%)")
    ax_cat.set_ylabel("")
    ax_cat.legend(title=selected_cat, bbox_to_anchor=(1.02, 1), loc="upper left")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    st.pyplot(fig_cat)
    plt.close(fig_cat)

  st.markdown(
      '<div class="section-heading">Pratinjau Dataset Bersih</div>'
      '<div class="section-subtitle">10 baris pertama dari dataset yang digunakan untuk pelatihan model.</div>',
      unsafe_allow_html=True,
  )
  st.dataframe(res["df_clean"].head(10), use_container_width=True)

# -------------------- TAB 2: MODELING & EVALUATION --------------------
with tab2:
  st.markdown(
      '<div class="section-heading">Uji Threshold Kelayakan Random Forest</div>'
      '<div class="section-subtitle">Evaluasi performa model utama terhadap patokan akurasi, Macro F1, dan batas selisih overfitting.</div>',
      unsafe_allow_html=True,
  )
  m1, m2, m3 = st.columns(3)
  m1.metric(
      "Test Accuracy (Target >= 0.85)",
      f"{res['rf_test_acc']:.4f}",
      "LULUS" if res["rf_test_acc"] >= 0.85 else "PERLU EVALUASI",
  )
  m2.metric(
      "Macro F1-Score (Target >= 0.85)",
      f"{res['rf_f1_macro']:.4f}",
      "LULUS" if res["rf_f1_macro"] >= 0.85 else "PERLU EVALUASI",
  )
  m3.metric(
      "Gap Train - Test (Batas <= 0.05)",
      f"{res['rf_gap']:.4f}",
      "AMAN" if res["rf_gap"] <= 0.05 else "OVERFITTING RINGAN",
      delta_color="inverse",
  )

  st.markdown("---")
  col_comp_tbl, col_comp_chart = st.columns([1.25, 1])

  with col_comp_tbl:
    st.markdown(
        '<div class="section-heading">Perbandingan Antar Model</div>'
        '<div class="section-subtitle">Benchmark Baseline (Dummy), Decision Tree, dan Random Forest.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(res["df_comparison"], use_container_width=True)

    st.markdown(
        '<div class="section-heading">Stratified 5-Fold Cross-Validation</div>'
        '<div class="section-subtitle">Kestabilan performa lintas 5 lipatan data berstratifikasi.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(res["df_cv"], use_container_width=True)

  with col_comp_chart:
    st.markdown(
        '<div class="section-heading">Grafik Benchmark Performa</div>'
        '<div class="section-subtitle">Perbandingan Test Accuracy & Macro F1 terhadap target 0.85.</div>',
        unsafe_allow_html=True,
    )
    fig_bench, ax_bench = plt.subplots(figsize=(6.5, 4.8))
    df_plot = res["df_comparison"].set_index("Model")[
        ["Test Acc", "Macro F1 (Test)"]
    ]
    df_plot.plot(
        kind="bar", ax=ax_bench, color=["#4338ca", "#ea580c"], width=0.65
    )
    ax_bench.axhline(
        0.85, color="#dc2626", linestyle="--", linewidth=1.3, label="Target (0.85)"
    )
    ax_bench.set_ylim(0, 1.08)
    ax_bench.set_ylabel("Skor")
    ax_bench.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    ax_bench.legend(loc="lower right")
    sns.despine(top=True, right=True)
    for container in ax_bench.containers:
      ax_bench.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig_bench)
    plt.close(fig_bench)

  st.markdown("---")
  col_left, col_right = st.columns(2)

  with col_left:
    st.markdown(
        '<div class="section-heading">Confusion Matrix (Data Uji)</div>'
        '<div class="section-subtitle">Sebaran prediksi benar (diagonal) dan misklasifikasi antar kelas.</div>',
        unsafe_allow_html=True,
    )
    fig_cm, ax_cm = plt.subplots(figsize=(7, 5.2))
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
    ax_cm.set_ylabel("Label Aktual")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

  with col_right:
    st.markdown(
        '<div class="section-heading">Top 15 Feature Importance</div>'
        '<div class="section-subtitle">Fitur dengan kontribusi terbesar pada keputusan Random Forest.</div>',
        unsafe_allow_html=True,
    )
    fig_imp, ax_imp = plt.subplots(figsize=(7, 5.2))
    top15 = res["importances"].head(15).sort_values(ascending=True)
    ax_imp.barh(top15.index, top15.values, color="#4f46e5")
    ax_imp.set_xlabel("Importance Score")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    st.pyplot(fig_imp)
    plt.close(fig_imp)

  st.markdown(
      '<div class="section-heading">Classification Report per Kelas</div>'
      '<div class="section-subtitle">Detail Precision, Recall, dan F1-Score untuk masing-masing kategori.</div>',
      unsafe_allow_html=True,
  )
  st.dataframe(res["report_df"], use_container_width=True)

# -------------------- TAB 3: SIMULASI PREDIKSI --------------------
with tab3:
  st.markdown(
      '<div class="section-heading">Simulasi Prediksi Tingkat Obesitas</div>'
      '<div class="section-subtitle">Masukkan data fisik dan kebiasaan harian untuk menguji prediksi model Random Forest.</div>',
      unsafe_allow_html=True,
  )

  with st.form("form_prediksi"):
    col1, col2, col3 = st.columns(3)

    with col1:
      gender = st.selectbox("Jenis Kelamin (Gender)", ["Female", "Male"])
      age = st.number_input("Usia (Age - tahun)", 14.0, 80.0, 23.0, step=1.0)
      height = st.number_input(
          "Tinggi Badan (Height - meter)", 1.30, 2.20, 1.70, step=0.01
      )
      weight = st.number_input(
          "Berat Badan (Weight - kg)", 30.0, 200.0, 75.0, step=0.5
      )
      fam_hist = st.selectbox(
          "Riwayat Keluarga Overweight (family_history_with_overweight)",
          ["yes", "no"],
      )
      favc = st.selectbox(
          "Sering Makan Tinggi Kalori (FAVC)", ["yes", "no"]
      )

    with col2:
      fcvc = st.slider(
          "Frekuensi Konsumsi Sayur (FCVC: 1=Jarang, 3=Selalu)",
          1.0,
          3.0,
          2.0,
          0.5,
      )
      ncp = st.slider("Jumlah Makan Utama per Hari (NCP)", 1.0, 4.0, 3.0, 0.5)
      caec = st.selectbox(
          "Ngemil di Luar Jam Makan (CAEC)",
          ["Sometimes", "Frequently", "Always", "no"],
      )
      smoke = st.selectbox("Merokok (SMOKE)", ["no", "yes"])
      ch2o = st.slider(
          "Konsumsi Air Minum Harian (CH2O: 1-3)", 1.0, 3.0, 2.0, 0.5
      )

    with col3:
      scc = st.selectbox("Memantau Asupan Kalori (SCC)", ["no", "yes"])
      faf = st.slider(
          "Frekuensi Aktivitas Fisik (FAF: 0=Tidak Pernah, 3=Sering)",
          0.0,
          3.0,
          1.0,
          0.5,
      )
      tue = st.slider(
          "Durasi Penggunaan Gawai (TUE: 0-2)", 0.0, 2.0, 1.0, 0.5
      )
      calc = st.selectbox(
          "Konsumsi Alkohol (CALC)", ["no", "Sometimes", "Frequently", "Always"]
      )
      mtrans = st.selectbox(
          "Transportasi Utama (MTRANS)",
          [
              "Public_Transportation",
              "Walking",
              "Automobile",
              "Motorbike",
              "Bike",
          ],
      )

    submitted = st.form_submit_button("🔍 Prediksi Kategori Obesitas")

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
    pred_idx = res["rf_model"].predict(input_prep)[0]
    pred_label = res["le"].inverse_transform([pred_idx])[0]
    proba = res["rf_model"].predict_proba(input_prep)[0]
    bmi = weight / (height**2)

    st.success(
        f"**Prediksi Kategori:** `{pred_label}`  ·  **BMI Simulasi:** `{bmi:.2f} kg/m²`"
    )
    st.caption(
        "Catatan: Hasil ini merupakan keluaran simulasi model machine learning berdasarkan dataset, bukan pengganti diagnosis medis."
    )

    proba_df = pd.DataFrame({
        "Kategori": res["le"].classes_,
        "Probabilitas (%)": np.round(proba * 100, 2),
    }).sort_values("Probabilitas (%)", ascending=False)

    col_p1, col_p2 = st.columns([1, 1.3])
    with col_p1:
      st.dataframe(proba_df, use_container_width=True)
    with col_p2:
      fig_prob, ax_prob = plt.subplots(figsize=(6.5, 3.6))
      proba_sorted = proba_df.sort_values("Probabilitas (%)", ascending=True)
      ax_prob.barh(
          proba_sorted["Kategori"],
          proba_sorted["Probabilitas (%)"],
          color="#ea580c",
      )
      ax_prob.set_xlabel("Probabilitas (%)")
      ax_prob.set_xlim(0, 105)
      sns.despine(top=True, right=True)
      for container in ax_prob.containers:
        ax_prob.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5)
      plt.tight_layout()
      st.pyplot(fig_prob)
      plt.close(fig_prob)
