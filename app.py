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

# ========================= TEMA & STYLE =========================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 8% 0%, rgba(34,197,94,.09), transparent 25%),
      linear-gradient(180deg, #f7faf9 0%, #f3f6fb 100%);
}
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102b27 0%, #163d35 100%);
}
[data-testid="stSidebar"] * {
    color: #f3faf7 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-bottom: .4rem;
}
.hero {
    padding: 2rem 2.2rem;
    border-radius: 24px;
    color: white;
    background: linear-gradient(115deg, #123b33 0%, #16745b 58%, #28a879 100%);
    box-shadow: 0 14px 35px rgba(18, 59, 51, .17);
    margin-bottom: 1.5rem;
}
.hero .eyebrow {
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: .72rem;
    font-weight: 700;
    opacity: .78;
}
.hero h1 {
    color: white !important;
    font-size: clamp(1.65rem, 3vw, 2.5rem) !important;
    line-height: 1.18;
    margin: .55rem 0 .6rem 0;
}
.hero p {
    color: rgba(255,255,255,.85);
    margin: 0;
    font-size: .98rem;
}
.section-heading {
    font-size: 1.15rem;
    font-weight: 800;
    color: #173c34;
    margin: 1.2rem 0 .25rem 0;
}
.section-subtitle {
    color: #64748b;
    font-size: .88rem;
    margin-bottom: .8rem;
}
div[data-testid="stMetric"] {
    background: rgba(255,255,255,.92);
    border: 1px solid #e5eee9;
    border-radius: 16px;
    padding: 1rem 1.1rem;
    box-shadow: 0 5px 18px rgba(15, 60, 45, .045);
}
div[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: #145c47;
    font-weight: 800;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #e9f0ed;
    padding: 7px;
    border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    height: 46px;
    border-radius: 10px;
    padding: 0 18px;
    color: #42645a;
    font-weight: 700;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: #126247 !important;
    box-shadow: 0 3px 10px rgba(15,60,45,.08);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border: 1px solid #e5eee9;
    border-radius: 14px;
    overflow: hidden;
}
.stButton > button, .stFormSubmitButton > button {
    border: 0;
    border-radius: 12px;
    background: linear-gradient(100deg, #126247, #20a477);
    color: white;
    font-weight: 700;
    padding: .65rem 1.2rem;
    transition: all .2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    color: white;
    border: 0;
    transform: translateY(-1px);
    box-shadow: 0 7px 18px rgba(18,98,71,.2);
}
div[data-testid="stAlert"] {
    border-radius: 14px;
}
hr {
    border-color: #e3ece7;
}
footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)

CANDIDATE_PATHS = [
    Path("ObesityDataSet_raw_and_data_sinthetic.csv"),
    Path("data/ObesityDataSet_raw_and_data_sinthetic.csv"),
]


def resolve_data_path() -> Path | None:
  for p in CANDIDATE_PATHS:
    if p.exists():
      return p
  csv_files = list(Path(".").glob("*.csv"))
  return csv_files[0] if csv_files else None


@st.cache_data
def load_raw_data(path_str: str) -> pd.DataFrame:
  return pd.read_csv(path_str)


@st.cache_resource
def train_pipeline(
    df_raw: pd.DataFrame, n_estimators: int = 100, max_depth: int | None = None
):
  total_raw = len(df_raw)
  dup_count = int(df_raw.duplicated().sum())
  missing_total = int(df_raw.isnull().sum().sum())

  df_clean = df_raw.drop_duplicates().reset_index(drop=True)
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

  le = LabelEncoder()
  y_train_enc = le.fit_transform(y_train)
  y_test_enc = le.transform(y_test)

  model = RandomForestClassifier(
      n_estimators=n_estimators,
      max_depth=max_depth,
      random_state=42,
      n_jobs=-1,
  )
  model.fit(X_train_prep, y_train_enc)

  y_train_pred = model.predict(X_train_prep)
  y_test_pred = model.predict(X_test_prep)

  train_acc = accuracy_score(y_train_enc, y_train_pred)
  test_acc = accuracy_score(y_test_enc, y_test_pred)
  prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
      y_test_enc, y_test_pred, average="macro", zero_division=0
  )
  _, _, f1_weighted, _ = precision_recall_fscore_support(
      y_test_enc, y_test_pred, average="weighted", zero_division=0
  )

  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  cv_res = cross_validate(
      model,
      X_train_prep,
      y_train_enc,
      cv=skf,
      scoring=["accuracy", "f1_macro"],
      return_train_score=False,
  )

  cm = confusion_matrix(y_test_enc, y_test_pred)
  cm_norm = confusion_matrix(y_test_enc, y_test_pred, normalize="true")
  report_df = pd.DataFrame(
      classification_report(
          y_test_enc,
          y_test_pred,
          target_names=le.classes_,
          output_dict=True,
          zero_division=0,
      )
  ).T

  feature_names = preprocessor.get_feature_names_out()
  importances = pd.Series(
      model.feature_importances_, index=feature_names
  ).sort_values(ascending=False)

  return {
      "df_clean": df_clean,
      "X": X,
      "num_cols": num_cols,
      "cat_cols": cat_cols,
      "preprocessor": preprocessor,
      "le": le,
      "model": model,
      "total_raw": total_raw,
      "dup_count": dup_count,
      "missing_total": missing_total,
      "train_size": len(X_train),
      "test_size": len(X_test),
      "train_acc": train_acc,
      "test_acc": test_acc,
      "prec_macro": prec_macro,
      "rec_macro": rec_macro,
      "f1_macro": f1_macro,
      "f1_weighted": f1_weighted,
      "cv_acc_mean": cv_res["test_accuracy"].mean(),
      "cv_acc_std": cv_res["test_accuracy"].std(),
      "cv_f1_mean": cv_res["test_f1_macro"].mean(),
      "cm": cm,
      "cm_norm": cm_norm,
      "report_df": report_df,
      "importances": importances,
  }


data_path = resolve_data_path()
if data_path is None:
  st.error(
      "File dataset CSV tidak ditemukan di repositori. Pastikan file"
      " `ObesityDataSet_raw_and_data_sinthetic.csv` sudah diunggah ke folder"
      " utama proyek."
  )
  st.stop()

df_raw = load_raw_data(str(data_path))

st.sidebar.header("Konfigurasi Model Random Forest")
n_estimators = st.sidebar.slider(
    "Jumlah Pohon (n_estimators)",
    min_value=50,
    max_value=300,
    value=100,
    step=50,
)
use_max_depth = st.sidebar.checkbox("Batasi Kedalaman Pohon (max_depth)", value=False)
max_depth = (
    st.sidebar.slider("max_depth", min_value=3, max_value=30, value=12, step=1)
    if use_max_depth
    else None
)

res = train_pipeline(df_raw, n_estimators=n_estimators, max_depth=max_depth)

st.sidebar.markdown("---")
st.sidebar.caption(f"Sumber file aktif: `{data_path.name}`")
st.sidebar.caption(
    f"Data bersih: {len(res['df_clean']):,} baris | Fitur terproses: 31"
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
