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

  # 1. Hapus data duplikat
  df_clean = df_raw.drop_duplicates().reset_index(drop=True)

  # 2. Pisahkan fitur (X) dan label target (y)
  X = df_clean.drop(columns=["NObeyesdad"])
  y = df_clean["NObeyesdad"]

  # 3. Stratified train-test split (80:20)
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
  cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

  # 4. Preprocessing fitur (fit hanya pada X_train untuk mencegah data leakage)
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

  # 5. Encoding target (fit hanya pada y_train)
  le = LabelEncoder()
  y_train_enc = le.fit_transform(y_train)
  y_test_enc = le.transform(y_test)

  # 6. Modeling Random Forest
  model = RandomForestClassifier(
      n_estimators=n_estimators,
      max_depth=max_depth,
      random_state=42,
      n_jobs=-1,
  )
  model.fit(X_train_prep, y_train_enc)

  y_train_pred = model.predict(X_train_prep)
  y_test_pred = model.predict(X_test_prep)

  # 7. Evaluasi & Stratified 5-Fold Cross-Validation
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

# Sidebar konfigurasi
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

# Header utama
st.title("Klasifikasi Tingkat Obesitas Menggunakan Algoritma Random Forest")
st.caption(
    "Dataset: Estimation of Obesity Levels Based on Eating Habits and Physical"
    " Condition (UCI Repository)"
)

tab1, tab2, tab3 = st.tabs(
    ["1. EDA & Data Understanding", "2. Modeling & Evaluasi", "3. Simulasi Prediksi"]
)

# ---------------- TAB 1: EDA ----------------
with tab1:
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
  fig
