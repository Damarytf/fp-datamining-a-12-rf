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
    layout="wide",
)

DATA_PATH = "ObesityDataSet_raw_and_data_sinthetic.csv"


@st.cache_data
def load_raw_data(path: str) -> pd.DataFrame:
  return pd.read_csv(path)


@st.cache_resource
def train_pipeline(df_raw: pd.DataFrame, n_estimators: int = 100):
  total_raw = len(df_raw)
  dup_count = int(df_raw.duplicated().sum())
  missing_total = int(df_raw.isnull().sum().sum())

  # 1. Hapus duplikat
  df_clean = df_raw.drop_duplicates().reset_index(drop=True)

  # 2. Pisahkan X dan y
  X = df_clean.drop(columns=["NObeyesdad"])
  y = df_clean["NObeyesdad"]

  # 3. Stratified train-test split (80:20)
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
  cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

  # 4. Preprocessing fitur (fit hanya pada X_train)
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
      n_estimators=n_estimators, random_state=42, n_jobs=-1
  )
  model.fit(X_train_prep, y_train_enc)

  y_train_pred = model.predict(X_train_prep)
  y_test_pred = model.predict(X_test_prep)
  y_test_proba = model.predict_proba(X_test_prep)

  # 7. Evaluasi & Stratified 5-Fold CV
  train_acc = accuracy_score(y_train_enc, y_train_pred)
  test_acc = accuracy_score(y_test_enc, y_test_pred)
  prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
      y_test_enc, y_test_pred, average="macro"
  )
  _, _, f1_weighted, _ = precision_recall_fscore_support(
      y_test_enc, y_test_pred, average="weighted"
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
          y_test_enc, y_test_pred, target_names=le.classes_, output_dict=True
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


df_raw = load_raw_data(DATA_PATH)

st.sidebar.header("Pengaturan Model")
n_estimators = st.sidebar.slider(
    "Jumlah Pohon (n_estimators)",
    min_value=50,
    max_value=300,
    value=100,
    step=50,
)
res = train_pipeline(df_raw, n_estimators=n_estimators)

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
        data=res["df_clean"], y="NObeyesdad", order=order, palette="viridis", ax=ax
    )
    ax.set_xlabel("Jumlah Data")
    ax.set_ylabel("Kategori Tingkat Obesitas")
    for container in ax.containers:
      ax.bar_label(container, padding=3)
    plt.tight_layout()
    st.pyplot(fig)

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

# ---------------- TAB 2: MODELING & EVALUASI ----------------
with tab2:
  st.info(
      f"Pembagian data stratified 80:20 menghasilkan **{res['train_size']}**"
      f" data latih dan **{res['test_size']}** data uji (31 fitur hasil"
      " StandardScaler + OneHotEncoder)."
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Test Accuracy", f"{res['test_acc']:.4f}")
  m2.metric("Train Accuracy", f"{res['train_acc']:.4f}")
  m3.metric(
      "5-Fold CV Accuracy",
      f"{res['cv_acc_mean']:.4f} ± {res['cv_acc_std']:.4f}",
  )
  m4.metric("Test Macro F1", f"{res['f1_macro']:.4f}")

  st.caption(f"Test Weighted F1-Score: {res['f1_weighted']:.4f}")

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

# ---------------- TAB 3: SIMULASI PREDIKSI ----------------
with tab3:
  st.subheader("Simulasi Prediksi Tingkat Obesitas")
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

    st.success(f"Hasil Prediksi Model: **{pred_label}**")
    proba_df = pd.DataFrame({
        "Kategori": res["le"].classes_,
        "Probabilitas": np.round(pred_proba, 4),
    }).sort_values("Probabilitas", ascending=False)
    st.dataframe(proba_df, use_container_width=True, hide_index=True)
