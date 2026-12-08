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

st.set_page_config(
    page_title="Klasifikasi Tingkat Obesitas - Random Forest",
    page_icon="📊",
    layout="wide",
)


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

  # Perbandingan antar model & Stratified 5-Fold CV
  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  candidates = {
      "Baseline (Dummy - Most Frequent)": dummy_model,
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


# ==================== UI UTAMA ====================
st.title("📊 Klasifikasi Tingkat Obesitas (Random Forest)")
st.caption("Dataset: FP-DM-A-12-DATASET.csv")

df_raw = load_data("FP-DM-A-12-DATASET.csv")

# Sidebar konfigurasi hyperparameter
st.sidebar.header("⚙️ Pengaturan Model")
n_estimators = st.sidebar.slider("Jumlah Pohon (n_estimators)", 50, 300, 100, 50)
limit_depth = st.sidebar.checkbox("Batasi max_depth (Kurangi Overfitting)", False)
max_depth = (
    st.sidebar.slider("max_depth", 3, 25, 10, 1) if limit_depth else None
)

res = run_pipeline(df_raw, n_estimators=n_estimators, max_depth=max_depth)

tab1, tab2, tab3 = st.tabs(
    ["1. Data Understanding & EDA", "2. Modeling & Evaluation", "3. Simulasi Prediksi"]
)

# -------------------- TAB 1: EDA --------------------
with tab1:
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Baris Mentah", f"{res['total_raw']:,}")
  c2.metric("Duplikat Dihapus", f"{res['duplicates_removed']:,}")
  c3.metric("Baris Bersih", f"{res['total_clean']:,}")
  c4.metric("Total Fitur Input", f"{len(res['num_cols']) + len(res['cat_cols'])}")

  st.subheader("Distribusi Kelas Target (NObeyesdad)")
  fig1, ax1 = plt.subplots(figsize=(9, 4))
  order = res["df_clean"]["NObeyesdad"].value_counts().index
  sns.countplot(
      data=res["df_clean"], y="NObeyesdad", order=order, palette="viridis", ax=ax1
  )
  ax1.set_xlabel("Jumlah Sampel")
  ax1.set_ylabel("Kategori Tingkat Obesitas")
  for container in ax1.containers:
    ax1.bar_label(container, padding=3)
  plt.tight_layout()
  st.pyplot(fig1)
  plt.close(fig1)

  st.subheader("Pratinjau Data Bersih")
  st.dataframe(res["df_clean"].head(10), use_container_width=True)

# -------------------- TAB 2: MODELING & EVALUATION --------------------
with tab2:
  st.subheader("Uji Threshold Kelayakan Random Forest")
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

  st.subheader("Perbandingan Model (Baseline vs Decision Tree vs Random Forest)")
  st.dataframe(res["df_comparison"], use_container_width=True)

  st.subheader("Hasil Stratified 5-Fold Cross-Validation")
  st.dataframe(res["df_cv"], use_container_width=True)

  col_left, col_right = st.columns(2)
  with col_left:
    st.subheader("Confusion Matrix (Data Uji)")
    fig_cm, ax_cm = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        res["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=res["le"].classes_,
        yticklabels=res["le"].classes_,
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Prediksi")
    ax_cm.set_ylabel("Aktual")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

  with col_right:
    st.subheader("Top 15 Feature Importance")
    fig_imp, ax_imp = plt.subplots(figsize=(7, 5))
    top15 = res["importances"].head(15).sort_values(ascending=True)
    ax_imp.barh(top15.index, top15.values, color="#2b7bba")
    ax_imp.set_xlabel("Importance Score")
    plt.tight_layout()
    st.pyplot(fig_imp)
    plt.close(fig_imp)

  st.subheader("Classification Report per Kelas")
  st.dataframe(res["report_df"], use_container_width=True)

# -------------------- TAB 3: SIMULASI PREDIKSI --------------------
with tab3:
  st.subheader("Simulasi Prediksi Tingkat Obesitas")
  st.write("Masukkan data fisik dan kebiasaan harian untuk memprediksi kategori.")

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
          "Frekuensi Konsumsi Sayur (FCVC: 1=Jarang, 3=Selalu)", 1.0, 3.0, 2.0, 0.5
      )
      ncp = st.slider("Jumlah Makan Utama per Hari (NCP)", 1.0, 4.0, 3.0, 0.5)
      caec = st.selectbox(
          "Ngemil di Luar Jam Makan (CAEC)",
          ["Sometimes", "Frequently", "Always", "no"],
      )
      smoke = st.selectbox("Merokok (SMOKE)", ["no", "yes"])
      ch2o = st.slider("Konsumsi Air Minum Harian (CH2O: 1-3)", 1.0, 3.0, 2.0, 0.5)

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
    pred_idx = res["rf_model"].predict(input_prep)[0]
    pred_label = res["le"].inverse_transform([pred_idx])[0]
    proba = res["rf_model"].predict_proba(input_prep)[0]
    bmi = weight / (height**2)

    st.success(
        f"**Hasil Prediksi Model:** `{pred_label}` | **BMI Simulasi:** `{bmi:.2f} kg/m²`"
    )

    proba_df = pd.DataFrame({
        "Kategori": res["le"].classes_,
        "Probabilitas (%)": np.round(proba * 100, 2),
    }).sort_values("Probabilitas (%)", ascending=False)

    st.dataframe(proba_df, use_container_width=True)
