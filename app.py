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


# ============================================================================
# 1. KONFIGURASI APLIKASI
# ============================================================================
st.set_page_config(
    page_title="Obesity Insight | Klasifikasi Tingkat Obesitas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = "FP-DM-A-12-DATASET.csv"
TARGET_COLUMN = "NObeyesdad"
ACCURACY_TARGET = 0.85
F1_TARGET = 0.85
GAP_LIMIT = 0.05


# ============================================================================
# 2. TEMA DAN KOMPONEN VISUAL (HIGH-CONTRAST LIGHT MODE)
# ============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: light;
        --ink: #172033;
        --muted: #526077;
        --teal: #087f8c;
        --teal-dark: #065661;
        --line: #dbe3ec;
        --surface: #ffffff;
        --canvas: #f5f8fb;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: var(--canvas) !important;
        color: var(--ink) !important;
    }

    /* Header atas agar ikon & teks tetap terbaca */
    [data-testid="stHeader"] {
        background-color: #f5f8fb !important;
        border-bottom: 1px solid #e6ecf2;
    }
    [data-testid="stHeader"] * {
        color: var(--ink) !important;
    }

    .block-container {
        max-width: 1460px;
        padding-top: 1.7rem;
        padding-bottom: 3.2rem;
    }

    /* Sidebar & seluruh teks di dalamnya */
    [data-testid="stSidebar"] {
        background-color: #eef3f7 !important;
        border-right: 1px solid #d8e1ea;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
        color: var(--ink) !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: var(--muted) !important;
    }

    /* Paksa teks umum di area utama berwarna gelap (mencegah konflik Dark Mode) */
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h4,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] strong,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] * {
        color: var(--ink) !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: var(--muted) !important;
    }

    /* Hero Banner */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 22px;
        color: #ffffff !important;
        background: linear-gradient(118deg, #12243a 0%, #164b5a 57%, #0b8790 100%);
        box-shadow: 0 14px 34px rgba(16, 50, 69, 0.13);
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 280px;
        height: 280px;
        right: -75px;
        top: -145px;
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.035),
                    0 0 0 58px rgba(255,255,255,0.025);
    }

    .hero-eyebrow {
        color: #a9f0e8 !important;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }

    .hero h1 {
        position: relative;
        z-index: 1;
        max-width: 900px;
        margin: 0;
        color: #ffffff !important;
        font-size: clamp(1.65rem, 3vw, 2.5rem) !important;
        font-weight: 800 !important;
        line-height: 1.2;
        letter-spacing: -0.8px;
    }

    .hero p {
        position: relative;
        z-index: 1;
        max-width: 850px;
        margin: 0.8rem 0 0;
        color: #e2f1f5 !important;
        font-size: 0.93rem;
        line-height: 1.7;
    }

    .hero-tags {
        position: relative;
        z-index: 1;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.15rem;
    }

    .hero-tag {
        padding: 0.36rem 0.7rem;
        border: 1px solid rgba(220, 252, 250, 0.25);
        border-radius: 999px;
        color: #e4fffb !important;
        background: rgba(255,255,255,0.09);
        font-size: 0.72rem;
        font-weight: 600;
    }

    .section-title {
        margin: 0.2rem 0 0.2rem;
        color: var(--ink) !important;
        font-size: 1.13rem;
        font-weight: 800;
        letter-spacing: -0.25px;
    }

    .section-subtitle {
        margin: 0 0 0.9rem;
        color: var(--muted) !important;
        font-size: 0.83rem;
        line-height: 1.6;
    }

    /* Kartu Metrik */
    div[data-testid="stMetric"] {
        min-height: 122px;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 15px;
        background: var(--surface) !important;
        box-shadow: 0 4px 14px rgba(31, 55, 78, 0.035);
    }

    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {
        color: var(--muted) !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: var(--ink) !important;
        font-size: 1.65rem !important;
        font-weight: 800 !important;
    }

    div[data-testid="stMetricDelta"] {
        font-size: 0.72rem !important;
        font-weight: 700 !important;
    }

    /* Navigasi Tab - Kontras Jelas untuk Aktif & Tidak Aktif */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        padding: 0.38rem;
        border: 1px solid #d5dfe9;
        border-radius: 14px;
        background: #e4ebf2 !important;
    }

    .stTabs [data-baseweb="tab"] {
        height: 46px;
        padding: 0 1.15rem;
        border-radius: 10px;
        background: transparent !important;
    }

    .stTabs [data-baseweb="tab"],
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span,
    .stTabs [data-baseweb="tab"] div {
        color: #334155 !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
    }

    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        box-shadow: 0 3px 10px rgba(30, 55, 75, 0.08);
    }

    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span,
    .stTabs [aria-selected="true"] div {
        color: var(--teal-dark) !important;
    }

    /* Input, Selectbox & Dropdown agar terang dan terbaca */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] > input {
        background-color: #ffffff !important;
        color: var(--ink) !important;
        border-color: #cbd5e1 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: var(--ink) !important;
    }
    ul[data-baseweb="menu"],
    ul[data-baseweb="menu"] li {
        background-color: #ffffff !important;
        color: var(--ink) !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #e6f4f5 !important;
    }

    /* Tabel & Dataframe */
    div[data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: #ffffff !important;
    }

    /* Tombol */
    .stButton > button, .stFormSubmitButton > button,
    [data-testid="stDownloadButton"] > button {
        min-height: 2.65rem;
        border: 0;
        border-radius: 10px;
        color: #ffffff !important;
        background: linear-gradient(110deg, #087f8c, #086b79) !important;
        font-weight: 700;
        box-shadow: 0 4px 10px rgba(8, 127, 140, 0.14);
        transition: transform 0.15s ease, filter 0.15s ease;
    }

    .stButton > button *, .stFormSubmitButton > button *,
    [data-testid="stDownloadButton"] > button * {
        color: #ffffff !important;
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        filter: brightness(0.96);
        transform: translateY(-1px);
    }

    /* Form & Expander */
    [data-testid="stForm"] {
        padding: 1.15rem 1.2rem 0.5rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #ffffff !important;
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: #ffffff !important;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary * {
        color: var(--ink) !important;
        background-color: #ffffff !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {
        color: var(--ink) !important;
    }

    hr {
        margin: 1.3rem 0;
        border-color: var(--line);
    }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# 3. FUNGSI DATA DAN PEMODELAN
# ============================================================================
@st.cache_data(show_spinner=False)
def load_data(file_name: str) -> pd.DataFrame:
  """Membaca dataset dari folder yang sama dengan file aplikasi."""
  file_path = APP_DIR / file_name
  if not file_path.exists():
    raise FileNotFoundError(
        f"File '{file_name}' tidak ditemukan. Letakkan file CSV di folder"
        " yang sama dengan aplikasi."
    )

  data = pd.read_csv(file_path)
  if TARGET_COLUMN not in data.columns:
    raise ValueError(
        f"Kolom target '{TARGET_COLUMN}' tidak ditemukan pada dataset. "
        f"Kolom yang tersedia: {', '.join(data.columns)}"
    )
  if data.empty:
    raise ValueError("Dataset tidak memiliki baris data.")
  return data


@st.cache_resource(show_spinner="Menyiapkan data dan melatih model...")
def run_pipeline(df_raw: pd.DataFrame, n_estimators: int, max_depth):
  """Membersihkan data, melatih model, dan menghitung metrik evaluasi."""
  total_raw = len(df_raw)
  duplicates_removed = int(df_raw.duplicated().sum())
  df_clean = df_raw.drop_duplicates().reset_index(drop=True)

  X = df_clean.drop(columns=[TARGET_COLUMN])
  y = df_clean[TARGET_COLUMN]

  if y.nunique() < 2:
    raise ValueError("Kolom target harus memiliki minimal dua kategori kelas.")

  X_train, X_test, y_train, y_test = train_test_split(
      X,
      y,
      test_size=0.2,
      random_state=42,
      stratify=y,
  )

  num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
  cat_cols = X_train.select_dtypes(
      include=["object", "category", "bool"]
  ).columns.tolist()

  transformers = []
  if num_cols:
    transformers.append(("num", StandardScaler(), num_cols))
  if cat_cols:
    transformers.append((
        "cat",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        cat_cols,
    ))

  if not transformers:
    raise ValueError(
        "Tidak ditemukan fitur numerik atau kategorikal untuk pemodelan."
    )

  preprocessor = ColumnTransformer(transformers=transformers)
  X_train_prep = preprocessor.fit_transform(X_train)
  X_test_prep = preprocessor.transform(X_test)
  feature_names = preprocessor.get_feature_names_out()

  label_encoder = LabelEncoder()
  y_train_enc = label_encoder.fit_transform(y_train)
  y_test_enc = label_encoder.transform(y_test)

  # Model utama dan model pembanding.
  dummy_model = DummyClassifier(strategy="most_frequent", random_state=42)
  dt_model = DecisionTreeClassifier(random_state=42)
  rf_model = RandomForestClassifier(
      n_estimators=n_estimators,
      max_depth=max_depth,
      random_state=42,
      n_jobs=-1,
  )

  models = {
      "Baseline (Dummy)": dummy_model,
      "Decision Tree": dt_model,
      f"Random Forest (n={n_estimators})": rf_model,
  }

  comparison_rows = []
  cv_rows = []

  for model_name, model in models.items():
    model.fit(X_train_prep, y_train_enc)
    train_prediction = model.predict(X_train_prep)
    test_prediction = model.predict(X_test_prep)

    train_accuracy = accuracy_score(y_train_enc, train_prediction)
    test_accuracy = accuracy_score(y_test_enc, test_prediction)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_test_enc,
        test_prediction,
        average="macro",
        zero_division=0,
    )

    comparison_rows.append({
        "Model": model_name,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy,
        "Gap (Train-Test)": train_accuracy - test_accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
    })

    cross_validator = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    cv_result = cross_validate(
        model,
        X_train_prep,
        y_train_enc,
        cv=cross_validator,
        scoring=["accuracy", "f1_macro"],
        return_train_score=True,
        n_jobs=-1,
    )
    cv_rows.append({
        "Model": model_name,
        "Rata-rata Train Accuracy": cv_result["train_accuracy"].mean(),
        "Rata-rata Validation Accuracy": cv_result["test_accuracy"].mean(),
        "Std. Validation Accuracy": cv_result["test_accuracy"].std(),
        "Rata-rata Validation Macro F1": cv_result["test_f1_macro"].mean(),
    })

  rf_prediction = rf_model.predict(X_test_prep)
  rf_train_accuracy = accuracy_score(y_train_enc, rf_model.predict(X_train_prep))
  rf_test_accuracy = accuracy_score(y_test_enc, rf_prediction)
  rf_macro_f1 = f1_score(
      y_test_enc,
      rf_prediction,
      average="macro",
      zero_division=0,
  )

  report = classification_report(
      y_test_enc,
      rf_prediction,
      target_names=label_encoder.classes_,
      output_dict=True,
      zero_division=0,
  )
  report_df = pd.DataFrame(report).T
  confusion = confusion_matrix(y_test_enc, rf_prediction)
  feature_importance = pd.Series(
      rf_model.feature_importances_,
      index=feature_names,
      name="Importance",
  ).sort_values(ascending=False)

  return {
      "total_raw": total_raw,
      "duplicates_removed": duplicates_removed,
      "total_clean": len(df_clean),
      "df_clean": df_clean,
      "num_cols": num_cols,
      "cat_cols": cat_cols,
      "preprocessor": preprocessor,
      "label_encoder": label_encoder,
      "rf_model": rf_model,
      "df_comparison": pd.DataFrame(comparison_rows),
      "df_cv": pd.DataFrame(cv_rows),
      "rf_train_accuracy": rf_train_accuracy,
      "rf_test_accuracy": rf_test_accuracy,
      "rf_macro_f1": rf_macro_f1,
      "rf_gap": rf_train_accuracy - rf_test_accuracy,
      "report_df": report_df,
      "confusion_matrix": confusion,
      "feature_importance": feature_importance,
  }


# ============================================================================
# 4. FUNGSI BANTU TAMPILAN
# ============================================================================
def section_heading(title: str, subtitle: str = ""):
  subtitle_html = (
      f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
  )
  st.markdown(
      f'<div class="section-title">{title}</div>{subtitle_html}',
      unsafe_allow_html=True,
  )


def style_axis(ax, grid_axis="x"):
  ax.set_axisbelow(True)
  ax.grid(axis=grid_axis, color="#e9eef3", linewidth=0.8)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color("#d9e2ea")
  ax.spines["bottom"].set_color("#d9e2ea")
  ax.tick_params(colors="#56657a", labelsize=8.5)


def format_metric_table(dataframe: pd.DataFrame) -> pd.io.formats.style.Styler:
  numeric_columns = dataframe.select_dtypes(include=[np.number]).columns
  formatters = {column: "{:.4f}" for column in numeric_columns}
  return dataframe.style.format(formatters).set_properties(
      **{"text-align": "left", "font-size": "12px"}
  )


# ============================================================================
# 5. HEADER UTAMA
# ============================================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">Data Mining · Machine Learning Dashboard</div>
        <h1>Klasifikasi Tingkat Obesitas Berdasarkan Pola Makan dan Aktivitas Fisik</h1>
        <p>
            Dashboard interaktif untuk mengeksplorasi dataset, membandingkan performa
            algoritma klasifikasi, mengevaluasi model Random Forest, dan mencoba
            simulasi prediksi berdasarkan karakteristik yang dimasukkan.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">Random Forest</span>
            <span class="hero-tag">Decision Tree</span>
            <span class="hero-tag">5-Fold Cross-Validation</span>
            <span class="hero-tag">Interactive Prediction</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# 6. SIDEBAR DAN KONFIGURASI MODEL
# ============================================================================
with st.sidebar:
  st.markdown("### ⚙️ Pengaturan Model")
  st.caption(
      "Atur parameter Random Forest untuk melihat pengaruhnya terhadap performa"
      " model."
  )

  n_estimators = st.slider(
      "Jumlah pohon (n_estimators)",
      min_value=50,
      max_value=300,
      value=100,
      step=50,
      help="Semakin banyak pohon, proses pelatihan dapat menjadi lebih lama.",
  )

  limit_depth = st.toggle(
      "Batasi kedalaman pohon",
      value=False,
      help=(
          "Aktifkan untuk membatasi kompleksitas setiap pohon pada Random"
          " Forest."
      ),
  )
  max_depth = (
      st.slider("Kedalaman maksimum (max_depth)", 3, 25, 10, 1)
      if limit_depth
      else None
  )

  st.divider()
  st.markdown("**Skema evaluasi**")
  st.markdown(
      "- Data latih: **80%**\n"
      "- Data uji: **20%**\n"
      "- Validasi: **Stratified 5-Fold**\n"
      "- Random state: **42**"
  )
  st.caption("Perubahan parameter akan memicu pelatihan ulang model.")


# ============================================================================
# 7. LOAD DATA DAN JALANKAN PIPELINE
# ============================================================================
try:
  df_raw = load_data(DATA_FILE)
  res = run_pipeline(
      df_raw,
      n_estimators=n_estimators,
      max_depth=max_depth,
  )
except FileNotFoundError as error:
  st.error(str(error))
  st.info(
      f"Pastikan **{DATA_FILE}** berada dalam satu folder dengan file Python"
      " ini, kemudian jalankan kembali aplikasi."
  )
  st.stop()
except Exception as error:
  st.error(f"Aplikasi tidak dapat memproses dataset: {error}")
  st.info(
      "Periksa struktur dataset, kelengkapan kolom, dan versi library "
      "scikit-learn yang digunakan."
  )
  st.stop()


# ============================================================================
# 8. NAVIGASI KONTEN
# ============================================================================
tab_data, tab_model, tab_prediction = st.tabs([
    "📁  Ringkasan Data",
    "📈  Evaluasi Model",
    "🧪  Simulasi Prediksi",
])


# ----------------------------------------------------------------------------
# TAB 1 — RINGKASAN DATA
# ----------------------------------------------------------------------------
with tab_data:
  section_heading(
      "Gambaran Umum Dataset",
      "Ringkasan kondisi data setelah pemeriksaan dan penghapusan baris"
      " duplikat.",
  )

  metric_columns = st.columns(4)
  metric_columns[0].metric(
      "Jumlah data awal", f"{res['total_raw']:,}".replace(",", ".")
  )
  metric_columns[1].metric(
      "Data duplikat", f"{res['duplicates_removed']:,}".replace(",", ".")
  )
  metric_columns[2].metric(
      "Data setelah dibersihkan", f"{res['total_clean']:,}".replace(",", ".")
  )
  metric_columns[3].metric(
      "Jumlah fitur input",
      str(len(res["num_cols"]) + len(res["cat_cols"])),
  )

  st.divider()

  left_eda, right_eda = st.columns([1, 1.15], gap="large")

  with left_eda:
    section_heading(
        "Distribusi Kategori Target",
        "Jumlah data pada setiap kategori tingkat obesitas (NObeyesdad).",
    )
    class_counts = res["df_clean"][TARGET_COLUMN].value_counts().sort_values()
    fig_distribution, ax_distribution = plt.subplots(figsize=(7.2, 4.7))
    bar_colors = sns.color_palette("crest", n_colors=len(class_counts))
    bars = ax_distribution.barh(
        class_counts.index.astype(str),
        class_counts.values,
        color=bar_colors,
        height=0.68,
    )
    ax_distribution.bar_label(
        bars,
        labels=[f"{value:,}".replace(",", ".") for value in class_counts.values],
        padding=4,
        fontsize=8.5,
        color="#425168",
        fontweight="bold",
    )
    ax_distribution.set_xlabel("Jumlah sampel", color="#56657a", fontsize=9)
    ax_distribution.set_ylabel("")
    ax_distribution.set_xlim(0, class_counts.max() * 1.18)
    style_axis(ax_distribution, "x")
    fig_distribution.tight_layout()
    st.pyplot(fig_distribution, use_container_width=True)
    plt.close(fig_distribution)

    st.caption(
        f"Terdapat **{len(class_counts)} kategori** target. "
        "Panjang batang menunjukkan jumlah observasi pada masing-masing"
        " kategori."
    )

  with right_eda:
    section_heading(
        "Komposisi Kebiasaan",
        "Bandingkan proporsi nilai suatu fitur kategorikal pada setiap kategori"
        " target.",
    )
    if res["cat_cols"]:
      default_feature = (
          "FAVC" if "FAVC" in res["cat_cols"] else res["cat_cols"][0]
      )
      selected_cat = st.selectbox(
          "Pilih fitur kategorikal",
          options=res["cat_cols"],
          index=res["cat_cols"].index(default_feature),
          help=(
              "Contoh: FAVC menggambarkan kebiasaan mengonsumsi makanan tinggi"
              " kalori."
          ),
      )
      cross_tab = (
          pd.crosstab(
              res["df_clean"][TARGET_COLUMN],
              res["df_clean"][selected_cat],
              normalize="index",
          )
          * 100
      )

      fig_category, ax_category = plt.subplots(figsize=(7.2, 4.4))
      cross_tab.plot(
          kind="barh",
          stacked=True,
          colormap="GnBu",
          width=0.72,
          ax=ax_category,
      )
      ax_category.set_xlabel("Proporsi dalam kategori target (%)", fontsize=9)
      ax_category.set_ylabel("")
      ax_category.set_xlim(0, 100)
      ax_category.legend(
          title=selected_cat,
          bbox_to_anchor=(1.02, 1),
          loc="upper left",
          frameon=False,
          fontsize=8,
          title_fontsize=8,
      )
      style_axis(ax_category, "x")
      fig_category.tight_layout()
      st.pyplot(fig_category, use_container_width=True)
      plt.close(fig_category)
    else:
      st.info("Tidak ditemukan fitur kategorikal pada dataset.")

  st.divider()

  section_heading(
      "Pratinjau Data Bersih",
      "Contoh baris data yang digunakan dalam proses pelatihan dan pengujian"
      " model.",
  )
  preview_col, download_col = st.columns([3, 1], vertical_alignment="center")
  with preview_col:
    preview_rows = st.selectbox(
        "Jumlah baris yang ditampilkan",
        options=[5, 10, 15, 20, 50],
        index=1,
        label_visibility="collapsed",
    )
  with download_col:
    st.download_button(
        "⬇️ Unduh data bersih",
        data=res["df_clean"].to_csv(index=False).encode("utf-8"),
        file_name="dataset_obesitas_bersih.csv",
        mime="text/csv",
        use_container_width=True,
    )
  st.dataframe(
      res["df_clean"].head(preview_rows),
      use_container_width=True,
      hide_index=True,
  )

  with st.expander("ℹ️ Memahami informasi dataset"):
    st.markdown(
        "- **Jumlah data awal** adalah seluruh baris sebelum pembersihan.\n"
        "- **Data duplikat** adalah baris yang memiliki isi sama dan dihapus"
        " sebelum pemodelan.\n"
        "- **Data setelah dibersihkan** merupakan jumlah observasi yang"
        " digunakan dalam analisis.\n"
        "- **Fitur input** adalah kolom prediktor selain kolom target"
        " `NObeyesdad`."
    )


# ----------------------------------------------------------------------------
# TAB 2 — EVALUASI MODEL
# ----------------------------------------------------------------------------
with tab_model:
  section_heading(
      "Performa Random Forest",
      "Nilai evaluasi model utama pada data uji. Gunakan indikator berikut"
      " untuk melihat apakah model memenuhi target evaluasi.",
  )

  accuracy_pass = res["rf_test_accuracy"] >= ACCURACY_TARGET
  f1_pass = res["rf_macro_f1"] >= F1_TARGET
  gap_pass = res["rf_gap"] <= GAP_LIMIT

  metric_1, metric_2, metric_3 = st.columns(3)
  metric_1.metric(
      "Test Accuracy",
      f"{res['rf_test_accuracy']:.4f}",
      (
          f"{'Memenuhi target' if accuracy_pass else 'Di bawah target'} ·"
          f" target ≥ {ACCURACY_TARGET:.2f}"
      ),
      delta_color="normal" if accuracy_pass else "inverse",
  )
  metric_2.metric(
      "Macro F1-Score",
      f"{res['rf_macro_f1']:.4f}",
      (
          f"{'Memenuhi target' if f1_pass else 'Di bawah target'} · target ≥"
          f" {F1_TARGET:.2f}"
      ),
      delta_color="normal" if f1_pass else "inverse",
  )
  metric_3.metric(
      "Gap Train–Test",
      f"{res['rf_gap']:.4f}",
      (
          f"{'Dalam batas' if gap_pass else 'Melebihi batas'} · batas ≤"
          f" {GAP_LIMIT:.2f}"
      ),
      delta_color="inverse" if gap_pass else "normal",
  )

  if accuracy_pass and f1_pass and gap_pass:
    st.success(
        "Model memenuhi ketiga kriteria evaluasi yang ditetapkan pada dashboard."
    )
  else:
    st.warning(
        "Masih terdapat kriteria yang belum terpenuhi. Perhatikan nilai metrik"
        " dan hasil evaluasi per kelas sebelum menarik kesimpulan."
    )

  with st.expander("Bagaimana membaca ketiga indikator ini?"):
    st.markdown(
        "- **Test Accuracy** menunjukkan proporsi prediksi yang benar pada data"
        " uji.\n"
        "- **Macro F1-Score** menghitung F1 pada setiap kelas lalu"
        " merata-ratakannya, sehingga setiap kelas memiliki bobot yang sama.\n"
        "- **Gap Train–Test** adalah selisih akurasi data latih dan data uji."
        " Selisih yang besar dapat menjadi indikasi model terlalu"
        " menyesuaikan diri pada data latih."
    )

  st.divider()

  comparison_col, chart_col = st.columns([1.12, 1], gap="large")

  with comparison_col:
    section_heading(
        "Perbandingan Algoritma",
        "Benchmark Baseline, Decision Tree, dan Random Forest pada data uji.",
    )
    st.dataframe(
        format_metric_table(res["df_comparison"]),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Macro Precision, Macro Recall, dan Macro F1 dihitung menggunakan"
        " rata-rata antar kelas."
    )

  with chart_col:
    section_heading(
        "Grafik Perbandingan Performa",
        "Bandingkan Test Accuracy dan Macro F1. Garis putus-putus menunjukkan"
        " target 0,85.",
    )
    plot_comparison = res["df_comparison"].set_index("Model")[
        ["Test Accuracy", "Macro F1"]
    ]
    fig_benchmark, ax_benchmark = plt.subplots(figsize=(7.0, 4.5))
    plot_comparison.plot(
        kind="bar",
        ax=ax_benchmark,
        color=["#8aa6b8", "#087f8c"],
        width=0.68,
    )
    ax_benchmark.axhline(
        ACCURACY_TARGET,
        color="#d97757",
        linestyle="--",
        linewidth=1.3,
        label=f"Target ({ACCURACY_TARGET:.2f})",
    )
    ax_benchmark.set_ylim(0, 1.12)
    ax_benchmark.set_ylabel("Skor", fontsize=9)
    ax_benchmark.set_xlabel("")
    ax_benchmark.tick_params(axis="x", rotation=12)
    ax_benchmark.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax_benchmark, "y")
    for container in ax_benchmark.containers:
      ax_benchmark.bar_label(
          container,
          fmt="%.3f",
          padding=3,
          fontsize=7.5,
          color="#405168",
      )
    fig_benchmark.tight_layout()
    st.pyplot(fig_benchmark, use_container_width=True)
    plt.close(fig_benchmark)

  st.divider()

  section_heading(
      "Hasil Stratified 5-Fold Cross-Validation",
      "Evaluasi berulang pada lima lipatan data latih untuk melihat kestabilan"
      " performa model.",
  )
  st.dataframe(
      format_metric_table(res["df_cv"]),
      use_container_width=True,
      hide_index=True,
  )

  st.divider()

  confusion_col, importance_col = st.columns(2, gap="large")

  with confusion_col:
    section_heading(
        "Confusion Matrix",
        "Baris menunjukkan label aktual, sedangkan kolom menunjukkan hasil"
        " prediksi model.",
    )
    fig_cm, ax_cm = plt.subplots(figsize=(7.5, 5.8))
    sns.heatmap(
        res["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="GnBu",
        linewidths=0.5,
        linecolor="#ffffff",
        xticklabels=res["label_encoder"].classes_,
        yticklabels=res["label_encoder"].classes_,
        cbar_kws={"shrink": 0.78, "label": "Jumlah data"},
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Prediksi model", fontsize=9)
    ax_cm.set_ylabel("Label aktual", fontsize=9)
    ax_cm.tick_params(axis="x", labelrotation=40, labelsize=7)
    ax_cm.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig_cm.tight_layout()
    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)
    st.caption(
        "Nilai pada diagonal utama merupakan jumlah prediksi yang sesuai dengan"
        " label aktual."
    )

  with importance_col:
    section_heading(
        "15 Fitur Paling Berpengaruh",
        "Peringkat fitur berdasarkan feature importance dari model Random"
        " Forest.",
    )
    top_features = res["feature_importance"].head(15).sort_values()
    fig_importance, ax_importance = plt.subplots(figsize=(7.5, 5.8))
    bars = ax_importance.barh(
        top_features.index.astype(str),
        top_features.values,
        color=sns.color_palette("crest", n_colors=len(top_features)),
        height=0.7,
    )
    ax_importance.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=7.5,
        color="#405168",
    )
    ax_importance.set_xlabel("Feature importance", fontsize=9)
    ax_importance.set_ylabel("")
    ax_importance.set_xlim(0, max(top_features.values) * 1.2)
    style_axis(ax_importance, "x")
    fig_importance.tight_layout()
    st.pyplot(fig_importance, use_container_width=True)
    plt.close(fig_importance)
    st.caption(
        "Feature importance menunjukkan kontribusi relatif fitur dalam model,"
        " bukan hubungan sebab-akibat."
    )

  st.divider()

  section_heading(
      "Classification Report",
      "Precision, Recall, F1-Score, dan jumlah data (support) pada setiap"
      " kelas.",
  )
  report_display = res["report_df"].copy()
  st.dataframe(
      report_display.style.format("{:.4f}"),
      use_container_width=True,
  )


# ----------------------------------------------------------------------------
# TAB 3 — SIMULASI PREDIKSI
# ----------------------------------------------------------------------------
with tab_prediction:
  section_heading(
      "Coba Prediksi Tingkat Obesitas",
      "Masukkan karakteristik fisik, pola makan, dan aktivitas. Model akan"
      " menghasilkan kategori prediksi beserta distribusi probabilitasnya.",
  )

  st.info(
      "Isi nilai berdasarkan pilihan yang tersedia. Formulir ini merupakan"
      " simulasi model machine learning, bukan alat diagnosis atau rekomendasi"
      " medis."
  )

  with st.form("form_prediksi", clear_on_submit=False):
    physical_col, food_col, activity_col = st.columns(3, gap="large")

    with physical_col:
      st.markdown("#### 👤 Data Fisik dan Keluarga")
      st.caption("Informasi dasar individu")
      gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
      age = st.number_input(
          "Usia (tahun)",
          min_value=14.0,
          max_value=80.0,
          value=23.0,
          step=1.0,
      )
      height = st.number_input(
          "Tinggi badan (meter)",
          min_value=1.30,
          max_value=2.20,
          value=1.70,
          step=0.01,
          format="%.2f",
      )
      weight = st.number_input(
          "Berat badan (kg)",
          min_value=30.0,
          max_value=200.0,
          value=75.0,
          step=0.5,
      )
      family_history = st.selectbox(
          "Riwayat keluarga overweight",
          ["yes", "no"],
          format_func=lambda value: "Ya" if value == "yes" else "Tidak",
      )

    with food_col:
      st.markdown("#### 🥗 Pola Makan")
      st.caption("Kebiasaan konsumsi sehari-hari")
      favc = st.selectbox(
          "Sering mengonsumsi makanan tinggi kalori?",
          ["yes", "no"],
          format_func=lambda value: "Ya" if value == "yes" else "Tidak",
      )
      fcvc = st.slider(
          "Frekuensi konsumsi sayur",
          min_value=1.0,
          max_value=3.0,
          value=2.0,
          step=0.5,
          help="Skala dataset: 1 = jarang, 3 = selalu.",
      )
      ncp = st.slider(
          "Jumlah makan utama per hari",
          min_value=1.0,
          max_value=4.0,
          value=3.0,
          step=0.5,
      )
      caec = st.selectbox(
          "Kebiasaan ngemil di luar jam makan",
          ["Sometimes", "Frequently", "Always", "no"],
          format_func=lambda value: {
              "Sometimes": "Kadang-kadang",
              "Frequently": "Sering",
              "Always": "Selalu",
              "no": "Tidak pernah",
          }[value],
      )
      ch2o = st.slider(
          "Konsumsi air putih",
          min_value=1.0,
          max_value=3.0,
          value=2.0,
          step=0.5,
          help="Skala dataset: 1–3.",
      )
      calc = st.selectbox(
          "Konsumsi alkohol",
          ["no", "Sometimes", "Frequently", "Always"],
          format_func=lambda value: {
              "no": "Tidak pernah",
              "Sometimes": "Kadang-kadang",
              "Frequently": "Sering",
              "Always": "Selalu",
          }[value],
      )

    with activity_col:
      st.markdown("#### 🚶 Aktivitas dan Kebiasaan")
      st.caption("Aktivitas fisik dan kebiasaan lainnya")
      smoke = st.selectbox(
          "Merokok",
          ["no", "yes"],
          format_func=lambda value: "Tidak" if value == "no" else "Ya",
      )
      scc = st.selectbox(
          "Memantau asupan kalori",
          ["no", "yes"],
          format_func=lambda value: "Tidak" if value == "no" else "Ya",
      )
      faf = st.slider(
          "Frekuensi aktivitas fisik",
          min_value=0.0,
          max_value=3.0,
          value=1.0,
          step=0.5,
          help="Skala dataset: 0 = tidak pernah, 3 = sering.",
      )
      tue = st.slider(
          "Penggunaan gawai (TUE)",
          min_value=0.0,
          max_value=2.0,
          value=1.0,
          step=0.5,
          help="Skala dataset: 0–2.",
      )
      mtrans = st.selectbox(
          "Transportasi utama",
          [
              "Public_Transportation",
              "Walking",
              "Automobile",
              "Motorbike",
              "Bike",
          ],
          format_func=lambda value: {
              "Public_Transportation": "Transportasi umum",
              "Walking": "Berjalan kaki",
              "Automobile": "Mobil",
              "Motorbike": "Sepeda motor",
              "Bike": "Sepeda",
          }[value],
      )

    st.divider()
    submitted = st.form_submit_button(
        "🔍 Proses Prediksi",
        use_container_width=True,
    )

  if submitted:
    input_data = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "family_history_with_overweight": family_history,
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

    try:
      # Samakan susunan kolom dengan fitur saat model dilatih.
      input_data = input_data[res["preprocessor"].feature_names_in_]
      input_processed = res["preprocessor"].transform(input_data)
      prediction_index = res["rf_model"].predict(input_processed)[0]
      prediction_label = res["label_encoder"].inverse_transform(
          [prediction_index]
      )[0]
      probabilities = res["rf_model"].predict_proba(input_processed)[0]
      predicted_probability = float(np.max(probabilities))
      bmi_value = weight / (height**2)

      st.divider()
      section_heading(
          "Hasil Simulasi",
          "Kategori berikut merupakan hasil prediksi model berdasarkan data"
          " yang dimasukkan.",
      )

      result_col, probability_col = st.columns([0.9, 1.5], gap="large")

      with result_col:
        st.success("Prediksi berhasil diproses")
        st.markdown("**Kategori prediksi**")
        st.markdown(
            "<div style='padding: 1.1rem; border-radius: 14px; background:"
            " linear-gradient(120deg, #e2f4f1, #edf7f8); border: 1px solid"
            " #c9e8e3; color: #075c68; font-size: 1.22rem; font-weight:"
            f" 800;'>{prediction_label}</div>",
            unsafe_allow_html=True,
        )
        st.metric(
            "Probabilitas kelas prediksi",
            f"{predicted_probability * 100:.2f}%",
        )
        st.metric("BMI hasil perhitungan", f"{bmi_value:.2f} kg/m²")
        st.caption(
            "BMI ditampilkan sebagai informasi tambahan dari tinggi dan berat"
            " badan. Nilai BMI bukan kolom fitur tersendiri yang dimasukkan ke"
            " model."
        )

      with probability_col:
        section_heading(
            "Distribusi Probabilitas Setiap Kelas",
            "Persentase menunjukkan keluaran probabilitas model untuk"
            " masing-masing kategori.",
        )
        probability_df = pd.DataFrame({
            "Kategori": res["label_encoder"].classes_,
            "Probabilitas (%)": probabilities * 100,
        }).sort_values("Probabilitas (%)", ascending=True)

        fig_probability, ax_probability = plt.subplots(figsize=(8.0, 4.8))
        probability_colors = [
            "#087f8c" if category == prediction_label else "#a9bdc8"
            for category in probability_df["Kategori"]
        ]
        probability_bars = ax_probability.barh(
            probability_df["Kategori"],
            probability_df["Probabilitas (%)"],
            color=probability_colors,
            height=0.68,
        )
        ax_probability.bar_label(
            probability_bars,
            labels=[
                f"{value:.1f}%" for value in probability_df["Probabilitas (%)"]
            ],
            padding=4,
            fontsize=8,
            color="#405168",
        )
        ax_probability.set_xlabel("Probabilitas (%)", fontsize=9)
        ax_probability.set_xlim(
            0,
            max(100, float(probability_df["Probabilitas (%)"].max()) * 1.18),
        )
        style_axis(ax_probability, "x")
        fig_probability.tight_layout()
        st.pyplot(fig_probability, use_container_width=True)
        plt.close(fig_probability)

        st.caption(
            "Batang berwarna teal menandai kategori dengan probabilitas"
            " tertinggi. Probabilitas model bukan ukuran kepastian diagnosis"
            " medis."
        )

    except Exception as error:
      st.error(
          "Data simulasi tidak dapat diproses. Pastikan seluruh nama fitur pada"
          " formulir sesuai dengan kolom dataset."
      )
      st.exception(error)


# ============================================================================
# 9. FOOTER
# ============================================================================
st.divider()
st.caption(
    "Obesity Insight · Dashboard klasifikasi tingkat obesitas untuk keperluan"
    " pembelajaran dan analisis data mining."
)
