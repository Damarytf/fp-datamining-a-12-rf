from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = "FP-DM-A-12-DATASET.csv"
TARGET_COLUMN = "NObeyesdad"
ACCURACY_TARGET = 0.85
F1_TARGET = 0.85
GAP_LIMIT = 0.05

# Label ramah baca + warna, diurutkan dari berat kurang sampai obesitas III.
CLASS_INFO = {
    "Insufficient_Weight": ("Berat Kurang", "#38bdf8"),
    "Normal_Weight": ("Berat Normal", "#22c55e"),
    "Overweight_Level_I": ("Overweight I", "#facc15"),
    "Overweight_Level_II": ("Overweight II", "#fb923c"),
    "Obesity_Type_I": ("Obesitas I", "#f97360"),
    "Obesity_Type_II": ("Obesitas II", "#e11d48"),
    "Obesity_Type_III": ("Obesitas III", "#9f1239"),
}
PALETTE = ["#0d9488", "#6366f1", "#f59e0b", "#ec4899", "#0ea5e9"]


def label_of(name):
    return CLASS_INFO.get(name, (str(name).replace("_", " "), "#0d9488"))[0]


def color_of(name):
    return CLASS_INFO.get(name, ("", "#0d9488"))[1]


def ordered(classes):
    keys = list(CLASS_INFO)
    return sorted(classes, key=lambda c: keys.index(c) if c in keys else len(keys))


# ============================================================================
# 2. TEMA
# ============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background:
        radial-gradient(900px 420px at 100% 0%, rgba(99,102,241,.10), transparent 60%),
        radial-gradient(700px 420px at 20% 0%, rgba(13,148,136,.10), transparent 60%),
        #f4f7fb;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1400px; padding-top: 2.6rem; padding-bottom: 3rem; }
footer { visibility: hidden; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2a3c 0%, #0f4c5c 55%, #0f766e 100%);
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] li, [data-testid="stSidebar"] [data-testid="stSliderTickBar"] * {
    color: #e6fffa !important;
}
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] { color: #fde68a !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }

.brand { display: flex; align-items: center; gap: .75rem; margin-bottom: .4rem; }
.brand-logo {
    width: 48px; height: 48px; border-radius: 15px; display: grid; place-items: center;
    font-size: 1.5rem; background: linear-gradient(135deg, #5eead4, #818cf8);
    box-shadow: 0 8px 20px rgba(0,0,0,.25);
}
.brand b { display: block; color: #fff; font-size: 1.08rem; font-weight: 800; }
.brand span { color: #99f6e4; font-size: .74rem; }
.side-label {
    color: #5eead4; font-size: .68rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; margin: .6rem 0 .2rem;
}

/* Menu navigasi (radio yang dibuat seperti tombol) */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > * { width: 100% !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .45rem; width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadio"] > div { width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    width: 100%; margin: 0; padding: .7rem .9rem; border-radius: 13px; cursor: pointer;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.10);
    transition: all .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,.16); transform: translateX(3px);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #fff; border-color: #fff; box-shadow: 0 8px 18px rgba(0,0,0,.22);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color: #0f4c5c !important; font-weight: 800;
}

.side-card {
    display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin-top: .3rem;
}
.side-card div {
    padding: .6rem .7rem; border-radius: 12px; background: rgba(255,255,255,.09);
}
.side-card b { display: block; color: #fff; font-size: 1.05rem; }
.side-card span { color: #99f6e4; font-size: .68rem; }

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden; border-radius: 26px; padding: 2.1rem 2.3rem;
    margin-bottom: 1.3rem; color: #fff;
    background: linear-gradient(120deg, #0f766e 0%, #0891b2 45%, #6366f1 100%);
    box-shadow: 0 18px 40px rgba(14,116,144,.28);
}
.hero::after {
    content: ""; position: absolute; width: 330px; height: 330px; right: -80px; top: -150px;
    border-radius: 50%; background: rgba(255,255,255,.10);
    box-shadow: 0 0 0 34px rgba(255,255,255,.06), 0 0 0 72px rgba(255,255,255,.04);
}
.hero small { font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; color: #ccfbf1; }
.hero h1 { color: #fff; font-size: clamp(1.5rem, 2.8vw, 2.3rem); font-weight: 800; margin: .4rem 0; padding: 0; line-height: 1.2; max-width: 880px; }
.stApp .hero p { color: #ecfeff; margin: 0; max-width: 760px; font-size: .93rem; }
.chip {
    display: inline-block; margin: 1rem .4rem 0 0; padding: .32rem .75rem; border-radius: 99px;
    background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
    font-size: .74rem; font-weight: 600;
}

/* ---------- Judul bagian & kartu ---------- */
.section { margin: .7rem 0 .8rem; padding-left: .8rem; border-left: 5px solid #0d9488; }
.section b { display: block; font-size: 1.12rem; font-weight: 800; color: #14213d; }
.section span { font-size: .82rem; color: #64748b; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .9rem; margin-bottom: 1rem; }
.kpi {
    background: #fff; border-radius: 20px; padding: 1.1rem 1.2rem; border-top: 5px solid var(--c);
    box-shadow: 0 8px 22px rgba(20,33,61,.07); transition: transform .15s ease;
}
.kpi:hover { transform: translateY(-4px); }
.kpi i { font-style: normal; font-size: 1.5rem; }
.kpi span { display: block; color: #64748b; font-size: .76rem; font-weight: 700; margin-top: .3rem; }
.kpi b { display: block; color: var(--c); font-size: 1.9rem; font-weight: 800; line-height: 1.25; }
.kpi em { font-style: normal; font-size: .72rem; font-weight: 700; color: #475569; }

/* Kartu grafik, form, tabel */
[data-testid="stPlotlyChart"], [data-testid="stForm"], [data-testid="stDataFrame"],
[data-testid="stExpander"] details {
    background: #fff; border-radius: 18px; border: 1px solid #e5ebf3;
    box-shadow: 0 8px 22px rgba(20,33,61,.05); overflow: hidden;
}
[data-testid="stForm"] { padding: 1.3rem; }

.stFormSubmitButton button, .stDownloadButton button {
    border: 0; border-radius: 12px; min-height: 2.9rem;
    background: linear-gradient(110deg, #0d9488, #6366f1);
    box-shadow: 0 8px 18px rgba(79,70,229,.25);
}
.stFormSubmitButton button p, .stDownloadButton button p { color: #fff !important; font-weight: 800; }

/* Kartu hasil prediksi */
.result {
    border-radius: 24px; padding: 1.6rem; text-align: center; color: #14213d; background: #fff;
    border: 3px solid var(--c); box-shadow: 0 16px 36px rgba(20,33,61,.12);
}
.result span { font-size: .72rem; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase; color: #64748b; }
.result b { display: block; font-size: 2.1rem; font-weight: 800; margin: .3rem 0 .7rem; }
.result .dot { display: inline-block; width: 70px; height: 8px; border-radius: 99px; background: var(--c); }
.result p { margin: .8rem 0 0; font-size: .9rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# 3. FUNGSI DATA DAN PEMODELAN (logika sama seperti versi asli)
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
  st.markdown(
      f'<div class="section"><b>{title}</b><span>{subtitle}</span></div>',
      unsafe_allow_html=True,
  )


def kpi_cards(cards):
  """cards: daftar (ikon, judul, nilai, keterangan, warna)."""
  html = "".join(
      f'<div class="kpi" style="--c:{color}"><i>{icon}</i><span>{title}</span>'
      f"<b>{value}</b><em>{note}</em></div>"
      for icon, title, value, note, color in cards
  )
  st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def show_chart(fig, height=380):
  fig.update_layout(
      height=height,
      margin=dict(l=28, r=32, t=56, b=16),
      paper_bgcolor="#ffffff",
      plot_bgcolor="#ffffff",
      font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155", size=12),
      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
  )
  fig.update_xaxes(gridcolor="#eef2f7", zeroline=False, automargin=True)
  fig.update_yaxes(gridcolor="#eef2f7", zeroline=False, automargin=True)
  st.plotly_chart(
      fig, use_container_width=True, theme=None, config={"displayModeBar": False}
  )


def thousands(value):
  return f"{value:,}".replace(",", ".")


# ============================================================================
# 5. SIDEBAR
# ============================================================================
with st.sidebar:
  st.markdown(
      '<div class="brand"><div class="brand-logo">🩺</div><div>'
      "<b>Obesity Insight</b><span>Data Mining Dashboard</span></div></div>",
      unsafe_allow_html=True,
  )
  st.markdown('<div class="side-label">Menu</div>', unsafe_allow_html=True)
  page = st.radio(
      "Menu",
      ["📊  Ringkasan Data", "🏆  Evaluasi Model", "🔮  Simulasi Prediksi"],
      label_visibility="collapsed",
  )
  st.divider()
  st.markdown('<div class="side-label">Pengaturan Model</div>', unsafe_allow_html=True)
  n_estimators = st.slider(
      "Jumlah pohon (n_estimators)", 50, 300, 100, 50,
      help="Semakin banyak pohon, proses pelatihan dapat menjadi lebih lama.",
  )
  limit_depth = st.toggle("Batasi kedalaman pohon", value=False)
  max_depth = (
      st.slider("Kedalaman maksimum (max_depth)", 3, 25, 10, 1)
      if limit_depth
      else None
  )
  st.divider()
  st.markdown(
      '<div class="side-label">Skema Evaluasi</div><div class="side-card">'
      "<div><b>80%</b><span>Data latih</span></div>"
      "<div><b>20%</b><span>Data uji</span></div>"
      "<div><b>5-Fold</b><span>Stratified CV</span></div>"
      "<div><b>42</b><span>Random state</span></div></div>",
      unsafe_allow_html=True,
  )


# ============================================================================
# 6. HEADER
# ============================================================================
st.markdown(
    '<div class="hero"><small>Data Mining · Machine Learning</small>'
    "<h1>Klasifikasi Tingkat Obesitas Berdasarkan Pola Makan dan Aktivitas Fisik</h1>"
    "<p>Jelajahi dataset, bandingkan algoritma klasifikasi, dan coba simulasi "
    "prediksi secara interaktif.</p>"
    '<span class="chip">🌲 Random Forest</span><span class="chip">🌿 Decision Tree</span>'
    '<span class="chip">🔁 5-Fold CV</span><span class="chip">🔮 Prediksi Interaktif</span></div>',
    unsafe_allow_html=True,
)


# ============================================================================
# 7. LOAD DATA DAN JALANKAN PIPELINE
# ============================================================================
try:
  df_raw = load_data(DATA_FILE)
  res = run_pipeline(df_raw, n_estimators=n_estimators, max_depth=max_depth)
except FileNotFoundError as error:
  st.error(str(error))
  st.stop()
except Exception as error:
  st.error(f"Aplikasi tidak dapat memproses dataset: {error}")
  st.stop()

classes = list(res["label_encoder"].classes_)
order = ordered(classes)
order_labels = [label_of(c) for c in order]


# ============================================================================
# HALAMAN 1 — RINGKASAN DATA
# ============================================================================
if page.endswith("Ringkasan Data"):
  kpi_cards([
      ("🗂️", "Jumlah data awal", thousands(res["total_raw"]), "Sebelum dibersihkan", "#6366f1"),
      ("🧹", "Data duplikat", thousands(res["duplicates_removed"]), "Sudah dihapus", "#f59e0b"),
      ("✅", "Data bersih", thousands(res["total_clean"]), "Dipakai untuk model", "#0d9488"),
      ("🧩", "Fitur input", len(res["num_cols"]) + len(res["cat_cols"]),
       f"{len(res['num_cols'])} numerik · {len(res['cat_cols'])} kategorikal", "#ec4899"),
  ])

  counts = res["df_clean"][TARGET_COLUMN].value_counts().reindex(order)
  left, right = st.columns([1, 1.15], gap="large")

  with left:
    section_heading("Distribusi Kategori Target", "Komposisi setiap tingkat obesitas.")
    fig = go.Figure(go.Pie(
        labels=order_labels, values=counts.values, hole=0.62, sort=False,
        direction="clockwise",
        marker=dict(colors=[color_of(c) for c in order], line=dict(color="#fff", width=3)),
        textinfo="percent",
        hovertemplate="<b>%{label}</b><br>%{value} data (%{percent})<extra></extra>",
    ))
    fig.add_annotation(
        text=f"<b>{thousands(res['total_clean'])}</b><br>data", showarrow=False,
        font=dict(size=20, color="#14213d"),
    )
    show_chart(fig, 420)

  with right:
    section_heading("Komposisi Kebiasaan", "Proporsi kebiasaan pada setiap kategori.")
    if res["cat_cols"]:
      default = "FAVC" if "FAVC" in res["cat_cols"] else res["cat_cols"][0]
      selected = st.selectbox(
          "Pilih fitur kategorikal", res["cat_cols"],
          index=res["cat_cols"].index(default),
      )
      cross = pd.crosstab(
          res["df_clean"][TARGET_COLUMN], res["df_clean"][selected], normalize="index"
      ).reindex(order) * 100
      fig = go.Figure()
      for i, column in enumerate(cross.columns):
        fig.add_bar(
            name=str(column), y=order_labels, x=cross[column], orientation="h",
            marker_color=PALETTE[i % len(PALETTE)],
            hovertemplate="%{y}: %{x:.1f}%<extra>" + str(column) + "</extra>",
        )
      fig.update_layout(barmode="stack")
      fig.update_xaxes(range=[0, 100], ticksuffix="%")
      fig.update_yaxes(autorange="reversed")
      show_chart(fig, 336)

  section_heading("Pratinjau Data Bersih", "Contoh data yang dipakai untuk melatih model.")
  preview_col, download_col = st.columns([3, 1])
  with preview_col:
    rows = st.selectbox("Jumlah baris", [5, 10, 15, 20, 50], index=1,
                        label_visibility="collapsed")
  with download_col:
    st.download_button(
        "⬇️ Unduh data bersih",
        data=res["df_clean"].to_csv(index=False).encode("utf-8"),
        file_name="dataset_obesitas_bersih.csv",
        mime="text/csv",
        use_container_width=True,
    )
  st.dataframe(res["df_clean"].head(rows), use_container_width=True, hide_index=True)


# ============================================================================
# HALAMAN 2 — EVALUASI MODEL
# ============================================================================
elif page.endswith("Evaluasi Model"):
  accuracy_pass = res["rf_test_accuracy"] >= ACCURACY_TARGET
  f1_pass = res["rf_macro_f1"] >= F1_TARGET
  gap_pass = res["rf_gap"] <= GAP_LIMIT

  def card(icon, title, value, passed, target):
    note = f"{'✔ Lolos' if passed else '✘ Belum lolos'} · {target}"
    return (icon, title, value, note, "#059669" if passed else "#e11d48")

  section_heading("Performa Random Forest", "Hasil model utama pada data uji.")
  kpi_cards([
      card("🎯", "Test Accuracy", f"{res['rf_test_accuracy']:.2%}", accuracy_pass,
           f"target ≥ {ACCURACY_TARGET:.0%}"),
      card("⚖️", "Macro F1-Score", f"{res['rf_macro_f1']:.2%}", f1_pass,
           f"target ≥ {F1_TARGET:.0%}"),
      card("📏", "Gap Train–Test", f"{res['rf_gap']:.2%}", gap_pass,
           f"batas ≤ {GAP_LIMIT:.0%}"),
  ])
  if accuracy_pass and f1_pass and gap_pass:
    st.success("Model memenuhi ketiga kriteria evaluasi.", icon="🎉")
  else:
    st.warning("Masih ada kriteria yang belum terpenuhi.", icon="⚠️")

  section_heading("Perbandingan Algoritma", "Garis putus-putus menunjukkan target 85%.")
  comparison = res["df_comparison"]
  fig = go.Figure()
  for metric, color in [("Test Accuracy", "#0d9488"), ("Macro F1", "#6366f1")]:
    fig.add_bar(
        name=metric, x=comparison["Model"], y=comparison[metric], marker_color=color,
        text=[f"{v:.1%}" for v in comparison[metric]], textposition="outside",
        hovertemplate="%{x}: %{y:.4f}<extra>" + metric + "</extra>",
    )
  fig.add_hline(y=ACCURACY_TARGET, line_dash="dash", line_color="#f59e0b")
  fig.update_layout(barmode="group")
  fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
  show_chart(fig, 390)

  number_format = {c: "{:.4f}" for c in comparison.columns if c != "Model"}
  st.dataframe(comparison.style.format(number_format),
               use_container_width=True, hide_index=True)

  section_heading("Stratified 5-Fold Cross-Validation", "Kestabilan model pada data latih.")
  cv = res["df_cv"]
  st.dataframe(
      cv.style.format({c: "{:.4f}" for c in cv.columns if c != "Model"}),
      use_container_width=True, hide_index=True,
  )

  left, right = st.columns(2, gap="large")
  with left:
    section_heading("Confusion Matrix", "Baris = aktual, kolom = prediksi.")
    index = [classes.index(c) for c in order]
    matrix = res["confusion_matrix"][np.ix_(index, index)]
    fig = px.imshow(
        matrix, x=order_labels, y=order_labels, text_auto=True, aspect="auto",
        color_continuous_scale=["#f0fdfa", "#5eead4", "#0d9488", "#134e4a"],
        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
    )
    fig.update_layout(coloraxis_showscale=False)
    show_chart(fig, 470)

  with right:
    section_heading("15 Fitur Paling Berpengaruh", "Kontribusi relatif, bukan sebab-akibat.")
    top = res["feature_importance"].head(15).sort_values()
    names = [n.split("__", 1)[-1] for n in top.index]
    fig = go.Figure(go.Bar(
        x=top.values, y=names, orientation="h",
        marker=dict(color=top.values, colorscale=["#99f6e4", "#0d9488", "#4f46e5"]),
        text=[f"{v:.3f}" for v in top.values], textposition="outside",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, top.values.max() * 1.18])
    show_chart(fig, 470)

  section_heading("Classification Report", "Precision, Recall, F1, dan support per kelas.")
  report = res["report_df"]
  report = report.loc[order + [i for i in report.index if i not in order]]
  report = report.rename(index=label_of)
  # Baris accuracy hanya punya satu nilai, ditampilkan terpisah di kartu atas.
  report = report.drop(index="accuracy", errors="ignore")
  st.dataframe(
      report.style.format("{:.4f}", subset=["precision", "recall", "f1-score"])
      .format("{:.0f}", subset=["support"]),
      use_container_width=True,
  )


# ============================================================================
# HALAMAN 3 — SIMULASI PREDIKSI
# ============================================================================
else:
  section_heading(
      "Coba Prediksi Tingkat Obesitas",
      "Simulasi model machine learning, bukan alat diagnosis medis.",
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
        "Gender": gender, "Age": age, "Height": height, "Weight": weight,
        "family_history_with_overweight": family_history, "FAVC": favc,
        "FCVC": fcvc, "NCP": ncp, "CAEC": caec, "SMOKE": smoke, "CH2O": ch2o,
        "SCC": scc, "FAF": faf, "TUE": tue, "CALC": calc, "MTRANS": mtrans,
    }])

    try:
      # Samakan susunan kolom dengan fitur saat model dilatih.
      input_data = input_data[res["preprocessor"].feature_names_in_]
      processed = res["preprocessor"].transform(input_data)
      prediction_index = res["rf_model"].predict(processed)[0]
      prediction = res["label_encoder"].inverse_transform([prediction_index])[0]
      probabilities = res["rf_model"].predict_proba(processed)[0]
      bmi = weight / (height**2)

      section_heading("Hasil Simulasi", "Prediksi berdasarkan data yang dimasukkan.")
      left, right = st.columns(2, gap="large")

      with left:
        st.markdown(
            f'<div class="result" style="--c:{color_of(prediction)}">'
            f"<span>Kategori prediksi</span><b>{label_of(prediction)}</b>"
            f'<div class="dot"></div><p>Probabilitas model: '
            f"<strong>{np.max(probabilities):.1%}</strong></p></div>",
            unsafe_allow_html=True,
        )

      with right:
        # Rentang warna memakai kategori BMI dewasa versi WHO.
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=bmi,
            number=dict(valueformat=".1f", suffix=" kg/m²", font=dict(size=30)),
                        gauge=dict(
                axis=dict(range=[10, 50]),
                bar=dict(color="#14213d", thickness=0.22),
                steps=[
                    dict(range=[10, 18.5], color="#38bdf8"),
                    dict(range=[18.5, 25], color="#22c55e"),
                    dict(range=[25, 30], color="#facc15"),
                    dict(range=[30, 50], color="#f97360"),
                ],
            ),
        ))
        fig.update_layout(title=dict(
            text="BMI (dihitung dari tinggi & berat)", x=0.5, xanchor="center",
            font=dict(size=13)))
        show_chart(fig, 270)

      section_heading("Probabilitas Setiap Kelas", "Keluaran model untuk semua kategori.")
      values = [probabilities[classes.index(c)] * 100 for c in order]
      fig = go.Figure(go.Bar(
          x=values, y=order_labels, orientation="h",
          marker_color=[color_of(c) for c in order],
          text=[f"{v:.1f}%" for v in values], textposition="outside",
          hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
      ))
      fig.update_xaxes(range=[0, 115], ticksuffix="%")
      fig.update_yaxes(autorange="reversed")
      show_chart(fig, 340)

    except Exception as error:
      st.error("Data simulasi tidak dapat diproses.")
      st.exception(error)


st.divider()
st.caption(
    "Obesity Insight · Dashboard klasifikasi tingkat obesitas untuk keperluan "
    "pembelajaran dan analisis data mining."
)
