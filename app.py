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
# 1. KONFIGURASI APLIKASI & KONSTANTA
# ============================================================================
st.set_page_config(
    page_title="Obesity Insight | Klasifikasi Tingkat Obesitas",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = "FP-DM-A-12-DATASET.csv"
TARGET_COLUMN = "NObeyesdad"

ATTRIBUTE_DESCRIPTIONS = [
    ("Gender", "Kategorikal", "Jenis kelamin responden (Female / Male)."),
    ("Age", "Numerik", "Usia responden dalam tahun."),
    ("Height", "Numerik", "Tinggi badan responden dalam meter."),
    ("Weight", "Numerik", "Berat badan responden dalam kilogram."),
    ("family_history_with_overweight", "Kategorikal", "Riwayat anggota keluarga dengan kelebihan berat badan."),
    ("FAVC", "Kategorikal", "Kebiasaan sering mengonsumsi makanan tinggi kalori."),
    ("FCVC", "Numerik", "Frekuensi konsumsi sayur dalam makanan (skala 1–3)."),
    ("NCP", "Numerik", "Jumlah waktu makan utama per hari (skala 1–4)."),
    ("CAEC", "Kategorikal", "Kebiasaan mengonsumsi camilan di luar jam makan utama."),
    ("SMOKE", "Kategorikal", "Status kebiasaan merokok."),
    ("CH2O", "Numerik", "Konsumsi air putih harian (skala 1–3)."),
    ("SCC", "Kategorikal", "Kebiasaan memantau asupan kalori harian."),
    ("FAF", "Numerik", "Frekuensi aktivitas fisik/olahraga (skala 0–3)."),
    ("TUE", "Numerik", "Durasi penggunaan perangkat elektronik harian (skala 0–2)."),
    ("CALC", "Kategorikal", "Frekuensi konsumsi alkohol."),
    ("MTRANS", "Kategorikal", "Moda transportasi utama yang digunakan sehari-hari."),
    ("NObeyesdad", "Target (7 Kelas)", "Kategori tingkat obesitas (Insufficient_Weight s.d. Obesity_Type_III)."),
]

PREDICTION_STYLES = {
    "Insufficient_Weight": {
        "title": "Berat Badan Kurang",
        "badge": "Underweight",
        "bg": "linear-gradient(135deg, rgba(30, 58, 138, 0.55), rgba(14, 116, 144, 0.45))",
        "border": "#38bdf8",
        "text": "#e0f2fe",
        "badge_bg": "rgba(56, 189, 248, 0.25)",
    },
    "Normal_Weight": {
        "title": "Berat Badan Normal",
        "badge": "Normal",
        "bg": "linear-gradient(135deg, rgba(6, 78, 59, 0.6), rgba(15, 118, 110, 0.45))",
        "border": "#34d399",
        "text": "#d1fae5",
        "badge_bg": "rgba(52, 211, 153, 0.25)",
    },
    "Overweight_Level_I": {
        "title": "Kelebihan Berat Badan (Tingkat I)",
        "badge": "Overweight I",
        "bg": "linear-gradient(135deg, rgba(120, 53, 15, 0.6), rgba(146, 64, 14, 0.45))",
        "border": "#fbbf24",
        "text": "#fef3c7",
        "badge_bg": "rgba(251, 191, 36, 0.25)",
    },
    "Overweight_Level_II": {
        "title": "Kelebihan Berat Badan (Tingkat II)",
        "badge": "Overweight II",
        "bg": "linear-gradient(135deg, rgba(124, 45, 18, 0.62), rgba(154, 52, 18, 0.48))",
        "border": "#fb923c",
        "text": "#ffedd5",
        "badge_bg": "rgba(251, 146, 60, 0.25)",
    },
    "Obesity_Type_I": {
        "title": "Obesitas Tipe I",
        "badge": "Obesity I",
        "bg": "linear-gradient(135deg, rgba(127, 29, 29, 0.65), rgba(153, 27, 27, 0.48))",
        "border": "#f87171",
        "text": "#fee2e2",
        "badge_bg": "rgba(248, 113, 113, 0.25)",
    },
    "Obesity_Type_II": {
        "title": "Obesitas Tipe II",
        "badge": "Obesity II",
        "bg": "linear-gradient(135deg, rgba(136, 19, 55, 0.68), rgba(159, 18, 57, 0.5))",
        "border": "#fb7185",
        "text": "#ffe4e6",
        "badge_bg": "rgba(251, 113, 133, 0.25)",
    },
    "Obesity_Type_III": {
        "title": "Obesitas Tipe III",
        "badge": "Obesity III",
        "bg": "linear-gradient(135deg, rgba(112, 26, 117, 0.68), rgba(131, 24, 67, 0.52))",
        "border": "#e879f9",
        "text": "#fae8ff",
        "badge_bg": "rgba(232, 121, 249, 0.25)",
    },
}

PRESET_PROFILES = {
    "normal": {
        "pred_gender": "Female",
        "pred_age": 22.0,
        "pred_height": 1.65,
        "pred_weight": 58.0,
        "pred_fam": "no",
        "pred_favc": "no",
        "pred_fcvc": 3.0,
        "pred_ncp": 3.0,
        "pred_caec": "no",
        "pred_ch2o": 2.5,
        "pred_calc": "no",
        "pred_smoke": "no",
        "pred_scc": "yes",
        "pred_faf": 2.5,
        "pred_tue": 0.5,
        "pred_mtrans": "Walking",
    },
    "overweight": {
        "pred_gender": "Male",
        "pred_age": 27.0,
        "pred_height": 1.75,
        "pred_weight": 84.0,
        "pred_fam": "yes",
        "pred_favc": "yes",
        "pred_fcvc": 2.0,
        "pred_ncp": 3.0,
        "pred_caec": "Sometimes",
        "pred_ch2o": 2.0,
        "pred_calc": "Sometimes",
        "pred_smoke": "no",
        "pred_scc": "no",
        "pred_faf": 1.0,
        "pred_tue": 1.5,
        "pred_mtrans": "Public_Transportation",
    },
    "obesity": {
        "pred_gender": "Male",
        "pred_age": 32.0,
        "pred_height": 1.72,
        "pred_weight": 112.0,
        "pred_fam": "yes",
        "pred_favc": "yes",
        "pred_fcvc": 1.5,
        "pred_ncp": 3.5,
        "pred_caec": "Frequently",
        "pred_ch2o": 1.5,
        "pred_calc": "Sometimes",
        "pred_smoke": "no",
        "pred_scc": "no",
        "pred_faf": 0.0,
        "pred_tue": 2.0,
        "pred_mtrans": "Automobile",
    },
}


# ============================================================================
# 2. TEMA VISUAL (MIDNIGHT AURORA GLASSMORPHISM)
# ============================================================================
def inject_custom_css():
  st.markdown(
      """
      <style>
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

      :root {
          color-scheme: dark;
          --ink: #f1f5f9;
          --muted: #94a3b8;
          --primary: #38bdf8;
          --primary-strong: #6366f1;
          --accent: #a855f7;
          --primary-soft: rgba(56, 189, 248, 0.14);
          --indigo-soft: rgba(99, 102, 241, 0.18);
          --line: rgba(148, 163, 184, 0.18);
          --surface: rgba(15, 23, 42, 0.72);
          --surface-elevated: rgba(30, 41, 59, 0.65);
      }

      html, body, .stApp, [data-testid="stAppViewContainer"] {
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
          background:
              radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.16), transparent 38%),
              radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.18), transparent 40%),
              radial-gradient(circle at 50% 92%, rgba(16, 185, 129, 0.10), transparent 45%),
              linear-gradient(155deg, #070b14 0%, #0f172a 55%, #13112c 100%) !important;
          background-attachment: fixed !important;
          color: var(--ink) !important;
      }

      [data-testid="stHeader"] {
          background: transparent !important;
          border-bottom: none;
      }
      [data-testid="stHeader"] * {
          color: var(--ink) !important;
      }

      .block-container {
          max-width: 1280px;
          padding-top: 1.5rem;
          padding-bottom: 3.5rem;
      }

      /* Sidebar */
      [data-testid="stSidebar"] {
          background:
              radial-gradient(circle at 20% 6%, rgba(56, 189, 248, 0.14), transparent 36%),
              radial-gradient(circle at 80% 92%, rgba(139, 92, 246, 0.14), transparent 40%),
              linear-gradient(180deg, rgba(9, 14, 28, 0.98) 0%, rgba(15, 23, 42, 0.98) 100%) !important;
          border-right: 1px solid var(--line);
          backdrop-filter: blur(16px);
      }
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] li,
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] strong {
          color: var(--ink) !important;
      }
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
          color: var(--muted) !important;
      }

      [data-testid="stSidebar"] .sidebar-brand {
          position: relative;
          overflow: hidden;
          padding: 1.15rem 1.2rem;
          margin-bottom: 1rem;
          border-radius: 18px;
          background:
              radial-gradient(circle at 90% 15%, rgba(255, 255, 255, 0.22), transparent 45%),
              linear-gradient(135deg, #0284c7 0%, #4f46e5 52%, #7c3aed 100%) !important;
          border: 1px solid rgba(255, 255, 255, 0.22);
          box-shadow: 0 14px 32px rgba(56, 189, 248, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.25);
      }
      .sidebar-brand-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          margin-bottom: 0.7rem;
      }
      .sidebar-brand-badge {
          width: 34px;
          height: 34px;
          border-radius: 10px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 0.85rem;
          font-weight: 800;
          background: rgba(255, 255, 255, 0.18);
          border: 1px solid rgba(255, 255, 255, 0.28);
          color: #ffffff !important;
          backdrop-filter: blur(8px);
      }
      .sidebar-status-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          padding: 0.22rem 0.6rem;
          border-radius: 999px;
          background: rgba(15, 23, 42, 0.38);
          border: 1px solid rgba(255, 255, 255, 0.2);
          font-size: 0.68rem;
          font-weight: 700;
          color: #e0f2fe !important;
      }
      .sidebar-status-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: #34d399;
          box-shadow: 0 0 8px #34d399;
      }
      [data-testid="stSidebar"] .sidebar-brand .sidebar-brand-title {
          font-size: 1.12rem;
          font-weight: 800;
          letter-spacing: -0.3px;
          color: #ffffff !important;
      }
      [data-testid="stSidebar"] .sidebar-brand .sidebar-brand-sub {
          font-size: 0.77rem;
          color: #e0f2fe !important;
          margin-top: 0.15rem;
          font-weight: 500;
      }
      .sidebar-brand-tags {
          display: flex;
          gap: 0.4rem;
          margin-top: 0.75rem;
      }
      .sidebar-brand-tag {
          padding: 0.2rem 0.55rem;
          border-radius: 8px;
          background: rgba(255, 255, 255, 0.14);
          border: 1px solid rgba(255, 255, 255, 0.18);
          font-size: 0.68rem;
          font-weight: 600;
          color: #ffffff !important;
      }

      .sidebar-section-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 0.55rem;
      }
      .sidebar-section-title {
          font-size: 0.88rem;
          font-weight: 700;
          color: #f8fafc !important;
          letter-spacing: -0.1px;
      }
      .sidebar-section-kicker {
          font-size: 0.64rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          padding: 0.16rem 0.5rem;
          border-radius: 999px;
          background: rgba(56, 189, 248, 0.14);
          border: 1px solid rgba(56, 189, 248, 0.28);
          color: #7dd3fc !important;
      }
      .sidebar-section-kicker.violet {
          background: rgba(168, 85, 247, 0.16);
          border-color: rgba(168, 85, 247, 0.32);
          color: #e9d5ff !important;
      }
      .sidebar-section-kicker.emerald {
          background: rgba(16, 185, 129, 0.14);
          border-color: rgba(16, 185, 129, 0.3);
          color: #a7f3d0 !important;
      }

      /* Sidebar Multiselect & Tags */
      [data-testid="stSidebar"] [data-baseweb="select"] > div {
          background: rgba(15, 23, 42, 0.72) !important;
          border: 1px solid rgba(148, 163, 184, 0.22) !important;
          border-radius: 12px !important;
      }
      [data-testid="stSidebar"] [data-baseweb="tag"] {
          background: rgba(56, 189, 248, 0.15) !important;
          border: 1px solid rgba(56, 189, 248, 0.38) !important;
          border-radius: 999px !important;
          padding: 0.15rem 0.55rem !important;
      }
      [data-testid="stSidebar"] [data-baseweb="tag"] span {
          color: #e0f2fe !important;
          font-size: 0.74rem !important;
          font-weight: 600 !important;
      }

      .sidebar-meta-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 0.55rem;
          margin-top: 0.25rem;
      }
      .sidebar-meta-item {
          padding: 0.65rem 0.78rem;
          border-radius: 12px;
          background: rgba(15, 23, 42, 0.68);
          border: 1px solid var(--line);
          border-top: 2px solid #38bdf8;
      }
      .sidebar-meta-item.indigo { border-top-color: #818cf8; }
      .sidebar-meta-item.emerald { border-top-color: #34d399; }
      .sidebar-meta-item.violet { border-top-color: #c084fc; }
      .sidebar-meta-label {
          font-size: 0.68rem;
          color: var(--muted) !important;
          font-weight: 600;
      }
      .sidebar-meta-value {
          font-size: 0.9rem;
          color: #f8fafc !important;
          font-weight: 800;
          margin-top: 0.15rem;
      }

      /* Slider & Tooltip Indicators */
      [data-testid="stSliderTickBarMin"],
      [data-testid="stSliderTickBarMax"],
      [data-testid="stThumbValue"] {
          color: var(--ink) !important;
          opacity: 1 !important;
          font-weight: 600 !important;
          font-size: 0.78rem !important;
      }
      [data-testid="stTooltipHoverTarget"],
      [data-testid="stTooltipHoverTarget"] svg {
          color: var(--muted) !important;
          fill: var(--muted) !important;
          opacity: 1 !important;
      }

      /* Topbar Header */
      .topbar {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: center;
          gap: 1rem;
          padding: 1.25rem 1.55rem;
          margin-bottom: 1.25rem;
          border-radius: 20px;
          background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(30, 27, 75, 0.75) 100%);
          border: 1px solid rgba(148, 163, 184, 0.22);
          backdrop-filter: blur(16px);
          box-shadow: 0 14px 36px rgba(2, 6, 23, 0.45);
      }
      .topbar-left {
          display: flex;
          align-items: center;
          gap: 1rem;
      }
      .topbar-icon {
          width: 48px;
          height: 48px;
          border-radius: 14px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 1.08rem;
          font-weight: 800;
          letter-spacing: -0.5px;
          background: linear-gradient(135deg, #06b6d4 0%, #6366f1 55%, #a855f7 100%);
          color: #ffffff !important;
          box-shadow: 0 8px 20px rgba(99, 102, 241, 0.38);
          flex-shrink: 0;
      }
      .topbar-title {
          margin: 0;
          font-size: 1.38rem;
          font-weight: 800;
          color: #ffffff !important;
          letter-spacing: -0.4px;
      }
      .topbar-sub {
          margin: 0.2rem 0 0;
          font-size: 0.84rem;
          color: var(--muted) !important;
      }
      .topbar-chips {
          display: flex;
          flex-wrap: wrap;
          gap: 0.55rem;
      }
      .topbar-chip {
          padding: 0.42rem 0.9rem;
          border-radius: 999px;
          background: var(--indigo-soft);
          border: 1px solid rgba(129, 140, 248, 0.35);
          color: #c7d2fe !important;
          font-size: 0.76rem;
          font-weight: 700;
      }
      .topbar-chip-sky {
          background: var(--primary-soft);
          border-color: rgba(56, 189, 248, 0.38);
          color: #7dd3fc !important;
      }

      /* Bordered Cards & Metrics */
      [data-testid="stVerticalBlockBorderWrapper"] {
          background: var(--surface) !important;
          border: 1px solid var(--line) !important;
          border-radius: 18px !important;
          backdrop-filter: blur(14px);
          box-shadow: 0 8px 28px rgba(2, 6, 23, 0.35);
      }
      div[data-testid="stMetric"] {
          padding: 1.05rem 1.2rem;
          border: 1px solid var(--line);
          border-top: 3px solid var(--primary);
          border-radius: 16px;
          background: var(--surface) !important;
          backdrop-filter: blur(14px);
          box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
      }
      div[data-testid="stMetricLabel"] p {
          color: var(--muted) !important;
          font-weight: 600 !important;
      }
      div[data-testid="stMetricValue"] {
          color: #ffffff !important;
          font-weight: 800 !important;
      }

      /* Tabs Navigation */
      .stTabs [data-baseweb="tab-list"] {
          gap: 0.45rem;
          padding: 0.42rem;
          border: 1px solid var(--line);
          border-radius: 16px;
          background: rgba(15, 23, 42, 0.78) !important;
          backdrop-filter: blur(12px);
          margin-bottom: 1rem;
      }
      .stTabs [data-baseweb="tab"] {
          height: 44px;
          padding: 0 1.25rem;
          border-radius: 12px;
          background: transparent !important;
          transition: all 0.2s ease;
      }
      .stTabs [data-baseweb="tab"],
      .stTabs [data-baseweb="tab"] p,
      .stTabs [data-baseweb="tab"] span {
          color: var(--muted) !important;
          font-size: 0.87rem !important;
          font-weight: 600 !important;
      }
      .stTabs [aria-selected="true"] {
          background: linear-gradient(120deg, rgba(56, 189, 248, 0.22), rgba(99, 102, 241, 0.28)) !important;
          border: 1px solid rgba(56, 189, 248, 0.32) !important;
          box-shadow: 0 4px 14px rgba(56, 189, 248, 0.14);
      }
      .stTabs [aria-selected="true"],
      .stTabs [aria-selected="true"] p,
      .stTabs [aria-selected="true"] span {
          color: #ffffff !important;
          font-weight: 700 !important;
      }

      /* Section Headings */
      .section-title {
          margin: 0.05rem 0 0.14rem;
          color: #f8fafc !important;
          font-size: 1.05rem;
          font-weight: 700;
          letter-spacing: -0.2px;
      }
      .section-subtitle {
          margin: 0 0 0.9rem;
          color: var(--muted) !important;
          font-size: 0.82rem;
      }

      /* Buttons */
      .stFormSubmitButton > button,
      [data-testid="stDownloadButton"] > button {
          min-height: 2.95rem;
          border: 0;
          border-radius: 12px;
          color: #ffffff !important;
          background: linear-gradient(120deg, #06b6d4 0%, #4f46e5 55%, #7c3aed 100%) !important;
          font-weight: 700;
          font-size: 0.92rem;
          box-shadow: 0 8px 22px rgba(79, 70, 229, 0.35);
          transition: transform 0.15s ease, box-shadow 0.15s ease;
      }
      .stFormSubmitButton > button:hover,
      [data-testid="stDownloadButton"] > button:hover {
          transform: translateY(-1px);
          box-shadow: 0 10px 26px rgba(56, 189, 248, 0.38);
      }
      .stFormSubmitButton > button *,
      [data-testid="stDownloadButton"] > button * {
          color: #ffffff !important;
      }
      .stButton > button {
          min-height: 2.5rem;
          border-radius: 12px;
          border: 1px solid var(--line) !important;
          background: var(--surface-elevated) !important;
          color: var(--ink) !important;
          font-weight: 600;
          font-size: 0.83rem;
          transition: all 0.15s ease;
      }
      .stButton > button:hover {
          border-color: var(--primary) !important;
          background: var(--primary-soft) !important;
          color: #ffffff !important;
      }

      /* Insight / Interpretation Callout */
      .insight-box {
          margin-top: 0.75rem;
          padding: 0.9rem 1.05rem;
          border-radius: 12px;
          background: rgba(30, 41, 59, 0.6);
          border: 1px solid var(--line);
          border-left: 4px solid var(--primary);
          color: #e2e8f0;
          font-size: 0.84rem;
          line-height: 1.65;
      }
      .insight-box strong {
          color: #7dd3fc;
      }
      .insight-box code {
          background: rgba(56, 189, 248, 0.14);
          color: #7dd3fc;
          padding: 0.1rem 0.35rem;
          border-radius: 5px;
      }

      /* Discussion Mini Cards */
      .discuss-card {
          padding: 1.15rem 1.25rem;
          border-radius: 16px;
          background: rgba(30, 41, 59, 0.52);
          border: 1px solid var(--line);
          height: 100%;
      }
      .discuss-title {
          font-size: 0.94rem;
          font-weight: 700;
          color: #7dd3fc;
          margin-bottom: 0.45rem;
      }
      .discuss-text {
          font-size: 0.84rem;
          color: #cbd5e1;
          line-height: 1.65;
      }

      /* Prediction Result Card */
      .pred-card {
          padding: 1.35rem 1.45rem;
          border-radius: 16px;
          margin-bottom: 0.9rem;
          backdrop-filter: blur(10px);
      }
      .pred-badge {
          display: inline-block;
          padding: 0.26rem 0.75rem;
          border-radius: 999px;
          font-size: 0.72rem;
          font-weight: 700;
          margin-bottom: 0.5rem;
      }
      .pred-title {
          font-size: 1.42rem;
          font-weight: 800;
          line-height: 1.25;
          margin: 0.1rem 0;
      }
      .pred-raw {
          font-size: 0.78rem;
          opacity: 0.9;
          font-weight: 600;
      }

      footer { visibility: hidden; }
      </style>
      """,
      unsafe_allow_html=True,
  )


# ============================================================================
# 3. FUNGSI DATA, PREPROCESSING & MODELING (BEBAS DATA LEAKAGE)
# ============================================================================
@st.cache_data(show_spinner=False)
def load_dataset_from_path(file_path_str: str) -> pd.DataFrame:
  """Memuat dataset mentah dari path lokal."""
  data = pd.read_csv(file_path_str)
  if TARGET_COLUMN not in data.columns:
    raise ValueError(
        f"Kolom target '{TARGET_COLUMN}' tidak ditemukan pada dataset."
    )
  if data.empty:
    raise ValueError("Dataset kosong.")
  return data


@st.cache_data(show_spinner=False)
def load_dataset_from_bytes(file_bytes: bytes) -> pd.DataFrame:
  """Memuat dataset mentah dari file yang diunggah pengguna."""
  from io import BytesIO

  data = pd.read_csv(BytesIO(file_bytes))
  if TARGET_COLUMN not in data.columns:
    raise ValueError(
        f"Kolom target '{TARGET_COLUMN}' tidak ditemukan pada dataset."
    )
  if data.empty:
    raise ValueError("Dataset kosong.")
  return data


@st.cache_data(show_spinner=False)
def prepare_clean_splits(df_raw: pd.DataFrame) -> dict:
  """Menghapus duplikat lalu melakukan stratified train-test split (80:20)."""
  total_raw = len(df_raw)
  duplicates_removed = int(df_raw.duplicated().sum())
  df_clean = df_raw.drop_duplicates().reset_index(drop=True)

  X = df_clean.drop(columns=[TARGET_COLUMN])
  y = df_clean[TARGET_COLUMN]

  # Split dilakukan SEBELUM encoding dan scaling untuk mencegah data leakage.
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

  return {
      "total_raw": total_raw,
      "duplicates_removed": duplicates_removed,
      "total_clean": len(df_clean),
      "df_clean": df_clean,
      "X_train": X_train,
      "X_test": X_test,
      "y_train": y_train,
      "y_test": y_test,
      "num_cols": num_cols,
      "cat_cols": cat_cols,
  }


@st.cache_resource(show_spinner="Melatih dan mengevaluasi model...")
def train_and_evaluate_models(
    _splits: dict, n_estimators: int, max_depth: int | None
) -> dict:
  """Melakukan preprocessing fit-on-train serta melatih Dummy, DT, dan RF."""
  X_train = _splits["X_train"]
  X_test = _splits["X_test"]
  y_train = _splits["y_train"]
  y_test = _splits["y_test"]
  num_cols = _splits["num_cols"]
  cat_cols = _splits["cat_cols"]

  transformers = []
  if num_cols:
    transformers.append(("num", StandardScaler(), num_cols))
  if cat_cols:
    transformers.append((
        "cat",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        cat_cols,
    ))

  preprocessor = ColumnTransformer(transformers=transformers)
  X_train_prep = preprocessor.fit_transform(X_train)
  X_test_prep = preprocessor.transform(X_test)
  feature_names = preprocessor.get_feature_names_out()

  label_encoder = LabelEncoder()
  y_train_enc = label_encoder.fit_transform(y_train)
  y_test_enc = label_encoder.transform(y_test)

  models = {
      "Baseline (Dummy)": DummyClassifier(
          strategy="most_frequent", random_state=42
      ),
      "Decision Tree": DecisionTreeClassifier(random_state=42),
      f"Random Forest (n={n_estimators})": RandomForestClassifier(
          n_estimators=n_estimators,
          max_depth=max_depth,
          random_state=42,
          n_jobs=-1,
      ),
  }

  comparison_rows = []
  cv_rows = []
  cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  for model_name, model in models.items():
    model.fit(X_train_prep, y_train_enc)
    train_pred = model.predict(X_train_prep)
    test_pred = model.predict(X_test_prep)

    train_acc = accuracy_score(y_train_enc, train_pred)
    test_acc = accuracy_score(y_test_enc, test_pred)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_test_enc, test_pred, average="macro", zero_division=0
    )

    comparison_rows.append({
        "Model": model_name,
        "Train Accuracy": train_acc,
        "Test Accuracy": test_acc,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1-Score": macro_f1,
        "Gap (Train-Test)": train_acc - test_acc,
    })

    cv_res = cross_validate(
        model,
        X_train_prep,
        y_train_enc,
        cv=cv_splitter,
        scoring=["accuracy", "f1_macro"],
        return_train_score=True,
        n_jobs=-1,
    )
    cv_rows.append({
        "Model": model_name,
        "Mean Train Acc (CV)": cv_res["train_accuracy"].mean(),
        "Mean Val Acc (CV)": cv_res["test_accuracy"].mean(),
        "Std Val Acc (CV)": cv_res["test_accuracy"].std(),
        "Mean Val Macro F1 (CV)": cv_res["test_f1_macro"].mean(),
    })

  rf_model = models[f"Random Forest (n={n_estimators})"]
  rf_test_pred = rf_model.predict(X_test_prep)
  rf_train_acc = accuracy_score(y_train_enc, rf_model.predict(X_train_prep))
  rf_test_acc = accuracy_score(y_test_enc, rf_test_pred)
  rf_macro_f1 = f1_score(
      y_test_enc, rf_test_pred, average="macro", zero_division=0
  )

  report_dict = classification_report(
      y_test_enc,
      rf_test_pred,
      target_names=label_encoder.classes_,
      output_dict=True,
      zero_division=0,
  )
  feature_importance = pd.Series(
      rf_model.feature_importances_,
      index=feature_names,
      name="Importance",
  ).sort_values(ascending=False)

  return {
      "preprocessor": preprocessor,
      "label_encoder": label_encoder,
      "rf_model": rf_model,
      "df_comparison": pd.DataFrame(comparison_rows),
      "df_cv": pd.DataFrame(cv_rows),
      "rf_train_accuracy": rf_train_acc,
      "rf_test_accuracy": rf_test_acc,
      "rf_macro_f1": rf_macro_f1,
      "rf_gap": rf_train_acc - rf_test_acc,
      "report_df": pd.DataFrame(report_dict).T,
      "confusion_matrix": confusion_matrix(y_test_enc, rf_test_pred),
      "feature_importance": feature_importance,
  }


# ============================================================================
# 4. FUNGSI BANTU TAMPILAN & REKOMENDASI
# ============================================================================
def section_heading(title: str, subtitle: str = ""):
  sub_html = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
  st.markdown(
      f'<div class="section-title">{title}</div>{sub_html}',
      unsafe_allow_html=True,
  )


def style_axis(ax, grid_axis: str = "x"):
  ax.set_facecolor("#0f172a")
  ax.set_axisbelow(True)
  ax.grid(axis=grid_axis, color="#1e293b", linewidth=1.0)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color("#334155")
  ax.spines["bottom"].set_color("#334155")
  ax.tick_params(colors="#cbd5e1", labelsize=8.5)
  ax.xaxis.label.set_color("#cbd5e1")
  ax.yaxis.label.set_color("#cbd5e1")


def format_metric_table(dataframe: pd.DataFrame):
  numeric_cols = dataframe.select_dtypes(include=[np.number]).columns
  return dataframe.style.format({col: "{:.4f}" for col in numeric_cols})


def get_bmi_category(bmi: float) -> str:
  if bmi < 18.5:
    return "Underweight"
  if bmi < 25.0:
    return "Normal"
  if bmi < 30.0:
    return "Overweight"
  return "Obesitas"


def generate_lifestyle_recommendations(
    prediction_label: str,
    fcvc: float,
    faf: float,
    ch2o: float,
    favc: str,
    scc: str,
) -> list[str]:
  """Menghasilkan rekomendasi tindak lanjut singkat berbasis fitur gaya hidup."""
  tips = []
  if fcvc < 2.5:
    tips.append(
        "**Tingkatkan konsumsi sayur (`FCVC`)**: Tambahkan porsi sayuran berserat pada setiap makan utama untuk membantu kontrol rasa kenyang."
    )
  if faf < 2.0:
    tips.append(
        "**Perbanyak aktivitas fisik (`FAF`)**: Targetkan minimal 150 menit olahraga intensitas sedang per minggu (seperti jalan cepat atau bersepeda)."
    )
  if ch2o < 2.0:
    tips.append(
        "**Cukupi asupan air putih (`CH2O`)**: Biasakan minum air putih secara teratur dan kurangi minuman tinggi gula."
    )
  if favc == "yes":
    tips.append(
        "**Kurangi makanan tinggi kalori (`FAVC`)**: Batasi makanan cepat saji atau gorengan, serta ganti camilan dengan buah segar."
    )
  if scc == "no" and prediction_label not in ("Insufficient_Weight", "Normal_Weight"):
    tips.append(
        "**Mulai pantau asupan kalori (`SCC`)**: Mencatat porsi makan harian membantu menjaga keseimbangan energi tubuh."
    )
  if not tips:
    tips.append(
        "**Pertahankan pola hidup sehat Anda**: Konsumsi sayur, aktivitas fisik, dan hidrasi sudah berada pada kategori baik."
    )
  return tips


def init_prediction_state():
  for key, value in PRESET_PROFILES["overweight"].items():
    if key not in st.session_state:
      st.session_state[key] = value


def apply_preset(name: str):
  for key, value in PRESET_PROFILES[name].items():
    st.session_state[key] = value


# ============================================================================
# 5. RENDER TIAP BAGIAN APLIKASI
# ============================================================================
def render_sidebar(df_clean: pd.DataFrame) -> tuple[int, int | None, list[str]]:
  with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-top">
                <div class="sidebar-brand-badge">OI</div>
                <div class="sidebar-status-pill">
                    <span class="sidebar-status-dot"></span>
                    <span>Model Active</span>
                </div>
            </div>
            <div class="sidebar-brand-title">Obesity Insight</div>
            <div class="sidebar-brand-sub">Random Forest Classification</div>
            <div class="sidebar-brand-tags">
                <span class="sidebar-brand-tag">17 Atribut</span>
                <span class="sidebar-brand-tag">7 Kelas Target</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
      st.markdown(
          """
          <div class="sidebar-section-head">
              <div class="sidebar-section-title">Parameter Model</div>
              <span class="sidebar-section-kicker">Tuning</span>
          </div>
          """,
          unsafe_allow_html=True,
      )
      n_estimators = st.slider(
          "Jumlah pohon (n_estimators)",
          min_value=50,
          max_value=300,
          value=100,
          step=50,
          help="Default 100 pohon menghasilkan akurasi ~93.78% dan Macro F1 ~0.9363.",
      )
      limit_depth = st.toggle(
          "Batasi kedalaman pohon",
          value=False,
          help="Aktifkan untuk membatasi max_depth tiap pohon.",
      )
      max_depth = (
          st.slider("Kedalaman maksimum (max_depth)", 3, 25, 10, 1)
          if limit_depth
          else None
      )

    with st.container(border=True):
      st.markdown(
          """
          <div class="sidebar-section-head">
              <div class="sidebar-section-title">Filter Kelas EDA</div>
              <span class="sidebar-section-kicker violet">Dataset</span>
          </div>
          """,
          unsafe_allow_html=True,
      )
      all_classes = sorted(df_clean[TARGET_COLUMN].unique().tolist())
      selected_classes = st.multiselect(
          "Filter kategori NObeyesdad",
          options=all_classes,
          default=all_classes,
          help="Filter ini memengaruhi grafik distribusi numerik & gaya hidup di tab EDA.",
      )
      if not selected_classes:
        selected_classes = all_classes

    with st.container(border=True):
      st.markdown(
          """
          <div class="sidebar-section-head">
              <div class="sidebar-section-title">Skema Evaluasi</div>
              <span class="sidebar-section-kicker emerald">Pipeline</span>
          </div>
          <div class="sidebar-meta-grid">
              <div class="sidebar-meta-item">
                  <div class="sidebar-meta-label">Data Latih</div>
                  <div class="sidebar-meta-value">80%</div>
              </div>
              <div class="sidebar-meta-item indigo">
                  <div class="sidebar-meta-label">Data Uji</div>
                  <div class="sidebar-meta-value">20%</div>
              </div>
              <div class="sidebar-meta-item emerald">
                  <div class="sidebar-meta-label">Validasi</div>
                  <div class="sidebar-meta-value">5-Fold CV</div>
              </div>
              <div class="sidebar-meta-item violet">
                  <div class="sidebar-meta-label">Random State</div>
                  <div class="sidebar-meta-value">42</div>
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )
    return n_estimators, max_depth, selected_classes


def render_tab_overview(df_raw: pd.DataFrame, splits: dict, model_res: dict):
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Total Observasi Awal", f"{splits['total_raw']:,}".replace(",", "."))
  m2.metric("Jumlah Fitur", "17 Atribut", "16 prediktor + 1 target")
  m3.metric("Kelas Target", f"{df_raw[TARGET_COLUMN].nunique()} Kategori", "NObeyesdad")
  m4.metric(
      "Akurasi Model Terbaik",
      f"{model_res['rf_test_accuracy']*100:.2f}%",
      f"Macro F1: {model_res['rf_macro_f1']:.4f}",
  )

  st.markdown(
      f'<div class="insight-box">'
      f'<strong>Ringkasan Pembersihan Data:</strong> Dari <strong>{splits["total_raw"]:,}</strong> baris mentah, '
      f'ditemukan <strong>{splits["duplicates_removed"]}</strong> baris duplikat yang telah dihapus sehingga tersisa '
      f'<strong>{splits["total_clean"]:,}</strong> data bersih. Pembagian data latih (80% = {len(splits["X_train"]):,}) '
      f'dan uji (20% = {len(splits["X_test"]):,}) dilakukan sebelum encoding &amp; scaling agar bebas <em>data leakage</em>.'
      f'</div><div style="height: 0.8rem"></div>',
      unsafe_allow_html=True,
  )

  col_prev, col_attr = st.columns([1.15, 1], gap="medium")
  with col_prev:
    with st.container(border=True):
      section_heading("Preview Dataset Mentah", "10 baris pertama dari dataset UCI Obesity.")
      st.dataframe(df_raw.head(10), width="stretch", hide_index=True)

      st.markdown("**Tipe Data Atribut**")
      dtype_df = pd.DataFrame({
          "Atribut": df_raw.columns,
          "Tipe Data": df_raw.dtypes.astype(str).values,
          "Missing Value": df_raw.isna().sum().values,
      })
      st.dataframe(dtype_df, width="stretch", hide_index=True, height=230)

  with col_attr:
    with st.container(border=True):
      section_heading("Deskripsi 17 Atribut Dataset", "Penjelasan singkat fitur prediktor dan target.")
      attr_df = pd.DataFrame(
          ATTRIBUTE_DESCRIPTIONS, columns=["Atribut", "Tipe", "Keterangan"]
      )
      st.dataframe(attr_df, width="stretch", hide_index=True, height=520)

  with st.container(border=True):
    section_heading("Ringkasan Statistik Deskriptif (Fitur Numerik)", "Mean, standar deviasi, kuartil, serta rentang nilai.")
    st.dataframe(
        format_metric_table(df_raw.describe().T),
        width="stretch",
    )


def render_tab_eda(df_clean: pd.DataFrame, selected_classes: list[str]):
  df_filtered = df_clean[df_clean[TARGET_COLUMN].isin(selected_classes)]

  col_dist, col_num = st.columns(2, gap="medium")

  with col_dist:
    with st.container(border=True):
      section_heading(
          "1. Distribusi Kelas Target (NObeyesdad)",
          "Proporsi jumlah observasi pada setiap kategori tingkat obesitas.",
      )
      counts = df_filtered[TARGET_COLUMN].value_counts().sort_values()
      fig, ax = plt.subplots(figsize=(7.0, 4.4))
      fig.patch.set_facecolor("#0f172a")
      bars = ax.barh(
          counts.index.astype(str),
          counts.values,
          color=sns.color_palette("mako", n_colors=len(counts)),
          height=0.65,
      )
      ax.bar_label(bars, padding=4, fontsize=8.5, color="#f1f5f9", fontweight="bold")
      ax.set_xlabel("Jumlah Observasi", fontsize=9)
      ax.set_xlim(0, counts.max() * 1.18)
      style_axis(ax, "x")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

      st.markdown(
          '<div class="insight-box"><strong>Interpretasi:</strong> Ketujuh kelas target terdistribusi relatif seimbang '
          '(267–351 observasi per kelas), sehingga model dapat belajar tiap kategori tanpa bias mayoritas.</div>',
          unsafe_allow_html=True,
      )

  with col_num:
    with st.container(border=True):
      section_heading(
          "2. Perbandingan Fitur Numerik per Kategori Obesitas",
          "Pilih fitur numerik utama (`Weight`, `Height`, `Age`, `FCVC`).",
      )
      num_feature = st.selectbox(
          "Pilih fitur numerik",
          options=["Weight", "Height", "Age", "FCVC"],
          index=0,
          label_visibility="collapsed",
      )
      fig, ax = plt.subplots(figsize=(7.0, 3.85))
      fig.patch.set_facecolor("#0f172a")
      order_cls = sorted(df_filtered[TARGET_COLUMN].unique())
      sns.boxplot(
          data=df_filtered,
          x=num_feature,
          y=TARGET_COLUMN,
          order=order_cls,
          palette="mako",
          width=0.6,
          fliersize=2,
          linecolor="#cbd5e1",
          ax=ax,
      )
      ax.set_xlabel(num_feature, fontsize=9)
      ax.set_ylabel("")
      style_axis(ax, "x")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

      interpretations_num = {
          "Weight": "Berat badan meningkat konsisten dari Insufficient_Weight hingga Obesity_Type_III, menjadi pembeda paling kuat antar kelas.",
          "Height": "Tinggi badan berinteraksi dengan berat badan membentuk rasio BMI; sebarannya relatif merata di tiap kategori.",
          "Age": "Kelompok Obesity_Type_I dan II cenderung memiliki median usia lebih tinggi dibanding Normal_Weight.",
          "FCVC": "Frekuensi konsumsi sayur bervariasi antar kelas dan membantu membedakan pola makan tiap tingkat obesitas.",
      }
      st.markdown(
          f'<div class="insight-box"><strong>Interpretasi ({num_feature}):</strong> {interpretations_num[num_feature]}</div>',
          unsafe_allow_html=True,
      )

  col_life, col_corr = st.columns(2, gap="medium")

  with col_life:
    with st.container(border=True):
      section_heading(
          "3. Pengaruh Kebiasaan Gaya Hidup",
          "Pilih faktor gaya hidup untuk melihat hubungannya dengan tingkat obesitas.",
      )
      life_feature = st.selectbox(
          "Pilih fitur gaya hidup",
          options=["FAVC", "family_history_with_overweight", "FAF", "CH2O"],
          index=0,
          label_visibility="collapsed",
      )
      fig, ax = plt.subplots(figsize=(7.0, 3.95))
      fig.patch.set_facecolor("#0f172a")
      if life_feature in ("FAVC", "family_history_with_overweight"):
        ct = (
            pd.crosstab(
                df_filtered[TARGET_COLUMN],
                df_filtered[life_feature],
                normalize="index",
            )
            * 100
        )
        ct.plot(kind="barh", stacked=True, color=["#6366f1", "#38bdf8"], width=0.68, ax=ax)
        ax.set_xlabel("Proporsi (%)", fontsize=9)
        ax.set_ylabel("")
        ax.set_xlim(0, 100)
        leg = ax.legend(title=life_feature, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8, labelcolor="#e2e8f0")
        if leg.get_title() is not None:
          leg.get_title().set_color("#cbd5e1")
      else:
        sns.barplot(
            data=df_filtered,
            x=life_feature,
            y=TARGET_COLUMN,
            order=sorted(df_filtered[TARGET_COLUMN].unique()),
            palette="mako",
            errorbar=None,
            ax=ax,
        )
        ax.set_xlabel(f"Rata-rata {life_feature}", fontsize=9)
        ax.set_ylabel("")
      style_axis(ax, "x")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

      interpretations_life = {
          "FAVC": "Kebiasaan makanan tinggi kalori (FAVC = yes) mendominasi kategori Overweight dan Obesity.",
          "family_history_with_overweight": "Riwayat keluarga overweight sangat kuat berasosiasi dengan kategori obesitas (proporsi >90% pada Obesity I–III).",
          "FAF": "Frekuensi aktivitas fisik (FAF) rata-rata lebih rendah pada kelompok Obesity_Type_III dibanding Normal_Weight.",
          "CH2O": "Asupan air putih (CH2O) bervariasi antar kategori dan kerap menyertai gaya hidup aktif pada berat badan normal.",
      }
      st.markdown(
          f'<div class="insight-box"><strong>Interpretasi ({life_feature}):</strong> {interpretations_life[life_feature]}</div>',
          unsafe_allow_html=True,
      )

  with col_corr:
    with st.container(border=True):
      section_heading(
          "4. Heatmap Korelasi Variabel Numerik",
          "Korelasi Pearson antar atribut numerik pada data terfilter.",
      )
      num_df = df_filtered.select_dtypes(include=[np.number])
      corr_matrix = num_df.corr()
      fig, ax = plt.subplots(figsize=(7.0, 4.4))
      fig.patch.set_facecolor("#0f172a")
      ax.set_facecolor("#0f172a")
      hm = sns.heatmap(
          corr_matrix,
          annot=True,
          fmt=".2f",
          cmap="mako",
          linewidths=0.6,
          linecolor="#0f172a",
          cbar_kws={"shrink": 0.8},
          ax=ax,
      )
      hm.collections[0].colorbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
      ax.tick_params(axis="x", labelrotation=30, labelsize=8, colors="#cbd5e1")
      ax.tick_params(axis="y", labelrotation=0, labelsize=8, colors="#cbd5e1")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

      st.markdown(
          '<div class="insight-box"><strong>Interpretasi:</strong> <code>Weight</code> dan <code>Height</code> berkorelasi positif '
          '(individu lebih tinggi cenderung memiliki berat absolut lebih besar), sedangkan korelasi antar fitur gaya hidup rendah '
          'sehingga tiap fitur memberi sinyal unik bagi model.</div>',
          unsafe_allow_html=True,
      )


def render_tab_evaluation(model_res: dict):
  m1, m2, m3 = st.columns(3)
  m1.metric("Test Accuracy (Random Forest)", f"{model_res['rf_test_accuracy']*100:.2f}%", "Target ≥ 85%")
  m2.metric("Macro F1-Score", f"{model_res['rf_macro_f1']:.4f}", "Target ≥ 0.85")
  m3.metric("Gap Train–Test", f"{model_res['rf_gap']*100:.2f}%", "Generalisasi Model")

  col_tbl, col_bar = st.columns([1.15, 1], gap="medium")
  with col_tbl:
    with st.container(border=True):
      section_heading("Perbandingan Performa 3 Pendekatan", "Evaluasi pada data uji (20%) tanpa data leakage.")
      st.dataframe(format_metric_table(model_res["df_comparison"]), width="stretch", hide_index=True)
      section_heading("Validasi Silang (Stratified 5-Fold CV)", "Rata-rata performa pada 5 lipatan data latih.")
      st.dataframe(format_metric_table(model_res["df_cv"]), width="stretch", hide_index=True)

  with col_bar:
    with st.container(border=True):
      section_heading("Grafik Perbandingan Model", "Test Accuracy vs Macro F1-Score.")
      plot_df = model_res["df_comparison"].set_index("Model")[["Test Accuracy", "Macro F1-Score"]]
      fig, ax = plt.subplots(figsize=(6.8, 4.4))
      fig.patch.set_facecolor("#0f172a")
      plot_df.plot(kind="bar", ax=ax, color=["#6366f1", "#38bdf8"], width=0.6)
      ax.axhline(0.85, color="#fbbf24", linestyle="--", linewidth=1.4, label="Target (0.85)")
      ax.set_ylim(0, 1.12)
      ax.set_ylabel("Skor", fontsize=9)
      ax.set_xlabel("")
      ax.tick_params(axis="x", rotation=10)
      ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor="#e2e8f0")
      style_axis(ax, "y")
      for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=3, fontsize=7.5, color="#f1f5f9")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

  col_cm, col_fi = st.columns(2, gap="medium")
  with col_cm:
    with st.container(border=True):
      section_heading("Confusion Matrix (Random Forest)", "Baris: label aktual · Kolom: hasil prediksi.")
      fig, ax = plt.subplots(figsize=(7.0, 5.0))
      fig.patch.set_facecolor("#0f172a")
      ax.set_facecolor("#0f172a")
      hm = sns.heatmap(
          model_res["confusion_matrix"],
          annot=True,
          fmt="d",
          cmap="mako",
          linewidths=0.6,
          linecolor="#0f172a",
          xticklabels=model_res["label_encoder"].classes_,
          yticklabels=model_res["label_encoder"].classes_,
          cbar_kws={"shrink": 0.78},
          ax=ax,
      )
      hm.collections[0].colorbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
      ax.set_xlabel("Prediksi", fontsize=9, color="#cbd5e1")
      ax.set_ylabel("Aktual", fontsize=9, color="#cbd5e1")
      ax.tick_params(axis="x", labelrotation=35, labelsize=7.2, colors="#cbd5e1")
      ax.tick_params(axis="y", labelrotation=0, labelsize=7.2, colors="#cbd5e1")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

  with col_fi:
    with st.container(border=True):
      section_heading("Feature Importance (Top 12)", "Kontribusi relatif fitur dalam model Random Forest.")
      top_fi = model_res["feature_importance"].head(12).sort_values()
      fig, ax = plt.subplots(figsize=(7.0, 5.0))
      fig.patch.set_facecolor("#0f172a")
      bars = ax.barh(
          top_fi.index.astype(str),
          top_fi.values,
          color=sns.color_palette("mako", n_colors=len(top_fi)),
          height=0.65,
      )
      ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8, color="#f1f5f9")
      ax.set_xlabel("Feature Importance", fontsize=9)
      ax.set_xlim(0, max(top_fi.values) * 1.2)
      style_axis(ax, "x")
      fig.tight_layout()
      st.pyplot(fig, width="stretch")
      plt.close(fig)

  with st.container(border=True):
    section_heading("Classification Report per Kelas (Random Forest)", "Precision, Recall, F1-Score, dan Support.")
    st.dataframe(format_metric_table(model_res["report_df"]), width="stretch")

  with st.container(border=True):
    section_heading("Pembahasan & Implikasi Studi Kasus", "Ringkasan analisis model dan relevansinya untuk deteksi dini.")
    d1, d2, d3 = st.columns(3, gap="medium")
    with d1:
      st.markdown(
          """
          <div class="discuss-card">
              <div class="discuss-title">1. Keunggulan Random Forest</div>
              <div class="discuss-text">
                  Menggabungkan banyak pohon keputusan teracak (<em>bagging</em> + <em>feature subsampling</em>) sehingga menekan overfitting Decision Tree tunggal dan menghasilkan akurasi ~93.78% serta Macro F1 ~0.9363.
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )
    with d2:
      st.markdown(
          """
          <div class="discuss-card">
              <div class="discuss-title">2. Antropometri vs Gaya Hidup</div>
              <div class="discuss-text">
                  <strong>Weight</strong> &amp; <strong>Height</strong> mendominasi karena berkaitan langsung dengan BMI, sedangkan <strong>Age</strong>, <strong>FCVC</strong>, dan <strong>FAF</strong> krusial membedakan kasus batas antar tingkat obesitas.
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )
    with d3:
      st.markdown(
          """
          <div class="discuss-card">
              <div class="discuss-title">3. Relevansi Deteksi Dini</div>
              <div class="discuss-text">
                  Cocok sebagai alat skrining awal risiko obesitas pada layanan kesehatan atau aplikasi kebugaran untuk mendorong intervensi pola makan dan aktivitas fisik lebih dini.
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )


def render_tab_prediction(model_res: dict):
  init_prediction_state()

  preset_info, p1, p2, p3 = st.columns([1.4, 1, 1, 1], vertical_alignment="center")
  with preset_info:
    st.markdown("**Isi cepat profil contoh:**")
  with p1:
    st.button("Profil: Berat Normal", width="stretch", on_click=apply_preset, args=("normal",))
  with p2:
    st.button("Profil: Overweight", width="stretch", on_click=apply_preset, args=("overweight",))
  with p3:
    st.button("Profil: Obesitas", width="stretch", on_click=apply_preset, args=("obesity",))

  with st.form("form_prediksi", clear_on_submit=False):
    physical_col, food_col, activity_col = st.columns(3, gap="medium")

    with physical_col:
      with st.container(border=True):
        st.markdown("#### Profil Fisik & Keluarga")
        gender = st.selectbox("Jenis kelamin", ["Female", "Male"], key="pred_gender")
        age = st.number_input("Usia (tahun)", min_value=14.0, max_value=80.0, step=1.0, key="pred_age")
        height = st.number_input("Tinggi badan (meter)", min_value=1.30, max_value=2.20, step=0.01, format="%.2f", key="pred_height")
        weight = st.number_input("Berat badan (kg)", min_value=30.0, max_value=200.0, step=0.5, key="pred_weight")
        family_history = st.selectbox(
            "Riwayat keluarga overweight",
            ["yes", "no"],
            format_func=lambda v: "Ya" if v == "yes" else "Tidak",
            key="pred_fam",
        )

    with food_col:
      with st.container(border=True):
        st.markdown("#### Pola Makan")
        favc = st.selectbox(
            "Sering konsumsi makanan tinggi kalori?",
            ["yes", "no"],
            format_func=lambda v: "Ya" if v == "yes" else "Tidak",
            key="pred_favc",
        )
        fcvc = st.slider("Frekuensi konsumsi sayur (1–3)", min_value=1.0, max_value=3.0, step=0.5, key="pred_fcvc")
        ncp = st.slider("Jumlah makan utama per hari", min_value=1.0, max_value=4.0, step=0.5, key="pred_ncp")
        caec = st.selectbox(
            "Kebiasaan ngemil",
            ["Sometimes", "Frequently", "Always", "no"],
            format_func=lambda v: {"Sometimes": "Kadang-kadang", "Frequently": "Sering", "Always": "Selalu", "no": "Tidak pernah"}[v],
            key="pred_caec",
        )
        ch2o = st.slider("Konsumsi air putih (1–3)", min_value=1.0, max_value=3.0, step=0.5, key="pred_ch2o")
        calc = st.selectbox(
            "Konsumsi alkohol",
            ["no", "Sometimes", "Frequently", "Always"],
            format_func=lambda v: {"no": "Tidak pernah", "Sometimes": "Kadang-kadang", "Frequently": "Sering", "Always": "Selalu"}[v],
            key="pred_calc",
        )

    with activity_col:
      with st.container(border=True):
        st.markdown("#### Aktivitas & Gaya Hidup")
        smoke = st.selectbox("Merokok", ["no", "yes"], format_func=lambda v: "Tidak" if v == "no" else "Ya", key="pred_smoke")
        scc = st.selectbox("Memantau asupan kalori", ["no", "yes"], format_func=lambda v: "Tidak" if v == "no" else "Ya", key="pred_scc")
        faf = st.slider("Frekuensi aktivitas fisik (0–3)", min_value=0.0, max_value=3.0, step=0.5, key="pred_faf")
        tue = st.slider("Penggunaan gawai (0–2)", min_value=0.0, max_value=2.0, step=0.5, key="pred_tue")
        mtrans = st.selectbox(
            "Transportasi utama",
            ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"],
            format_func=lambda v: {
                "Public_Transportation": "Transportasi umum",
                "Walking": "Berjalan kaki",
                "Automobile": "Mobil",
                "Motorbike": "Sepeda motor",
                "Bike": "Sepeda",
            }[v],
            key="pred_mtrans",
        )

    submitted = st.form_submit_button("Prediksi Tingkat Obesitas", width="stretch")

  if submitted:
    input_df = pd.DataFrame([{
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
    input_df = input_df[model_res["preprocessor"].feature_names_in_]
    input_proc = model_res["preprocessor"].transform(input_df)
    pred_idx = model_res["rf_model"].predict(input_proc)[0]
    pred_label = model_res["label_encoder"].inverse_transform([pred_idx])[0]
    probs = model_res["rf_model"].predict_proba(input_proc)[0]
    confidence = float(np.max(probs))
    bmi_val = weight / (height**2)
    style = PREDICTION_STYLES[pred_label]

    res_col, prob_col = st.columns([0.95, 1.45], gap="medium")
    with res_col:
      with st.container(border=True):
        st.markdown(
            f"""
            <div class="pred-card" style="background: {style['bg']}; border: 1px solid {style['border']}; color: {style['text']};">
                <div class="pred-badge" style="background: {style['badge_bg']}; color: {style['text']};">{style['badge']}</div>
                <div class="pred-title" style="color: {style['text']};">{style['title']}</div>
                <div class="pred-raw" style="color: {style['text']};">Kelas NObeyesdad: {pred_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f"**Keyakinan Model**: `{confidence * 100:.1f}%`")
        st.progress(min(max(confidence, 0.0), 1.0))
        st.metric("Estimasi BMI", f"{bmi_val:.2f} kg/m²", f"Kategori WHO: {get_bmi_category(bmi_val)}")

        st.markdown("**Rekomendasi Tindak Lanjut**")
        for tip in generate_lifestyle_recommendations(pred_label, fcvc, faf, ch2o, favc, scc):
          st.markdown(f"- {tip}")

    with prob_col:
      with st.container(border=True):
        section_heading("Distribusi Probabilitas 7 Kelas", "Persentase keyakinan model Random Forest pada setiap kategori.")
        prob_df = pd.DataFrame({
            "Kategori": model_res["label_encoder"].classes_,
            "Probabilitas (%)": probs * 100,
        }).sort_values("Probabilitas (%)", ascending=True)

        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        fig.patch.set_facecolor("#0f172a")
        colors = ["#38bdf8" if c == pred_label else "#334155" for c in prob_df["Kategori"]]
        bars = ax.barh(prob_df["Kategori"], prob_df["Probabilitas (%)"], color=colors, height=0.65)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in prob_df["Probabilitas (%)"]], padding=5, fontsize=8, color="#f1f5f9", fontweight="bold")
        ax.set_xlabel("Probabilitas (%)", fontsize=9)
        ax.set_xlim(0, max(100, float(prob_df["Probabilitas (%)"].max()) * 1.18))
        style_axis(ax, "x")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption("Simulasi ini bersifat edukatif berbasis model machine learning, bukan diagnosis medis.")


# ============================================================================
# 6. ENTRYPOINT UTAMA
# ============================================================================
def main():
  inject_custom_css()

  local_csv = APP_DIR / DATA_FILE
  df_raw = None

  if local_csv.exists():
    df_raw = load_dataset_from_path(str(local_csv))
  else:
    st.warning(f"File lokal `{DATA_FILE}` tidak ditemukan di direktori proyek. Silakan unggah dataset CSV UCI Obesity di bawah ini.")
    uploaded = st.file_uploader("Unggah Dataset CSV (UCI Obesity)", type=["csv"])
    if uploaded is not None:
      df_raw = load_dataset_from_bytes(uploaded.getvalue())

  if df_raw is None:
    st.stop()

  splits = prepare_clean_splits(df_raw)
  n_estimators, max_depth, selected_classes = render_sidebar(splits["df_clean"])
  model_res = train_and_evaluate_models(splits, n_estimators=n_estimators, max_depth=max_depth)

  st.markdown(
      f"""
      <div class="topbar">
          <div class="topbar-left">
              <div class="topbar-icon">OI</div>
              <div>
                  <div class="topbar-title">Klasifikasi Tingkat Obesitas</div>
                  <div class="topbar-sub">Final Project Data Mining · UCI Obesity Dataset (2.111 Observasi, 17 Atribut)</div>
              </div>
          </div>
          <div class="topbar-chips">
              <span class="topbar-chip">{splits['total_clean']:,} Data Bersih</span>
              <span class="topbar-chip topbar-chip-sky">Akurasi {model_res['rf_test_accuracy']*100:.2f}%</span>
              <span class="topbar-chip">Macro F1 {model_res['rf_macro_f1']:.4f}</span>
          </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  tab_overview, tab_eda, tab_eval, tab_pred = st.tabs([
      "Ringkasan & Dataset",
      "Exploratory Data Analysis",
      "Evaluasi & Interpretasi",
      "Simulasi Prediksi",
  ])

  with tab_overview:
    render_tab_overview(df_raw, splits, model_res)
  with tab_eda:
    render_tab_eda(splits["df_clean"], selected_classes)
  with tab_eval:
    render_tab_evaluation(model_res)
  with tab_pred:
    render_tab_prediction(model_res)


if __name__ == "__main__":
  main()
