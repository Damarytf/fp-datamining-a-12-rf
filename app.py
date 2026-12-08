from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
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
# 2. TEMA DAN KOMPONEN VISUAL
# ============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172033;
        --muted: #65728a;
        --teal: #087f8c;
        --teal-dark: #075c68;
        --line: #e4eaf1;
        --surface: #ffffff;
        --canvas: #f5f8fb;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--ink);
    }

    [data-testid="stAppViewContainer"] {
        background: var(--canvas);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 248, 251, 0.88);
    }

    .block-container {
        max-width: 1460px;
        padding-top: 1.7rem;
        padding-bottom: 3.2rem;
    }

    [data-testid="stSidebar"] {
        background: #eef3f7;
        border-right: 1px solid #e1e8ef;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 22px;
        color: #ffffff;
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
        color: #a9f0e8;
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
        color: #d8e8ee;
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
        color: #e4fffb;
        background: rgba(255,255,255,0.09
