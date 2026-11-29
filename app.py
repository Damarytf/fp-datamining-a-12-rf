from pathlib import Path

src = Path("/mnt/data/Teks yang ditempel (1).txt")
code = src.read_text(encoding="utf-8")

# Add a polished visual theme immediately after the page configuration.
anchor = '''st.set_page_config(
    page_title="Klasifikasi Tingkat Obesitas - Random Forest",
    page_icon="📊",
    layout="wide",
)
'''
theme = anchor + '''

# ========================= TEMA & STYLE =========================
st.markdown("""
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
""", unsafe_allow_html=True)
'''
if anchor not in code:
    raise ValueError("Bagian set_page_config tidak ditemukan.")
code = code.replace(anchor, theme, 1)

old_header = '''# Header utama
st.title("Klasifikasi Tingkat Obesitas Menggunakan Algoritma Random Forest")
st.caption(
    "Dataset: Estimation of Obesity Levels Based on Eating Habits and Physical"
    " Condition (UCI Repository)"
)
'''
new_header = '''# Header utama
st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine Learning Dashboard · Random Forest</div>
  <h1>Obesity Level Classification</h1>
  <p>Dashboard eksplorasi data, evaluasi model, dan simulasi prediksi tingkat obesitas.</p>
</div>
""", unsafe_allow_html=True)
st.caption(
    "Dataset: Estimation of Obesity Levels Based on Eating Habits and Physical "
    "Condition · UCI Repository"
)
'''
if old_header not in code:
    raise ValueError("Bagian header utama tidak ditemukan.")
code = code.replace(old_header, new_header, 1)

# Improve the tab labels while preserving the original analysis sections.
code = code.replace(
    '["1. EDA & Data Understanding", "2. Modeling & Evaluasi", "3. Simulasi Prediksi"]',
    '["📊 Eksplorasi Data", "🎯 Evaluasi Model", "🧪 Simulasi Prediksi"]',
    1
)

# Add concise section descriptions to make each tab easier to scan.
code = code.replace(
    'with tab1:\n  c1, c2, c3, c4 = st.columns(4)',
    '''with tab1:
  st.markdown('<div class="section-heading">Ringkasan Dataset</div><div class="section-subtitle">Kenali kondisi data sebelum digunakan dalam proses pemodelan.</div>', unsafe_allow_html=True)
  c1, c2, c3, c4 = st.columns(4)''',
    1
)
code = code.replace(
    'with tab2:\n  depth_label',
    '''with tab2:
  st.markdown('<div class="section-heading">Performa dan Validasi Model</div><div class="section-subtitle">Evaluasi kemampuan Random Forest dalam mengklasifikasikan kategori tingkat obesitas.</div>', unsafe_allow_html=True)
  depth_label''',
    1
)
code = code.replace(
    'with tab3:\n  st.subheader("Simulasi Prediksi Tingkat Obesitas")',
    '''with tab3:
  st.markdown('<div class="section-heading">Coba Prediksi Tingkat Obesitas</div><div class="section-subtitle">Masukkan karakteristik dan kebiasaan untuk melihat hasil prediksi model. Hasil ini hanya simulasi model, bukan diagnosis medis.</div>', unsafe_allow_html=True)''',
    1
)

# Make the prediction result clearer and add a short disclaimer.
code = code.replace(
    '''    st.success(
        f"Hasil Prediksi Model: **{pred_label}** | Indeks Massa Tubuh (BMI)"
        f" simulasi: **{bmi_simulasi:.2f} kg/m²**"
    )''',
    '''    st.success(
        f"Prediksi kategori: **{pred_label}**  ·  BMI simulasi: **{bmi_simulasi:.2f} kg/m²**"
    )
    st.caption("Catatan: hasil klasifikasi merupakan keluaran model machine learning berdasarkan dataset, bukan pengganti pemeriksaan atau diagnosis tenaga kesehatan.")''',
    1
)

out = Path("/mnt/data/obesity_dashboard_streamlit.py")
out.write_text(code, encoding="utf-8")
print(f"Berhasil membuat: {out.name}")
print(f"Ukuran file: {out.stat().st_size:,} bytes")
