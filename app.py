"""
╔══════════════════════════════════════════════════════════════╗
║          Symptomatica                        ║
║   Demonstrating all 7 AI/ML Modules via Medical Diagnosis    ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Symptomatica",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS Theme — "Clinical Nightshift" (dark navy + teal/purple gradient accents) ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── App background ─────────────────────────────────────── */
.stApp { background: #0a0e1a; }
.main { background: #0a0e1a; }
.block-container { padding: 1.5rem 2.5rem; }

/* ── Sidebar ─────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0d1424;
    border-right: 1px solid rgba(148,163,184,0.08);
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] .stRadio label {
    font-size: 0.9rem; padding: 6px 4px; border-radius: 8px;
}
section[data-testid="stSidebar"] .stRadio > div { gap: 0.15rem; }
section[data-testid="stSidebar"] hr { border-color: rgba(148,163,184,0.12); }

/* ── Stat / metric cards ────────────────────────────────────
   Rotating teal → purple → amber → rose gradient accents,
   echoing the colored stat-card language of the reference brief. */
.metric-card {
    background: linear-gradient(145deg, #131a2b 0%, #0f1526 100%);
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 18px;
    padding: 1.3rem 1.5rem;
    text-align: center;
    box-shadow: 0 8px 28px rgba(0,0,0,0.45);
    transition: transform 0.2s, box-shadow 0.2s;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #2dd4bf, #8b5cf6);
}
.metric-card:hover { transform: translateY(-4px); box-shadow: 0 12px 36px rgba(45,212,191,0.15); }
.metric-card .value { font-size: 2.2rem; font-weight: 800; }
.metric-card .label { font-size: 0.8rem; color: #7c8797; margin-top: 4px; letter-spacing: 0.02em; }

.module-card {
    background: linear-gradient(135deg, #131a2b, #0d1424);
    border-left: 4px solid;
    border-radius: 14px;
    padding: 1rem 1.4rem;
    margin: 0.5rem 0;
    box-shadow: 0 2px 16px rgba(0,0,0,0.35);
}

/* ── Info / success / warning callouts ─────────────────────── */
.info-box {
    background: rgba(45, 212, 191, 0.08);
    border: 1px solid rgba(45, 212, 191, 0.28);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    color: #cbd5e1;
    font-size: 0.9rem;
    line-height: 1.6;
}
.success-box {
    background: rgba(45, 212, 191, 0.10);
    border: 1px solid rgba(45, 212, 191, 0.35);
    border-radius: 12px;
    padding: 0.8rem 1.2rem;
    margin: 0.6rem 0;
    color: #99f6e4;
    font-size: 0.9rem;
}
.warning-box {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.32);
    border-radius: 12px;
    padding: 0.8rem 1.2rem;
    margin: 0.6rem 0;
    color: #fcd34d;
    font-size: 0.9rem;
}

/* ── Page header band ────────────────────────────────────────
   Diagonal teal → purple gradient, matching the brief's
   colored-card visual language, used once per page for focus. */
.page-header {
    background: linear-gradient(120deg, #0d9488 0%, #2dd4bf 35%, #8b5cf6 75%, #7c3aed 100%);
    border-radius: 18px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 40px rgba(45,212,191,0.18);
}
.page-header h1 { color: white !important; font-size: 1.9rem; margin: 0; font-weight: 800; }
.page-header p  { color: rgba(255,255,255,0.9); margin: 0.3rem 0 0; font-size: 0.95rem; }

h2, h3 { color: #e8ecf3 !important; font-weight: 700 !important; }
p, li   { color: #a8b2c1; }
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Plotly chart container */
.js-plotly-plot { border-radius: 14px; overflow: hidden; }

/* ── Streamlit native elements ───────────────────────────────── */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #131a2b, #0f1526);
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 14px;
    padding: 1rem 1.2rem;
}
div[data-testid="stMetric"] label { color: #7c8797 !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #2dd4bf !important; font-weight: 800; }

.stSelectbox > label, .stSlider > label, .stMultiSelect > label, .stNumberInput > label { color: #a8b2c1 !important; }
.stButton > button {
    background: linear-gradient(100deg, #0d9488, #2dd4bf 45%, #8b5cf6);
    color: white; border: none; border-radius: 10px;
    padding: 0.5rem 1.5rem; font-weight: 700;
    transition: all 0.25s;
    box-shadow: 0 4px 16px rgba(45,212,191,0.18);
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 22px rgba(139,92,246,0.35); }
.stTabs [data-baseweb="tab"] { color: #7c8797; font-weight: 500; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: #2dd4bf; border-bottom-color: #2dd4bf; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #2dd4bf !important; }

/* File uploader + inputs */
[data-testid="stFileUploader"] { border-radius: 12px; }
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
    background: #131a2b !important; border-radius: 8px !important;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 2px 10px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; margin: 2px;
}
</style>
""", unsafe_allow_html=True)

# ─── Helpers ──────────────────────────────────────────────────
import plotly.io as pio

# Custom Plotly template — "Clinical Nightshift" dark navy + teal/purple/amber/rose,
# registered once so every existing `template=PLOTLY_TEMPLATE` chart call picks it up.
pio.templates["symptomatica"] = pio.templates["plotly_dark"]
pio.templates["symptomatica"].layout.update(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#0f1526",
    font=dict(family="Inter, sans-serif", color="#cbd5e1"),
    colorway=["#2dd4bf", "#8b5cf6", "#f59e0b", "#f43f5e", "#60a5fa", "#34d399", "#fb923c", "#c084fc"],
    xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.15)"),
    yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.15)"),
)
PLOTLY_TEMPLATE = "symptomatica"
COLORS = {
    "primary":   "#2dd4bf",
    "secondary": "#8b5cf6",
    "success":   "#2dd4bf",
    "warning":   "#f59e0b",
    "danger":    "#f43f5e",
    "info":      "#8b5cf6",
    "palette":   ["#2dd4bf", "#8b5cf6", "#f59e0b", "#f43f5e", "#60a5fa", "#34d399", "#fb923c", "#c084fc"],
}

@st.cache_data
def load_data():
    path = "data/patient_data.csv"
    if not os.path.exists(path):
        import subprocess
        subprocess.run(["python", "generate_data.py"])
    return pd.read_csv(path)

def get_dataset():
    """Returns the active dataset — a user-uploaded & column-mapped CSV if one
    has been applied this session, otherwise the built-in synthetic dataset.
    This lets every module transparently work on either source."""
    if st.session_state.get('using_custom_data') and 'custom_df' in st.session_state:
        return st.session_state['custom_df']
    return load_data()

def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def gradient_colors(series, low="#f43f5e", high="#2dd4bf"):
    """Dependency-free replacement for pandas Styler.background_gradient()
    (which requires matplotlib — an extra install we don't want to force).
    Manually interpolates a linear color scale between two hex colors."""
    lo = _hex_to_rgb(low)
    hi = _hex_to_rgb(high)
    mn, mx = series.min(), series.max()
    styles = []
    for v in series:
        if pd.isna(v) or mx == mn:
            styles.append('')
            continue
        t = (v - mn) / (mx - mn)
        rgb = tuple(int(lo[i] + (hi[i] - lo[i]) * t) for i in range(3))
        styles.append(f'background-color: rgb({rgb[0]},{rgb[1]},{rgb[2]}); color: white')
    return styles

def safe_train_test_split(X, y, test_size=0.2, random_state=42):
    """train_test_split with stratify, but falls back to a plain (non-stratified)
    split if any class has too few members to stratify — this matters once
    real-world uploaded datasets are in play, where class counts aren't
    guaranteed to be well-behaved like the synthetic demo data."""
    from sklearn.model_selection import train_test_split
    class_counts = pd.Series(y).value_counts()
    can_stratify = (class_counts >= 2).all() and len(y) * test_size >= len(class_counts)
    if can_stratify:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def header(icon, title, subtitle=""):
    st.markdown(f"""
    <div class="page-header">
        <h1>{icon} {title}</h1>
        {'<p>' + subtitle + '</p>' if subtitle else ''}
    </div>""", unsafe_allow_html=True)

def info(text):
    st.markdown(f'<div class="info-box">💡 {text}</div>', unsafe_allow_html=True)

def success(text):
    st.markdown(f'<div class="success-box">✅ {text}</div>', unsafe_allow_html=True)

def warn(text):
    st.markdown(f'<div class="warning-box">⚠️ {text}</div>', unsafe_allow_html=True)

def section_title(text):
    st.markdown(f"<h3 style='color:#2dd4bf;border-bottom:1px solid rgba(148,163,184,0.18);padding-bottom:6px'>{text}</h3>",
                unsafe_allow_html=True)

# ─── Sidebar Navigation ───────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 0.5rem'>
        <div style='font-size:2.5rem'>🧬</div>
        <div style='font-weight:700;font-size:1.1rem;color:#a78bfa'>Symptomatica</div>
        <div style='font-size:0.75rem;color:#6b7280;margin-top:4px'>AI/ML Intelligence Suite</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    PAGES = {
        "🏠  Home Dashboard":             "home",
        "📤  Use My Own Data":            "upload",
        "🤖  M1 · Foundations of AI":     "m1",
        "🔍  M2 · Problem-Solving Search": "m2",
        "🧠  M3 · Knowledge Representation":"m3",
        "📊  M4 · Probability & Uncertainty":"m4",
        "🔧  M5 · Data Preparation":       "m5",
        "📈  M6 · Learning from Examples": "m6",
        "🕸️  M7 · Deep Learning":          "m7",
    }
    page_label = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    page = PAGES[page_label]

    st.divider()
    if st.session_state.get('using_custom_data'):
        n_rows = len(st.session_state['custom_df'])
        st.markdown(f"<div style='font-size:0.75rem;color:#2dd4bf;text-align:center'>✅ Using your uploaded data<br>{n_rows} records active</div>",
                    unsafe_allow_html=True)
        if st.button("↩️ Revert to demo data", width='stretch'):
            st.session_state['using_custom_data'] = False
            st.rerun()
    else:
        st.markdown("<div style='font-size:0.75rem;color:#6b7280;text-align:center'>Dataset: 1,000 patient records<br>Topics: 7 AI/ML modules covered</div>",
                    unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# UPLOAD YOUR OWN DATA
# ═══════════════════════════════════════════════════════════════
if page == "upload":
    header("📤", "Use Your Own Patient Data",
           "Upload any CSV of patient/health records — map your columns once, and every module runs on your data instead of the synthetic demo set")

    info("This only works with **tabular numeric health data** (one row per patient/record). "
         "You'll map your column names to the fields Symptomatica expects — nothing gets uploaded "
         "anywhere outside this app session, it's processed locally in your browser session.")

    REQUIRED_FIELDS = {
        'age':               'Age (years)',
        'bmi':                'Body Mass Index',
        'bp_systolic':        'Systolic Blood Pressure',
        'bp_diastolic':       'Diastolic Blood Pressure',
        'cholesterol':        'Cholesterol level',
        'glucose_level':      'Glucose level',
        'exercise_hrs_week':  'Exercise (hours/week)',
        'stress_level':       'Stress level (1-10 or similar scale)',
        'sleep_hours':        'Sleep (hours/night)',
        'smoking':            'Smoking (0/1 or Yes/No)',
        'family_history':     'Family history of disease (0/1 or Yes/No)',
        'alcohol_per_week':   'Alcohol drinks per week',
    }
    OPTIONAL_FIELDS = {
        'diagnosis':          '(Optional) Existing diagnosis / outcome label',
    }

    uploaded = st.file_uploader("Upload a CSV file", type=['csv'])

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Couldn't read that file as a CSV: {e}")
            raw_df = None

        if raw_df is not None:
            section_title(f"Preview — {raw_df.shape[0]} rows × {raw_df.shape[1]} columns")
            st.dataframe(raw_df.head(8), width='stretch')

            st.markdown("---")
            section_title("Map Your Columns")
            info("For each field Symptomatica needs, pick the matching column from your file. "
                 "We've auto-guessed the closest name matches — double-check them before applying.")

            source_cols = ["— none / not available —"] + list(raw_df.columns)

            KEYWORD_HINTS = {
                'age':               ['age'],
                'bmi':               ['bmi', 'body_mass', 'bodymass'],
                'bp_systolic':       ['systolic', 'sys_bp', 'bp_sys', 'sbp'],
                'bp_diastolic':      ['diastolic', 'dia_bp', 'bp_dia', 'dbp'],
                'cholesterol':       ['cholesterol', 'chol'],
                'glucose_level':     ['glucose', 'sugar', 'blood_sugar'],
                'exercise_hrs_week': ['exercise', 'activity', 'workout'],
                'stress_level':      ['stress'],
                'sleep_hours':       ['sleep'],
                'smoking':           ['smok'],
                'family_history':    ['family', 'fam_hist', 'famhist', 'hereditary'],
                'alcohol_per_week':  ['alcohol', 'drink'],
                'diagnosis':         ['diagnos', 'outcome', 'condition', 'label', 'result', 'target', 'class'],
            }

            def best_guess(field_key, used_cols):
                """Keyword-based column matching — far more reliable for short technical
                column names than generic string-similarity (difflib), which was matching
                fields like 'cholesterol' to 'sleep_hours' just from letter overlap."""
                hints = KEYWORD_HINTS.get(field_key, [])
                for col in raw_df.columns:
                    if col in used_cols:
                        continue
                    norm = col.lower().replace(' ', '').replace('_', '')
                    for hint in hints:
                        if hint.replace('_', '') in norm:
                            return col
                return None

            mapping = {}
            used_cols = set()
            col1, col2 = st.columns(2)
            all_fields = list(REQUIRED_FIELDS.items()) + list(OPTIONAL_FIELDS.items())
            for i, (field_key, field_label) in enumerate(all_fields):
                target_col = col1 if i % 2 == 0 else col2
                guess = best_guess(field_key, used_cols)
                if guess:
                    used_cols.add(guess)
                default_idx = source_cols.index(guess) if guess in source_cols else 0
                mapping[field_key] = target_col.selectbox(
                    field_label, source_cols, index=default_idx, key=f"map_{field_key}"
                )

            st.markdown("---")
            if st.button("✅ Apply Mapping & Use This Data", width='stretch', type="primary"):
                missing_required = [REQUIRED_FIELDS[k] for k in REQUIRED_FIELDS
                                    if mapping[k] == "— none / not available —"]
                if missing_required:
                    warn("These required fields aren't mapped yet, so results may be incomplete or "
                         "some modules may not work: " + ", ".join(missing_required) +
                         ". You can still apply — unmapped numeric fields will be filled with the "
                         "column median where needed.")

                new_df = pd.DataFrame()
                new_df['patient_id'] = [f'U{str(i+1).zfill(4)}' for i in range(len(raw_df))]

                for field_key in REQUIRED_FIELDS:
                    src = mapping[field_key]
                    if src != "— none / not available —":
                        col = pd.to_numeric(raw_df[src], errors='coerce')
                        new_df[field_key] = col
                    else:
                        new_df[field_key] = np.nan

                # Fill any missing/unmapped numeric fields with column median (clearly a fallback, not silent)
                for field_key in REQUIRED_FIELDS:
                    if new_df[field_key].isna().all():
                        # No data at all for this field — use a neutral synthetic default
                        defaults = {'age':45,'bmi':25,'bp_systolic':120,'bp_diastolic':80,
                                   'cholesterol':200,'glucose_level':100,'exercise_hrs_week':3,
                                   'stress_level':5,'sleep_hours':7,'smoking':0,'family_history':0,
                                   'alcohol_per_week':2}
                        new_df[field_key] = defaults.get(field_key, 0)
                    elif new_df[field_key].isna().any():
                        new_df[field_key] = new_df[field_key].fillna(new_df[field_key].median())

                # Diagnosis: use provided labels if mapped, else derive a heuristic estimate
                diag_src = mapping.get('diagnosis')
                if diag_src and diag_src != "— none / not available —":
                    new_df['diagnosis'] = raw_df[diag_src].astype(str)
                    new_df['at_risk_binary'] = (new_df['diagnosis'].str.lower() != 'healthy').astype(int)
                    diag_source_note = "using the diagnosis labels you provided"
                else:
                    # Heuristic fallback, clearly labeled as an estimate, not a real diagnosis
                    risk_flag = (
                        (new_df['glucose_level'] > 180) |
                        (new_df['bp_systolic'] > 150) |
                        (new_df['bmi'] > 32) |
                        (new_df['cholesterol'] > 280)
                    )
                    new_df['at_risk_binary'] = risk_flag.astype(int)
                    new_df['diagnosis'] = np.where(risk_flag, 'At Risk (estimated)', 'Healthy (estimated)')
                    diag_source_note = ("**auto-estimated** from vitals since no diagnosis column was "
                                        "mapped — clearly not a real medical label, just a rough heuristic")

                st.session_state['custom_df'] = new_df
                st.session_state['using_custom_data'] = True
                success(f"Applied! {len(new_df)} records are now active across all 7 modules, "
                        f"with diagnosis {diag_source_note}. Use the sidebar to navigate to any module.")
                st.dataframe(new_df.head(8), width='stretch')

    elif st.session_state.get('using_custom_data'):
        info("Your uploaded data is currently active. Upload a different file above to replace it, "
             "or use the 'Revert to demo data' button in the sidebar.")

# ═══════════════════════════════════════════════════════════════
# HOME DASHBOARD
# ═══════════════════════════════════════════════════════════════
elif page == "home":
    header("🧬", "Symptomatica",
           "An AI-powered medical diagnosis system demonstrating all 7 AI/ML modules end-to-end")

    df = get_dataset()

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    diag_counts = df['diagnosis'].value_counts()
    c1.metric("👥 Patients", f"{len(df):,}")
    c2.metric("🟢 Healthy",   str(diag_counts.get('Healthy', 0)))
    c3.metric("🟡 At Risk",   str(diag_counts.get('At Risk', 0)))
    c4.metric("🟠 Diabetic",  str(diag_counts.get('Diabetic', 0)))
    c5.metric("🔴 Heart Dis.", str(diag_counts.get('Heart Disease', 0)))

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns([1.4, 1])

    with col_l:
        section_title("📊 Diagnosis Distribution")
        fig = px.pie(df, names='diagnosis',
                     color_discrete_sequence=COLORS["palette"],
                     hole=0.45, template=PLOTLY_TEMPLATE)
        fig.update_traces(textinfo='percent+label', textfont_size=13)
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=380, margin=dict(t=10,b=10,l=10,r=10),
                          legend=dict(orientation='h', y=-0.15))
        st.plotly_chart(fig, width='stretch', theme=None)

    with col_r:
        section_title("🗺️ Module Roadmap")
        modules = [
            ("M1","Foundations of AI","4h","#ef4444"),
            ("M2","Search Algorithms","7h","#f97316"),
            ("M3","Knowledge Repr.","6h","#eab308"),
            ("M4","Probability","6h","#22c55e"),
            ("M5","Data Preparation","4h","#06b6d4"),
            ("M6","ML Models","9h","#8b5cf6"),
            ("M7","Deep Learning","7h","#ec4899"),
        ]
        for code, name, hrs, col in modules:
            st.markdown(f"""
            <div class='module-card' style='border-left-color:{col}'>
                <span style='color:{col};font-weight:700'>{code}</span>
                <span style='color:#e8ecf3;margin-left:8px'>{name}</span>
                <span style='float:right;color:#7c8797;font-size:0.8rem'>{hrs}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        section_title("🎂 Age Distribution by Diagnosis")
        fig2 = px.histogram(df, x='age', color='diagnosis', barmode='overlay',
                            nbins=30, template=PLOTLY_TEMPLATE,
                            color_discrete_sequence=COLORS["palette"])
        fig2.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=10,b=10,l=10,r=10),
                           legend=dict(orientation='h', y=-0.25, font_size=10))
        st.plotly_chart(fig2, width='stretch', theme=None)

    with col_b:
        section_title("⚖️ BMI vs Glucose")
        sample = df.sample(min(400, len(df)), random_state=1)
        fig3 = px.scatter(sample, x='bmi', y='glucose_level', color='diagnosis',
                          template=PLOTLY_TEMPLATE, opacity=0.7,
                          color_discrete_sequence=COLORS["palette"])
        fig3.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=10,b=10,l=10,r=10),
                           legend=dict(orientation='h', y=-0.25, font_size=10))
        st.plotly_chart(fig3, width='stretch', theme=None)

    with col_c:
        section_title("🌍 Diagnosis by Region")
        if 'region' in df.columns:
            region_df = df.groupby(['region','diagnosis']).size().reset_index(name='count')
            fig4 = px.bar(region_df, x='region', y='count', color='diagnosis',
                          barmode='stack', template=PLOTLY_TEMPLATE,
                          color_discrete_sequence=COLORS["palette"])
            fig4.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=10,b=10,l=10,r=10),
                               legend=dict(orientation='h', y=-0.25, font_size=10))
            st.plotly_chart(fig4, width='stretch', theme=None)
        else:
            info("No region/location column in the active dataset, so this breakdown isn't available. "
                 "This chart only appears for the built-in demo data.")

    info("Navigate through the modules in the sidebar to explore AI concepts applied to this dataset. Each module is interactive and educational.")

# ═══════════════════════════════════════════════════════════════
# MODULE 1 — FOUNDATIONS OF AI
# ═══════════════════════════════════════════════════════════════
elif page == "m1":
    header("🤖", "Module 1: Foundations of AI",
           "Agents, Rationality, Task Environments & Agent Architectures")
    df = get_dataset()

    tab1, tab2, tab3 = st.tabs(["🎯 Agent & Rationality", "🌍 Task Environments", "🏗️ Agent Architectures"])

    with tab1:
        col_l, col_r = st.columns([1, 1])
        with col_l:
            section_title("What is an AI Agent?")
            st.markdown("""
            <div class='info-box'>
            An <b>AI Agent</b> is anything that <i>perceives</i> its environment through sensors and <i>acts</i> on it
            through actuators. In Symptomatica, the agent perceives patient vitals and outputs a diagnosis decision.<br><br>
            <b>Rationality</b> = choosing the action that <i>maximizes expected performance</i> given the percept sequence.
            </div>""", unsafe_allow_html=True)

            section_title("🎯 PEAS Description — Symptomatica Agent")
            peas = pd.DataFrame({
                "Component": ["Performance", "Environment", "Actuators", "Sensors"],
                "Description": [
                    "Diagnostic accuracy, patient survival rate, false-positive rate",
                    "Patient records, vitals, symptoms, lab results, history",
                    "Diagnosis output, treatment recommendation, risk alert",
                    "Blood tests, BP monitor, glucose meter, patient questionnaire"
                ]
            })
            st.dataframe(peas, width='stretch', hide_index=True)

        with col_r:
            section_title("📐 Rationality Measure — Live Calculator")
            info("Adjust the agent's performance metrics to compute a rationality score.")
            acc  = st.slider("Diagnostic Accuracy (%)", 50, 100, 87)
            fp   = st.slider("False Positive Rate (%)", 0, 50, 8)
            fn   = st.slider("False Negative Rate (%)", 0, 50, 5)
            resp = st.slider("Response Time (seconds)", 1, 60, 3)

            rationality = (acc * 0.5) + ((100-fp) * 0.2) + ((100-fn) * 0.2) + (max(0, 60-resp)/60 * 100 * 0.1)
            color = "#2dd4bf" if rationality > 80 else "#f59e0b" if rationality > 60 else "#f43f5e"
            level = "High ✅" if rationality > 80 else "Moderate ⚠️" if rationality > 60 else "Low ❌"

            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=round(rationality, 1),
                title={"text": "Rationality Score", "font": {"size": 16, "color": "#e8ecf3"}},
                number={"suffix": "%", "font": {"color": color, "size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#7c8797"},
                    "bar": {"color": color},
                    "bgcolor": "#131a2b",
                    "steps": [
                        {"range": [0,   60], "color": "#2d1010"},
                        {"range": [60,  80], "color": "#2d2510"},
                        {"range": [80, 100], "color": "#102d15"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 2}, "value": 80}
                }
            ))
            fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=30,b=10,l=20,r=20),
                              font=dict(color="#e8ecf3"))
            st.plotly_chart(fig, width='stretch', theme=None)
            st.markdown(f"<div class='success-box'>Agent Rationality Level: <b>{level}</b></div>", unsafe_allow_html=True)

    with tab2:
        section_title("🌍 Task Environment Properties")
        col_a, col_b = st.columns(2)
        with col_a:
            env_props = pd.DataFrame({
                "Property": ["Observability","Agents","Determinism","Episodic/Sequential",
                             "Static/Dynamic","Discrete/Continuous","Known/Unknown"],
                "Symptomatica": ["Partially Observable","Single Agent","Stochastic",
                           "Sequential","Dynamic","Continuous","Known"],
                "Impact": [
                    "Lab results may be incomplete or noisy",
                    "One diagnostic AI per patient session",
                    "Same vitals may yield different outcomes",
                    "History matters for chronic conditions",
                    "Patient state changes during diagnosis",
                    "Vitals are measured on continuous scales",
                    "Medical domain rules are pre-defined"
                ]
            })
            st.dataframe(env_props, width='stretch', hide_index=True)

        with col_b:
            section_title("Environment Complexity Radar")
            categories = ['Observability','Multi-Agent','Stochasticity','Sequentiality','Dynamism','Continuity']
            values_symptomatica  = [6, 2, 7, 8, 7, 8]
            values_chess   = [10, 9, 1, 9, 1, 1]
            values_thermos = [10, 1, 1, 1, 1, 1]

            fig = go.Figure()
            for name, vals, hex_col in [("Symptomatica", values_symptomatica, "#8b5cf6"),
                                         ("Chess", values_chess, "#2dd4bf"),
                                         ("Thermostat", values_thermos, "#f43f5e")]:
                r, g, b = int(hex_col[1:3], 16), int(hex_col[3:5], 16), int(hex_col[5:7], 16)
                fig.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=categories + [categories[0]],
                    fill='toself', fillcolor=f'rgba({r},{g},{b},0.2)',
                    line_color=hex_col,
                    name=name
                ))
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", polar=dict(radialaxis=dict(visible=True, range=[0,10])),
                              template=PLOTLY_TEMPLATE, height=350,
                              margin=dict(t=20,b=20,l=30,r=30))
            st.plotly_chart(fig, width='stretch', theme=None)

    with tab3:
        section_title("🏗️ Agent Architecture Comparison")
        arch_data = {
            "Architecture": ["Simple Reflex", "Model-Based Reflex", "Goal-Based", "Utility-Based", "Learning Agent"],
            "Memory": ["None", "Internal State", "Goal State", "Utility Function", "Learned Model"],
            "Complexity": [1, 3, 5, 7, 9],
            "Symptomatica Use Case": [
                "IF glucose>200 THEN alert diabetes",
                "Track BP trend over visits",
                "Plan: reach 'healthy' diagnosis",
                "Maximize: diagnosis + minimal tests",
                "Improve accuracy from past cases"
            ],
            "Suitable For Symptomatica": ["Basic", "Better", "Good", "Best", "Optimal"]
        }
        df_arch = pd.DataFrame(arch_data)

        fig = px.bar(df_arch, x='Architecture', y='Complexity',
                     color='Complexity', text='Suitable For Symptomatica',
                     color_continuous_scale='Viridis', template=PLOTLY_TEMPLATE)
        fig.update_traces(textposition='outside')
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch', theme=None)
        st.dataframe(df_arch[['Architecture','Memory','Symptomatica Use Case']], width='stretch', hide_index=True)

# ═══════════════════════════════════════════════════════════════
# MODULE 2 — SEARCH
# ═══════════════════════════════════════════════════════════════
elif page == "m2":
    header("🔍", "Module 2: Problem-Solving by Searching",
           "Search Space, BFS/DFS Algorithms, and Heuristic Search for Diagnosis Pathways")
    df = get_dataset()

    tab1, tab2, tab3 = st.tabs(["🌳 Search Tree Visualization", "⚡ Algorithm Comparison", "🎯 A* Diagnosis Path"])

    with tab1:
        section_title("Symptom Search Tree — BFS vs DFS (live traversal)")
        info("This is a real graph traversal, not a static picture — pick a goal diagnosis and the "
             "algorithms below actually run on the graph and report their real visit order and node counts.")

        # ─── The actual graph being searched ────────────────────
        GRAPH = {
            "Start":            ["High BP", "High Glucose", "High Cholesterol", "Low Exercise"],
            "High BP":          ["Hypertension", "Heart Disease"],
            "High Glucose":     ["Diabetic"],
            "High Cholesterol": ["Heart Disease"],
            "Low Exercise":     ["At Risk"],
            "Hypertension":     ["Healthy"],
            "Diabetic":         ["Healthy"],
            "Heart Disease":    ["Healthy"],
            "At Risk":          ["Healthy"],
            "Healthy":          [],
        }
        NODE_LIST = list(GRAPH.keys())

        def run_bfs(graph, start, goal):
            """Real breadth-first search. Returns (visit_order, parent_map, path_to_goal)."""
            from collections import deque
            frontier = deque([start])
            visited = {start}
            order = [start]
            parent = {start: None}
            while frontier:
                node = frontier.popleft()
                if node == goal:
                    break
                for neighbor in graph.get(node, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        order.append(neighbor)
                        parent[neighbor] = node
                        frontier.append(neighbor)
            path = []
            if goal in parent:
                cur = goal
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
            return order, parent, path

        def run_dfs(graph, start, goal):
            """Real depth-first search (iterative, explicit stack). Returns (visit_order, parent_map, path_to_goal)."""
            stack = [start]
            visited = set()
            order = []
            parent = {start: None}
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                order.append(node)
                if node == goal:
                    break
                for neighbor in reversed(graph.get(node, [])):
                    if neighbor not in visited:
                        parent.setdefault(neighbor, node)
                        stack.append(neighbor)
            path = []
            if goal in parent:
                cur = goal
                while cur is not None:
                    path.append(cur)
                    cur = parent.get(cur)
                path.reverse()
            return order, parent, path

        col_ctrl_a, col_ctrl_b = st.columns(2)
        with col_ctrl_a:
            algo = st.radio("Select Algorithm", ["BFS (Breadth-First)", "DFS (Depth-First)"], horizontal=True)
        with col_ctrl_b:
            goal_node = st.selectbox("Goal diagnosis to search for",
                                     ["Hypertension", "Diabetic", "Heart Disease", "At Risk", "Healthy"])

        if "BFS" in algo:
            order, parent, path = run_bfs(GRAPH, "Start", goal_node)
            algo_name = "BFS"
        else:
            order, parent, path = run_dfs(GRAPH, "Start", goal_node)
            algo_name = "DFS"

        visited_set = set(order)
        node_colors = ["#2dd4bf" if n in path else ("#2dd4bf" if n in visited_set else "rgba(148,163,184,0.18)")
                       for n in NODE_LIST]

        sources, targets = [], []
        for src, nbrs in GRAPH.items():
            for nb in nbrs:
                sources.append(NODE_LIST.index(src))
                targets.append(NODE_LIST.index(nb))

        fig = go.Figure(go.Sankey(
            node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5),
                      label=NODE_LIST, color=node_colors),
            link=dict(source=sources, target=targets, value=[10]*len(sources),
                      color=["rgba(102,126,234,0.3)"]*len(sources))
        ))
        fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=380, margin=dict(t=10,b=10))
        st.plotly_chart(fig, width='stretch', theme=None)

        st.markdown(f"**{algo_name} visit order:** {' → '.join(order)}")
        if path:
            st.markdown(f"**Path found to '{goal_node}':** {' → '.join(path)}  (length {len(path)-1} hops)")
            success(f"{algo_name} explored **{len(order)} nodes** out of {len(NODE_LIST)} in the graph "
                    f"before reaching the goal.")
        else:
            warn(f"'{goal_node}' was not reached from 'Start' in this graph.")

        col_a, col_b = st.columns(2)
        with col_a:
            section_title("This Graph's Real Statistics")
            out_degrees = [len(v) for v in GRAPH.values() if len(v) > 0]
            all_bfs_paths = [run_bfs(GRAPH, "Start", g)[2] for g in NODE_LIST]
            path_lengths = [len(p) - 1 for p in all_bfs_paths if p]
            longest_path = max(path_lengths) if path_lengths else "n/a"

            stats = pd.DataFrame({
                "Metric": ["Total Nodes", "Total Edges", "Avg Branching Factor",
                           "Longest Shortest-Path from Start (hops)", f"Nodes Explored ({algo_name}, this goal)"],
                "Value": [
                    str(len(NODE_LIST)),
                    str(sum(len(v) for v in GRAPH.values())),
                    f"{np.mean(out_degrees):.2f}",
                    str(longest_path),
                    str(len(order)),
                ]
            })
            st.dataframe(stats, width='stretch', hide_index=True)
        with col_b:
            section_title("Nodes Explored: BFS vs DFS (this graph, this goal)")
            bfs_order, _, bfs_path = run_bfs(GRAPH, "Start", goal_node)
            dfs_order, _, dfs_path = run_dfs(GRAPH, "Start", goal_node)
            comp_df = pd.DataFrame({
                "Algorithm": ["BFS", "DFS"],
                "Nodes Explored": [len(bfs_order), len(dfs_order)],
                "Path Length": [len(bfs_path)-1 if bfs_path else None, len(dfs_path)-1 if dfs_path else None],
                "Optimal (shortest path)?": ["Yes — guaranteed on unweighted graphs", "Not guaranteed"],
            })
            fig2 = px.bar(comp_df, x='Algorithm', y='Nodes Explored',
                          color='Algorithm', text='Nodes Explored',
                          color_discrete_map={"BFS":"#2dd4bf","DFS":"#f43f5e"},
                          template=PLOTLY_TEMPLATE)
            fig2.update_traces(textposition='outside')
            fig2.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=220, margin=dict(t=10,b=10,l=10,r=10), showlegend=False,
                               font=dict(color="#cbd5e1"))
            st.plotly_chart(fig2, width='stretch', theme=None)
            st.dataframe(comp_df, width='stretch', hide_index=True)

    with tab2:
        section_title("⚡ Algorithm Complexity Comparison")
        depths = list(range(1, 11))
        branching = 3
        bfs_nodes  = [branching**d for d in depths]
        dfs_nodes  = [branching * d for d in depths]
        astar_nodes = [int(branching**d * 0.3) for d in depths]

        fig = go.Figure()
        for name, vals, col in [("BFS", bfs_nodes,"#f43f5e"),
                                  ("DFS", dfs_nodes,"#2dd4bf"),
                                  ("A*",  astar_nodes,"#2dd4bf")]:
            fig.add_trace(go.Scatter(x=depths, y=vals, name=name, mode='lines+markers',
                                     line=dict(color=col, width=2.5),
                                     marker=dict(size=7)))
        fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320,
                          xaxis_title="Search Depth", yaxis_title="Nodes Explored",
                          margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, width='stretch', theme=None)

        col_a, col_b, col_c = st.columns(3)
        for metric, bfs_v, dfs_v, astar_v, col_w in [
            ("Time Complexity", "O(b^d)", "O(b^m)", "O(b^d)*","col_a"),
            ("Space Complexity", "O(b^d)", "O(bm)", "O(b^d)*","col_b"),
            ("Optimality", "✅ Yes", "❌ No", "✅ Yes","col_c"),
        ]:
            locals()[col_w].metric(f"BFS — {metric}", bfs_v)

    with tab3:
        section_title("🎯 Interactive A* Diagnosis Pathfinder")
        info("A* uses f(n) = g(n) + h(n) where g = cost so far, h = heuristic distance to goal.")

        col_l, col_r = st.columns([1, 1.2])
        with col_l:
            st.markdown("**Enter Patient Symptoms:**")
            has_bp      = st.checkbox("High Blood Pressure (>160 mmHg)")
            has_glucose = st.checkbox("High Glucose (>200 mg/dL)")
            has_chol    = st.checkbox("High Cholesterol (>280 mg/dL)")
            has_bmi     = st.checkbox("High BMI (>35)")
            has_smoke   = st.checkbox("Smoker")
            has_fh      = st.checkbox("Family History of Disease")

            if st.button("🔍 Run A* Search"):
                symptoms = sum([has_bp, has_glucose, has_chol, has_bmi, has_smoke, has_fh])
                g_cost = symptoms * 2
                h_heuristic = max(0, 6 - symptoms) * 1.5
                f_total = g_cost + h_heuristic

                if has_glucose and has_bp:   diag = "Hypertensive Diabetic"
                elif has_glucose:             diag = "Diabetic"
                elif has_bp and has_chol:     diag = "Heart Disease Risk"
                elif has_bp:                  diag = "Hypertension"
                elif symptoms >= 3:           diag = "At Risk (Multiple Factors)"
                else:                         diag = "Healthy"

                st.markdown(f"""
                <div class='success-box'>
                <b>A* Search Complete</b><br>
                g(n) = {g_cost}  |  h(n) = {h_heuristic:.1f}  |  f(n) = {f_total:.1f}<br>
                Diagnosis: <b>{diag}</b><br>
                Symptoms Active: {symptoms}/6
                </div>""", unsafe_allow_html=True)

        with col_r:
            section_title("A* Path Cost Heuristic Map")
            x = np.linspace(0, 6, 7)
            y = np.linspace(0, 6, 7)
            z = np.array([[abs(i-3)+abs(j-3) for j in range(7)] for i in range(7)])
            fig_h = px.imshow(z, color_continuous_scale='RdYlGn_r',
                              labels=dict(x="Symptom Depth", y="Risk Level", color="f(n)"),
                              template=PLOTLY_TEMPLATE)
            fig_h.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_h, width='stretch', theme=None)

# ═══════════════════════════════════════════════════════════════
# MODULE 3 — KNOWLEDGE REPRESENTATION
# ═══════════════════════════════════════════════════════════════
elif page == "m3":
    header("🧠", "Module 3: Knowledge Representation",
           "Knowledge-Based Agents, Propositional Logic, and First-Order Logic for Medical Diagnosis")
    df = get_dataset()

    tab1, tab2, tab3 = st.tabs(["📚 Knowledge Base", "⚙️ Rule Engine", "🔣 First-Order Logic"])

    with tab1:
        section_title("Medical Knowledge Base")
        info("A knowledge base stores domain facts and rules. Our agent uses it to infer diagnosis from symptoms.")

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            facts = pd.DataFrame({
                "Rule ID": ["R01","R02","R03","R04","R05","R06","R07","R08"],
                "Propositional Rule": [
                    "HighGlucose ∧ HighBMI → Diabetic",
                    "HighBP ∧ HighCholesterol → HeartDisease",
                    "HighBP ∧ Age>60 → Hypertension",
                    "Smoker ∧ LowExercise → AtRisk",
                    "FamilyHistory ∧ HighCholesterol → HeartDisease",
                    "¬Healthy → RequiresTreatment",
                    "Diabetic ∨ HeartDisease → HighRisk",
                    "HighRisk → ImmediateReferral",
                ],
                "Certainty": [0.92, 0.88, 0.85, 0.72, 0.84, 1.0, 1.0, 0.95],
                "Type": ["Diagnostic","Diagnostic","Diagnostic","Preventive","Diagnostic","Causal","Aggregation","Action"]
            })
            st.dataframe(facts.style.apply(gradient_colors, subset=['Certainty']),
                         width='stretch', hide_index=True)

        with col_r:
            section_title("Knowledge Graph")
            nodes_kb = ["Symptoms","HighBP","HighGlucose","HighChol","Smoker","Hypertension","Diabetic","HeartDisease","AtRisk","Treatment"]
            edges_kb = [(0,1),(0,2),(0,3),(0,4),(1,5),(2,6),(1,3,),(4,8),(5,9),(6,9),(7,9),(8,9)]
            x_pos = [0.5,0.1,0.3,0.5,0.7,0.1,0.3,0.5,0.7,0.5]
            y_pos = [1.0,0.6,0.6,0.6,0.6,0.2,0.2,0.2,0.2,0.0]

            fig = go.Figure()
            for e in edges_kb:
                if len(e) >= 2:
                    x0,y0 = x_pos[e[0]], y_pos[e[0]]
                    x1,y1 = x_pos[e[1]], y_pos[e[1]]
                    fig.add_trace(go.Scatter(x=[x0,x1,None],y=[y0,y1,None],
                                            mode='lines',line=dict(color='rgba(148,163,184,0.18)',width=2),
                                            showlegend=False))
            node_colors_kb = ["#2dd4bf"]*5 + ["#f43f5e","#eab308","#ef4444","#f59e0b","#2dd4bf"]
            fig.add_trace(go.Scatter(x=x_pos, y=y_pos, mode='markers+text',
                                     text=nodes_kb, textposition='top center',
                                     marker=dict(size=22, color=node_colors_kb, line=dict(width=2,color='#0a0e1a')),
                                     textfont=dict(color='#e8ecf3', size=10),
                                     showlegend=False))
            fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320,
                              xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                              yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                              margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig, width='stretch', theme=None)

    with tab2:
        section_title("⚙️ Live Inference Engine")
        info("Enter patient data and watch the knowledge-based agent fire rules to infer diagnosis.")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            p_bp   = st.number_input("Blood Pressure (systolic)", 80, 220, 155)
            p_gluc = st.number_input("Glucose Level (mg/dL)", 70, 350, 185)
            p_chol = st.number_input("Cholesterol (mg/dL)", 100, 400, 260)
        with col_b:
            p_age   = st.number_input("Age", 18, 90, 58)
            p_bmi   = st.number_input("BMI", 15.0, 50.0, 29.5)
            p_smoke = st.selectbox("Smoker?", ["No", "Yes"])
        with col_c:
            p_fh   = st.selectbox("Family History?", ["No", "Yes"])
            p_exer = st.number_input("Exercise hrs/week", 0.0, 14.0, 1.5)
            run_kb = st.button("🔍 Run Inference Engine", width='stretch')

        if run_kb:
            st.markdown("---")
            rules_fired = []
            diagnoses   = []

            if p_gluc > 180 and p_bmi > 27:
                rules_fired.append(("R01", "HighGlucose ∧ HighBMI → Diabetic", "✅ FIRED", "#eab308"))
                diagnoses.append("Diabetic")
            if p_bp > 150 and p_chol > 250:
                rules_fired.append(("R02", "HighBP ∧ HighCholesterol → HeartDisease", "✅ FIRED", "#ef4444"))
                diagnoses.append("Heart Disease")
            if p_bp > 160 and p_age > 55:
                rules_fired.append(("R03", "HighBP ∧ Age>55 → Hypertension", "✅ FIRED", "#f43f5e"))
                diagnoses.append("Hypertension")
            if p_smoke == "Yes" and p_exer < 2:
                rules_fired.append(("R04", "Smoker ∧ LowExercise → AtRisk", "✅ FIRED", "#f59e0b"))
                diagnoses.append("At Risk")
            if p_fh == "Yes" and p_chol > 240:
                rules_fired.append(("R05", "FamilyHistory ∧ HighCholesterol → HeartDisease", "✅ FIRED", "#ef4444"))
                diagnoses.append("Heart Disease")

            if not rules_fired:
                rules_fired.append(("—", "No rules fired — all parameters within safe range", "⬜ NONE", "#2dd4bf"))
                diagnoses.append("Healthy")

            col_res, col_rules = st.columns([1, 1.5])
            with col_rules:
                for rid, rule, status, col in rules_fired:
                    st.markdown(f"""
                    <div class='module-card' style='border-left-color:{col}'>
                        <span style='color:{col};font-weight:700'>{rid}</span>
                        <span style='color:#a8b2c1;margin-left:8px;font-size:0.85rem'>{rule}</span>
                        <span style='float:right;color:{col}'>{status}</span>
                    </div>""", unsafe_allow_html=True)

            with col_res:
                final = list(set(diagnoses))
                d_col = {"Diabetic":"#eab308","Heart Disease":"#ef4444","Hypertension":"#f43f5e",
                          "At Risk":"#f59e0b","Healthy":"#2dd4bf"}
                for d in final:
                    c = d_col.get(d,"#2dd4bf")
                    st.markdown(f"""
                    <div style='background:linear-gradient(135deg,{c}22,{c}11);border:2px solid {c};
                    border-radius:14px;padding:1.2rem;text-align:center;margin:0.5rem 0'>
                        <div style='color:{c};font-size:1.8rem;font-weight:700'>{d}</div>
                        <div style='color:#7c8797;font-size:0.8rem'>Knowledge-Based Inference</div>
                    </div>""", unsafe_allow_html=True)

    with tab3:
        section_title("🔣 First-Order Logic Representation")
        fol_examples = [
            ("∀x Patient(x) ∧ Glucose(x) > 200 → Risk(x, diabetes)",
             "All patients with glucose >200 are at diabetes risk"),
            ("∀x ∀y HasParent(x,y) ∧ HasDisease(y, heart_disease) → FamilyRisk(x)",
             "Anyone with a parent having heart disease has family risk"),
            ("∃x Patient(x) ∧ Healthy(x) ∧ Age(x) > 60",
             "There exists a healthy patient over 60"),
            ("¬∃x Patient(x) ∧ Glucose(x) > 300 ∧ ¬Diabetic(x)",
             "No patient with glucose >300 is non-diabetic"),
        ]
        col_l, col_r = st.columns(2)
        for i, (logic, meaning) in enumerate(fol_examples):
            col = col_l if i % 2 == 0 else col_r
            with col:
                st.markdown(f"""
                <div class='module-card' style='border-left-color:#8b5cf6'>
                    <div style='color:#a78bfa;font-family:monospace;font-size:0.85rem'>{logic}</div>
                    <div style='color:#7c8797;margin-top:6px;font-size:0.82rem'>💬 {meaning}</div>
                </div>""", unsafe_allow_html=True)

        section_title("FOL Predicate Coverage in Dataset")
        fol_stats = {
            "HighGlucose (>200)": (df['glucose_level'] > 200).sum(),
            "HighBP (>160)":      (df['bp_systolic'] > 160).sum(),
            "HighCholesterol (>280)": (df['cholesterol'] > 280).sum(),
            "HighBMI (>35)":      (df['bmi'] > 35).sum(),
            "Smoker":             df['smoking'].sum(),
            "Family History":     df['family_history'].sum(),
        }
        fol_df = pd.DataFrame({"Predicate": list(fol_stats.keys()), "Count": list(fol_stats.values())})
        fol_df["Percentage"] = (fol_df["Count"] / len(df) * 100).round(1)
        fig = px.bar(fol_df, x='Predicate', y='Percentage', text='Percentage',
                     color='Percentage', color_continuous_scale='Purples',
                     template=PLOTLY_TEMPLATE)
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=10,b=10,l=10,r=10), coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch', theme=None)

# ═══════════════════════════════════════════════════════════════
# MODULE 4 — PROBABILITY & UNCERTAINTY
# ═══════════════════════════════════════════════════════════════
elif page == "m4":
    header("📊", "Module 4: Probability Reasoning & Uncertainty",
           "Bayesian Networks, Uncertainty Quantification, and Decision Making under Uncertainty")
    df = get_dataset()

    tab1, tab2, tab3 = st.tabs(["🎲 Bayesian Inference", "📉 Uncertainty Visualization", "🃏 Decision Theory"])

    with tab1:
        section_title("Bayesian Diagnosis Calculator")
        info("P(Disease | Symptoms) = P(Symptoms | Disease) × P(Disease) / P(Symptoms) — Bayes' Theorem")

        col_l, col_r = st.columns(2)
        with col_l:
            disease = st.selectbox("Select Disease", ["Diabetic","Heart Disease","Hypertension","At Risk"])

            # Prior probabilities from dataset
            priors = df['diagnosis'].value_counts(normalize=True).to_dict()
            prior = priors.get(disease, 0.1)

            st.markdown(f"**Prior P({disease}) from dataset:** `{prior:.3f}` ({prior*100:.1f}%)")
            st.markdown("---")
            st.markdown("**Enter Observed Evidence:**")

            e_gluc = st.slider("P(HighGlucose | evidence)", 0.0, 1.0, 0.7)
            e_bp   = st.slider("P(HighBP | evidence)", 0.0, 1.0, 0.6)
            e_fh   = st.slider("P(FamilyHistory | evidence)", 0.0, 1.0, 0.4)

            # Likelihoods from dataset
            disease_mask = df['diagnosis'] == disease
            ll_gluc = (df.loc[disease_mask,'glucose_level'] > 180).mean() if disease_mask.sum() > 0 else 0.5
            ll_bp   = (df.loc[disease_mask,'bp_systolic'] > 150).mean() if disease_mask.sum() > 0 else 0.5
            ll_fh   = df.loc[disease_mask,'family_history'].mean() if disease_mask.sum() > 0 else 0.5

            # P(E|D) × P(D)
            posterior_unnorm = (ll_gluc * e_gluc + ll_bp * e_bp + ll_fh * e_fh) / 3 * prior
            # Normalise approximately
            base_rate = (df['at_risk_binary'].mean())
            posterior = min(0.99, posterior_unnorm * 3)

            st.markdown("---")
            fig_bay = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=round(posterior*100, 1),
                title={"text": f"P({disease} | Evidence)", "font": {"color":"#e8ecf3","size":14}},
                number={"suffix":"%","font":{"size":40,"color":"#2dd4bf"}},
                delta={"reference": round(prior*100,1), "relative":False,
                       "decreasing":{"color":"#2dd4bf"},"increasing":{"color":"#f43f5e"}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#7c8797"},
                       "bar":{"color":"#2dd4bf"},
                       "bgcolor":"#131a2b",
                       "steps":[{"range":[0,30],"color":"#102d15"},
                                 {"range":[30,60],"color":"#2d2510"},
                                 {"range":[60,100],"color":"#2d1010"}],
                       "threshold":{"line":{"color":"white","width":2},"value":50}}
            ))
            fig_bay.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280, margin=dict(t=20,b=10,l=20,r=20),
                                  font=dict(color="#e8ecf3"))
            st.plotly_chart(fig_bay, width='stretch', theme=None)

        with col_r:
            section_title("Bayesian Network Structure")
            bn_nodes = ["Age","BMI","Glucose","BP","Cholesterol","Smoking","Family\nHistory","DIABETES","HEART\nDISEASE","HYPER-\nTENSION"]
            x_bn = [0.15,0.5,0.85,0.15,0.5,0.85,0.5, 0.2,0.5,0.8]
            y_bn = [0.9,  0.9, 0.9, 0.5, 0.5, 0.5, 0.5, 0.1,0.1,0.1]
            bn_edges = [(0,7),(1,7),(2,7),(1,8),(3,9),(4,8),(5,8),(6,8),(6,9),(3,8)]

            fig_bn = go.Figure()
            for e in bn_edges:
                fig_bn.add_trace(go.Scatter(x=[x_bn[e[0]],x_bn[e[1]],None],
                                             y=[y_bn[e[0]],y_bn[e[1]],None],
                                             mode='lines',
                                             line=dict(color='rgba(102,126,234,0.5)',width=1.5),
                                             showlegend=False))
            bn_cols = ["#2dd4bf"]*7 + ["#eab308","#ef4444","#f43f5e"]
            fig_bn.add_trace(go.Scatter(x=x_bn, y=y_bn, mode='markers+text',
                                         text=bn_nodes, textposition='top center',
                                         marker=dict(size=24,color=bn_cols,line=dict(width=2,color='#0a0e1a')),
                                         textfont=dict(size=9,color='#e8ecf3'),
                                         showlegend=False))
            fig_bn.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=360,
                                  xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                                  yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                                  margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_bn, width='stretch', theme=None)

    with tab2:
        section_title("📉 Uncertainty in Diagnoses")
        info("Uncertainty arises from noisy measurements, incomplete data, and individual variation.")

        col_a, col_b = st.columns(2)
        with col_a:
            section_title("Confidence Interval: Glucose Distribution")
            for diag, color in [("Healthy","#2dd4bf"),("Diabetic","#eab308"),("Heart Disease","#ef4444")]:
                subset = df[df['diagnosis']==diag]['glucose_level'].dropna()
                if len(subset) > 0:
                    mean, std = subset.mean(), subset.std()
                    ci_low, ci_high = mean - 1.96*std/np.sqrt(len(subset)), mean + 1.96*std/np.sqrt(len(subset))
                    st.markdown(f"""
                    <div class='module-card' style='border-left-color:{color}'>
                        <b style='color:{color}'>{diag}</b><br>
                        <span style='color:#a8b2c1'>Mean: {mean:.1f}  |  95% CI: [{ci_low:.1f}, {ci_high:.1f}]</span>
                    </div>""", unsafe_allow_html=True)

        with col_b:
            section_title("Risk Probability by Age Group")
            df_temp = df.copy()
            df_temp['age_group'] = pd.cut(df_temp['age'], bins=[20,35,50,65,80],
                                           labels=['20-35','35-50','50-65','65-80'])
            risk_by_age = df_temp.groupby('age_group',observed=True)['at_risk_binary'].agg(['mean','std','count']).reset_index()
            risk_by_age.columns = ['Age Group','Risk Prob','Std','N']
            risk_by_age['CI'] = 1.96 * risk_by_age['Std'] / np.sqrt(risk_by_age['N'])

            fig_unc = go.Figure()
            fig_unc.add_trace(go.Bar(x=risk_by_age['Age Group'].astype(str),
                                      y=risk_by_age['Risk Prob'],
                                      error_y=dict(type='data', array=risk_by_age['CI']),
                                      marker_color='#8b5cf6', name='Risk Prob'))
            fig_unc.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280,
                                   yaxis_title="P(At Risk)", margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_unc, width='stretch', theme=None)

        section_title("Missing Data Uncertainty Heatmap")
        missing = df.isnull().mean() * 100
        missing_df = missing[missing > 0].reset_index()
        missing_df.columns = ['Feature','Missing %']
        fig_miss = px.bar(missing_df, x='Feature', y='Missing %',
                          color='Missing %', color_continuous_scale='Reds',
                          template=PLOTLY_TEMPLATE, text='Missing %')
        fig_miss.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_miss.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=250, margin=dict(t=10,b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_miss, width='stretch', theme=None)

    with tab3:
        section_title("🃏 Decision Theory — Expected Utility")
        info("The AI agent selects the action with Maximum Expected Utility (MEU) = Σ P(outcome) × Utility(outcome)")

        col_l, col_r = st.columns(2)
        with col_l:
            actions = ["Do Nothing","Order Basic Tests","Full Diagnostic Panel","Immediate Specialist Referral"]
            prob_disease = st.slider("P(Disease Present)", 0.0, 1.0, 0.6, 0.05)
            prob_healthy = 1 - prob_disease

            utils = {
                "Do Nothing":        prob_healthy * 100 + prob_disease * (-200),
                "Order Basic Tests": prob_healthy * 80  + prob_disease * 50,
                "Full Diagnostic Panel": prob_healthy * 60  + prob_disease * 120,
                "Immediate Specialist Referral": prob_healthy * 20  + prob_disease * 180,
            }
            best_action = max(utils, key=utils.get)

            for action, eu in utils.items():
                color = "#2dd4bf" if action == best_action else "rgba(148,163,184,0.18)"
                st.markdown(f"""
                <div style='background:#131a2b;border:1px solid {color};border-radius:10px;
                padding:0.6rem 1rem;margin:0.3rem 0;display:flex;justify-content:space-between'>
                    <span style='color:#a8b2c1'>{action}</span>
                    <span style='color:{color};font-weight:700'>EU = {eu:.0f}</span>
                </div>""", unsafe_allow_html=True)
            success(f"Optimal Action: **{best_action}** (MEU = {utils[best_action]:.0f})")

        with col_r:
            fig_eu = px.bar(x=list(utils.keys()), y=list(utils.values()),
                            labels={"x":"Action","y":"Expected Utility"},
                            color=list(utils.values()),
                            color_continuous_scale=["#f43f5e","#f59e0b","#2dd4bf"],
                            template=PLOTLY_TEMPLATE)
            fig_eu.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10),
                                  coloraxis_showscale=False,
                                  xaxis_tickangle=-15)
            st.plotly_chart(fig_eu, width='stretch', theme=None)

# ═══════════════════════════════════════════════════════════════
# MODULE 5 — DATA PREPARATION
# ═══════════════════════════════════════════════════════════════
elif page == "m5":
    header("🔧", "Module 5: Data Preparation for Machine Learning",
           "Vectors & Matrices, Data Cleaning, Integration, Transformation & Dimensionality Reduction")
    df = get_dataset()

    tab1, tab2, tab3, tab4 = st.tabs(["🗂️ Raw Data", "🧹 Cleaning", "📐 Transformation", "🔻 Reduction (PCA)"])

    with tab1:
        section_title("Dataset Overview")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("📄 Rows", f"{len(df):,}")
        c2.metric("📊 Features", str(df.shape[1]))
        c3.metric("❓ Missing Values", str(df.isnull().sum().sum()))
        c4.metric("🏷️ Diagnosis Classes", str(df['diagnosis'].nunique()))

        st.dataframe(df.head(20), width='stretch')

        section_title("Feature Data Types & Stats")
        num_df = df.select_dtypes(include=np.number).describe().T.round(2)
        st.dataframe(num_df.style.apply(gradient_colors, subset=['mean','std'], low="#1f6feb", high="#2dd4bf"),
                     width='stretch')

    with tab2:
        section_title("🧹 Data Cleaning Pipeline")
        info("Step 1: Detect missing values. Step 2: Impute with median (numerical) or mode (categorical).")

        before_missing = df.isnull().sum()
        df_clean = df.copy()
        for col in df_clean.select_dtypes(include=np.number).columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        after_missing = df_clean.isnull().sum()

        col_a, col_b = st.columns(2)
        with col_a:
            section_title("Before Cleaning")
            miss_b = before_missing[before_missing > 0].reset_index()
            miss_b.columns = ['Feature','Missing Count']
            miss_b['%'] = (miss_b['Missing Count']/len(df)*100).round(1)
            st.dataframe(miss_b, width='stretch', hide_index=True)

        with col_b:
            section_title("After Cleaning")
            miss_a = after_missing[after_missing > 0].reset_index()
            if miss_a.empty:
                success("✅ All missing values imputed successfully! 0 missing values remain.")
            else:
                st.dataframe(miss_a, width='stretch', hide_index=True)

        section_title("Outlier Detection — Box Plots")
        feat = st.selectbox("Select Feature", ['bmi','glucose_level','bp_systolic','cholesterol','age'])
        fig_box = px.box(df_clean, x='diagnosis', y=feat, color='diagnosis',
                         template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS["palette"])
        fig_box.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10),
                               showlegend=False)
        st.plotly_chart(fig_box, width='stretch', theme=None)

    with tab3:
        section_title("📐 Feature Transformation")
        col_a, col_b = st.columns(2)

        with col_a:
            section_title("Correlation Heatmap")
            num_cols = ['age','bmi','bp_systolic','bp_diastolic','cholesterol',
                        'glucose_level','exercise_hrs_week','stress_level','sleep_hours']
            corr = df_clean[num_cols].corr().round(2)
            fig_corr = px.imshow(corr, text_auto=True,
                                 color_continuous_scale='RdBu_r',
                                 template=PLOTLY_TEMPLATE, aspect='auto')
            fig_corr.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=380, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_corr, width='stretch', theme=None)

        with col_b:
            section_title("Feature Distributions — Before vs After Normalization")
            feat_norm = st.selectbox("Feature to Normalize", ['bmi','glucose_level','cholesterol','age'], key='norm')
            raw_data = df_clean[feat_norm].dropna()
            normalized = (raw_data - raw_data.mean()) / raw_data.std()

            fig_norm = make_subplots(rows=1, cols=2, subplot_titles=["Original", "Z-Score Normalized"])
            fig_norm.add_trace(go.Histogram(x=raw_data, nbinsx=30,
                                             marker_color='#8b5cf6', name='Original'), row=1, col=1)
            fig_norm.add_trace(go.Histogram(x=normalized, nbinsx=30,
                                             marker_color='#2dd4bf', name='Normalized'), row=1, col=2)
            fig_norm.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=280,
                                    margin=dict(t=30,b=10,l=10,r=10), showlegend=False)
            st.plotly_chart(fig_norm, width='stretch', theme=None)

            if 'diet_quality' in df_clean.columns:
                section_title("One-Hot Encoding — Diet Quality")
                ohe = pd.get_dummies(df_clean['diet_quality'], prefix='diet')
                st.dataframe(ohe.head(8), width='stretch')
            else:
                categorical_cols = [c for c in df_clean.columns
                                    if df_clean[c].dtype == object and c not in ('patient_id', 'diagnosis')]
                if categorical_cols:
                    demo_col = categorical_cols[0]
                    section_title(f"One-Hot Encoding — {demo_col}")
                    ohe = pd.get_dummies(df_clean[demo_col], prefix=demo_col[:8])
                    st.dataframe(ohe.head(8), width='stretch')
                else:
                    info("No categorical (text) column available in the active dataset to demonstrate "
                         "one-hot encoding on. This step only runs when one is present.")

    with tab4:
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        section_title("🔻 Dimensionality Reduction with PCA")
        info("PCA reduces high-dimensional data to 2D/3D while preserving maximum variance.")

        num_feat = ['age','bmi','bp_systolic','bp_diastolic','cholesterol',
                    'glucose_level','exercise_hrs_week','stress_level','sleep_hours',
                    'smoking','family_history']
        X = df_clean[num_feat].fillna(df_clean[num_feat].median())
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        n_comp = st.slider("Number of PCA Components to compute", 2, len(num_feat), 6)
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X_scaled)

        col_a, col_b = st.columns(2)
        with col_a:
            section_title("Explained Variance")
            ev = pca.explained_variance_ratio_ * 100
            pc_labels = [f"PC{i+1}" for i in range(n_comp)]
            fig_ev = px.bar(x=pc_labels, y=ev,
                            text=[f"{v:.1f}%" for v in ev],
                            color=ev, color_continuous_scale='Viridis',
                            template=PLOTLY_TEMPLATE)
            fig_ev.update_traces(textposition='outside')
            fig_ev.add_scatter(x=pc_labels,
                               y=np.cumsum(ev), mode='lines+markers',
                               line=dict(color='#f43f5e',width=2), name='Cumulative')
            fig_ev.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=300, margin=dict(t=10,b=10,l=10,r=10),
                                  coloraxis_showscale=False, yaxis_title="Variance %")
            st.plotly_chart(fig_ev, width='stretch', theme=None)
            total_var = ev.sum()
            info(f"These {n_comp} components together explain **{total_var:.1f}%** of the total variance in the data.")

        with col_b:
            section_title("PCA 2D Scatter")
            pca_df = pd.DataFrame({'PC1': X_pca[:,0], 'PC2': X_pca[:,1],
                                   'Diagnosis': df_clean['diagnosis']})
            fig_pca = px.scatter(pca_df, x='PC1', y='PC2', color='Diagnosis',
                                 opacity=0.7, template=PLOTLY_TEMPLATE,
                                 color_discrete_sequence=COLORS["palette"])
            fig_pca.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=300, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_pca, width='stretch', theme=None)

        section_title("Feature Loadings (PC1 & PC2)")
        loadings = pd.DataFrame(pca.components_[:2].T, index=num_feat, columns=['PC1','PC2']).round(3)
        fig_load = px.imshow(loadings, text_auto=True, color_continuous_scale='RdBu_r',
                             template=PLOTLY_TEMPLATE, aspect='auto')
        fig_load.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=300, margin=dict(t=10,b=10))
        st.plotly_chart(fig_load, width='stretch', theme=None)

# ═══════════════════════════════════════════════════════════════
# MODULE 6 — LEARNING FROM EXAMPLES
# ═══════════════════════════════════════════════════════════════
elif page == "m6":
    header("📈", "Module 6: Learning from Examples",
           "Naïve Bayes, KNN, Decision Trees, Random Forest, Clustering, Dimensionality Reduction")
    df = get_dataset()

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    from sklearn.cluster import KMeans

    # Prepare data
    num_feat = ['age','bmi','bp_systolic','bp_diastolic','cholesterol',
                'glucose_level','exercise_hrs_week','stress_level','sleep_hours',
                'smoking','family_history','alcohol_per_week']
    df_ml = df[num_feat + ['at_risk_binary']].dropna()
    X = df_ml[num_feat]
    y = df_ml['at_risk_binary']
    X_train, X_test, y_train, y_test = safe_train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏋️ Train & Compare", "📊 Confusion Matrix", "🎯 Live Predict (At-Risk)",
                                             "🔵 Clustering", "🩺 Full Diagnosis (multi-class)"])

    with tab1:
        section_title("Train All Classifiers")
        models = {
            "Naïve Bayes":      GaussianNB(),
            "KNN (k=5)":        KNeighborsClassifier(n_neighbors=5),
            "Decision Tree":    DecisionTreeClassifier(max_depth=6, random_state=42),
            "Random Forest":    RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boost":   GradientBoostingClassifier(n_estimators=100, random_state=42),
        }
        if st.button("🚀 Train All Models", width='stretch'):
            results = []
            prog = st.progress(0)
            for i, (name, model) in enumerate(models.items()):
                model.fit(X_train_sc, y_train)
                preds = model.predict(X_test_sc)
                results.append({
                    "Model": name,
                    "Accuracy": accuracy_score(y_test, preds),
                    "Precision": precision_score(y_test, preds, zero_division=0),
                    "Recall": recall_score(y_test, preds, zero_division=0),
                    "F1 Score": f1_score(y_test, preds, zero_division=0),
                })
                prog.progress((i+1) / len(models))
            prog.empty()
            st.session_state['ml_results'] = results
            st.session_state['trained_models'] = models

        if 'ml_results' in st.session_state:
            res_df = pd.DataFrame(st.session_state['ml_results'])
            res_df_fmt = res_df.copy()
            for c in ['Accuracy','Precision','Recall','F1 Score']:
                res_df_fmt[c] = (res_df[c]*100).round(1).astype(str) + '%'

            best_idx = res_df['F1 Score'].idxmax()
            st.dataframe(res_df_fmt.style.apply(
                lambda x: ['background: rgba(63,185,80,0.2)' if i==best_idx else '' for i in range(len(x))],
                axis=0), width='stretch', hide_index=True)

            success(f"Best Model: **{res_df.iloc[best_idx]['Model']}** "
                    f"(F1 = {res_df.iloc[best_idx]['F1 Score']*100:.1f}%)")

            col_a, col_b = st.columns(2)
            with col_a:
                fig_cmp = px.bar(res_df, x='Model', y=['Accuracy','Precision','Recall','F1 Score'],
                                 barmode='group', template=PLOTLY_TEMPLATE,
                                 color_discrete_sequence=COLORS["palette"])
                fig_cmp.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10),
                                       legend=dict(orientation='h',y=-0.2))
                st.plotly_chart(fig_cmp, width='stretch', theme=None)

            with col_b:
                section_title("Feature Importance — Random Forest")
                rf = st.session_state['trained_models']['Random Forest']
                fi = pd.DataFrame({'Feature': num_feat, 'Importance': rf.feature_importances_})
                fi = fi.sort_values('Importance', ascending=True)
                fig_fi = px.bar(fi, x='Importance', y='Feature', orientation='h',
                                color='Importance', color_continuous_scale='Viridis',
                                template=PLOTLY_TEMPLATE)
                fig_fi.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10),
                                      coloraxis_showscale=False)
                st.plotly_chart(fig_fi, width='stretch', theme=None)

    with tab2:
        section_title("📊 Confusion Matrix")
        if 'trained_models' not in st.session_state:
            warn("Please train the models first in the 'Train & Compare' tab.")
        else:
            chosen = st.selectbox("Select Model", list(st.session_state['trained_models'].keys()))
            model_sel = st.session_state['trained_models'][chosen]
            preds_sel = model_sel.predict(X_test_sc)
            cm = confusion_matrix(y_test, preds_sel)

            fig_cm = px.imshow(cm, text_auto=True,
                               labels=dict(x="Predicted", y="Actual"),
                               x=['Healthy','At Risk'], y=['Healthy','At Risk'],
                               color_continuous_scale='Blues',
                               template=PLOTLY_TEMPLATE)
            fig_cm.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=350, margin=dict(t=10,b=10,l=10,r=10))

            col_cm, col_stats = st.columns([1, 1])
            with col_cm:
                st.plotly_chart(fig_cm, width='stretch', theme=None)
            with col_stats:
                tn,fp2,fn2,tp = cm.ravel()
                stats_data = {
                    "True Positive (TP)":  int(tp),
                    "True Negative (TN)":  int(tn),
                    "False Positive (FP)": int(fp2),
                    "False Negative (FN)": int(fn2),
                    "Sensitivity (Recall)": f"{tp/(tp+fn2)*100:.1f}%",
                    "Specificity":         f"{tn/(tn+fp2)*100:.1f}%",
                    "PPV (Precision)":     f"{tp/(tp+fp2)*100:.1f}%",
                }
                for k, v in stats_data.items():
                    st.markdown(f"""
                    <div style='display:flex;justify-content:space-between;padding:4px 8px;
                    border-bottom:1px solid rgba(148,163,184,0.18)'>
                        <span style='color:#7c8797'>{k}</span>
                        <span style='color:#2dd4bf;font-weight:600'>{v}</span>
                    </div>""", unsafe_allow_html=True)

    with tab3:
        section_title("🎯 Live Patient Risk Prediction")
        if 'trained_models' not in st.session_state:
            warn("Please train the models first in the 'Train & Compare' tab.")
        else:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                p_age   = st.number_input("Age", 18, 90, 52, key="pred_age")
                p_bmi   = st.number_input("BMI", 15.0, 50.0, 30.5, key="pred_bmi")
                p_bps   = st.number_input("BP Systolic", 80, 220, 148, key="pred_bps")
                p_bpd   = st.number_input("BP Diastolic", 50, 130, 92, key="pred_bpd")
            with col_b:
                p_chol  = st.number_input("Cholesterol", 100, 400, 265, key="pred_chol")
                p_gluc  = st.number_input("Glucose", 70, 350, 190, key="pred_gluc")
                p_exer  = st.number_input("Exercise hrs/wk", 0.0, 14.0, 1.5, key="pred_exer")
                p_str   = st.slider("Stress Level", 1, 10, 7, key="pred_str")
            with col_c:
                p_slp   = st.number_input("Sleep Hours", 3.0, 12.0, 5.5, key="pred_slp")
                p_smk   = st.selectbox("Smoking", [0, 1], format_func=lambda x: "Yes" if x else "No", key="pred_smk")
                p_fh    = st.selectbox("Family History", [0, 1], format_func=lambda x: "Yes" if x else "No", key="pred_fh")
                p_alc   = st.number_input("Alcohol/week", 0, 14, 3, key="pred_alc")

            if st.button("🔬 Predict Risk", width='stretch'):
                patient = np.array([[p_age,p_bmi,p_bps,p_bpd,p_chol,p_gluc,p_exer,p_str,p_slp,p_smk,p_fh,p_alc]])
                patient_sc = scaler.transform(patient)

                preds_all = {}
                for mname, mobj in st.session_state['trained_models'].items():
                    prob = mobj.predict_proba(patient_sc)[0][1]
                    preds_all[mname] = prob

                avg_risk = np.mean(list(preds_all.values()))
                risk_color = "#2dd4bf" if avg_risk < 0.3 else "#f59e0b" if avg_risk < 0.6 else "#f43f5e"
                risk_label = "Low Risk" if avg_risk < 0.3 else "Moderate Risk" if avg_risk < 0.6 else "High Risk"

                st.markdown(f"""
                <div style='background:linear-gradient(135deg,{risk_color}22,{risk_color}11);
                border:2px solid {risk_color};border-radius:16px;padding:1.2rem;text-align:center;margin:1rem 0'>
                    <div style='color:{risk_color};font-size:2.2rem;font-weight:800'>{risk_label}</div>
                    <div style='color:{risk_color};font-size:1.1rem'>Ensemble Risk Score: {avg_risk*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)

                cols = st.columns(len(preds_all))
                for ci, (mname, prob) in enumerate(preds_all.items()):
                    cols[ci].metric(mname, f"{prob*100:.1f}%")

    with tab4:
        section_title("🔵 K-Means Clustering")
        info("Unsupervised learning discovers hidden patterns without labeled data.")

        n_clusters_requested = st.slider("Number of Clusters", 2, 6, 4)
        feat_x = st.selectbox("X-axis Feature", num_feat, index=num_feat.index('glucose_level'))
        feat_y = st.selectbox("Y-axis Feature", num_feat, index=num_feat.index('bmi'))

        X_cluster = df[num_feat].dropna()
        n_clusters = min(n_clusters_requested, max(2, len(X_cluster) - 1))
        if n_clusters < n_clusters_requested:
            warn(f"Only {len(X_cluster)} complete records available — using {n_clusters} clusters instead of {n_clusters_requested}.")
        scaler2 = StandardScaler()
        X_cl_sc = scaler2.fit_transform(X_cluster)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_cl_sc)

        cluster_df = X_cluster.copy()
        cluster_df['Cluster'] = cluster_labels.astype(str)
        cluster_df['Cluster'] = 'Cluster ' + cluster_df['Cluster']

        fig_cl = px.scatter(cluster_df, x=feat_x, y=feat_y, color='Cluster',
                            template=PLOTLY_TEMPLATE, opacity=0.7,
                            color_discrete_sequence=COLORS["palette"])
        centers_orig = scaler2.inverse_transform(kmeans.cluster_centers_)
        centers_df = pd.DataFrame(centers_orig, columns=num_feat)
        fig_cl.add_trace(go.Scatter(x=centers_df[feat_x], y=centers_df[feat_y],
                                     mode='markers', marker=dict(symbol='star',size=18,
                                     color='white',line=dict(width=2,color='black')),
                                     name='Centroids'))
        fig_cl.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=400, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig_cl, width='stretch', theme=None)

        success(f"K-Means identified {n_clusters} patient clusters. "
                f"Inertia (within-cluster variance): {kmeans.inertia_:.0f}")

    with tab5:
        section_title("🩺 Full Multi-Class Diagnosis Predictor")
        info("Everything above only predicts a binary *at-risk / not at-risk* flag. This tab trains a "
             "genuine **multi-class classifier** on the real `diagnosis` column, and gives a per-patient "
             "probability breakdown across every outcome present in the active dataset — the actual "
             "diagnostic task this platform is named for.")

        df_mc = df[num_feat + ['diagnosis']].dropna()
        X_mc = df_mc[num_feat]
        y_mc = df_mc['diagnosis']

        if y_mc.nunique() < 2:
            warn("The active dataset only has one diagnosis class, so a classifier can't be trained on it. "
                 "This can happen with a small or unbalanced custom upload — try a larger sample.")
        elif st.button("🚀 Train Multi-Class Model", width='stretch', key="train_mc"):
            Xmc_tr, Xmc_te, ymc_tr, ymc_te = safe_train_test_split(X_mc, y_mc, test_size=0.2, random_state=42)
            scaler_mc = StandardScaler()
            Xmc_tr_sc = scaler_mc.fit_transform(Xmc_tr)
            Xmc_te_sc = scaler_mc.transform(Xmc_te)

            clf_mc = RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight='balanced', random_state=42
            )
            clf_mc.fit(Xmc_tr_sc, ymc_tr)
            preds_mc = clf_mc.predict(Xmc_te_sc)

            st.session_state['mc_model'] = clf_mc
            st.session_state['mc_scaler'] = scaler_mc
            st.session_state['mc_classes'] = clf_mc.classes_
            st.session_state['mc_acc'] = accuracy_score(ymc_te, preds_mc)
            st.session_state['mc_f1'] = f1_score(ymc_te, preds_mc, average='weighted')
            st.session_state['mc_cm'] = confusion_matrix(ymc_te, preds_mc, labels=clf_mc.classes_)
            st.session_state['mc_test_dist'] = ymc_te.value_counts()

        if 'mc_model' not in st.session_state:
            warn("Click 'Train Multi-Class Model' above to fit the classifier on the real diagnosis labels.")
        else:
            col_acc, col_f1 = st.columns(2)
            n_classes = len(st.session_state['mc_classes'])
            col_acc.metric(f"Test Accuracy ({n_classes}-class)", f"{st.session_state['mc_acc']*100:.1f}%")
            col_f1.metric("Weighted F1 Score", f"{st.session_state['mc_f1']*100:.1f}%")
            test_dist = st.session_state['mc_test_dist']
            dist_str = ", ".join(f"{k}: {int(v)}" for k, v in test_dist.items())
            majority_label = test_dist.idxmax()
            info(f"Test set class balance — {dist_str}. A naive model that always guessed "
                 f"'{majority_label}' would score ~{test_dist.max()/test_dist.sum()*100:.0f}% accuracy, "
                 "so compare against that baseline, not just against 100%.")

            fig_cm5 = px.imshow(st.session_state['mc_cm'], text_auto=True,
                                x=list(st.session_state['mc_classes']), y=list(st.session_state['mc_classes']),
                                color_continuous_scale='Blues', template=PLOTLY_TEMPLATE,
                                labels=dict(x="Predicted", y="Actual"))
            fig_cm5.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=380, margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig_cm5, width='stretch', theme=None)

            st.markdown("---")
            section_title("Predict a Real Patient")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                q_age  = st.number_input("Age", 18, 90, 58, key="mc_age")
                q_bmi  = st.number_input("BMI", 15.0, 50.0, 29.0, key="mc_bmi")
                q_bps  = st.number_input("BP Systolic", 80, 220, 150, key="mc_bps")
                q_bpd  = st.number_input("BP Diastolic", 50, 130, 95, key="mc_bpd")
            with col_b:
                q_chol = st.number_input("Cholesterol", 100, 400, 270, key="mc_chol")
                q_gluc = st.number_input("Glucose", 70, 350, 230, key="mc_gluc")
                q_exer = st.number_input("Exercise hrs/wk", 0.0, 14.0, 1.0, key="mc_exer")
                q_str  = st.slider("Stress Level", 1, 10, 7, key="mc_str")
            with col_c:
                q_slp  = st.number_input("Sleep Hours", 3.0, 12.0, 5.5, key="mc_slp")
                q_smk  = st.selectbox("Smoking", [0, 1], format_func=lambda x: "Yes" if x else "No", key="mc_smk")
                q_fh   = st.selectbox("Family History", [0, 1], format_func=lambda x: "Yes" if x else "No", key="mc_fh")
                q_alc  = st.number_input("Alcohol/week", 0, 14, 4, key="mc_alc")

            if st.button("🔬 Run Full Diagnosis", width='stretch', key="predict_mc"):
                patient_vec = np.array([[q_age,q_bmi,q_bps,q_bpd,q_chol,q_gluc,q_exer,q_str,q_slp,q_smk,q_fh,q_alc]])
                patient_sc = st.session_state['mc_scaler'].transform(patient_vec)
                probs = st.session_state['mc_model'].predict_proba(patient_sc)[0]
                classes = st.session_state['mc_classes']
                order_idx = np.argsort(probs)[::-1]
                top_class = classes[order_idx[0]]
                top_prob = probs[order_idx[0]]

                dcolor = {"Healthy":"#2dd4bf","At Risk":"#f59e0b","Hypertension":"#f0883e",
                          "Heart Disease":"#f43f5e","Diabetic":"#a371f7"}.get(top_class, "#2dd4bf")
                st.markdown(f"""
                <div style='background:linear-gradient(135deg,{dcolor}22,{dcolor}11);
                border:2px solid {dcolor};border-radius:16px;padding:1.2rem;text-align:center;margin:1rem 0'>
                    <div style='color:{dcolor};font-size:2rem;font-weight:800'>{top_class}</div>
                    <div style='color:{dcolor};font-size:1.05rem'>Model Confidence: {top_prob*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)

                prob_df = pd.DataFrame({"Diagnosis": classes, "Probability": probs}).sort_values(
                    "Probability", ascending=True)
                fig_probs = px.bar(prob_df, x='Probability', y='Diagnosis', orientation='h',
                                   text=[f"{p*100:.1f}%" for p in prob_df['Probability']],
                                   color='Probability', color_continuous_scale='Viridis',
                                   template=PLOTLY_TEMPLATE)
                fig_probs.update_traces(textposition='outside')
                fig_probs.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=260, margin=dict(t=10,b=10,l=10,r=10),
                                        coloraxis_showscale=False, xaxis_tickformat='.0%')
                st.plotly_chart(fig_probs, width='stretch', theme=None)

                report_lines = [
                    "=" * 52,
                    "SYMPTOMATICA — PATIENT DIAGNOSTIC SUMMARY",
                    "(Synthetic demo data — not a real medical device)",
                    "=" * 52,
                    "",
                    f"Age: {q_age}   Sex input not collected in this form",
                    f"BMI: {q_bmi}   BP: {q_bps}/{q_bpd}   Cholesterol: {q_chol}   Glucose: {q_gluc}",
                    f"Exercise: {q_exer} hrs/wk   Sleep: {q_slp} hrs   Stress: {q_str}/10",
                    f"Smoking: {'Yes' if q_smk else 'No'}   Family History: {'Yes' if q_fh else 'No'}   "
                    f"Alcohol: {q_alc} drinks/wk",
                    "",
                    "-" * 52,
                    f"PREDICTED DIAGNOSIS: {top_class}  (confidence {top_prob*100:.1f}%)",
                    "-" * 52,
                    "",
                    "Full probability breakdown:",
                ] + [f"  {c:<16s}: {p*100:5.1f}%" for c, p in sorted(zip(classes, probs), key=lambda x: -x[1])] + [
                    "",
                    f"Model: Random Forest (200 trees), test accuracy {st.session_state['mc_acc']*100:.1f}%, "
                    f"weighted F1 {st.session_state['mc_f1']*100:.1f}% on held-out synthetic data.",
                    "",
                    "This report is generated from a student AI/ML coursework project using entirely",
                    "synthetic data. It is NOT a medical diagnosis and must not be used for real",
                    "clinical decisions.",
                ]
                report_text = "\n".join(report_lines)
                st.download_button(
                    "📄 Download Patient Report (.txt)",
                    data=report_text,
                    file_name=f"symptomatica_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    width='stretch'
                )

# ═══════════════════════════════════════════════════════════════
# MODULE 7 — DEEP LEARNING
# ═══════════════════════════════════════════════════════════════
elif page == "m7":
    header("🕸️", "Module 7: Deep Learning",
           "Feed Forward Networks, Computational Graphs, CNNs, RNNs, Kernel Machines & HMMs")
    df = get_dataset()

    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.svm import SVC

    tab1, tab2, tab3, tab4 = st.tabs(["🧠 Neural Network", "📐 Architecture Viz", "🔧 SVM / Kernel", "📈 Training Curves"])

    num_feat = ['age','bmi','bp_systolic','bp_diastolic','cholesterol',
                'glucose_level','exercise_hrs_week','stress_level','sleep_hours',
                'smoking','family_history','alcohol_per_week']
    df_dl = df[num_feat + ['at_risk_binary']].dropna()
    X_dl = df_dl[num_feat].values
    y_dl = df_dl['at_risk_binary'].values
    X_tr, X_te, y_tr, y_te = safe_train_test_split(X_dl, y_dl, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_te_sc  = sc.transform(X_te)

    with tab1:
        section_title("🧠 Multi-Layer Perceptron (Feed Forward Network)")
        info("A Feed Forward Neural Network passes data through layers of neurons with learned weights.")

        col_a, col_b = st.columns([1, 1.5])
        with col_a:
            hidden1  = st.slider("Neurons in Layer 1", 8, 128, 64)
            hidden2  = st.slider("Neurons in Layer 2", 4, 64, 32)
            hidden3  = st.slider("Neurons in Layer 3 (0 = skip)", 0, 32, 16)
            lr       = st.select_slider("Learning Rate", [0.001, 0.005, 0.01, 0.05, 0.1], value=0.01)
            max_iter = st.slider("Max Epochs", 50, 500, 200, step=50)
            activation = st.selectbox("Activation Function", ["relu","tanh","logistic"])

            hidden_layers = (hidden1, hidden2) if hidden3 == 0 else (hidden1, hidden2, hidden3)

            if st.button("⚡ Train Neural Network", width='stretch'):
                with st.spinner("Training..."):
                    mlp = MLPClassifier(hidden_layer_sizes=hidden_layers,
                                        activation=activation,
                                        learning_rate_init=lr,
                                        max_iter=max_iter,
                                        random_state=42,
                                        verbose=False)
                    mlp.fit(X_tr_sc, y_tr)
                    tr_preds = mlp.predict(X_tr_sc)
                    te_preds = mlp.predict(X_te_sc)

                    tr_acc = accuracy_score(y_tr, tr_preds)
                    te_acc = accuracy_score(y_te, te_preds)
                    te_f1  = f1_score(y_te, te_preds)

                    st.session_state['mlp_model']  = mlp
                    st.session_state['mlp_metrics'] = (tr_acc, te_acc, te_f1)

        with col_b:
            if 'mlp_metrics' in st.session_state:
                tr_acc, te_acc, te_f1 = st.session_state['mlp_metrics']
                mlp = st.session_state['mlp_model']

                m1, m2, m3 = st.columns(3)
                m1.metric("Train Accuracy", f"{tr_acc*100:.1f}%")
                m2.metric("Test Accuracy",  f"{te_acc*100:.1f}%")
                m3.metric("F1 Score",       f"{te_f1*100:.1f}%")

                # Loss curve
                loss_curve = mlp.loss_curve_
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(y=loss_curve, mode='lines',
                                               line=dict(color='#8b5cf6', width=2),
                                               name='Training Loss'))
                fig_loss.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=260,
                                        xaxis_title="Epoch", yaxis_title="Loss",
                                        margin=dict(t=10,b=10,l=10,r=10))
                st.plotly_chart(fig_loss, width='stretch', theme=None)

                success(f"Network converged in {len(loss_curve)} epochs. "
                        f"Final loss: {loss_curve[-1]:.4f}")
            else:
                info("Configure the network and click 'Train Neural Network' to see results.")
                # Show placeholder architecture
                st.markdown("""
                <div class='info-box'>
                Network Architecture:<br>
                Input (12) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(16, ReLU) → Output(1, Sigmoid)
                </div>""", unsafe_allow_html=True)

    with tab2:
        section_title("📐 Neural Network Architecture Visualization")
        info("Visualizing the computational graph of a feedforward network.")

        # Draw NN architecture
        layer_sizes = [4, 6, 5, 3, 2]
        layer_labels = ["Input\n(Features)","Hidden\nLayer 1","Hidden\nLayer 2","Hidden\nLayer 3","Output"]
        max_nodes = max(layer_sizes)

        fig_nn = go.Figure()
        node_positions = []

        for l_idx, (n_nodes, label) in enumerate(zip(layer_sizes, layer_labels)):
            x = l_idx / (len(layer_sizes)-1)
            y_start = (max_nodes - n_nodes) / (2 * max_nodes)
            positions = []
            for n_idx in range(n_nodes):
                y = y_start + n_idx / max_nodes
                positions.append((x, y))
            node_positions.append(positions)

            # Add label
            fig_nn.add_annotation(x=x, y=-0.08, text=label, showarrow=False,
                                   font=dict(size=10, color='#7c8797'))

        # Draw edges
        layer_colors = ["#8b5cf6","#8b5cf6","#a855f7","#ec4899"]
        for l_idx in range(len(node_positions)-1):
            color = layer_colors[l_idx % len(layer_colors)]
            for p1 in node_positions[l_idx]:
                for p2 in node_positions[l_idx+1]:
                    fig_nn.add_trace(go.Scatter(
                        x=[p1[0], p2[0], None], y=[p1[1], p2[1], None],
                        mode='lines', line=dict(color=color.replace('#','rgba(').replace('eea','238,234,0.15)') if 'eea' in color else f"rgba(139,92,246,0.15)", width=0.8),
                        showlegend=False
                    ))

        # Draw nodes
        node_cols = ["#2dd4bf","#8b5cf6","#8b5cf6","#a855f7","#2dd4bf"]
        for l_idx, (positions, col) in enumerate(zip(node_positions, node_cols)):
            fig_nn.add_trace(go.Scatter(
                x=[p[0] for p in positions], y=[p[1] for p in positions],
                mode='markers',
                marker=dict(size=28, color=col, line=dict(width=2, color='#0a0e1a')),
                showlegend=False
            ))

        fig_nn.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=380,
                              xaxis=dict(showgrid=False,zeroline=False,showticklabels=False,range=[-0.05,1.05]),
                              yaxis=dict(showgrid=False,zeroline=False,showticklabels=False,range=[-0.15,1.1]),
                              margin=dict(t=10,b=30,l=10,r=10))
        st.plotly_chart(fig_nn, width='stretch', theme=None)

        col_a, col_b, col_c = st.columns(3)
        col_a.markdown("""<div class='info-box'><b>Feedforward (MLP)</b><br>
        Used here for binary risk classification. Data flows input→hidden→output (no cycles).</div>""",
        unsafe_allow_html=True)
        col_b.markdown("""<div class='info-box'><b>Convolutional (CNN)</b><br>
        Would be used for ECG/MRI image analysis — detects local patterns in spatial data.</div>""",
        unsafe_allow_html=True)
        col_c.markdown("""<div class='info-box'><b>Recurrent (RNN/LSTM)</b><br>
        Used for sequential patient records over time — captures temporal dependencies.</div>""",
        unsafe_allow_html=True)

    with tab3:
        section_title("🔧 Support Vector Machine & Kernel Methods")
        info("SVMs find the maximum-margin hyperplane. Kernels map data to higher dimensions for non-linear separation.")

        col_a, col_b = st.columns(2)
        with col_a:
            kernel = st.selectbox("Kernel Function", ["rbf","linear","poly","sigmoid"])
            C_val  = st.select_slider("Regularization C", [0.01, 0.1, 1, 10, 100], value=1)

            if st.button("Train SVM", width='stretch'):
                with st.spinner("Training SVM..."):
                    svm = SVC(kernel=kernel, C=C_val, random_state=42, probability=True)
                    svm.fit(X_tr_sc, y_tr)
                    svm_preds = svm.predict(X_te_sc)
                    svm_acc = accuracy_score(y_te, svm_preds)
                    svm_f1  = f1_score(y_te, svm_preds)
                    n_sv = svm.support_vectors_.shape[0]

                    st.session_state['svm_results'] = (svm_acc, svm_f1, n_sv, kernel, C_val)

            if 'svm_results' in st.session_state:
                svm_acc, svm_f1, n_sv, k, c = st.session_state['svm_results']
                m1, m2, m3 = st.columns(3)
                m1.metric("Test Accuracy", f"{svm_acc*100:.1f}%")
                m2.metric("F1 Score",      f"{svm_f1*100:.1f}%")
                m3.metric("Support Vectors", str(n_sv))
                success(f"SVM ({k} kernel, C={c}) trained successfully!")

        with col_b:
            section_title("Kernel Comparison")
            kernels = ["linear","rbf","poly","sigmoid"]
            kernel_accs = []
            for kname in kernels:
                svm_k = SVC(kernel=kname, C=1, random_state=42)
                svm_k.fit(X_tr_sc[:300], y_tr[:300])
                kernel_accs.append(accuracy_score(y_te, svm_k.predict(X_te_sc)))

            fig_svm = px.bar(x=kernels, y=[a*100 for a in kernel_accs],
                             text=[f"{a*100:.1f}%" for a in kernel_accs],
                             color=kernel_accs, color_continuous_scale='Viridis',
                             template=PLOTLY_TEMPLATE,
                             labels={"x":"Kernel","y":"Accuracy %"})
            fig_svm.update_traces(textposition='outside')
            fig_svm.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=300, margin=dict(t=10,b=10,l=10,r=10),
                                   coloraxis_showscale=False)
            st.plotly_chart(fig_svm, width='stretch', theme=None)

        section_title("Hidden Markov Model — Patient State Transitions")
        info("HMMs model sequential patient health states. Each state emits observations (vitals) with certain probabilities.")

        states = ["Healthy","At Risk","Critical","Recovering"]
        trans = np.array([
            [0.80, 0.15, 0.03, 0.02],
            [0.20, 0.55, 0.20, 0.05],
            [0.05, 0.15, 0.60, 0.20],
            [0.40, 0.30, 0.10, 0.20],
        ])
        fig_hmm = px.imshow(trans, x=states, y=states, text_auto=True,
                            color_continuous_scale='YlOrRd', template=PLOTLY_TEMPLATE,
                            labels=dict(x="To State", y="From State", color="P(transition)"))
        fig_hmm.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig_hmm, width='stretch', theme=None)

    with tab4:
        section_title("📈 Deep Learning vs Traditional ML — Final Comparison")
        info("Accuracy, F1 and training time below are measured live on this session's held-out test "
             "split (20% of the data, same split used throughout this module) — not fixed reference numbers.")

        @st.cache_data(show_spinner="Training all models for comparison...")
        def compute_model_comparison(_X_tr, _y_tr, _X_te, _y_te):
            import time
            from sklearn.naive_bayes import GaussianNB
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.ensemble import RandomForestClassifier

            candidates = {
                "Naïve Bayes":          (GaussianNB(), "Traditional"),
                "KNN (k=5)":            (KNeighborsClassifier(n_neighbors=5), "Traditional"),
                "Decision Tree":        (DecisionTreeClassifier(max_depth=6, random_state=42), "Traditional"),
                "Random Forest":        (RandomForestClassifier(n_estimators=100, random_state=42), "Ensemble"),
                "SVM (RBF kernel)":     (SVC(kernel='rbf', C=1, random_state=42), "Kernel Method"),
                "Neural Network (MLP)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                                        random_state=42), "Deep Learning"),
            }
            rows = []
            for name, (model, mtype) in candidates.items():
                t0 = time.perf_counter()
                model.fit(_X_tr, _y_tr)
                train_time = time.perf_counter() - t0
                preds = model.predict(_X_te)
                rows.append({
                    "Model": name,
                    "Type": mtype,
                    "Accuracy": round(accuracy_score(_y_te, preds) * 100, 1),
                    "F1 Score": round(f1_score(_y_te, preds) * 100, 1),
                    "Train Time (s)": round(train_time, 4),
                })
            return pd.DataFrame(rows)

        comparison = compute_model_comparison(X_tr_sc, y_tr, X_te_sc, y_te)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_acc = px.bar(comparison, x='Model', y='Accuracy',
                             color='Type', text='Accuracy',
                             color_discrete_sequence=COLORS["palette"],
                             template=PLOTLY_TEMPLATE)
            fig_acc.update_traces(texttemplate='%{text}%', textposition='outside')
            fig_acc.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=30,l=10,r=10),
                                   xaxis_tickangle=-20, yaxis_title="Test Accuracy %")
            st.plotly_chart(fig_acc, width='stretch', theme=None)

        with col_b:
            section_title("Training Time (log scale)")
            fig_time = px.bar(comparison, x='Model', y='Train Time (s)',
                              color='Type', color_discrete_sequence=COLORS["palette"],
                              template=PLOTLY_TEMPLATE, log_y=True,
                              text=[f"{t:.3f}s" for t in comparison['Train Time (s)']])
            fig_time.update_traces(textposition='outside')
            fig_time.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0f1526", height=320, margin=dict(t=10,b=30,l=10,r=10),
                                    xaxis_tickangle=-20)
            st.plotly_chart(fig_time, width='stretch', theme=None)

        st.dataframe(
            comparison.style
                .format({"Accuracy": "{:.1f}%", "F1 Score": "{:.1f}%", "Train Time (s)": "{:.4f}"})
                .apply(gradient_colors, subset=['Accuracy']),
            width='stretch', hide_index=True
        )

        best_row = comparison.loc[comparison['F1 Score'].idxmax()]
        success(f"On this dataset and this train/test split, **{best_row['Model']}** scored highest "
                f"(F1 = {best_row['F1 Score']:.1f}%, Accuracy = {best_row['Accuracy']:.1f}%). "
                "Results can shift with a different random split, dataset size, or hyperparameters — "
                "that's expected and worth noting in a report, not a flaw.")
        info("General rule of thumb (not measured here): neural networks tend to need the most data and "
             "are the least directly interpretable, while Decision Trees and Naïve Bayes are the most "
             "transparent about *why* they reached a conclusion. Random Forest is often a good "
             "accuracy/interpretability compromise via feature importances.")
