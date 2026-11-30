"""
AI-HRM Strategic Analytics v5.0
Dashboard early warning turnover Gen Z berbasis Random Forest + TreeSHAP.
Prototipe Penelitian Hibah Kolaboratif UM.ID 2026.

Menjalankan lokal:   streamlit run app_hr_analytics.py
Konfigurasi akun:    lihat README.md (bagian Keamanan & Akun)
"""
import hashlib
import hmac
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from security import make_password_hash, verify_password
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict

# ==============================================================================
# 0. KONFIGURASI APLIKASI
# ==============================================================================
APP_VERSION = "5.1"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_CANDIDATES = [
    BASE_DIR / "data" / "Data Statistik deskriptif Gen Z.xlsx",
    BASE_DIR / "Data Statistik deskriptif Gen Z.xlsx",
]
RANDOM_STATE = 42
RISK_MODERATE = 0.35          # batas bawah kategori Moderate Risk
TI_THRESHOLD = 3.0            # label High Risk: rata-rata turnover intention > 3.0
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_SECONDS = 60
COLOR = {
    "primary": "#4F46E5",
    "accent": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "ink": "#0F172A",
    "muted": "#64748B",
    "line": "#E2E8F0",
}
RISK_COLORS = {"High Risk": COLOR["danger"], "Moderate Risk": COLOR["warning"], "Low Risk": COLOR["success"]}
# Sumber Google Sheets bersifat opsional dan TIDAK disimpan di kode.
# Isi di .streamlit/secrets.toml pada bagian [data] (gsheet_export_url), atau lewat env HRM_GSHEET_EXPORT_URL.
# Pastikan berkas sheet hanya dapat diakses akun yang berwenang.
# (3) Kode item yang skornya perlu dibalik, mis. ["WLB_1"]. Kosong sampai kuesioner asli dikonfirmasi.
REVERSE_ITEMS = []
SCALE_MIN, SCALE_MAX = 1, 5
MIN_ALPHA = 0.70
MIN_ITEM_TOTAL = 0.30
SURVEY_PUBLIC_URL = "https://dadanirwan465.github.io/GenZ_Pulse_Survei/"

st.set_page_config(
    page_title=f"AI-HRM Analytics v{APP_VERSION}",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 1. GAYA VISUAL (CSS)
# ==============================================================================
APP_CSS = """
<style>
:root {
  --primary: #4F46E5; --accent: #0EA5E9; --success: #10B981; --warning: #F59E0B;
  --danger: #EF4444; --ink: #0F172A; --muted: #64748B; --line: #E2E8F0; --card: #FFFFFF;
}
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.01em; }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%); }
section[data-testid="stSidebar"] * { color: #E2E8F0; }
section[data-testid="stSidebar"] .stRadio label p { font-weight: 600; font-size: 0.95rem; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }
section[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: rgba(255,255,255,0.06); }

/* Hero */
.hero { background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 45%, #0EA5E9 100%);
  border-radius: 20px; padding: 28px 32px; color: #FFFFFF; box-shadow: 0 14px 36px rgba(79,70,229,0.25);
  margin-bottom: 18px; position: relative; overflow: hidden; }
.hero:after { content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(255,255,255,0.10); }
.hero .eyebrow { display: inline-block; background: rgba(255,255,255,0.18); padding: 4px 12px;
  border-radius: 999px; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.02em; }
.hero h1 { color: #FFFFFF; font-size: 1.9rem; margin: 10px 0 6px 0; line-height: 1.2; }
.hero p { color: #E0E7FF; margin: 0; font-size: 1rem; max-width: 860px; }
.hero .tag { margin-top: 12px; font-weight: 700; color: #BAE6FD; font-size: 0.92rem; }

/* KPI cards */
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(15,23,42,0.04), 0 6px 18px rgba(15,23,42,0.05); height: 100%; }
.kpi-top { display: flex; justify-content: space-between; align-items: center; }
.kpi-label { color: var(--muted); font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-icon { width: 36px; height: 36px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem; background: #EEF2FF; }
.kpi-value { font-size: 1.75rem; font-weight: 800; color: var(--ink); margin-top: 8px; line-height: 1.1; }
.kpi-sub { font-size: 0.82rem; color: var(--muted); margin-top: 6px; }
.kpi.good .kpi-icon { background: #D1FAE5; } .kpi.warn .kpi-icon { background: #FEF3C7; }
.kpi.bad .kpi-icon { background: #FEE2E2; } .kpi.info .kpi-icon { background: #E0F2FE; }

/* Cards & callouts */
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px;
  box-shadow: 0 1px 2px rgba(15,23,42,0.04); margin-bottom: 14px; }
.card h4 { margin-top: 0; }
.step { border-top: 4px solid var(--primary); }
.step .num { display: inline-flex; width: 28px; height: 28px; border-radius: 50%; background: var(--primary);
  color: #FFF; align-items: center; justify-content: center; font-weight: 800; font-size: 0.9rem; }
.muted { color: var(--muted); font-size: 0.92rem; }
section[data-testid="stSidebar"] .pill-info { background: #E0E7FF !important; color: #3730A3 !important; }
section[data-testid="stSidebar"] .stButton > button { background: rgba(255,255,255,0.08); color: #F8FAFC;
  border: 1px solid rgba(255,255,255,0.25); }
section[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,0.16); }
.pill { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; }
.pill-high { background: #FEE2E2; color: #991B1B; }
.pill-mod { background: #FEF3C7; color: #92400E; }
.pill-low { background: #D1FAE5; color: #065F46; }
.pill-info { background: #E0E7FF; color: #3730A3; }
.result-box { border-radius: 16px; padding: 18px 20px; font-weight: 700; font-size: 1.02rem; margin: 6px 0 12px 0; }
.result-high { background: #FEE2E2; color: #991B1B; } .result-ok { background: #D1FAE5; color: #065F46; }
.result-mod { background: #FEF3C7; color: #92400E; }

/* Rekomendasi */
.rec { background: #FFFFFF; border: 1px solid var(--line); border-left: 5px solid var(--primary);
  border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }
.rec .rec-title { font-weight: 700; color: var(--ink); font-size: 0.95rem; }
.rec .rec-meta { font-size: 0.8rem; color: var(--muted); margin: 2px 0 6px 0; }
.rec .rec-strategy { font-weight: 700; color: var(--primary); font-size: 0.92rem; }
.rec .rec-desc { color: #334155; font-size: 0.9rem; margin: 4px 0 0 0; }


/* Wizard & Likert Cards */
.wizard-bar { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 18px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }
.wizard-meta { display: flex; justify-content: space-between; align-items: center;
  font-size: 0.85rem; font-weight: 700; color: var(--ink); margin-bottom: 8px; }
.wizard-pct { color: var(--primary); font-weight: 800; }
.construct-badge { display: inline-block; background: #EEF2FF; color: #4338CA;
  font-size: 0.78rem; font-weight: 700; padding: 4px 12px; border-radius: 999px; margin-bottom: 8px; }
.item-code { display: inline-block; background: #F1F5F9; color: #475569; font-weight: 800;
  font-size: 0.78rem; padding: 2px 8px; border-radius: 6px; margin-right: 6px; }
.item-prompt { font-weight: 700; color: var(--ink); font-size: 0.96rem; margin-bottom: 10px; line-height: 1.4; }
.likert-caption { font-size: 0.74rem; color: var(--muted); text-align: center; margin-top: -4px; line-height: 1.25; }

/* Login */
.st-key-login_box .stFormSubmitButton > button { background: #14365F; border: none; color: #FFFFFF; }
.st-key-login_box .stFormSubmitButton > button:hover { background: #0C2448; color: #FFFFFF; }
.st-key-login_box .stFormSubmitButton > button:focus:not(:active) { border-color: #0C2448; }
.login-hero { background: linear-gradient(160deg, #14365F 0%, #0C2448 100%); color: #FFFFFF;
  border-radius: 18px; padding: 28px 30px; box-shadow: 0 10px 30px rgba(12,36,72,0.18); margin-top: 0;
  text-align: center; }
.login-hero img { width: 112px; height: 112px; object-fit: cover; background: #FFFFFF;
  border-radius: 50%; padding: 4px; display: block; margin: 0 auto;
  box-shadow: 0 4px 14px rgba(0,0,0,0.22); }
.login-hero .univ-name { color: #FFFFFF; font-size: 1.08rem; font-weight: 800; margin-top: 12px; letter-spacing: 0.01em; }
.login-hero .univ-fac { color: #BAE6FD; font-size: 0.84rem; font-weight: 600; margin-top: 2px; }
.login-hero h2 { color: #FFFFFF !important; margin: 12px 0 4px 0; text-align: center; }
.login-hero .login-title { color: #9FD8FF; font-size: 1.02rem; font-weight: 800; margin-top: 14px; }
.login-hero .muted { color: #CBD5E1 !important; text-align: center; }
.login-hero .team { margin-top: 18px; color: #E2E8F0; font-size: 0.9rem; line-height: 1.5;
  border-top: 1px solid rgba(255,255,255,0.18); padding-top: 14px; text-align: center; }
.login-hero .team b { color: #FFFFFF; }
.login-hero .team span { color: #CBD5E1 !important; }
.login-wrap { max-width: 460px; margin: 4vh auto 0 auto; }

div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 600; }
.stButton > button[kind="primary"], .stFormSubmitButton > button { background: var(--primary); border: none; }
@media (max-width: 760px) { .hero h1 { font-size: 1.35rem; } .kpi-value { font-size: 1.4rem; } }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=COLOR["ink"]),
    margin=dict(l=10, r=20, t=10, b=10),
)

# ==============================================================================
# 2. AUTENTIKASI (HASH PBKDF2, TANPA PASSWORD DI KODE)
# ==============================================================================
DEMO_ACCOUNTS = {
    # Hanya untuk demo lokal. Aktif jika HRM_DEMO_MODE=1. Jangan dipakai di server produksi.
    "admin": ("admin123", "admin", "Administrator HR & Tim Peneliti"),
    "hr_manager": ("hrm2026", "admin", "Manajer SDM Mitra Perusahaan"),
    "user": ("user123", "user", "Karyawan Generasi Z (Peserta Asesmen)"),
    "genz01": ("genz2026", "user", "Responden Gen Z #01"),
}


def load_users():
    """Sumber akun: [users.<username>] di secrets, atau env HRM_USERS_JSON. Demo hanya bila diaktifkan."""
    users = {}
    try:
        for uname, rec in dict(st.secrets.get("users", {})).items():
            users[uname] = {
                "password_hash": str(rec["password_hash"]),
                "role": str(rec.get("role", "user")),
                "name": str(rec.get("name", uname)),
            }
    except Exception:
        users = {}
    raw_env = os.environ.get("HRM_USERS_JSON", "").strip()
    if not users and raw_env:
        try:
            for uname, rec in json.loads(raw_env).items():
                users[uname] = {
                    "password_hash": rec["password_hash"],
                    "role": rec.get("role", "user"),
                    "name": rec.get("name", uname),
                }
        except (ValueError, KeyError):
            users = {}
    if not users and demo_mode_enabled():
        for uname, (pwd, role, name) in DEMO_ACCOUNTS.items():
            users[uname] = {"password_hash": make_password_hash(pwd), "role": role, "name": name}
    return users


def demo_mode_enabled():
    return os.environ.get("HRM_DEMO_MODE", "0") == "1"


def gsheet_export_url():
    try:
        url = st.secrets["data"]["gsheet_export_url"]
    except Exception:
        url = os.environ.get("HRM_GSHEET_EXPORT_URL", "")
    return str(url).strip()


def render_login_page(users):
    st.session_state.setdefault("failed_attempts", 0)
    st.session_state.setdefault("locked_until", 0.0)
    left, right = st.columns([1.15, 1], gap="large")
    team_html = "".join(
        f'<div style="margin:4px 0;"><b>{name}</b><br><span class="muted" style="font-size:0.8rem;">{role}</span></div>'
        for name, role in RESEARCH_TEAM
    )
    with left:
        st.markdown(
            f"""
            <div class="login-hero">
              <img src="{logo_data_uri()}" alt="Logo Universitas Muhammadiyah Indonesia"/>
              <div class="univ-name">Universitas Muhammadiyah Indonesia</div>
              <div class="univ-fac">FEB - FTST - FPKH</div>
              <div class="login-title">Hibah Penelitian Kolaboratif Tahun 2026</div>
              <h2>AI-HRM Analytics</h2>
              <div class="muted">Sistem early warning turnover karyawan Generasi Z</div>
              <div class="team">{team_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Masuk ke sistem")
        st.caption("Pilih peran akses lalu masukkan kredensial akun Anda.")
        if not users:
            st.error(
                "Akun belum dikonfigurasi. Administrator perlu menambahkan akun di `secrets.toml` "
                "(lihat README bagian Keamanan & Akun)."
            )
            return
        with st.container(key="login_box"), st.form("login_form"):
            role_choice = st.radio(
                "Masuk sebagai",
                ["Admin HR / Peneliti", "Karyawan Gen Z"],
                horizontal=True,
            )
            username = st.text_input("Username", placeholder="contoh: hr_manager")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Masuk", type="primary", width="stretch")

        locked = time.time() < st.session_state["locked_until"]
        if locked:
            wait = int(st.session_state["locked_until"] - time.time())
            st.warning(f"Terlalu banyak percobaan gagal. Coba lagi dalam {wait} detik.")
            return
        if submitted:
            expected_role = "admin" if role_choice.startswith("Admin") else "user"
            rec = users.get(username.strip())
            if rec and verify_password(password, rec["password_hash"]) and rec["role"] == expected_role:
                st.session_state.update(
                    authenticated=True,
                    user_role=rec["role"],
                    username=username.strip(),
                    display_name=rec["name"],
                    failed_attempts=0,
                )
                st.rerun()
            else:
                st.session_state["failed_attempts"] += 1
                if st.session_state["failed_attempts"] >= MAX_LOGIN_ATTEMPTS:
                    st.session_state["locked_until"] = time.time() + LOCKOUT_SECONDS
                    st.session_state["failed_attempts"] = 0
                st.error("Username, password, atau jenis akun tidak cocok.")
        if demo_mode_enabled():
            # Hanya tampil jika HRM_DEMO_MODE=1, sehingga tidak muncul di server produksi.
            with st.expander("🔑 Lihat akun demo uji coba (prototipe)"):
                st.caption("Gunakan akun berikut untuk mencoba aplikasi. Akun ini hanya aktif dalam mode demo.")
                for uname, (pwd, role, name) in DEMO_ACCOUNTS.items():
                    label = "Admin HR / Peneliti" if role == "admin" else "Karyawan Gen Z"
                    st.markdown(f"**{label}** · username `{uname}` · password `{pwd}`")
            st.caption("Mode demo aktif (HRM_DEMO_MODE=1). Matikan sebelum dipublikasikan.")


# ==============================================================================
# 3. HELPER TAMPILAN
# ==============================================================================
def short_name(construct_label):
    return construct_label.split(" (")[0]


def kpi(label, value, sub="", icon="📌", tone=""):
    st.markdown(
        f"""
        <div class="kpi {tone}">
          <div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-icon">{icon}</span></div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_category(p, threshold):
    if p >= threshold:
        return "High Risk"
    if p >= RISK_MODERATE:
        return "Moderate Risk"
    return "Low Risk"


def risk_pill(category):
    cls = {"High Risk": "pill-high", "Moderate Risk": "pill-mod", "Low Risk": "pill-low"}.get(category, "pill-info")
    return f'<span class="pill {cls}">{category}</span>'


def gauge(prob, threshold, title="Risiko Turnover"):
    threshold = max(threshold, RISK_MODERATE)  # urutan langkah gauge harus naik
    color = COLOR["danger"] if prob >= threshold else (COLOR["warning"] if prob >= RISK_MODERATE else COLOR["success"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": title, "font": {"size": 14, "color": COLOR["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, RISK_MODERATE * 100], "color": "#D1FAE5"},
                    {"range": [RISK_MODERATE * 100, threshold * 100], "color": "#FEF3C7"},
                    {"range": [threshold * 100, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    fig.update_layout(**{**PLOT_LAYOUT, "margin": dict(l=32, r=32, t=44, b=0)}, height=260)
    return fig


def shap_bar(labels, values, title_x="Kontribusi SHAP (+ mendorong risiko, − menahan)"):
    colors = [COLOR["danger"] if v > 0 else COLOR["success"] for v in values]
    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h", marker_color=colors,
            text=[f"{v:+.4f}" for v in values], textposition="outside", cliponaxis=False,
        )
    )
    pad = max(float(np.max(np.abs(values))) * 0.3, 0.01) if len(values) else 0.01
    fig.update_layout(
        **PLOT_LAYOUT, height=max(260, 42 * len(labels) + 60),
        xaxis=dict(title=title_x, showgrid=True, gridcolor="#F1F5F9",
                   range=[min(0, float(np.min(values)) - pad), max(0, float(np.max(values)) + pad)] if len(values) else None),
        yaxis=dict(title=""),
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#334155")
    return fig


def rec_card(code, item_label, score, impact_pct, title_rec, desc_rec):
    st.markdown(
        f"""
        <div class="rec">
          <div class="rec-title">{item_label}</div>
          <div class="rec-meta">Skor saat ini {score}/5 &middot; kontribusi risiko +{impact_pct:.1f}%</div>
          <div class="rec-strategy">🎯 {title_rec}</div>
          <p class="rec-desc">{desc_rec}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
          <span class="eyebrow">{eyebrow}</span>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


LOGO_PATH = BASE_DIR / "assets" / "logo_umid.png"
BRAND_NAVY = "#14365F"
BRAND_NAVY_DARK = "#0C2448"
RESEARCH_TEAM = [
    ("Ria Marginingsih, S.E., M.B.A.", "Ketua Peneliti · Manajemen"),
    ("Dadan Irwan, S.T., M.Kom.", "Anggota · Teknik Komputer/IT"),
    ("Novita Dian Iva Prestiana, S.Psi., M.Psi., Psikolog", "Anggota · Psikologi"),
]


def logo_data_uri():
    import base64
    return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")


def default_data_path():
    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    return None



# ==============================================================================
# 3b. SKEMA, TEMPLATE, DAN PEMUATAN DATA (dari v4.4, tidak diubah)
# ==============================================================================
# 2. SKEMA KONSTRUK & ATURAN INTERVENSI HR
# ==============================================================================
FULL_SCHEMA_CONFIG = {
    'FK': {
        'name': 'Fleksibilitas Kerja',
        'role': 'predictor',
        'items': {
            'FK_1': 'FK_1: Kebebasan mengatur jadwal/jam kerja fleksibel',
            'FK_2': 'FK_2: Kemudahan akses kerja remote/hybrid',
            'FK_3': 'FK_3: Otonomi menentukan metode penyelesaian tugas',
            'FK_4': 'FK_4: Dukungan kebijakan perusahaan thd fleksibilitas'
        }
    },
    'WLB': {
        'name': 'Work-Life Balance',
        'role': 'predictor',
        'items': {
            'WLB_1': 'WLB_1: Pekerjaan tidak mengganggu kehidupan pribadi (WIPL-R)',
            'WLB_2': 'WLB_2: Kehidupan pribadi tidak mengganggu pekerjaan (PLIW-R)',
            'WLB_3': 'WLB_3: Pekerjaan memberi energi positif bg kehidupan pribadi',
            'WLB_4': 'WLB_4: Keseimbangan waktu kerja, keluarga & pengembangan diri'
        }
    },
    'KK': {
        'name': 'Kepuasan Kerja',
        'role': 'predictor',
        'items': {
            'KK_1': 'KK_1: Puas dengan pekerjaan saat ini secara keseluruhan',
            'KK_2': 'KK_2: Puas dengan sistem penghargaan & kompensasi',
            'KK_3': 'KK_3: Puas dengan sistem kerja & peluang promosi adil',
            'KK_4': 'KK_4: Puas dengan dukungan atasan & rekan kerja'
        }
    },
    'KO': {
        'name': 'Komitmen Organisasi',
        'role': 'predictor',
        'items': {
            'KO_1': 'KO_1: Keterikatan emosional & kebanggaan thd organisasi',
            'KO_2': 'KO_2: Kesesuaian nilai personal dengan nilai organisasi',
            'KO_3': 'KO_3: Komitmen bertahan karena penghargaan & benefit layak',
            'KO_4': 'KO_4: Loyalitas & rasa tanggung jawab moral thd organisasi'
        }
    },
    'MW': {
        'name': 'Meaningful Work',
        'role': 'predictor',
        'items': {
            'MW_1': 'MW_1: Merasakan makna positif dalam pekerjaan',
            'MW_2': 'MW_2: Pekerjaan membantu memahami tujuan hidup',
            'MW_3': 'MW_3: Pekerjaan memberi dampak baik bg masyarakat luas',
            'MW_4': 'MW_4: Pekerjaan selaras dengan potensi & pertumbuhan diri'
        }
    },
    'TI': {
        'name': 'Turnover Intention',
        'role': 'target',
        'items': {
            'TI_1': 'TI_1: Sering mempertimbangkan meninggalkan perusahaan',
            'TI_2': 'TI_2: Niat keluar dari organisasi dalam waktu dekat',
            'TI_3': 'TI_3: Aktif mencari peluang karier di perusahaan lain',
            'TI_4': 'TI_4: Menurunnya usaha kerja karena rencana pindah kerja'
        }
    }
}

BASELINE_LABELS = {
    'V1_1': 'V1_1: Terikat emosional dg perusahaan',
    'V1_2': 'V1_2: Meyakini nilai-nilai perusahaan',
    'V1_3': 'V1_3: Bangga menceritakan perusahaan',
    'V1_4': 'V1_4: Bertahan krn penghasilan penting',
    'V1_5': 'V1_5: Rugi finansial jika keluar',
    'V1_6': 'V1_6: Bergantung pd gaji & tunjangan',
    'V1_7': 'V1_7: Keterikatan kontrak kerja',
    'V1_8': 'V1_8: Belum banyak berkontribusi (Reverse)',
    'V1_9': 'V1_9: Kewajiban balas budi ke perusahaan',
    'V2_1': 'V2_1: Bersemangat menyelesaikan pekerjaan',
    'V2_2': 'V2_2: Antusiasme & fokus tinggi bekerja',
    'V2_3': 'V2_3: Bangga dengan pekerjaan saat ini',
    'V2_4': 'V2_4: Bangga dg dedikasi untuk perusahaan',
    'V2_5': 'V2_5: Antusias membangun ide kemajuan',
    'V2_6': 'V2_6: Fokus mendalam hingga sulit beralih',
    'V2_7': 'V2_7: Waktu terasa cepat saat bekerja',
    'V3_1': 'V3_1: Puas dengan pekerjaan saat ini',
    'V3_2': 'V3_2: Puas dg sistem penghargaan perusahaan',
    'V3_3': 'V3_3: Puas dg sistem kerja perusahaan',
    'V3_4': 'V3_4: Gaji sesuai standar berlaku',
    'V3_5': 'V3_5: Upah mencukupi kebutuhan hidup layak',
    'V3_6': 'V3_6: Kenaikan jabatan sesuai prosedur',
    'V3_7': 'V3_7: Kesempatan promosi berkembang adil',
    'V3_8': 'V3_8: Interaksi baik dengan rekan kerja',
    'V3_9': 'V3_9: Diterima kelompok tanpa dibedakan',
    'V3_10': 'V3_10: Dukungan atasan tingkatkan prestasi',
    'V3_11': 'V3_11: Arahan & petunjuk jelas dari atasan'
}

INTERVENTION_RULES = {
    'FK_1': ("Kebijakan Jam Kerja Fleksibel (Flextime)", "Terapkan core working hours dengan fleksibilitas jam mulai/selesai kerja untuk meningkatkan otonomi Gen Z."),
    'FK_2': ("Skema Kerja Hybrid Terstruktur", "Fasilitasi opsi remote/hybrid working berbasis capaian output untuk peran yang memungkinkan."),
    'FK_3': ("Pemberian Otonomi Metode Kerja (SDT Autonomy)", "Kurangi micromanagement; berikan ruang bagi karyawan Gen Z merancang cara kerja paling efektif."),
    'FK_4': ("Sosialisasi & Konsistensi Kebijakan Fleksibilitas", "Pastikan manajer lini menerapkan kebijakan fleksibilitas secara adil tanpa bias penilaian kinerja."),
    'WLB_1': ("Audit Beban Kerja & Right to Disconnect", "Batasi komunikasi kerja di luar jam operasional dan redistribusi beban kerja tim yang berlebih."),
    'WLB_2': ("Program Konseling & Dukungan Kesejahteraan (EAP)", "Sediakan dukungan fleksibilitas darurat atau program well-being untuk mengelola tuntutan pribadi."),
    'WLB_3': ("Penguatan Sinergi Kerja-Kehidupan", "Kembangkan program pengembangan diri yang bermanfaat bagi karier sekaligus kehidupan personal."),
    'WLB_4': ("Evaluasi Keseimbangan Waktu & Cuti Berkala", "Dorong pemanfaatan hak cuti serta rotasi beban proyek puncak agar tidak terjadi burnout kronis."),
    'KK_1': ("Redesain Peran & Kesesuaian Tugas", "Lakukan stay interview untuk mengevaluasi aspek pekerjaan harian yang menurunkan kepuasan."),
    'KK_2': ("Evaluasi Sistem Total Rewards & Pengakuan", "Kombinasikan insentif berbasis kinerja dengan apresiasi instan (peer-to-peer recognition)."),
    'KK_3': ("Transparansi Jenjang Karier & Promosi Adil", "Susun peta jalur karier (career path) yang jelas dan berbasis kompetensi terukur."),
    'KK_4': ("Coaching Kepemimpinan Suportif bagi Atasan", "Latih manajer lini menerapkan gaya kepemimpinan coaching & mentoring yang empatik."),
    'KO_1': ("Penguatan Keterikatan Emosional & Budaya Inklusif", "Libatkan karyawan dalam proyek lintas fungsi yang memperkuat rasa memiliki (sense of belonging)."),
    'KO_2': ("Penyelarasan Nilai Organisasi (Value Alignment)", "Komunikasikan dampak sosial dan nilai etis perusahaan yang relevan dengan aspirasi Gen Z."),
    'KO_3': ("Benchmarking Paket Kompensasi & Benefit", "Tinjau daya saing gaji dan tunjangan fleksibel (flexible benefits) sesuai kebutuhan Gen Z."),
    'KO_4': ("Program Mentoring & Dukungan Pengembangan", "Bangun hubungan timbal balik positif melalui investasi pelatihan dan sertifikasi kompetensi."),
    'MW_1': ("Sesi Impact Mapping & Kebermaknaan Tugas", "Hubungkan secara eksplisit tugas harian karyawan dengan dampak nyata bagi pengguna/organisasi."),
    'MW_2': ("Job Crafting & Perencanaan Makna Karier", "Fasilitasi penyesuaian peran agar selaras dengan minat, kekuatan, dan tujuan jangka panjang."),
    'MW_3': ("Proyek Sosial & Greater Good Initiative", "Libatkan karyawan dalam inisiatif keberlanjutan (SDGs) atau proyek berdampak sosial perusahaan."),
    'MW_4': ("Akselerasi Kompetensi & Mastery (SDT Competence)", "Berikan tantangan kerja bertahap disertai umpan balik konstruktif untuk memicu pertumbuhan diri."),
    'V1_8': ("Penguatan Meaningfulness & Onboarding Kontribusi", "Adakan sesi 1-on-1 feedback dan pemetaan dampak proyek (impact mapping) agar Gen Z melihat kontribusi nyatanya."),
    'V1_1': ("Pembangunan Keterikatan Emosional & Budaya", "Libatkan karyawan dalam proyek lintas fungsi dan komunitas internal yang selaras dengan nilai personal."),
    'V1_9': ("Program Pengembangan & Dukungan Timbal Balik", "Berikan dukungan pengembangan kompetensi yang meningkatkan rasa dihargai secara timbal balik."),
    'V2_6': ("Audit Beban Kerja & Pencegahan Burnout (WLB)", "Skor penyerapan ekstrem terdeteksi; evaluasi distribusi beban kerja dan batasi komunikasi di luar jam kerja."),
    'V2_3': ("Job Crafting & Pengayaan Peran (Autonomy)", "Berikan ruang otonomi untuk merancang metode kerja guna menumbuhkan kebanggaan atas peran."),
    'V3_3': ("Evaluasi Sistem Kerja & Fleksibilitas", "Tinjau ulang alur kerja birokratis; pertimbangkan skema hybrid/flexible working yang adaptif."),
    'V3_2': ("Redesain Sistem Penghargaan (Total Rewards)", "Kombinasikan penghargaan finansial berbasis kinerja dengan pengakuan non-finansial instan."),
    'V3_4': ("Peninjauan Kesetaraan Kompensasi (Benchmarking)", "Lakukan audit struktur gaji terhadap standar industri/UMR setempat."),
    'V3_10': ("Coaching Kepemimpinan Suportif bagi Atasan", "Latih manajer lini untuk menerapkan gaya coaching dan mentoring berkala.")
}

# ==============================================================================
# 3. FUNGSI TEMPLATE EXCEL & PEMROSESAN DATA
# ==============================================================================
def generate_full_template_excel():
    cols = ['Res', 'Departemen', 'Usia', 'Masa_Kerja_Tahun']
    mapping_rows = []
    for prefix, cfg in FULL_SCHEMA_CONFIG.items():
        for code, desc in cfg['items'].items():
            cols.append(code)
            mapping_rows.append({
                'Kode Item': code,
                'Konstruk': cfg['name'],
                'Peran Variabel': 'Prediktor (X)' if cfg['role'] == 'predictor' else 'Target (Y)',
                'Pernyataan Indikator': desc
            })
    np.random.seed(42)
    sample_rows = []
    depts = ['IT & Digital', 'Marketing', 'Operasional', 'Finance', 'HR & GA']
    for i in range(1, 21):
        row = {
            'Res': f'R{i:03d}',
            'Departemen': depts[i % len(depts)],
            'Usia': int(np.random.randint(22, 28)),
            'Masa_Kerja_Tahun': round(float(np.random.uniform(0.5, 4.0)), 1)
        }
        high_risk = (i % 3 == 0)
        for prefix, cfg in FULL_SCHEMA_CONFIG.items():
            for code in cfg['items'].keys():
                if cfg['role'] == 'predictor':
                    row[code] = int(np.random.randint(1, 3)) if high_risk else int(np.random.randint(4, 6))
                else:
                    row[code] = int(np.random.randint(4, 6)) if high_risk else int(np.random.randint(1, 3))
        sample_rows.append(row)

    df_template = pd.DataFrame(sample_rows)[cols]
    df_mapping = pd.DataFrame(mapping_rows)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df_template.to_excel(writer, sheet_name='Data_Survei_GenZ', index=False)
        df_mapping.to_excel(writer, sheet_name='Pemetaan_Konstruk', index=False)
    return buffer.getvalue()

import urllib.request

@st.cache_data(ttl=60)
def load_and_clean_data(uploaded_file=None):
    if uploaded_file is None and default_data_path() is None:
        raise FileNotFoundError("Data bawaan tidak ditemukan di folder data/.")
    source = uploaded_file if uploaded_file is not None else default_data_path()
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=20) as resp:
            source = io.BytesIO(resp.read())
    xls = pd.ExcelFile(source)
    preferred_sheets = ['Data_Survei_GenZ', 'book tabulasi (hanya Gen Z)']
    sheet = next((s for s in preferred_sheets if s in xls.sheet_names), xls.sheet_names[0])
    df = pd.read_excel(xls, sheet_name=sheet)

    if 'Res' not in df.columns:
        df.insert(0, 'Res', [f'R{i+1}' for i in range(len(df))])

    cols_set = set(df.columns)
    has_full_schema = any(c.startswith('FK_') for c in cols_set) and any(c.startswith('MW_') for c in cols_set) and any(c.startswith('TI_') for c in cols_set)

    if has_full_schema:
        schema_mode = "FULL_PROPOSAL"
        schema_label = "Skema Full Proposal (Fleksibilitas, WLB, Kepuasan, Komitmen, Meaningful Work → Turnover)"
        predictor_groups, feature_cols, item_labels = {}, [], {}
        for prefix in ['FK', 'WLB', 'KK', 'KO', 'MW']:
            matched = sorted([c for c in df.columns if c.startswith(f'{prefix}_')], key=lambda x: int(x.split('_')[1]))
            if matched:
                predictor_groups[FULL_SCHEMA_CONFIG[prefix]['name']] = matched
                feature_cols.extend(matched)
                for m in matched:
                    item_labels[m] = FULL_SCHEMA_CONFIG[prefix]['items'].get(m, m)
        target_cols = sorted([c for c in df.columns if c.startswith('TI_')], key=lambda x: int(x.split('_')[1]))
    else:
        schema_mode = "BASELINE_V1_V4"
        schema_label = "Skema Dataset Baseline Awal (Komitmen V1, Engagement V2, Kepuasan V3 → Turnover V4)"
        v1 = [f'V1_{i}' for i in range(1, 10) if f'V1_{i}' in cols_set]
        v2 = [f'V2_{i}' for i in range(1, 8) if f'V2_{i}' in cols_set]
        v3 = [f'V3_{i}' for i in range(1, 12) if f'V3_{i}' in cols_set]
        v4 = [f'V4_{i}' for i in range(1, 10) if f'V4_{i}' in cols_set]
        predictor_groups = {'Komitmen Organisasional (V1)': v1, 'Work Engagement (V2)': v2, 'Kepuasan Kerja (V3)': v3}
        feature_cols = v1 + v2 + v3
        target_cols = v4
        item_labels = {c: BASELINE_LABELS.get(c, c) for c in feature_cols}

    all_items = feature_cols + target_cols
    for code in REVERSE_ITEMS:
        if code in df.columns:
            df[code] = SCALE_MIN + SCALE_MAX - pd.to_numeric(df[code], errors='coerce')  # skor = min + max - x
    # Straightlining: jawaban identik di semua item (sama dengan skrip validasi_data.py)
    straight = df[all_items].nunique(axis=1) == 1
    df['row_std'] = df[all_items].std(axis=1)
    df_clean = df[~straight].copy().reset_index(drop=True)
    removed_count = len(df) - len(df_clean)

    construct_means = {}
    for g_name, g_cols in predictor_groups.items():
        short_col = f"Mean_{g_name.split(' (')[0]}"
        df_clean[short_col] = df_clean[g_cols].mean(axis=1)
        construct_means[g_name] = short_col

    df_clean['Mean_Target_Turnover'] = df_clean[target_cols].mean(axis=1)
    df_clean['Target_HighRisk'] = (df_clean['Mean_Target_Turnover'] > 3.0).astype(int)

    return {
        'df': df_clean,
        'removed': removed_count,
        'schema_mode': schema_mode,
        'schema_label': schema_label,
        'predictor_groups': predictor_groups,
        'feature_cols': feature_cols,
        'target_cols': target_cols,
        'item_labels': item_labels,
        'construct_means': construct_means
    }



# ==============================================================================
# 4. MODEL: RANDOM FOREST + TREESHAP (DENGAN SKOR OUT-OF-FOLD)
# ==============================================================================
def _shap_class1(explainer, X):
    """Ambil nilai SHAP untuk kelas 1 (risiko tinggi) dan baseline-nya, lintas format versi shap."""
    raw = explainer.shap_values(X)
    ev = np.atleast_1d(explainer.expected_value)
    if isinstance(raw, list):
        return np.asarray(raw[1]), float(ev[1])
    if raw.ndim == 3:
        return raw[:, :, 1], float(ev[1])
    return np.asarray(raw), float(ev[-1])


@st.cache_resource(show_spinner="Melatih model AI dan menghitung penjelasan XAI...")
def train_model(df_clean, feature_cols):
    X = df_clean[feature_cols]
    y = df_clean["Target_HighRisk"]
    if y.nunique() < 2:
        return None

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3 if len(df_clean) < 100 else 4,
        random_state=RANDOM_STATE,
    )
    n_splits = min(5, int(y.value_counts().min()))
    metrics = {"auc": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    probs_oof = None
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        cv_res = cross_validate(rf, X, y, cv=cv, scoring=["roc_auc", "f1", "precision", "recall"])
        metrics = {
            "auc": float(cv_res["test_roc_auc"].mean()),
            "f1": float(cv_res["test_f1"].mean()),
            "precision": float(cv_res["test_precision"].mean()),
            "recall": float(cv_res["test_recall"].mean()),
        }
        # Skor out-of-fold: setiap responden diprediksi oleh model yang TIDAK melihat dirinya.
        probs_oof = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]

    rf.fit(X, y)
    explainer = shap.TreeExplainer(rf)
    shap_vals, base_val = _shap_class1(explainer, X)
    probs_full = rf.predict_proba(X)[:, 1]
    return {
        "model": rf,
        "explainer": explainer,
        "shap_vals": shap_vals,
        "base_val": base_val,
        "probs_full": probs_full,
        "probs_oof": probs_oof if probs_oof is not None else probs_full,
        "metrics": metrics,
        "n_splits": n_splits,
    }


@st.cache_resource(show_spinner="Membandingkan beberapa model...")
def compare_models(df_clean, feature_cols):
    X = df_clean[feature_cols]
    y = df_clean["Target_HighRisk"]
    if y.nunique() < 2:
        return None
    n_splits = min(5, int(y.value_counts().min()))
    if n_splits < 2:
        return None
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Regresi logistik": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "Random Forest (dipakai di dashboard)": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=3 if len(df_clean) < 100 else 4, random_state=RANDOM_STATE),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=RANDOM_STATE),
    }
    rows = []
    for name, est in models.items():
        res = cross_validate(est, X, y, cv=cv, scoring=["roc_auc", "f1", "precision", "recall"])
        rows.append({
            "Model": name,
            "ROC-AUC": res["test_roc_auc"].mean(),
            "SD AUC": res["test_roc_auc"].std(),
            "F1": res["test_f1"].mean(),
            "Precision": res["test_precision"].mean(),
            "Recall": res["test_recall"].mean(),
        })
    return pd.DataFrame(rows), n_splits


def render_model_comparison(ctx):
    with st.container(border=True):
        st.markdown("##### Perbandingan model (validasi silang yang sama)")
        out = compare_models(ctx["df"], ctx["feature_cols"])
        if out is None:
            st.info("Perbandingan tidak tersedia: label hanya memiliki satu kelas atau data terlalu sedikit.")
            return
        table, n_splits = out
        st.caption(f"{n_splits} lipatan stratified, tanpa penyetelan hiperparameter. Model dengan AUC tertinggi "
                   "belum tentu layak dipakai; pertimbangkan juga kemudahan penjelasan.")
        st.dataframe(table.round(3), hide_index=True, width="stretch")


def cronbach_alpha(m):
    """Cronbach alpha untuk DataFrame item (baris = responden, kolom = item). Sama dengan skrip validasi."""
    k = m.shape[1]
    if k < 2 or m.shape[0] < 3:
        return float("nan")
    total_var = m.sum(axis=1).var(ddof=1)
    if total_var == 0 or np.isnan(total_var):
        return float("nan")
    item_var = m.var(ddof=1).sum()
    return k / (k - 1) * (1 - item_var / total_var)


def item_reliability(m):
    rows = []
    for col in m.columns:
        rest = m.drop(columns=col)
        citc = m[col].corr(rest.sum(axis=1)) if len(rest.columns) else float("nan")
        aid = cronbach_alpha(rest) if len(rest.columns) >= 2 else float("nan")
        rows.append({"Item": col, "Korelasi item-total": citc, "Alpha jika item dihapus": aid})
    return pd.DataFrame(rows)


def page_validitas(ctx):
    df = ctx["df"]
    page_header("Validitas & Reliabilitas", "Seberapa konsisten setiap konstruk?",
                "Konsistensi internal (Cronbach alpha) dan korelasi item-total, dihitung pada responden valid setelah pembersihan.")
    blocks = list(ctx["predictor_groups"].items()) + [("Turnover Intention", ctx["target_cols"])]
    summary = []
    for name, cols in blocks:
        m = df[cols].astype(float)
        alpha = cronbach_alpha(m)
        rel = item_reliability(m)
        weak = rel.loc[rel["Korelasi item-total"] < MIN_ITEM_TOTAL, "Item"].tolist()
        summary.append({
            "Konstruk": name,
            "Jumlah item": len(cols),
            "Cronbach alpha": round(alpha, 3) if alpha == alpha else None,
            "Status": "Baik" if alpha == alpha and alpha >= MIN_ALPHA else "Perhatikan",
            "Item korelasi rendah": ", ".join(weak) if weak else "-",
        })
        with st.expander(f"Detail item: {name}"):
            st.dataframe(rel.round(3), hide_index=True, width="stretch")
    st.markdown("#### Ringkasan per konstruk")
    st.caption(f"Ambang: alpha ≥ {MIN_ALPHA:.2f} dan korelasi item-total ≥ {MIN_ITEM_TOTAL:.2f}.")
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    st.caption("Item yang dibalik (REVERSE_ITEMS) sudah dihitung dalam arah skor yang dipakai model.")


def predict_full(model_pkg, feature_frame):
    return float(model_pkg["model"].predict_proba(feature_frame)[0, 1])


# ==============================================================================
# 5. HALAMAN-HALAMAN DASHBOARD
# ==============================================================================
def page_beranda(ctx):
    df, model_pkg, thr = ctx["df"], ctx["model"], ctx["threshold"]
    high_mask = df["Prob_Turnover"] >= thr
    high_n = int(high_mask.sum())
    high_pct = high_n / len(df) * 100
    cm = list(ctx["construct_means"].items())
    page_header(
        ctx["mode_badge"],
        "Early Warning Risiko Turnover Intention Gen Z",
        "Pantau pengalaman kerja Gen Z secara berkala: kenali pendorong risiko keluar, lalu rancang intervensi yang tepat sasaran.",
    )
    st.caption(ctx["schema_label"])
    if ctx["schema_mode"] != "FULL_PROPOSAL":
        st.warning(
            "Dataset ini memakai skema V1–V4, bukan skema proposal (FK, WLB, KK, KO, MW → TI). "
            "Meaningful work sebagai mediator tidak tersedia pada skema ini. Pemetaan V1–V4 perlu dikonfirmasi tim peneliti."
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Responden valid", f"{len(df)}", f"{ctx['removed']} responden straightlining dikeluarkan", "👥", "info")
    with c2:
        kpi("Terdeteksi High Risk", f"{high_n}", f"{high_pct:.1f}% dari responden valid (ambang {thr*100:.0f}%)",
            "🚨", "bad" if high_pct >= 25 else "warn")
    with c3:
        name_a, col_a = cm[0] if cm else ("-", None)
        val_a = df[col_a].mean() if col_a else float("nan")
        kpi(f"Rata-rata {short_name(name_a)}", f"{val_a:.2f}", "Skala 1 - 5", "🌟", "good")
    with c4:
        kpi("Akurasi model (ROC-AUC)", f"{model_pkg['metrics']['auc']:.3f}",
            f"Validasi silang {model_pkg['n_splits']} lipatan", "🤖", "good")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("#### Mulai dari sini")
    s1, s2, s3 = st.columns(3)
    steps = [
        ("1", "Pantau watchlist", "Lihat siapa yang berada di kategori High atau Moderate Risk, lalu unduh daftarnya."),
        ("2", "Diagnosis individu", "Pahami faktor pendorong dan penahan pada satu karyawan, beserta rekomendasi intervensinya."),
        ("3", "Uji skenario", "Gunakan simulator untuk melihat seberapa besar intervensi tertentu bisa menurunkan risiko."),
    ]
    for col, (num, title, desc) in zip([s1, s2, s3], steps):
        with col:
            st.markdown(
                f"""<div class="card step"><span class="num">{num}</span>
                <h4 style="margin:10px 0 4px 0;">{title}</h4><div class="muted">{desc}</div></div>""",
                unsafe_allow_html=True,
            )

    if len(df) < 100:
        st.warning(
            f"Hanya {len(df)} responden valid. Metrik validasi dan peringkat risiko belum stabil. "
            "Gunakan sampel yang lebih besar sebelum mengambil keputusan. Berkas template berisi data contoh sintetis."
        )
    st.info(
        "Skor risiko pada watchlist berasal dari validasi silang (out-of-fold), sehingga mencerminkan kemampuan "
        "prediksi pada responden yang tidak dipakai melatih model. Hasil ini adalah alat bantu, bukan keputusan kepegawaian."
    )


def page_ringkasan(ctx):
    df, model_pkg, feature_cols = ctx["df"], ctx["model"], ctx["feature_cols"]
    item_labels = ctx["item_labels"]
    page_header("Ringkasan Populasi", "Apa yang paling mendorong turnover?",
                "Faktor yang paling berpengaruh di seluruh responden, serta sebaran tingkat risikonya.")

    mean_abs = np.abs(model_pkg["shap_vals"]).mean(axis=0)
    imp = pd.DataFrame({"Indikator": [item_labels[c] for c in feature_cols], "Pengaruh": mean_abs})
    imp = imp.sort_values("Pengaruh", ascending=True).tail(10)

    left, right = st.columns([1.25, 1])
    with left:
        with st.container(border=True):
            st.markdown("##### Top 10 faktor paling berpengaruh")
            st.caption("Rata-rata besar kontribusi SHAP. Semakin panjang batang, semakin besar pengaruhnya terhadap prediksi.")
            fig = go.Figure(go.Bar(
                x=imp["Pengaruh"], y=imp["Indikator"], orientation="h",
                marker=dict(color=imp["Pengaruh"], colorscale=[[0, "#A5B4FC"], [1, COLOR["primary"]]]),
                text=[f"{v:.4f}" for v in imp["Pengaruh"]], textposition="outside", cliponaxis=False,
            ))
            fig.update_layout(**PLOT_LAYOUT, height=440,
                              xaxis=dict(title="Mean |SHAP|", gridcolor="#F1F5F9",
                                         range=[0, float(imp["Pengaruh"].max()) * 1.3]),
                              yaxis=dict(title=""))
            st.plotly_chart(fig, width="stretch")

    with right:
        with st.container(border=True):
            st.markdown("##### Sebaran kategori risiko")
            cats = df["Kategori_Risiko"].value_counts().reindex(["High Risk", "Moderate Risk", "Low Risk"]).fillna(0)
            donut = go.Figure(go.Pie(
                labels=cats.index, values=cats.values, hole=0.6, sort=False,
                marker=dict(colors=[RISK_COLORS[c] for c in cats.index]),
                textinfo="label+value", textposition="outside",
            ))
            donut.update_layout(**PLOT_LAYOUT, height=260, showlegend=False)
            st.plotly_chart(donut, width="stretch")

    c_left, c_right = st.columns([1, 1])
    with c_left:
        with st.container(border=True):
            st.markdown("##### Rata-rata skor per konstruk")
            names = [short_name(k) for k in ctx["construct_means"].keys()]
            vals = [df[v].mean() for v in ctx["construct_means"].values()]
            bars = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=COLOR["accent"],
                                    text=[f"{v:.2f}" for v in vals], textposition="outside", cliponaxis=False))
            bars.update_layout(**PLOT_LAYOUT, height=300, xaxis=dict(range=[0, 5.5], title="Skala 1 - 5", gridcolor="#F1F5F9"),
                               yaxis=dict(title=""))
            st.plotly_chart(bars, width="stretch")
    with c_right:
        with st.container(border=True):
            st.markdown("##### Distribusi probabilitas risiko")
            hist = go.Figure(go.Histogram(x=df["Prob_Turnover"] * 100, nbinsx=20, marker_color=COLOR["primary"]))
            hist.add_vline(x=ctx["threshold"] * 100, line_dash="dash", line_color=COLOR["danger"],
                           annotation_text="Ambang High Risk", annotation_position="top right")
            hist.update_layout(**PLOT_LAYOUT, height=300, xaxis=dict(title="Probabilitas risiko (%)", gridcolor="#F1F5F9"),
                               yaxis=dict(title="Jumlah responden"))
            st.plotly_chart(hist, width="stretch")


def page_watchlist(ctx):
    df, thr = ctx["df"], ctx["threshold"]
    page_header("Early Warning", "Watchlist karyawan",
                "Daftar responden diurutkan dari risiko tertinggi. Gunakan filter untuk fokus pada kelompok tertentu.")
    f1, f2, f3 = st.columns([1.2, 1.4, 1])
    with f1:
        cats = st.multiselect("Kategori risiko", ["High Risk", "Moderate Risk", "Low Risk"],
                              default=["High Risk", "Moderate Risk"])
    with f2:
        query = st.text_input("Cari ID responden", placeholder="contoh: R12")
    with f3:
        if "Departemen" in df.columns:
            depts = sorted(df["Departemen"].dropna().unique().tolist())
            dept = st.selectbox("Departemen", ["Semua"] + depts)
        else:
            dept = "Semua"

    view = df.copy()
    if cats:
        view = view[view["Kategori_Risiko"].isin(cats)]
    else:
        view = view.iloc[0:0]
    if query.strip():
        view = view[view["Res"].astype(str).str.contains(query.strip(), case=False)]
    if dept != "Semua":
        view = view[view["Departemen"] == dept]
    view = view.sort_values("Prob_Turnover", ascending=False).copy()
    view["Risiko (%)"] = view["Prob_Turnover"] * 100

    st.markdown(f"**{len(view)}** responden ditampilkan dari {len(df)}.")
    display_cols = ["Res"]
    display_cols += [c for c in ["Departemen", "Usia", "Masa_Kerja_Tahun"] if c in view.columns]
    display_cols += ["Risiko (%)", "Kategori_Risiko"] + list(ctx["construct_means"].values())
    config = {
        "Res": st.column_config.TextColumn("ID"),
        "Risiko (%)": st.column_config.ProgressColumn("Risiko turnover", min_value=0, max_value=100, format="%.1f%%"),
        "Kategori_Risiko": st.column_config.TextColumn("Kategori"),
        "Masa_Kerja_Tahun": st.column_config.NumberColumn("Masa kerja (th)", format="%.1f"),
    }
    for cm in ctx["construct_means"].values():
        config[cm] = st.column_config.NumberColumn(cm.replace("Mean_", "Rata-rata "), format="%.2f")

    st.dataframe(view[display_cols], width="stretch", hide_index=True, column_config=config, height=420)
    export = view.drop(columns=["row_std"], errors="ignore").to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Unduh watchlist (CSV)", data=export, file_name="watchlist_early_warning.csv",
                       mime="text/csv", width="stretch")


def page_diagnosis(ctx):
    df, model_pkg, thr = ctx["df"], ctx["model"], ctx["threshold"]
    feature_cols, item_labels, cmeans = ctx["feature_cols"], ctx["item_labels"], ctx["construct_means"]
    page_header("Diagnosis Individu", "Mengapa seorang karyawan berisiko?",
                "Lihat faktor pendorong dan penahan pada satu responden, lalu baca rekomendasi intervensinya.")

    ranked = df.sort_values("Prob_Turnover", ascending=False)
    ids = ranked["Res"].tolist()
    selected = st.selectbox(
        "Pilih responden (diurutkan dari risiko tertinggi)",
        ids,
        format_func=lambda x: f"{x}  •  risiko {ranked.loc[ranked['Res'] == x, 'Prob_Turnover'].values[0]*100:.1f}%",
    )
    idx = df.index[df["Res"] == selected][0]
    row = df.loc[idx]
    p_val = float(row["Prob_Turnover"])
    cat = risk_category(p_val, thr)

    top_l, top_r = st.columns([1, 1.2])
    with top_l:
        with st.container(border=True):
            st.plotly_chart(gauge(p_val, thr, "Risiko turnover (out-of-fold)"), width="stretch")
            st.markdown(
                f"<div style='text-align:center'>{risk_pill(cat)}</div>"
                f"<div class='muted' style='text-align:center;margin-top:8px'>Rata-rata populasi: "
                f"{df['Prob_Turnover'].mean()*100:.1f}%</div>",
                unsafe_allow_html=True,
            )
    with top_r:
        with st.container(border=True):
            st.markdown("##### Profil konstruk dibanding populasi")
            cats_radar = [short_name(k) for k in cmeans.keys()]
            indiv = [float(row[v]) for v in cmeans.values()]
            popul = [float(df[v].mean()) for v in cmeans.values()]
            radar = go.Figure()
            radar.add_trace(go.Scatterpolar(r=indiv + indiv[:1], theta=cats_radar + cats_radar[:1], fill="toself",
                                            name="Responden ini", line_color=COLOR["primary"]))
            radar.add_trace(go.Scatterpolar(r=popul + popul[:1], theta=cats_radar + cats_radar[:1], name="Rata-rata populasi",
                                            line=dict(color=COLOR["accent"], dash="dot")))
            radar.update_layout(**{**PLOT_LAYOUT, "margin": dict(l=60, r=80, t=24, b=30)}, height=320, polar=dict(radialaxis=dict(range=[1, 5], tickvals=[1, 2, 3, 4, 5])),
                                legend=dict(orientation="h", y=-0.12))
            st.plotly_chart(radar, width="stretch")

    sv_ind = model_pkg["shap_vals"][idx]
    fv_ind = row[feature_cols].values.astype(float)
    with st.container(border=True):
        st.markdown("##### Faktor pendorong dan penahan (Local SHAP)")
        st.caption("Batang merah mendorong risiko naik; batang hijau menahan karyawan tetap bertahan.")
        top_idx = np.argsort(np.abs(sv_ind))[::-1][:8][::-1]
        labels = [f"{item_labels[feature_cols[i]]} [skor {int(fv_ind[i])}]" for i in top_idx]
        values = [float(sv_ind[i]) for i in top_idx]
        st.plotly_chart(shap_bar(labels, values), width="stretch")

    st.markdown("#### Rekomendasi intervensi HR")
    drivers = [(feature_cols[i], float(sv_ind[i]), int(fv_ind[i])) for i in np.argsort(sv_ind)[::-1]
               if sv_ind[i] > 0.003]
    if not drivers:
        st.success("Tidak ada pemicu risiko yang menonjol pada responden ini. Pertahankan pola dukungan yang sudah berjalan.")
    else:
        for code, impact, score in drivers[:4]:
            title_rec, desc_rec = INTERVENTION_RULES.get(
                code,
                (f"Evaluasi indikator {code}",
                 f"Lakukan sesi coaching terkait '{item_labels[code]}' yang saat ini berada pada skor {score}/5."),
            )
            rec_card(code, item_labels[code], score, impact * 100, title_rec, desc_rec)
    st.caption("Rekomendasi bersifat umum dan perlu disesuaikan dengan konteks organisasi serta percakapan langsung dengan karyawan.")


def page_simulator(ctx):
    df, model_pkg, thr = ctx["df"], ctx["model"], ctx["threshold"]
    feature_cols, item_labels = ctx["feature_cols"], ctx["item_labels"]
    page_header("Simulator Kebijakan", "Uji skenario intervensi (what-if)",
                "Ubah skor indikator kunci untuk melihat perkiraan perubahan risiko turnover. Hasil berupa estimasi model.")

    ranked = df.sort_values("Prob_Turnover", ascending=False)
    sorted_ids = ranked["Res"].tolist()
    sim_id = st.selectbox("Pilih responden", sorted_ids, key="sim_select")
    sim_row = df[df["Res"] == sim_id].iloc[0]
    base_prob = predict_full(model_pkg, sim_row[feature_cols].to_frame().T.astype(float))

    mean_abs = np.abs(model_pkg["shap_vals"]).mean(axis=0)
    top6 = [feature_cols[i] for i in np.argsort(mean_abs)[::-1][:6]]

    for c in top6:
        st.session_state.setdefault(f"sim_{sim_id}_{c}", int(sim_row[c]))

    st.markdown("**Skenario cepat**")
    b1, b2, b3 = st.columns(3)
    if b1.button("↩️ Kembali ke data aktual", width="stretch"):
        for c in top6:
            st.session_state[f"sim_{sim_id}_{c}"] = int(sim_row[c])
        st.rerun()
    if b2.button("📈 Intervensi moderat (+1)", width="stretch"):
        for c in top6:
            if c == "V1_8":
                st.session_state[f"sim_{sim_id}_{c}"] = max(1, int(sim_row[c]) - 1)
            else:
                st.session_state[f"sim_{sim_id}_{c}"] = min(5, int(sim_row[c]) + 1)
        st.rerun()
    if b3.button("🚀 Intervensi optimal (skor 5)", width="stretch"):
        for c in top6:
            st.session_state[f"sim_{sim_id}_{c}"] = 1 if c == "V1_8" else 5
        st.rerun()

    likert_meta = [
        (1, "😟", "Sangat Tidak Setuju"),
        (2, "🙁", "Tidak Setuju"),
        (3, "😐", "Netral"),
        (4, "🙂", "Setuju"),
        (5, "🤩", "Sangat Setuju"),
    ]

    with st.container(border=True):
        st.caption("Klik kartu emosi (1–5) pada tiap indikator untuk menguji skenario intervensi.")
        sim_inputs = {c: int(sim_row[c]) for c in feature_cols}
        grid_cols = st.columns(2)
        for i, code in enumerate(top6):
            key = f"sim_{sim_id}_{code}"
            cur_v = int(st.session_state.get(key, int(sim_row[code])))
            with grid_cols[i % 2]:
                with st.container(border=True):
                    st.markdown(
                        f"<div class='item-prompt'>{item_labels[code]}</div>",
                        unsafe_allow_html=True,
                    )
                    cols_5 = st.columns(5)
                    for opt_val, emoji_icon, opt_desc in likert_meta:
                        is_sel = cur_v == opt_val
                        with cols_5[opt_val - 1]:
                            if st.button(
                                f"{emoji_icon} {opt_val}",
                                key=f"sim_lk_{sim_id}_{code}_{opt_val}",
                                type="primary" if is_sel else "secondary",
                                width="stretch",
                            ):
                                st.session_state[key] = opt_val
                                st.rerun()
                            st.markdown(
                                f"<div class='likert-caption'>{opt_desc}</div>",
                                unsafe_allow_html=True,
                            )
            sim_inputs[code] = int(st.session_state.get(key, int(sim_row[code])))

    new_prob = predict_full(model_pkg, pd.DataFrame([sim_inputs])[feature_cols].astype(float))
    delta = new_prob - base_prob
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(gauge(base_prob, thr, "Sebelum intervensi"), width="stretch")
    with g2:
        st.plotly_chart(gauge(new_prob, thr, "Sesudah intervensi"), width="stretch")

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi("Perubahan risiko", f"{delta*100:+.1f} poin", "Negatif berarti risiko turun", "🧭",
            "good" if delta <= 0 else "bad")
    with k2:
        kpi("Status baru", risk_category(new_prob, thr), f"Ambang {thr*100:.0f}%", "🎯",
            "good" if new_prob < thr else "bad")
    with k3:
        changed = [c for c in top6 if sim_inputs[c] != int(sim_row[c])]
        kpi("Indikator diubah", f"{len(changed)}", "dari 6 indikator teratas", "🛠️", "info")

    st.info("Simulasi memperkirakan dampak berdasarkan pola data historis. Pengaruh nyata sebuah kebijakan perlu diuji "
            "melalui implementasi terbatas dan pengukuran pra-pascates.")


def page_asesmen(ctx):
    model_pkg, thr = ctx["model"], ctx["threshold"]
    feature_cols, item_labels, pg = ctx["feature_cols"], ctx["item_labels"], ctx["predictor_groups"]
    explainer = model_pkg["explainer"]
    page_header(
        "Asesmen Mandiri",
        "Refleksi pengalaman kerja Anda",
        "Jawab setiap pernyataan per bagian sesuai kondisi Anda saat ini. Hasil bersifat refleksi pribadi dan tidak disimpan.",
    )

    groups = list(pg.items())
    total_steps = len(groups) + 1
    st.session_state.setdefault("wizard_step", 0)
    st.session_state.setdefault("wizard_answers", {})

    for code in feature_cols:
        st.session_state["wizard_answers"].setdefault(code, 4)

    step = min(max(0, int(st.session_state["wizard_step"])), total_steps - 1)
    st.session_state["wizard_step"] = step
    pct = int(round(((step + 1) / total_steps) * 100))

    if step < len(groups):
        g_name, g_cols = groups[step]
        step_label = f"Langkah {step + 1} dari {total_steps} • {g_name}"
    else:
        step_label = f"Langkah {total_steps} dari {total_steps} • Hasil Refleksi & Profil"

    st.markdown(
        f"""
        <div class="wizard-bar">
          <div class="wizard-meta">
            <span>{step_label}</span>
            <span class="wizard-pct">{pct}%</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(pct / 100.0)

    likert_meta = [
        (1, "😟", "Sangat Tidak Setuju"),
        (2, "🙁", "Tidak Setuju"),
        (3, "😐", "Netral"),
        (4, "🙂", "Setuju"),
        (5, "🤩", "Sangat Setuju"),
    ]

    if step < len(groups):
        g_name, g_cols = groups[step]
        with st.container(border=True):
            st.markdown(f"<span class='construct-badge'>Bagian {step + 1} dari {len(groups)}</span>", unsafe_allow_html=True)
            st.markdown(f"### {g_name}")
            st.caption("Pilih salah satu kartu skala 1–5 yang paling menggambarkan kondisi Anda saat ini.")

            for code in g_cols:
                raw_label = item_labels[code]
                prompt_text = raw_label.split(": ", 1)[1] if ": " in raw_label else raw_label
                cur_val = int(st.session_state["wizard_answers"].get(code, 4))

                with st.container(border=True):
                    st.markdown(
                        f"<div class='item-prompt'><span class='item-code'>{code}</span>{prompt_text}</div>",
                        unsafe_allow_html=True,
                    )
                    cols_5 = st.columns(5)
                    for opt_val, emoji_icon, opt_desc in likert_meta:
                        is_sel = cur_val == opt_val
                        btn_label = f"{emoji_icon} {opt_val}"
                        with cols_5[opt_val - 1]:
                            if st.button(
                                btn_label,
                                key=f"lk_{step}_{code}_{opt_val}",
                                type="primary" if is_sel else "secondary",
                                width="stretch",
                            ):
                                st.session_state["wizard_answers"][code] = opt_val
                                st.rerun()
                            st.markdown(
                                f"<div class='likert-caption'>{opt_desc}</div>",
                                unsafe_allow_html=True,
                            )

        nav_l, nav_mid, nav_r = st.columns([1, 1.5, 1])
        with nav_l:
            if step > 0:
                if st.button("← Sebelumnya", key="wiz_prev", width="stretch"):
                    st.session_state["wizard_step"] = step - 1
                    st.rerun()
        with nav_r:
            is_last_q = step == len(groups) - 1
            next_label = "🚀 Lihat Hasil Refleksi" if is_last_q else "Lanjut Bagian Berikutnya →"
            if st.button(next_label, key="wiz_next", type="primary", width="stretch"):
                st.session_state["wizard_step"] = step + 1
                st.rerun()
        return

    input_df = pd.DataFrame([st.session_state["wizard_answers"]])[feature_cols].astype(float)
    p_new = predict_full(model_pkg, input_df)
    cat = risk_category(p_new, thr)
    label_id = {"High Risk": "Risiko tinggi", "Moderate Risk": "Risiko sedang", "Low Risk": "Risiko rendah"}[cat]
    box_cls = {"High Risk": "result-high", "Moderate Risk": "result-mod", "Low Risk": "result-ok"}[cat]

    st.markdown(
        f"<div class='result-box {box_cls}'>"
        f"Indeks kerentanan turnover: {p_new*100:.1f}% · {label_id}</div>",
        unsafe_allow_html=True,
    )

    g_col, t_col = st.columns([1, 1.3])
    with g_col:
        st.plotly_chart(gauge(p_new, thr, "Indeks kerentanan"), width="stretch")
    with t_col:
        with st.container(border=True):
            st.markdown("##### Area yang perlu perhatian")
            s_new, _ = _shap_class1(explainer, input_df)
            s_new = s_new[0]
            order = [i for i in np.argsort(s_new)[::-1] if s_new[i] > 0.003][:3]
            if not order:
                st.success("Tidak ada area yang menonjol sebagai pemicu risiko. Pertahankan kondisi yang sudah baik.")
            for i in order:
                code = feature_cols[i]
                title_rec, desc_rec = INTERVENTION_RULES.get(
                    code, (f"Refleksikan {item_labels[code]}", "Diskusikan aspek ini dengan atasan atau rekan kerja."),
                )
                st.markdown(f"**{item_labels[code]}** (skor Anda {int(input_df.iloc[0][code])}/5)  \n{title_rec}")

    act_l, act_r = st.columns(2)
    with act_l:
        if st.button("← Ubah Jawaban Bagian Terakhir", key="wiz_back_last", width="stretch"):
            st.session_state["wizard_step"] = len(groups) - 1
            st.rerun()
    with act_r:
        if st.button("🔄 Mulai Ulang Asesmen", key="wiz_restart", type="primary", width="stretch"):
            for code in feature_cols:
                st.session_state["wizard_answers"][code] = 4
            st.session_state["wizard_step"] = 0
            st.rerun()

    st.caption(
        "Hasil ini bukan diagnosis dan tidak digunakan untuk keputusan kepegawaian. "
        "Bila Anda merasa tertekan, bicarakan dengan atasan, HR, atau profesional kesehatan mental."
    )


def page_metodologi(ctx):
    mp = ctx["model"]
    m = mp["metrics"]
    page_header("Metodologi & Etika", "Cara kerja dan batasan sistem",
                "Transparansi tentang data, model, dan batas penggunaannya.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("ROC-AUC", f"{m['auc']:.3f}", "validasi silang", "📈", "good")
    with c2:
        kpi("F1-score", f"{m['f1']:.3f}", "validasi silang", "🎯", "info")
    with c3:
        kpi("Precision", f"{m['precision']:.3f}", "validasi silang", "🔍", "info")
    with c4:
        kpi("Recall", f"{m['recall']:.3f}", "validasi silang", "🛡️", "info")

    render_model_comparison(ctx)

    with st.container(border=True):
        st.markdown(f"""
##### Data dan label
- Sumber: {ctx['schema_label']}.
- Responden dengan jawaban seragam di semua item (straightlining) dikeluarkan: **{ctx['removed']}** responden.
- Label **High Risk** = rata-rata turnover intention > {TI_THRESHOLD}. Ambang ini adalah pilihan peneliti dan perlu dikaji ulang.

##### Model
- Random Forest (200 pohon, kedalaman maks. 5) dengan penjelasan TreeSHAP.
- Skor pada watchlist dan diagnosis berasal dari **validasi silang {mp['n_splits']} lipatan** (out-of-fold).
- Simulator dan asesmen mandiri memakai model penuh yang dilatih pada seluruh data.

##### Batasan yang perlu diketahui
- Ukuran sampel kecil dan bersifat potong-lintang; hubungan yang tampak belum tentu sebab-akibat.
- Turnover intention adalah niat yang dilaporkan sendiri, bukan turnover aktual dari data HRIS.
- Arah pernyataan item V1_8 (berlabel reverse) perlu dikonfirmasi ulang terhadap kuesioner asli.
- Gunakan hasil untuk merancang intervensi kelompok, bukan untuk menilai atau memberhentikan individu.
- Item yang skornya dibalik: {', '.join(REVERSE_ITEMS) if REVERSE_ITEMS else 'belum ada, menunggu konfirmasi kuesioner asli'}.
""")

    with st.container(border=True):
        st.markdown("""
##### Privasi dan akses
- Admin HR melihat data individu seluruh responden. Karyawan hanya melihat asesmen mandiri miliknya sendiri.
- Hasil asesmen mandiri tidak disimpan oleh aplikasi.
- Data yang diunggah hanya tersedia di sesi admin tersebut dan hilang ketika sesi berakhir.
- Pemrosesan data pribadi harus mengikuti persetujuan responden dan UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.
""")


def page_tentang_user():
    page_header("Tentang Asesmen", "Apa yang akan Anda dapatkan?",
                "Asesmen ini membantu Anda merefleksikan pengalaman kerja, bukan untuk menilai kinerja.")
    st.markdown("""
<div class="card">
<h4>Yang diukur</h4>
<p class="muted">Fleksibilitas kerja, keseimbangan kerja-kehidupan, kepuasan kerja, komitmen organisasi, dan kebermaknaan kerja
(meaningful work). Jawaban dibandingkan dengan pola data populasi untuk memperkirakan kerentanan turnover.</p>
<h4>Kerahasiaan</h4>
<p class="muted">Hasil Anda tidak dibagikan kepada orang lain dan tidak disimpan oleh aplikasi.</p>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# 6. ALUR UTAMA
# ==============================================================================
def main():
    users = load_users()
    if not st.session_state.get("authenticated"):
        render_login_page(users)
        return

    role = st.session_state.get("user_role", "user")
    display_name = st.session_state.get("display_name", "Pengguna")
    is_admin = role == "admin"
    admin_pages = ["🏠 Beranda", "📊 Ringkasan Populasi", "🚨 Watchlist Early Warning", "🔍 Diagnosis Individu",
                   "🎛️ Simulator Kebijakan", "📝 Asesmen Mandiri", "🧪 Validitas & Reliabilitas", "📘 Metodologi & Etika"]
    user_pages = ["📝 Asesmen Mandiri", "📘 Tentang Asesmen"]
    uploaded_file = None

    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <img src="{logo_data_uri()}" alt="UM Indonesia" style="width:40px;height:40px;object-fit:cover;background:#FFFFFF;border-radius:50%;padding:2px;"/>
              <div>
                <div style="font-weight:800;font-size:1.05rem;color:#FFFFFF;">AI-HRM Analytics</div>
                <div style="font-size:0.74rem;color:#94A3B8;">v{APP_VERSION} · People Intelligence</div>
              </div>
            </div>
            <div style="background:rgba(255,255,255,0.08);padding:10px 12px;border-radius:12px;margin:6px 0 10px 0;">
              <span class="pill pill-info">{'Admin HR' if is_admin else 'Karyawan Gen Z'}</span>
              <div style="font-weight:700;margin-top:6px;color:#F8FAFC;">{display_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Keluar", width="stretch"):
            for key in ["authenticated", "user_role", "username", "display_name"]:
                st.session_state[key] = None if key != "authenticated" else False
            st.rerun()
        st.markdown("---")

        threshold = 0.50
        if is_admin:
            st.markdown("##### Sumber data")
            gsheet_url = gsheet_export_url()
            source_opts = ["Dataset Bawaan"] + (["Live Google Sheets"] if gsheet_url else []) + ["Unggah Excel (.xlsx)"]
            source_mode = st.radio("Pilih sumber data", source_opts, label_visibility="collapsed")
            if source_mode == "Live Google Sheets":
                uploaded_file = gsheet_url
                if st.button("🔄 Segarkan Data Cloud", width="stretch"):
                    st.cache_data.clear()
                    st.rerun()
            elif source_mode == "Unggah Excel (.xlsx)":
                uploaded_file = st.file_uploader("Unggah data survei (.xlsx)", type=["xlsx"],
                                                 help="Opsional. Tanpa unggahan, dashboard memakai data bawaan.")
            else:
                uploaded_file = None
            st.download_button("📥 Unduh template survei", data=generate_full_template_excel(),
                               file_name="Template_Survei_Full_Model_GenZ.xlsx", width="stretch",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.markdown("##### Ambang risiko")
            threshold = st.slider("Ambang High Risk", min_value=0.30, max_value=0.80, value=0.50, step=0.05,
                                  help="Responden dengan probabilitas di atas ambang ini ditandai High Risk.")
            st.markdown("---")
            pages = admin_pages
        else:
            pages = user_pages

        page = st.radio("Menu", pages, label_visibility="collapsed", key=f"nav_{role}")
        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.78rem;line-height:1.6;color:#CBD5E1;">
              <b style="color:#7DD3FC;">Tim Peneliti UM.ID</b><br>
              Penelitian Hibah Kolaboratif 2026<br>
              • Ria Marginingsih (Manajemen)<br>
              • Dadan Irwan (Teknik Komputer/IT)<br>
              • Novita Dian Iva P. (Psikologi)
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        with st.spinner("Memuat dan memvalidasi data..."):
            data_pkg = load_and_clean_data(uploaded_file)
    except Exception as exc:  # tampilkan pesan yang bisa ditindaklanjuti
        st.error(f"Data tidak dapat dibaca: {exc}")
        st.info("Pastikan file .xlsx memiliki kolom item (mis. V1_1 ... V4_9 atau FK_1 ... TI_4).")
        st.stop()

    if data_pkg["df"] is None or len(data_pkg["df"]) < 20:
        st.error("Jumlah responden valid terlalu sedikit untuk melatih model (minimal 20).")
        st.stop()

    model_pkg = train_model(data_pkg["df"], data_pkg["feature_cols"])
    if model_pkg is None:
        st.error("Label High Risk hanya memiliki satu kelas, sehingga model tidak dapat dilatih. Periksa data turnover.")
        st.stop()

    df_clean = data_pkg["df"].copy()
    df_clean["Prob_Turnover"] = model_pkg["probs_oof"]
    df_clean["Kategori_Risiko"] = [risk_category(p, threshold) for p in df_clean["Prob_Turnover"]]

    ctx = {
        "df": df_clean,
        "model": model_pkg,
        "threshold": threshold,
        "feature_cols": data_pkg["feature_cols"],
        "item_labels": data_pkg["item_labels"],
        "predictor_groups": data_pkg["predictor_groups"],
        "construct_means": data_pkg["construct_means"],
        "target_cols": data_pkg["target_cols"],
        "schema_mode": data_pkg["schema_mode"],
        "removed": data_pkg["removed"],
        "schema_label": data_pkg["schema_label"],
        "mode_badge": "Model penuh proposal aktif" if data_pkg["schema_mode"] == "FULL_PROPOSAL"
        else "Model baseline V1-V4 aktif",
    }

    dispatch = {
        "🏠 Beranda": page_beranda,
        "📊 Ringkasan Populasi": page_ringkasan,
        "🚨 Watchlist Early Warning": page_watchlist,
        "🔍 Diagnosis Individu": page_diagnosis,
        "🎛️ Simulator Kebijakan": page_simulator,
        "📝 Asesmen Mandiri": page_asesmen,
        "🧪 Validitas & Reliabilitas": page_validitas,
        "📘 Metodologi & Etika": page_metodologi,
    }
    if is_admin:
        dispatch[page](ctx)
    elif page == "📝 Asesmen Mandiri":
        page_asesmen(ctx)
    else:
        page_tentang_user()

    st.markdown(
        f"<div class='muted' style='text-align:center;margin-top:28px;font-size:0.8rem;'>"
        f"AI-HRM Analytics v{APP_VERSION} · Prototipe penelitian hibah 2026</div>",
        unsafe_allow_html=True,
    )


main()
