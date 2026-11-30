import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import pandas as pd
import altair as alt
import os
import json
import time
import re
import hashlib
import random
import socket
import urllib.request
from datetime import datetime

st.set_page_config(page_title="AI Smart Banking", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "faces")
INTRUDERS_DIR = os.path.join(BASE_DIR, "intruders")
USERS_FILE = os.path.join(BASE_DIR, "users_db.json")
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(INTRUDERS_DIR, exist_ok=True)

THEMES = {
    "Cyber Aurora": (
        "radial-gradient(circle at 15% 20%, rgba(0, 245, 212, 0.20) 0%, transparent 42%), "
        "radial-gradient(circle at 85% 15%, rgba(59, 130, 246, 0.28) 0%, transparent 45%), "
        "radial-gradient(circle at 50% 88%, rgba(139, 92, 246, 0.22) 0%, transparent 50%), "
        "linear-gradient(rgba(56, 189, 248, 0.04) 1px, transparent 1px), "
        "linear-gradient(90deg, rgba(56, 189, 248, 0.04) 1px, transparent 1px), "
        "linear-gradient(135deg, #040814 0%, #0b132b 50%, #050816 100%)"
    ),
    "Midnight Navy": (
        "radial-gradient(circle at 80% 18%, rgba(56, 189, 248, 0.22) 0%, transparent 45%), "
        "linear-gradient(135deg, #090d1a 0%, #172554 55%, #050812 100%)"
    ),
    "Royal Emerald": (
        "radial-gradient(circle at 20% 20%, rgba(16, 185, 129, 0.22) 0%, transparent 45%), "
        "linear-gradient(135deg, #021f18 0%, #064e3b 55%, #03110e 100%)"
    ),
    "Cyber Purple": (
        "radial-gradient(circle at 82% 22%, rgba(217, 70, 239, 0.20) 0%, transparent 45%), "
        "linear-gradient(135deg, #130f33 0%, #4c1d95 55%, #090517 100%)"
    ),
    "Ocean Teal": (
        "radial-gradient(circle at 25% 80%, rgba(34, 211, 238, 0.25) 0%, transparent 45%), "
        "linear-gradient(135deg, #042426 0%, #0e7490 55%, #04131a 100%)"
    ),
    "Aqua Cyber": (
        "radial-gradient(circle at 20% 25%, rgba(0, 255, 225, 0.26) 0%, transparent 45%), "
        "radial-gradient(circle at 80% 75%, rgba(14, 165, 233, 0.28) 0%, transparent 45%), "
        "linear-gradient(135deg, #031525 0%, #073b56 50%, #020c18 100%)"
    ),
}


@st.cache_resource
def get_face_cascade():
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None and hasattr(cv2, "objdetect"):
        cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
    if cascade_cls is not None and hasattr(cv2, "data"):
        try:
            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            fc = cascade_cls(xml_path)
            if not fc.empty():
                return fc
        except Exception:
            pass
    return None


@st.cache_resource
def get_oval_mask():
    mask = np.zeros((128, 128), dtype=np.float32)
    cv2.ellipse(mask, (64, 64), (46, 56), 0, 0, 360, 1.0, -1)
    return mask


def apply_theme(theme_name):
    bg = THEMES.get(theme_name, THEMES["Midnight Navy"])
    st.markdown(
        f"""<style>
        @keyframes auroraFlow {{
            0% {{ background-position: 0% 50%, 100% 20%, 50% 100%, 0 0, 0 0, 0% 50%; }}
            50% {{ background-position: 100% 30%, 20% 80%, 50% 0%, 38px 38px, 38px 38px, 100% 50%; }}
            100% {{ background-position: 0% 50%, 100% 20%, 50% 100%, 0 0, 0 0, 0% 50%; }}
        }}
        .stApp {{
            background: {bg};
            background-size: 220% 220%, 220% 220%, 220% 220%, 38px 38px, 38px 38px, 220% 220%;
            animation: auroraFlow 9s ease-in-out infinite;
            color: #f8fafc;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp span, .stApp label, .stApp div {{
            color: #f8fafc;
        }}
        [data-testid="stSidebar"] {{ background: #0f172a; border-right: 1px solid rgba(255,255,255,0.18); }}
        [data-testid="stSidebar"] * {{ color: #f8fafc !important; }}
        [data-testid="stMetric"] {{
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(255,255,255,0.22);
            padding: 14px 16px;
            border-radius: 12px;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: #f8fafc !important; }}
        .stTabs [data-baseweb="tab"] {{ color: #cbd5e1 !important; font-weight: 600; }}
        .stTabs [aria-selected="true"] {{ color: #ffffff !important; border-bottom-color: #38bdf8 !important; }}
        input, textarea, select {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
        }}
        [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
        }}
        [data-baseweb="input"] button, [data-baseweb="select"] svg,
        [data-testid="stNumberInput"] button, [data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
            fill: #f8fafc !important;
            border-color: rgba(255,255,255,0.2) !important;
        }}
        [data-testid="stAlert"], [data-testid="stNotification"], .stAlert, .stAlert > div, [data-baseweb="notification"] {{
            background-color: rgba(15, 23, 42, 0.94) !important;
            border: 1px solid rgba(56, 189, 248, 0.55) !important;
            border-radius: 10px !important;
        }}
        [data-testid="stAlert"] *, [data-testid="stNotification"] *, .stAlert *, [data-baseweb="notification"] * {{
            color: #f8fafc !important;
        }}
        .stApp button, .stButton > button, .stDownloadButton > button,
        div[data-testid="stCameraInput"] button {{
            background-color: #1d4ed8 !important;
            color: #ffffff !important;
            border: 1px solid rgba(255,255,255,0.30) !important;
            font-weight: 600 !important;
        }}
        .stApp button:hover {{
            background-color: #2563eb !important;
            color: #ffffff !important;
        }}
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], li[role="option"] {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
        }}
        li[role="option"]:hover {{
            background-color: #2563eb !important;
            color: #ffffff !important;
        }}
        [data-testid="stExpander"], [data-testid="stChatMessage"] {{
            background-color: rgba(15, 23, 42, 0.85) !important;
            border: 1px solid rgba(255,255,255,0.20) !important;
            border-radius: 10px !important;
        }}
        .bank-card {{
            background: linear-gradient(135deg, #1d4ed8 0%, #0f172a 100%);
            border: 1px solid rgba(255,255,255,0.32);
            border-radius: 16px;
            padding: 18px 20px;
            color: #ffffff;
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
            margin-bottom: 14px;
        }}
        .bank-card-frozen {{
            background: linear-gradient(135deg, #475569 0%, #1e293b 100%);
            border: 1px solid #ef4444;
        }}
        @keyframes cyberScan {{
            0% {{ top: 8%; opacity: 0.45; }}
            50% {{ top: 88%; opacity: 1.0; }}
            100% {{ top: 8%; opacity: 0.45; }}
        }}
        div[data-testid="stCameraInput"] {{
            position: relative;
            border: 2px solid #00f5d4 !important;
            border-radius: 14px !important;
            box-shadow: 0 0 22px rgba(0, 245, 212, 0.35), inset 0 0 18px rgba(0, 245, 212, 0.15) !important;
            overflow: hidden !important;
        }}
        div[data-testid="stCameraInput"]::before {{
            content: "";
            position: absolute;
            inset: 0;
            background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 300'><g fill='none' stroke='%2300f5d4' stroke-width='2' opacity='0.92'><path d='M75,55 L75,26 L112,26'/><path d='M325,55 L325,26 L288,26'/><path d='M75,245 L75,274 L112,274'/><path d='M325,245 L325,274 L288,274'/><line x1='90' y1='150' x2='122' y2='150'/><line x1='278' y1='150' x2='310' y2='150'/><line x1='200' y1='32' x2='200' y2='54'/><line x1='200' y1='246' x2='200' y2='268'/></g><g fill='none' stroke='%2300f5d4' stroke-width='1.6' opacity='0.85'><circle cx='200' cy='150' r='102' stroke-dasharray='18 8 4 8'><animateTransform attributeName='transform' type='rotate' from='0 200 150' to='360 200 150' dur='8s' repeatCount='indefinite'/></circle><circle cx='200' cy='150' r='82' stroke='%2338bdf8' stroke-dasharray='6 10'><animateTransform attributeName='transform' type='rotate' from='360 200 150' to='0 200 150' dur='5s' repeatCount='indefinite'/></circle></g><g fill='none' stroke='%2338bdf8' stroke-width='1.1' opacity='0.75'><polygon points='155,95 245,95 268,145 248,205 200,232 152,205 132,145'/><polyline points='155,95 168,132 200,122 232,132 245,95'/><polyline points='132,145 168,132 200,165 232,132 268,145'/><polyline points='152,205 200,165 248,205'/><polyline points='168,132 152,205 200,192 248,205 232,132'/><line x1='200' y1='122' x2='200' y2='232'/></g><g fill='none' stroke='%2300f5d4' stroke-width='1.6' opacity='0.95'><circle cx='168' cy='132' r='13' stroke-dasharray='5 4'><animateTransform attributeName='transform' type='rotate' from='0 168 132' to='360 168 132' dur='3s' repeatCount='indefinite'/></circle><circle cx='168' cy='132' r='3' fill='%2300f5d4'/><circle cx='232' cy='132' r='13' stroke-dasharray='5 4'><animateTransform attributeName='transform' type='rotate' from='360 232 132' to='0 232 132' dur='3s' repeatCount='indefinite'/></circle><circle cx='232' cy='132' r='3' fill='%2300f5d4'/></g><circle cx='200' cy='150' r='116' fill='none' stroke='%2300f5d4' stroke-width='1.2' stroke-dasharray='35 55' opacity='0.7'><animateTransform attributeName='transform' type='rotate' from='0 200 150' to='360 200 150' dur='4s' repeatCount='indefinite'/></circle><circle cx='360' cy='22' r='4' fill='%23ef4444'><animate attributeName='opacity' values='1;0.15;1' dur='1s' repeatCount='indefinite'/></circle><text x='16' y='22' fill='%2300f5d4' font-family='monospace' font-size='11' font-weight='bold'>TARGET LOCK // BIOMETRIC MESH SCANNER</text></svg>");
            background-repeat: no-repeat;
            background-position: center 48%;
            background-size: 95% 88%;
            pointer-events: none;
            z-index: 4;
        }}
        div[data-testid="stCameraInput"]::after {{
            content: "";
            position: absolute;
            left: 0;
            width: 100%;
            height: 4px;
            background: linear-gradient(90deg, transparent, #00f5d4, #38bdf8, #00f5d4, transparent);
            box-shadow: 0 0 18px #00f5d4, 0 0 32px #38bdf8;
            animation: cyberScan 2.2s ease-in-out infinite;
            pointer-events: none;
            z-index: 5;
        }}
        </style>""",
        unsafe_allow_html=True,
    )


def get_network_info():
    try:
        host = socket.gethostname()
        ip = socket.gethostbyname(host)
        return f"{host} ({ip})"
    except Exception:
        return "Local-Device"


def check_login_shield(username, users_db):
    net = get_network_info()
    hour = datetime.now().hour
    trusted_net = users_db.get(username, {}).get("trusted_net", "")
    alerts = []

    if not trusted_net:
        users_db[username]["trusted_net"] = net
        save_users(users_db)
    elif trusted_net != net:
        alerts.append(f"New Network/Device: {net} (Expected: {trusted_net})")

    if 0 <= hour < 5:
        alerts.append(f"Odd-Hour Access at {datetime.now().strftime('%H:%M')}")

    if alerts:
        add_security_log(username, "Network/Time Shield Alert", " | ".join(alerts))
    return alerts


def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def make_account_no(username):
    return "AIBK-" + hashlib.md5(username.encode("utf-8")).hexdigest()[:6].upper()


def make_card_no(username):
    digits = "".join(str(int(c, 16) % 10) for c in hashlib.md5(username.encode("utf-8")).hexdigest()[:12])
    raw = "4532" + digits
    return f"{raw[:4]} {raw[4:8]} {raw[8:12]} {raw[12:16]}"


def get_user_tx_file(username):
    safe = "".join(c for c in username if c.isalnum() or c in ("_", "-")).strip() or "user"
    return os.path.join(BASE_DIR, f"transactions_{safe}.csv")


def get_user_log_file(username):
    safe = "".join(c for c in username if c.isalnum() or c in ("_", "-")).strip() or "user"
    return os.path.join(BASE_DIR, f"security_log_{safe}.csv")


def _compute_log_hash(prev_hash, t_str, event, details):
    payload = f"{prev_hash}|{t_str}|{event}|{details}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def add_security_log(username, event, details):
    log_file = get_user_log_file(username)
    t_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prev_hash = "GENESIS"
    if os.path.exists(log_file):
        old_df = pd.read_csv(log_file)
        if not old_df.empty:
            if "Hash" in old_df.columns and pd.notna(old_df.iloc[-1].get("Hash")):
                prev_hash = str(old_df.iloc[-1]["Hash"])
            else:
                prev_hash = "LEGACY"
    else:
        old_df = pd.DataFrame(columns=["Time", "Event", "Details", "Hash"])
    new_hash = _compute_log_hash(prev_hash, t_str, event, details)
    row = pd.DataFrame([{
        "Time": t_str,
        "Event": event,
        "Details": details,
        "Hash": new_hash,
    }])
    df = pd.concat([old_df, row], ignore_index=True)
    df.to_csv(log_file, index=False)


def verify_security_log_chain(username):
    df = load_security_log(username)
    if df.empty or "Hash" not in df.columns:
        return True, 0, "No hashed audit entries yet."
    checked = 0
    prev_hash = "GENESIS"
    for idx, r in df.iterrows():
        h = r.get("Hash")
        if pd.isna(h) or not str(h).strip():
            prev_hash = "LEGACY"
            continue
        expected = _compute_log_hash(prev_hash, str(r["Time"]), str(r["Event"]), str(r["Details"]))
        if str(h) != expected:
            return False, checked, f"Tampering detected at row {idx + 1} ({r['Time']})!"
        prev_hash = str(h)
        checked += 1
    return True, checked, f"SHA-256 Chain Verified ({checked} tamper-proof entries)."


def load_security_log(username):
    log_file = get_user_log_file(username)
    if os.path.exists(log_file):
        return pd.read_csv(log_file)
    return pd.DataFrame(columns=["Time", "Event", "Details", "Hash"])


def analyze_tx_risk(uname, t_type, amount, df_tx, shield_alerts):
    """Real-time AI Behavioral Anomaly & Velocity Fraud Engine.
    Returns (risk_score_0_100, reasons_list)
    """
    if t_type == "Deposit":
        return 0, []
    risk = 0
    reasons = []
    if amount >= 25000:
        risk += 35
        reasons.append("High Value (>= INR 25,000)")
    if shield_alerts:
        risk += 25
        reasons.append("Untrusted Network / Odd-Hour Session")
    if not df_tx.empty:
        sp = df_tx[df_tx["Type"].isin(["Withdraw", "Transfer"])]
        if len(sp) >= 2:
            avg_sp = float(sp["Amount"].mean())
            if avg_sp > 0 and amount > avg_sp * 3.0 and amount >= 2000:
                risk += 35
                reasons.append(f"Unusual Amount Spike (>3x avg INR {avg_sp:,.0f})")
        try:
            now_dt = datetime.now()
            recent_cnt = 0
            for t_val in sp["Time"].tail(8):
                try:
                    dt = datetime.strptime(str(t_val)[:16], "%Y-%m-%d %H:%M")
                    if (now_dt - dt).total_seconds() <= 300:
                        recent_cnt += 1
                except Exception:
                    pass
            if recent_cnt >= 3:
                risk += 40
                reasons.append(f"Rapid Velocity Burst ({recent_cnt} outgoing tx in 5 min)")
        except Exception:
            pass
    return min(100, risk), reasons


def check_face_liveness(img, box):
    """AI Anti-Spoofing / Liveness Check against flat photos or screen glare.
    Returns (passed_bool, reason_str, score_0_100)
    """
    if img is None or box is None:
        return False, "No face region", 0
    x, y, w, h = box
    crop = img[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return False, "Empty face crop", 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gray_std = float(np.std(gray))
    glare_ratio = float(np.mean(gray > 248))

    score = 100
    if lap_var < 3.0:
        score -= 45
        return False, f"Low texture/flat surface detected (Sharpness {lap_var:.1f})", max(0, score)
    if gray_std < 7.0:
        score -= 40
        return False, f"Flat lighting/printed photo suspected (Contrast {gray_std:.1f})", max(0, score)
    if glare_ratio > 0.55:
        score -= 45
        return False, f"Screen glare/reflection detected ({glare_ratio*100:.0f}%)", max(0, score)
    return True, "Live 3D face texture verified", score


def load_transactions(username):
    tx_file = get_user_tx_file(username)
    if os.path.exists(tx_file):
        return pd.read_csv(tx_file)
    return pd.DataFrame(columns=["Time", "Type", "Category", "Amount", "Status"])


def save_transactions(username, df):
    df.to_csv(get_user_tx_file(username), index=False)


def get_balance(df):
    if df.empty:
        return 0.0
    dep = df[df["Type"] == "Deposit"]["Amount"].sum()
    sp = df[df["Type"].isin(["Withdraw", "Transfer"])]["Amount"].sum()
    return float(dep - sp)


def find_money_leaks(df):
    if df.empty:
        return pd.DataFrame()
    sp = df[df["Type"].isin(["Withdraw", "Transfer"]) & (df["Category"] != "Piggy Bank Auto-Save")]
    if sp.empty:
        return pd.DataFrame()
    grouped = sp.groupby(["Category", "Amount"], as_index=False).size().rename(columns={"size": "Count"})
    leaks = grouped[grouped["Count"] >= 2].copy()
    if not leaks.empty:
        leaks["Total Spent (INR)"] = leaks["Amount"] * leaks["Count"]
        leaks["Est. Yearly Drain (INR)"] = leaks["Amount"] * leaks["Count"] * 12
    return leaks


def build_html_report(username, acc_no, balance, piggy_bal, total_income, total_expense, credit_score, alerts_count):
    health = "Excellent" if credit_score >= 750 else ("Good" if credit_score >= 600 else "Needs Attention")
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>AI Smart Bank Report - {username}</title>
<style>
  body {{ font-family: Arial, sans-serif; background: #f1f5f9; color: #0f172a; padding: 30px; }}
  .card {{ max-width: 720px; margin: auto; background: #ffffff; border-radius: 14px; padding: 28px; box-shadow: 0 6px 20px rgba(0,0,0,0.08); }}
  h1 {{ color: #1e3a8a; margin-bottom: 4px; }}
  .sub {{ color: #64748b; margin-bottom: 20px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 20px 0; }}
  .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .val {{ font-size: 20px; font-weight: bold; color: #0f172a; margin-top: 4px; }}
  .footer {{ margin-top: 20px; font-size: 12px; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 12px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>AI Smart Bank — Financial Health Report</h1>
    <div class="sub">Account Holder: <b>{username}</b> | A/C No: <b>{acc_no}</b> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
    <div class="grid">
      <div class="box"><div class="label">Available Balance</div><div class="val">INR {balance:,.2f}</div></div>
      <div class="box"><div class="label">Digital Piggy Bank</div><div class="val">INR {piggy_bal:,.2f}</div></div>
      <div class="box"><div class="label">Total Deposits</div><div class="val">INR {total_income:,.2f}</div></div>
      <div class="box"><div class="label">Total Spent</div><div class="val">INR {total_expense:,.2f}</div></div>
      <div class="box"><div class="label">AI Credit Score</div><div class="val">{credit_score} / 900 ({health})</div></div>
      <div class="box"><div class="label">High-Value Alerts</div><div class="val">{alerts_count}</div></div>
    </div>
    <div class="footer">AI Smart Banking System — Verified Digital Statement Summary</div>
  </div>
</body>
</html>"""


def detect_face_box(img):
    if img is None or img.size == 0:
        return None
    h, w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if float(np.mean(gray)) < 20.0 or float(np.std(gray)) < 10.0:
        return None

    fc = get_face_cascade()
    if fc is not None:
        try:
            clahe_det = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            eq = clahe_det.apply(gray)
            faces = fc.detectMultiScale(eq, scaleFactor=1.08, minNeighbors=3, minSize=(36, 36))
            if len(faces) == 0:
                faces = fc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(36, 36))
            if len(faces) > 0:
                best = max(faces, key=lambda r: r[2] * r[3])
                return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))
        except Exception:
            pass

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = (cr >= 125) & (cr <= 182) & (cb >= 74) & (cb <= 135)
    upper_skin = skin[int(h * 0.08):int(h * 0.68), int(w * 0.25):int(w * 0.75)]
    if upper_skin.size > 0 and float(np.mean(upper_skin)) > 0.05:
        ys, xs = np.where(upper_skin)
        if len(xs) > 0 and len(ys) > 0:
            ox, oy = int(w * 0.25), int(h * 0.08)
            x1, x2 = ox + int(np.percentile(xs, 15)), ox + int(np.percentile(xs, 85))
            y1, y2 = oy + int(np.percentile(ys, 10)), oy + int(np.percentile(ys, 85))
            if x2 - x1 > 40 and y2 - y1 > 40:
                return (x1, y1, x2 - x1, y2 - y1)

    return None


def face_similarity(img1, img2):
    if img1 is None or img2 is None:
        return -1.0
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def prep_face(im):
        box = detect_face_box(im)
        if box is not None:
            x, y, bw, bh = box
            pad_x = int(bw * 0.06)
            pad_y = int(bh * 0.06)
            crop = im[y + pad_y:max(y + pad_y + 20, y + bh - pad_y), x + pad_x:max(x + pad_x + 20, x + bw - pad_x)]
        else:
            h, w, _ = im.shape
            crop = im[int(h * 0.16):int(h * 0.64), int(w * 0.30):int(w * 0.70)]

        res = cv2.resize(crop, (128, 128))
        gray = clahe.apply(cv2.cvtColor(res, cv2.COLOR_BGR2GRAY))

        gf = gray.astype(np.float32)
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) * 180.0 / np.pi) % 180.0

        hog_feats = []
        for r in range(0, 128, 16):
            for c in range(0, 128, 16):
                m_blk = mag[r:r + 16, c:c + 16]
                a_blk = ang[r:r + 16, c:c + 16]
                hist, _ = np.histogram(a_blk, bins=8, range=(0, 180), weights=m_blk)
                hog_feats.append(hist)
        hog_vec = np.concatenate(hog_feats).astype(np.float32)
        hog_vec = hog_vec - hog_vec.mean()
        hog_vec /= (np.linalg.norm(hog_vec) + 1e-6)

        coarse = cv2.resize(gray[16:112, 16:112], (16, 16)).astype(np.float32).flatten()
        coarse = coarse - coarse.mean()
        coarse /= (np.linalg.norm(coarse) + 1e-6)
        return gray, hog_vec, coarse

    g1, h1, c1 = prep_face(img1)
    g2, h2, c2 = prep_face(img2)

    hog_sim = float(np.dot(h1, h2))
    coarse_sim = float(np.dot(c1, c2))

    # Multi-scale shift-tolerant template match (handles webcam zoom & slight head tilt)
    best_ncc = -1.0
    tpl_base = g1[20:108, 20:108]
    for sc in [0.90, 1.0, 1.10]:
        tw = max(40, int(tpl_base.shape[1] * sc))
        th = max(40, int(tpl_base.shape[0] * sc))
        if tw <= 126 and th <= 126:
            tpl_s = cv2.resize(tpl_base, (tw, th))
            val = float(cv2.matchTemplate(g2, tpl_s, cv2.TM_CCOEFF_NORMED).max())
            if val > best_ncc:
                best_ncc = val

    # Also check horizontally flipped template in case camera_input vs VideoCapture mirrors differently
    g1_flip = cv2.flip(g1, 1)
    tpl_flip = g1_flip[20:108, 20:108]
    flip_ncc = float(cv2.matchTemplate(g2, tpl_flip, cv2.TM_CCOEFF_NORMED).max())
    best_ncc = max(best_ncc, flip_ncc * 0.96)
    return 0.35 * hog_sim + 0.45 * best_ncc + 0.20 * coarse_sim


def draw_cinematic_face_hud(img, box, label, match_pct, live_score, granted=True, scan_progress=0.5, stage_text="BIOMETRIC SCAN"):
    """Draws a hacker-movie style 3D wireframe + sweeping laser + telemetry HUD onto the face."""
    import math
    hud = img.copy()
    h_img, w_img = hud.shape[:2]
    x, y, bw, bh = box
    color = (212, 245, 0) if granted else (60, 60, 255)    # Neon Cyan-Green vs Alert Red (BGR)
    accent = (255, 220, 0) if granted else (0, 140, 255)

    # Darken background for dramatic cyber-terminal contrast
    overlay = hud.copy()
    cv2.rectangle(overlay, (0, 0), (w_img, h_img), (6, 12, 22), -1)
    overlay[y:y + bh, x:x + bw] = hud[y:y + bh, x:x + bw]
    hud = cv2.addWeighted(overlay, 0.55, hud, 0.45, 0)

    # Neon Canny Wireframe inside the face box (hacker-movie 3D contour look!)
    roi = hud[y:y + bh, x:x + bw]
    if roi.size > 0:
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray_roi, (3, 3), 0), 55, 135)
        wire = np.zeros_like(roi)
        wire[edges > 0] = color
        hud[y:y + bh, x:x + bw] = cv2.addWeighted(roi, 0.78, wire, 0.55, 0)

    # Cyber grid inside face box
    step_x = max(14, bw // 6)
    step_y = max(14, bh // 6)
    grid = hud.copy()
    for gx in range(x, x + bw, step_x):
        cv2.line(grid, (gx, y), (gx, y + bh), color, 1)
    for gy in range(y, y + bh, step_y):
        cv2.line(grid, (x, gy), (x + bw, gy), color, 1)
    hud = cv2.addWeighted(grid, 0.22, hud, 0.78, 0)

    # Dense 10-node facial geometry mesh + coordinate tags
    cx, cy = x + bw // 2, y + bh // 2
    brow_l = (x + int(bw * 0.30), y + int(bh * 0.28))
    brow_r = (x + int(bw * 0.70), y + int(bh * 0.28))
    le = (x + int(bw * 0.32), y + int(bh * 0.39))
    re_pt = (x + int(bw * 0.68), y + int(bh * 0.39))
    cheek_l = (x + int(bw * 0.18), y + int(bh * 0.55))
    cheek_r = (x + int(bw * 0.82), y + int(bh * 0.55))
    nose = (cx, y + int(bh * 0.56))
    mouth_l = (x + int(bw * 0.36), y + int(bh * 0.76))
    mouth_r = (x + int(bw * 0.64), y + int(bh * 0.76))
    chin = (cx, y + int(bh * 0.92))

    edges_mesh = [
        (brow_l, brow_r), (brow_l, le), (brow_r, re_pt), (le, re_pt),
        (le, cheek_l), (re_pt, cheek_r), (le, nose), (re_pt, nose),
        (cheek_l, mouth_l), (cheek_r, mouth_r), (nose, mouth_l), (nose, mouth_r),
        (mouth_l, mouth_r), (mouth_l, chin), (mouth_r, chin), (cheek_l, chin), (cheek_r, chin),
    ]
    for a, b in edges_mesh:
        cv2.line(hud, a, b, accent, 1, cv2.LINE_AA)
    for pt in [brow_l, brow_r, le, re_pt, cheek_l, cheek_r, nose, mouth_l, mouth_r, chin]:
        cv2.circle(hud, pt, 3, color, -1, cv2.LINE_AA)

    # Dual eye-target lock reticles (spinning sniper-lock around BOTH eyes!)
    eye_r = max(10, bw // 10)
    ang_off = int(scan_progress * 180)
    for ept in [le, re_pt]:
        cv2.circle(hud, ept, eye_r, color, 1, cv2.LINE_AA)
        cv2.circle(hud, ept, max(4, eye_r // 2), accent, 1, cv2.LINE_AA)
        for ea in range(0, 360, 90):
            er = math.radians(ea + ang_off)
            cv2.line(
                hud,
                (int(ept[0] + (eye_r - 3) * math.cos(er)), int(ept[1] + (eye_r - 3) * math.sin(er))),
                (int(ept[0] + (eye_r + 5) * math.cos(er)), int(ept[1] + (eye_r + 5) * math.sin(er))),
                color, 2, cv2.LINE_AA,
            )

    # Concentric radar targeting rings + crosshairs
    r_main = max(22, min(bw, bh) // 3)
    cv2.circle(hud, (cx, cy), r_main, color, 1, cv2.LINE_AA)
    cv2.circle(hud, (cx, cy), int(r_main * 0.6), accent, 1, cv2.LINE_AA)
    cv2.line(hud, (cx - r_main - 10, cy), (cx - r_main + 6, cy), color, 1)
    cv2.line(hud, (cx + r_main - 6, cy), (cx + r_main + 10, cy), color, 1)

    # Sweeping horizontal laser scan beam
    scan_y = max(y, min(y + bh, y + int(bh * scan_progress)))
    cv2.line(hud, (max(0, x - 24), scan_y), (min(w_img, x + bw + 24), scan_y), (255, 255, 120), 2, cv2.LINE_AA)
    cv2.line(hud, (max(0, x - 18), max(0, scan_y - 3)), (min(w_img, x + bw + 18), max(0, scan_y - 3)), color, 1, cv2.LINE_AA)

    # Thick corner tactical brackets
    blen = max(18, min(bw, bh) // 4)
    for (px, py, dx, dy) in [(x, y, 1, 1), (x + bw, y, -1, 1), (x, y + bh, 1, -1), (x + bw, y + bh, -1, -1)]:
        cv2.line(hud, (px, py), (px + dx * blen, py), color, 3, cv2.LINE_AA)
        cv2.line(hud, (px, py), (px, py + dy * blen), color, 3, cv2.LINE_AA)

    # Side telemetry readout
    if x + bw + 120 < w_img:
        tx = x + bw + 10
        cv2.putText(hud, f"VEC: {bw}x{bh}", (tx, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
        cv2.putText(hud, f"LIVE: {live_score}%", (tx, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
        cv2.putText(hud, f"SIM: {match_pct:.1f}%", (tx, y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    # Top & Bottom Hacker Terminal Bars
    cv2.rectangle(hud, (0, 0), (w_img, 28), (8, 14, 26), -1)
    cv2.putText(hud, f"SYS://NEURAL-HOG // {stage_text}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    status_txt = f"ID: {label.upper()} | MATCH: {match_pct:.1f}% | ACCESS GRANTED" if granted else f"UNKNOWN SUBJECT | MATCH: {match_pct:.1f}% | ACCESS DENIED"
    cv2.rectangle(hud, (0, max(0, h_img - 30)), (w_img, h_img), (8, 14, 26), -1)
    cv2.putText(hud, status_txt, (10, h_img - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    # Rotating radar degree ticks + progress bar inside HUD
    for deg in range(0, 360, 30):
        rad = math.radians(deg + int(scan_progress * 120))
        x1 = int(cx + (r_main + 2) * math.cos(rad))
        y1 = int(cy + (r_main + 2) * math.sin(rad))
        x2 = int(cx + (r_main + 8) * math.cos(rad))
        y2 = int(cy + (r_main + 8) * math.sin(rad))
        cv2.line(hud, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
    bar_w = max(80, min(180, bw))
    bx = max(10, cx - bar_w // 2)
    by = min(h_img - 42, y + bh + 10)
    cv2.rectangle(hud, (bx, by), (bx + bar_w, by + 8), (30, 41, 59), -1)
    cv2.rectangle(hud, (bx, by), (bx + int(bar_w * max(0.1, min(1.0, scan_progress))), by + 8), color, -1)
    return hud


def get_user_face_paths(uname, info):
    """Resolves face photo paths across any USB pendrive drive letter (D:, E:, F:)."""
    paths = []
    candidates = [info.get("face_path", "")] + list(info.get("extra_faces", []))
    for raw_p in candidates:
        if not raw_p:
            continue
        if os.path.exists(raw_p):
            paths.append(raw_p)
            continue
        bname = raw_p.replace("\\", "/").split("/")[-1]
        local_p = os.path.join(FACES_DIR, bname)
        if bname and os.path.exists(local_p):
            paths.append(local_p)
    # Fallback scan by username inside FACES_DIR
    for fname in sorted(os.listdir(FACES_DIR)):
        low = fname.lower()
        ulow = uname.lower()
        if (low == f"{ulow}.jpg" or low.startswith(f"{ulow}_")) and low.endswith((".jpg", ".png")):
            fp = os.path.join(FACES_DIR, fname)
            if fp not in paths:
                paths.append(fp)
    return paths


def speak_text(text_to_speak):
    safe_json = json.dumps(text_to_speak.replace("*", ""))
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            var msg = new SpeechSynthesisUtterance({safe_json});
            msg.rate = 1.0;
            msg.pitch = 1.0;
            window.speechSynthesis.speak(msg);
        }}
        </script>
        """,
        height=0,
    )


def execute_transaction(uname, t_type, category, amount, df_tx, users_db, receiver=None):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    status = "High Value Alert" if amount >= 25000 and t_type != "Deposit" else "Safe"

    if receiver:
        df_tx = pd.concat([df_tx, pd.DataFrame([{"Time": now_str, "Type": "Transfer", "Category": f"To {receiver}", "Amount": float(amount), "Status": status}])], ignore_index=True)
        save_transactions(uname, df_tx)
        rec_df = pd.concat([load_transactions(receiver), pd.DataFrame([{"Time": now_str, "Type": "Deposit", "Category": f"From {uname}", "Amount": float(amount), "Status": "Safe"}])], ignore_index=True)
        save_transactions(receiver, rec_df)
        add_security_log(uname, "Money Transfer", f"Sent INR {amount:,.2f} to {receiver}")
    else:
        df_tx = pd.concat([df_tx, pd.DataFrame([{"Time": now_str, "Type": t_type, "Category": category, "Amount": float(amount), "Status": status}])], ignore_index=True)
        save_transactions(uname, df_tx)
        if "Alert" in status:
            add_security_log(uname, "High Value Alert", f"{t_type} INR {amount:,.2f} ({category})")
        else:
            add_security_log(uname, "Transaction", f"{t_type} INR {amount:,.2f} ({category})")

    if t_type in ["Withdraw", "Transfer"] and category != "Piggy Bank Transfer":
        rem = amount % 100
        spare = (100 - rem) if rem > 0 else 0.0
        if spare > 0 and get_balance(df_tx) >= spare:
            df_tx = pd.concat([df_tx, pd.DataFrame([{"Time": now_str, "Type": "Withdraw", "Category": "Piggy Bank Auto-Save", "Amount": float(spare), "Status": "Safe"}])], ignore_index=True)
            save_transactions(uname, df_tx)
            users_db[uname]["piggy_bank"] = float(users_db[uname].get("piggy_bank", 0.0)) + float(spare)
            save_users(users_db)

    return df_tx


def smart_ai_reply(user_q, username, balance, piggy_bal, income, expense, credit_score, alerts_count, df_tx, api_key=""):
    ctx = (
        f"User: {username}, Balance: INR {balance:,.2f}, Piggy Bank: INR {piggy_bal:,.2f}, "
        f"Deposits: INR {income:,.2f}, Spent: INR {expense:,.2f}, Score: {credit_score}/900, Alerts: {alerts_count}."
    )
    if api_key.strip():
        for model_name in ["gemini-2.5-flash", "gemini-2.0-flash"]:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key.strip()}"
                payload = {"contents": [{"parts": [{"text": f"You are an AI Banking Assistant. {ctx} Answer concisely: {user_q}"}]}]}
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=12) as resp:
                    return json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                continue

    q = user_q.lower().strip()
    sp = df_tx[df_tx["Type"].isin(["Withdraw", "Transfer"])]
    top_cat = sp.groupby("Category")["Amount"].sum().idxmax() if not sp.empty else "None"

    if any(w in q for w in ["deposit", "deposite", "add money", "put money", "cash in"]):
        return (
            f"To deposit money, **{username}**: go to **Transactions & Split** -> select **Deposit** -> "
            f"choose a Category (e.g., Salary) -> enter the Amount -> click **Submit Transaction**. "
            f"Your current balance is **INR {balance:,.2f}**."
        )
    elif any(w in q for w in ["withdraw", "withdrw", "take out", "cash out"]):
        return (
            f"To withdraw money: go to **Transactions & Split** -> select **Withdraw** -> "
            f"enter Amount -> click **Submit Transaction**. "
            f"(Note: Withdrawals of **INR 25,000+** require a 4-digit **Security OTP** and your card must not be frozen.)"
        )
    elif any(w in q for w in ["transfer", "send money", "send", "split", "friend", "pay someone"]):
        return (
            f"To send money to another registered user: go to **Transactions & Split** -> under **Send Money & Split Bill**, "
            f"choose the receiver, enter the amount, and click **Send Money Now**. You can also expand **Split a Group Bill Equally** to share a bill."
        )
    elif any(w in q for w in ["freeze", "block", "card", "debit", "upi"]):
        return (
            f"Your virtual debit card is linked to UPI ID **{username.lower()}@aibank**. "
            f"You can instantly lock or unlock your card using the **Freeze Debit Card** toggle in the left sidebar."
        )
    elif any(w in q for w in ["pin", "password", "panic", "ghost", "face", "intruder", "shield"]):
        return (
            f"Security Options: Go to **Security & Shield** to update your **4-digit PIN**, configure your **Ghost Panic PIN** "
            f"(which opens a decoy INR 500 account under duress), view **Intruder Photos**, or add extra **Face Scan** photos."
        )
    elif any(w in q for w in ["piggy", "spare", "round", "coins"]):
        return (
            f"Your **Digital Piggy Bank** automatically saves spare change by rounding up outgoing payments to the next INR 100. "
            f"You currently have **INR {piggy_bal:,.2f}** saved — click **Withdraw Piggy Bank to Main** in the sidebar anytime to redeem it!"
        )
    elif any(w in q for w in ["emi", "loan", "borrow", "fd", "fixed deposit", "interest", "currency", "usd", "dollar", "rate"]):
        return (
            f"Based on your balance, your **Eligible Loan Limit** is **INR {max(0.0, balance * 3):,.2f}** and Credit Score is **{credit_score}/900**. "
            f"Open the **Fraud, Credit, FD & FX** tab to calculate monthly **Loan EMI**, **FD maturity returns**, or convert INR to **USD/EUR/GBP/AED/JPY**."
        )
    elif any(w in q for w in ["credit", "score"]):
        return f"Your estimated **Credit Score** is **{credit_score} / 900** (calculated from your savings ratio and fraud alert history)."
    elif any(w in q for w in ["leak", "subscription", "budget", "forecast", "time machine", "future", "wealth"]):
        return (
            f"Open **Analytics & Time-Machine** to check **AI Money Leak Hunter** (spots repeated bill drains), "
            f"set your **Monthly Spending Budget**, and view your **5-Year Wealth Projection**."
        )
    elif any(w in q for w in ["statement", "receipt", "report", "download", "history", "bill", "recharge"]):
        return (
            f"In **Transactions & Split**, you can pay quick bills (**Mobile/Electricity/Wi-Fi**), filter history, "
            f"and download your **Statement (.csv)**, **Latest Receipt (.txt)**, or **Financial Health Report (.html)**."
        )
    elif any(w in q for w in ["fraud", "alert", "otp", "scam", "safe", "security"]):
        return (
            f"You currently have **{alerts_count}** high-value alert(s). All outgoing transactions of **INR 25,000+** "
            f"require **2-Step OTP Verification** and are logged in **Security & Shield**."
        )
    elif any(w in q for w in ["spend", "spent", "expense", "category"]):
        return f"Your total spending is **INR {expense:,.2f}** (out of **INR {income:,.2f}** deposited). Highest spending category: **{top_cat}**."
    elif any(w in q for w in ["balance", "blance", "how much", "available", "money"]):
        return f"Hi **{username}**, your available balance is **INR {balance:,.2f}** (Piggy Bank: **INR {piggy_bal:,.2f}**)."
    elif any(w in q for w in ["account number", "acc no", "account no", "card number", "card no"]):
        return (
            f"Your Account Number is **{make_account_no(username)}**, Virtual Debit Card is **{make_card_no(username)}**, "
            f"and UPI ID is **{username.lower()}@aibank**."
        )
    elif any(w in q for w in ["compound", "sip", "mutual fund", "invest", "wealth"]):
        return (
            f"**Smart Investing Tip:** Compound interest earns returns on both your principal and past interest. "
            f"Starting a monthly SIP or FD early grows wealth exponentially — check **Analytics & Time-Machine** to see your 5-year projection!"
        )
    elif any(w in q for w in ["neft", "rtgs", "imps", "upi", "payment method"]):
        return (
            f"**Payment Modes:** **UPI & IMPS** transfer money 24x7 instantly (best for small/medium amounts), "
            f"**NEFT** settles in half-hourly batches, and **RTGS** is for high-value transfers (**INR 2,00,000+**). "
            f"Here you can use instant User-to-User transfer in **Transactions & Split** or via the AI Agent!"
        )
    elif any(w in q for w in ["kyc", "register", "new account", "open account", "sign up"]):
        return (
            f"To open a new account (eKYC): click **Logout** -> go to **Register New User** -> enter Username, 4-digit PIN, "
            f"initial deposit, and capture a live **Face Scan** photo."
        )
    elif any(w in q for w in ["tax", "80c", "deduction", "inflation"]):
        return (
            f"**Finance Tip:** Inflation reduces purchasing power over time (~5-7%/yr), so keeping all money idle loses value. "
            f"Use **FDs**, **SIPs**, or **Section 80C** tax-saving instruments to beat inflation."
        )
    elif any(w in q for w in ["thank", "thanks", "good", "nice", "awesome", "great"]):
        return f"You're welcome, **{username}**! Let me know anytime you want to check balances, transfer money, or audit your account."
    elif any(w in q for w in ["who are you", "what can you do", "save", "tip", "advice", "help", "hi", "hello", "hey"]):
        return (
            f"Hello **{username}**! I am your **AI Banking Agent**. I can **execute actions** (*Deposit 2000*, *Withdraw 500*, "
            f"*Send 300 to ayush*, *Freeze my card*, *Audit my account*) AND answer questions on **balance, EMI, FD, UPI/NEFT/RTGS, "
            f"Piggy Bank, Credit Score, Money Leaks, and Security**!"
        )
    else:
        return (
            f"**{username}'s Account Summary**: Balance **INR {balance:,.2f}** | Piggy Bank **INR {piggy_bal:,.2f}** | "
            f"Credit Score **{credit_score}/900** | Top Expense: **{top_cat}**. "
            f"Ask me anything about **deposits, withdrawals, transfers, EMI/FD, UPI/NEFT, investing, or security** — or give a command like *Audit my account*!"
        )



def run_ai_agent(user_q, uname, df_tx, users_db, is_frozen, is_ghost, api_key=""):
    """Autonomous AI Banking Agent: executes real banking actions or answers smartly.
    Returns (reply_text, mutated_bool)
    """
    q = user_q.lower().strip()
    uinfo = users_db.get(uname, {})
    balance = 500.0 if is_ghost else get_balance(df_tx)
    piggy_bal = 0.0 if is_ghost else float(uinfo.get("piggy_bank", 0.0))
    income = float(df_tx[df_tx["Type"] == "Deposit"]["Amount"].sum()) if not df_tx.empty else 0.0
    expense = float(df_tx[df_tx["Type"].isin(["Withdraw", "Transfer"])]["Amount"].sum()) if not df_tx.empty else 0.0
    alerts_count = int((df_tx["Status"] == "High Value Alert").sum()) if not df_tx.empty else 0
    savings_ratio = ((income - expense) / income) if income > 0 else 0.0
    credit_score = int(max(300, min(900, 550 + savings_ratio * 300 - alerts_count * 40)))

    # Helper to extract first number from query
    nums = re.findall(r"(?:inr|rs\.?|₹)?\s*(\d+(?:,\d+)*(?:\.\d+)?)", q)
    amt = float(nums[0].replace(",", "")) if nums else None

    # Detect category keyword
    cat = "Other"
    if any(w in q for w in ["salary", "paycheck", "income"]):
        cat = "Salary"
    elif any(w in q for w in ["food", "dinner", "lunch", "coffee", "snack", "pizza"]):
        cat = "Food"
    elif any(w in q for w in ["shop", "shopping", "clothes", "amazon", "flipkart"]):
        cat = "Shopping"
    elif any(w in q for w in ["bill", "bills", "electricity", "wifi", "recharge", "rent"]):
        cat = "Bills"
    elif any(w in q for w in ["invest", "investment", "stock", "mutual", "sip"]):
        cat = "Investment"

    is_how_to = any(q.startswith(p) or f" {p} " in f" {q} " for p in ["how", "what", "why", "where", "can i", "tell me", "explain"])

    # 1. Card Freeze / Unfreeze Action
    if any(w in q for w in ["unfreeze", "unblock", "activate card", "unlock card"]) and not is_how_to:
        if is_ghost:
            return "Card controls are restricted in Ghost Mode.", False
        users_db[uname]["frozen"] = False
        save_users(users_db)
        add_security_log(uname, "AI Agent Action", "Unfroze Debit Card via AI Agent")
        return f"Done! I have **unfrozen** your Debit Card (`{make_card_no(uname)}`). It is now **ACTIVE**.", True

    if any(w in q for w in ["freeze", "block card", "lock card"]) and not is_how_to:
        if is_ghost:
            return "Card controls are restricted in Ghost Mode.", False
        users_db[uname]["frozen"] = True
        save_users(users_db)
        add_security_log(uname, "AI Agent Action", "Froze Debit Card via AI Agent")
        return f"Done! I have **frozen** your Debit Card (`{make_card_no(uname)}`) for safety. All outgoing payments are now blocked.", True

    # 2. Redeem Piggy Bank Action
    if any(w in q for w in ["redeem piggy", "move piggy", "transfer piggy", "withdraw piggy", "empty piggy"]) and not is_how_to:
        if is_ghost:
            return "Piggy Bank transfer is disabled in Ghost Mode.", False
        if piggy_bal <= 0:
            return "Your Digital Piggy Bank currently has **INR 0.00**, so there is nothing to transfer.", False
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        df_tx = pd.concat([df_tx, pd.DataFrame([{"Time": now_str, "Type": "Deposit", "Category": "Piggy Bank Transfer", "Amount": float(piggy_bal), "Status": "Safe"}])], ignore_index=True)
        save_transactions(uname, df_tx)
        users_db[uname]["piggy_bank"] = 0.0
        save_users(users_db)
        add_security_log(uname, "AI Agent Action", f"Redeemed Piggy Bank INR {piggy_bal:,.2f}")
        new_bal = get_balance(df_tx)
        return f"Done! Transferred **INR {piggy_bal:,.2f}** from your Digital Piggy Bank to your Main Balance. New Balance: **INR {new_bal:,.2f}**.", True

    # 3. Quick Bill Pay Action
    if any(w in q for w in ["pay wifi", "pay broadband", "pay electricity", "pay electric", "pay mobile", "recharge mobile"]) and not is_how_to:
        if is_ghost:
            return "Bill payments are disabled in Ghost Mode.", False
        if is_frozen:
            return "Action blocked: Your Debit Card is **FROZEN**. Say *Unfreeze my card* first!", False
        if "wifi" in q or "broadband" in q:
            b_amt, b_name = 799.0, "Wi-Fi / Broadband"
        elif "electric" in q:
            b_amt, b_name = 1250.0, "Electricity Bill"
        else:
            b_amt, b_name = 299.0, "Mobile Recharge"
        if balance < b_amt:
            return f"Insufficient balance (**INR {balance:,.2f}**) to pay {b_name} (**INR {b_amt:,.2f}**).", False
        df_tx = execute_transaction(uname, "Withdraw", "Bills", b_amt, df_tx, users_db)
        add_security_log(uname, "AI Agent Action", f"Paid {b_name} INR {b_amt:,.2f}")
        new_bal = get_balance(df_tx)
        return f"Done! Paid **{b_name} (INR {b_amt:,.2f})** with Auto Round-Up to your Piggy Bank. New Balance: **INR {new_bal:,.2f}**.", True

    # 4. Deposit Action (e.g., "deposit 5000", "add 2000 salary")
    if any(w in q for w in ["deposit", "deposite", "add money", "credit "]) and amt is not None and amt > 0 and not is_how_to:
        if is_ghost:
            return "Deposits are disabled in Ghost Mode.", False
        dep_cat = "Salary" if cat == "Other" and "salary" in q else (cat if cat != "Other" else "Salary")
        df_tx = execute_transaction(uname, "Deposit", dep_cat, amt, df_tx, users_db)
        add_security_log(uname, "AI Agent Action", f"Deposited INR {amt:,.2f} ({dep_cat})")
        new_bal = get_balance(df_tx)
        return f"Done! Deposited **INR {amt:,.2f}** under **{dep_cat}**. Your new balance is **INR {new_bal:,.2f}**.", True

    # 5. Send / Transfer Money Action (e.g., "send 500 to ayush", "transfer 1000 to Dhruv")
    if any(w in q for w in ["send", "transfer", "pay "]) and amt is not None and amt > 0 and not is_how_to:
        target_user = None
        for u in users_db.keys():
            if u != uname and re.search(r"\b" + re.escape(u.lower()) + r"\b", q):
                target_user = u
                break
        if target_user:
            if is_ghost:
                return "Transfers are disabled in Ghost Mode.", False
            if is_frozen:
                return "Action blocked: Your Debit Card is **FROZEN**. Say *Unfreeze my card* first!", False
            if amt > balance:
                return f"Insufficient balance! You have **INR {balance:,.2f}**, tried to send **INR {amt:,.2f}**.", False
            risk_score, risk_reasons = analyze_tx_risk(uname, "Transfer", amt, df_tx, st.session_state.shield_alerts)
            if risk_score >= 85:
                users_db[uname]["frozen"] = True
                save_users(users_db)
                add_security_log(uname, "CRITICAL AI Fraud Block", f"Blocked transfer INR {amt:,.2f} to {target_user} | Risk {risk_score}/100: {', '.join(risk_reasons)}")
                return (
                    f"**CRITICAL AI SECURITY BLOCK (Risk {risk_score}/100):** {', '.join(risk_reasons)}. "
                    f"Your Debit Card has been **auto-frozen** for protection!"
                ), True
            if amt >= 25000 or risk_score >= 55:
                otp_code = str(random.randint(1000, 9999))
                st.session_state.pending_otp_tx = {
                    "type": "Transfer",
                    "category": f"To {target_user}",
                    "amount": float(amt),
                    "receiver": target_user,
                    "otp": otp_code,
                }
                why = ", ".join(risk_reasons) if risk_reasons else "High Value"
                add_security_log(uname, "AI Anomaly OTP Gate", f"Risk {risk_score}/100 ({why}) on Transfer INR {amt:,.2f}")
                return (
                    f"**AI Security Gate (Risk {risk_score}/100 - {why}):** Sending **INR {amt:,.2f}** to **{target_user}** requires **2-Step OTP**. "
                    f"Your Demo OTP is **{otp_code}** — open the **Transactions & Split** tab to verify & complete!"
                ), False
            df_tx = execute_transaction(uname, "Transfer", f"To {target_user}", amt, df_tx, users_db, receiver=target_user)
            add_security_log(uname, "AI Agent Action", f"Transferred INR {amt:,.2f} to {target_user}")
            new_bal = get_balance(df_tx)
            return f"Done! Sent **INR {amt:,.2f}** to **{target_user}**. Your new balance is **INR {new_bal:,.2f}**.", True

    # 6. Withdraw Action (e.g., "withdraw 500 for food", "take out 1000")
    if any(w in q for w in ["withdraw", "withdrw", "take out", "cash out", "spend "]) and amt is not None and amt > 0 and not is_how_to:
        if is_ghost:
            return "Withdrawals are disabled in Ghost Mode.", False
        if is_frozen:
            return "Action blocked: Your Debit Card is **FROZEN**. Say *Unfreeze my card* first!", False
        if amt > balance:
            return f"Insufficient balance! Your balance is **INR {balance:,.2f}**.", False
        risk_score, risk_reasons = analyze_tx_risk(uname, "Withdraw", amt, df_tx, st.session_state.shield_alerts)
        if risk_score >= 85:
            users_db[uname]["frozen"] = True
            save_users(users_db)
            add_security_log(uname, "CRITICAL AI Fraud Block", f"Blocked withdraw INR {amt:,.2f} | Risk {risk_score}/100: {', '.join(risk_reasons)}")
            return (
                f"**CRITICAL AI SECURITY BLOCK (Risk {risk_score}/100):** {', '.join(risk_reasons)}. "
                f"Your Debit Card has been **auto-frozen** for protection!"
            ), True
        if amt >= 25000 or risk_score >= 55:
            otp_code = str(random.randint(1000, 9999))
            st.session_state.pending_otp_tx = {
                "type": "Withdraw",
                "category": cat,
                "amount": float(amt),
                "otp": otp_code,
            }
            why = ", ".join(risk_reasons) if risk_reasons else "High Value"
            add_security_log(uname, "AI Anomaly OTP Gate", f"Risk {risk_score}/100 ({why}) on Withdraw INR {amt:,.2f}")
            return (
                f"**AI Security Gate (Risk {risk_score}/100 - {why}):** Withdrawing **INR {amt:,.2f}** requires **2-Step OTP**. "
                f"Your Demo OTP is **{otp_code}** — open the **Transactions & Split** tab to verify & complete!"
            ), False
        df_tx = execute_transaction(uname, "Withdraw", cat, amt, df_tx, users_db)
        add_security_log(uname, "AI Agent Action", f"Withdrew INR {amt:,.2f} ({cat})")
        new_bal = get_balance(df_tx)
        return f"Done! Withdrew **INR {amt:,.2f}** ({cat}). Your new balance is **INR {new_bal:,.2f}**.", True

    # 7. Live AI Account Audit
    if any(w in q for w in ["audit", "full report", "health check", "analyze my account", "analyse my account"]):
        leaks_df = find_money_leaks(df_tx)
        leak_note = f"{len(leaks_df)} recurring leak(s) (~INR {leaks_df['Est. Yearly Drain (INR)'].sum():,.0f}/yr)" if not leaks_df.empty else "No money leaks detected"
        sav_rate = ((income - expense) / income * 100) if income > 0 else 0.0
        card_state = "FROZEN" if is_frozen else "ACTIVE"
        return (
            f"**AI Agent Account Audit for {uname}:**\n"
            f"- **Balance:** INR {balance:,.2f} | **Piggy Bank:** INR {piggy_bal:,.2f}\n"
            f"- **Deposits vs Spent:** INR {income:,.2f} in / INR {expense:,.2f} out (Savings Rate: **{sav_rate:.1f}%**)\n"
            f"- **Credit Score:** **{credit_score}/900** | **Card Status:** {card_state}\n"
            f"- **Security Alerts:** {alerts_count} high-value alert(s) | **Money Leaks:** {leak_note}"
        ), False

    # 8. Last Transactions Query
    if any(w in q for w in ["last transaction", "recent transaction", "last 5", "mini statement", "recent history"]):
        if df_tx.empty:
            return "You have no transactions recorded yet.", False
        recent = df_tx.tail(5).iloc[::-1]
        lines = [f"- `{r['Time']}` | **{r['Type']}** ({r['Category']}): INR {float(r['Amount']):,.2f} [{r['Status']}]" for _, r in recent.iterrows()]
        return "**Your Last Transactions:**\n" + "\n".join(lines), False

    # 9. Money Leaks Live Query
    if any(w in q for w in ["money leak", "leaks", "subscription", "drain"]) and not is_how_to:
        leaks_df = find_money_leaks(df_tx)
        if leaks_df.empty:
            return "Good news! No repeated subscription drains or money leaks were detected in your transactions.", False
        items = [f"- **{r['Category']}** (INR {float(r['Amount (INR)']):,.0f} x {int(r['Count'])}) -> ~INR {float(r['Est. Yearly Drain (INR)']):,.0f}/yr" for _, r in leaks_df.iterrows()]
        return "**AI Money Leak Hunter Results:**\n" + "\n".join(items), False

    # 10. Quick Live Currency Conversion (e.g., "convert 1000 inr to usd" or "convert 5000 usd")
    if "convert" in q and amt is not None:
        rates = {"usd": ("USD", 0.0119), "eur": ("EUR", 0.0110), "gbp": ("GBP", 0.0094), "aed": ("AED", 0.0437), "jpy": ("JPY", 1.82)}
        for k, (code, rate) in rates.items():
            if k in q:
                return f"**Live FX Conversion:** INR {amt:,.2f} = **{code} {amt * rate:,.2f}**", False

    # 11. Quick Live EMI Calculation (e.g., "emi 500000")
    if "emi" in q and amt is not None and amt >= 1000:
        mr = (10.5 / 12) / 100
        emi_val = (amt * mr * ((1 + mr) ** 12)) / (((1 + mr) ** 12) - 1)
        return f"**AI EMI Estimate** (for INR {amt:,.0f} @ 10.5% for 12 months): **INR {emi_val:,.2f}/month** (Total: INR {emi_val * 12:,.2f}).", False

    # Fallback to smart Q&A / Gemini API
    return smart_ai_reply(user_q, uname, balance, piggy_bal, income, expense, credit_score, alerts_count, df_tx, api_key), False

if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "ghost_mode" not in st.session_state:
    st.session_state.ghost_mode = False
if "shield_alerts" not in st.session_state:
    st.session_state.shield_alerts = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "theme" not in st.session_state:
    st.session_state.theme = "Cyber Aurora"
if "pending_otp_tx" not in st.session_state:
    st.session_state.pending_otp_tx = None
if "failed_attempts" not in st.session_state:
    st.session_state.failed_attempts = 0
if "lockout_until" not in st.session_state:
    st.session_state.lockout_until = 0.0
if "last_active_ts" not in st.session_state:
    st.session_state.last_active_ts = time.time()

# Session inactivity auto-lock (15 minutes)
if st.session_state.current_user is not None:
    if time.time() - st.session_state.last_active_ts > 900:
        add_security_log(st.session_state.current_user, "Session Auto-Locked", "Inactive for >15 minutes")
        st.session_state.current_user = None
        st.session_state.ghost_mode = False
        st.session_state.pending_otp_tx = None
        st.warning("Session auto-locked after 15 minutes of inactivity for your security.")
    else:
        st.session_state.last_active_ts = time.time()

st.session_state.theme = st.sidebar.selectbox("Background Theme", list(THEMES.keys()), index=list(THEMES.keys()).index(st.session_state.theme))
apply_theme(st.session_state.theme)
users_db = load_users()

if st.session_state.current_user is None:
    st.title("AI Smart Banking System (Multi-User)")
    st.caption("HOG + Liveness Anti-Spoof | Brute-Force Lockout | Behavioral Fraud AI | SHA-256 Audit Chain")
    now_ts = time.time()
    is_locked_out = now_ts < st.session_state.lockout_until
    if is_locked_out:
        rem_sec = int(st.session_state.lockout_until - now_ts) + 1
        st.error(f"BRUTE-FORCE LOCKDOWN ACTIVE: Too many failed attempts. Please wait {rem_sec} second(s) and click Refresh / Retry.")
    auth_tab1, auth_tab2, auth_tab3 = st.tabs(["Face Scan Login", "Register New User", "PIN / Panic Login"])

    with auth_tab1:
        st.subheader("Automatic Face Recognition Login")
        if not users_db:
            st.info("No users registered yet. Please go to 'Register New User' tab first!")
        else:
            verify_mode = st.selectbox(
                "Verification Mode",
                ["Auto-Detect (Strict Safety)"] + [f"Verify: {u}" for u in users_db.keys()],
            )
            scan_ui_mode = st.radio(
                "Scanner Mode",
                ["LIVE Video Scanner (Movie Style)", "Photo Snapshot Scanner"],
                horizontal=True,
            )
            cam_photo = None
            if scan_ui_mode == "LIVE Video Scanner (Movie Style)":
                if st.button("Start LIVE AI Face Scan (Real-Time Auto Login)"):
                    if is_locked_out:
                        st.error("Login blocked during 30-second Brute-Force Lockdown.")
                    else:
                        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                        if not cap.isOpened():
                            cap = cv2.VideoCapture(0)
                        if not cap.isOpened():
                            st.warning("Live webcam could not open (browser may be using it). Use Manual Photo Scan below!")
                        else:
                            live_slot = st.empty()
                            stat_slot = st.empty()
                            stat_slot.info("LIVE AI SCANNER ACTIVE — Look at the camera (auto-login on face lock)...")
                            matched_user = None
                            matched_sc = 0.0
                            matched_live = 100
                            last_box = None
                            last_frame = None
                            streak = 0
                            try:
                                for idx in range(75):
                                    ret, frame = cap.read()
                                    if not ret or frame is None:
                                        continue
                                    frame = cv2.flip(frame, 1)
                                    last_frame = frame
                                    box = detect_face_box(frame)
                                    prog = abs(((idx % 20) / 10.0) - 1.0)
                                    if box is None:
                                        streak = 0
                                        disp = frame.copy()
                                        h_i, w_i = disp.shape[:2]
                                        cv2.rectangle(disp, (0, 0), (w_i, 28), (8, 14, 26), -1)
                                        cv2.putText(disp, "SYS://LIVE-CAM // SEARCHING FOR FACE TARGET...", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (212, 245, 0), 1, cv2.LINE_AA)
                                        live_slot.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), width="stretch")
                                    else:
                                        last_box = box
                                        if idx % 3 == 0:
                                            live_ok, live_msg, l_sc = check_face_liveness(frame, box)
                                            if live_ok:
                                                if verify_mode.startswith("Verify: "):
                                                    tu = verify_mode.replace("Verify: ", "", 1)
                                                    u_scores = [face_similarity(frame, cv2.imread(p)) for p in get_user_face_paths(tu, users_db[tu])]
                                                    sc_val = max(u_scores) if u_scores else -1.0
                                                    if sc_val >= 0.38:
                                                        streak += 1
                                                        matched_user, matched_sc, matched_live = tu, sc_val, l_sc
                                                    else:
                                                        streak = 0
                                                        matched_user, matched_sc, matched_live = None, sc_val, l_sc
                                                else:
                                                    sc_list = []
                                                    for un, inf in users_db.items():
                                                        us = [face_similarity(frame, cv2.imread(p)) for p in get_user_face_paths(un, inf)]
                                                        if us:
                                                            sc_list.append((max(us), un))
                                                    sc_list.sort(reverse=True)
                                                    bs, bu = sc_list[0] if sc_list else (-1.0, None)
                                                    ss = sc_list[1][0] if len(sc_list) > 1 else -1.0
                                                    if bu is not None and bs >= 0.44 and (len(sc_list) == 1 or (bs - ss) >= 0.04):
                                                        streak += 1
                                                        matched_user, matched_sc, matched_live = bu, bs, l_sc
                                                    else:
                                                        streak = 0
                                                        matched_user, matched_sc, matched_live = None, bs, l_sc
                                            else:
                                                streak = 0
                                        lbl = matched_user if matched_user else "SCANNING"
                                        stg = f"LOCKED ({streak}/2) // {lbl.upper()}" if matched_user else "LIVE GEOMETRY & LIVENESS SCAN..."
                                        hud = draw_cinematic_face_hud(
                                            frame, box, lbl, max(0.0, min(99.9, matched_sc * 100)),
                                            matched_live, granted=bool(matched_user or streak == 0),
                                            scan_progress=prog, stage_text=stg,
                                        )
                                        live_slot.image(cv2.cvtColor(hud, cv2.COLOR_BGR2RGB), width="stretch")
                                        if streak >= 2 and matched_user:
                                            break
                                    time.sleep(0.05)
                            finally:
                                cap.release()

                            if streak >= 2 and matched_user:
                                stat_slot.success(f"LIVE ACCESS GRANTED -> Welcome, {matched_user}! (Match: {matched_sc*100:.1f}%)")
                                add_security_log(matched_user, "Live Face Login", f"Auto-locked score: {matched_sc:.2f} | {get_network_info()}")
                                st.session_state.shield_alerts = check_login_shield(matched_user, users_db)
                                st.session_state.current_user = matched_user
                                st.session_state.ghost_mode = False
                                st.session_state.chat_history = []
                                st.session_state.pending_otp_tx = None
                                st.session_state.failed_attempts = 0
                                st.session_state.last_active_ts = time.time()
                                time.sleep(0.9)
                                st.rerun()
                            else:
                                if last_frame is not None and last_box is not None:
                                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    cv2.imwrite(os.path.join(INTRUDERS_DIR, f"intruder_{ts}.jpg"), last_frame)
                                stat_slot.error(f"Live Scan did not verify a registered face (Score: {matched_sc*100:.0f}%). Select 'Verify: <Your Name>' above or switch to Photo Snapshot Scanner to save this camera's sample!")

            else:
                cam_photo = st.camera_input("Look straight at the camera and click Take Photo")
            if cam_photo is not None:
                img = cv2.imdecode(np.frombuffer(cam_photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                box = detect_face_box(img)
                if is_locked_out:
                    st.error("Login blocked during 30-second Brute-Force Lockdown.")
                elif box is None:
                    st.error("Face not detected clearly. Please face the camera in good light.")
                else:
                    live_ok, live_msg, live_score = check_face_liveness(img, box)
                    if not live_ok:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        cv2.imwrite(os.path.join(INTRUDERS_DIR, f"spoof_{ts}.jpg"), img)
                        st.session_state.failed_attempts += 1
                        if st.session_state.failed_attempts >= 3:
                            st.session_state.lockout_until = time.time() + 30
                            st.session_state.failed_attempts = 0
                        st.error(f"AI Liveness Anti-Spoof Blocked ({live_score}/100): {live_msg}. Snapshot saved!")
                    elif verify_mode.startswith("Verify: "):
                        target_u = verify_mode.replace("Verify: ", "", 1)
                        u_scores = [face_similarity(img, cv2.imread(p)) for p in get_user_face_paths(target_u, users_db[target_u])]
                        sc = max(u_scores) if u_scores else -1.0
                        if sc >= 0.38:
                            hud_slot = st.empty()
                            stat_slot = st.empty()
                            for prog, stg in [(0.15, "1/4 LOCKING TARGET..."), (0.40, "2/4 MAPPING 3D WIREFRAME..."), (0.68, "3/4 ANTI-SPOOF IR CHECK..."), (0.92, "4/4 IDENTITY VERIFIED")]:
                                frame = draw_cinematic_face_hud(img, box, target_u, min(99.9, sc * 100), live_score, granted=True, scan_progress=prog, stage_text=stg)
                                hud_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=stg)
                                time.sleep(0.32)
                            stat_slot.success(f"ACCESS GRANTED -> Welcome, {target_u}! (Match: {sc*100:.1f}% | Liveness: {live_score}/100)")
                            time.sleep(0.7)
                            add_security_log(target_u, "Face Login", f"Verified score: {sc:.2f} | {get_network_info()}")
                            st.session_state.shield_alerts = check_login_shield(target_u, users_db)
                            st.session_state.current_user = target_u
                            st.session_state.ghost_mode = False
                            st.session_state.chat_history = []
                            st.session_state.pending_otp_tx = None
                            st.session_state.failed_attempts = 0
                            st.session_state.last_active_ts = time.time()
                            st.rerun()
                        else:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            cv2.imwrite(os.path.join(INTRUDERS_DIR, f"intruder_{ts}.jpg"), img)
                            st.session_state.failed_attempts += 1
                            if st.session_state.failed_attempts >= 3:
                                st.session_state.lockout_until = time.time() + 30
                                st.session_state.failed_attempts = 0
                            hud_deny = draw_cinematic_face_hud(img, box, target_u, max(0.0, sc * 100), live_score, granted=False)
                            st.image(cv2.cvtColor(hud_deny, cv2.COLOR_BGR2RGB), caption="SECURITY ALERT: BIOMETRIC MISMATCH")
                            st.error(f"ACCESS DENIED: Face did not match {target_u} (Score: {sc:.2f}). Intruder snapshot logged.")
                    else:
                        scores = []
                        for uname, info in users_db.items():
                            u_scores = [face_similarity(img, cv2.imread(p)) for p in get_user_face_paths(uname, info)]
                            if u_scores:
                                scores.append((max(u_scores), uname))
                        scores.sort(reverse=True)
                        best_score, best_user = scores[0] if scores else (-1.0, None)
                        second_score = scores[1][0] if len(scores) > 1 else -1.0

                        # Strict anti-mistake check: high score + clear margin over 2nd best so it NEVER opens wrong account!
                        if best_user is not None and best_score >= 0.44 and (len(scores) == 1 or (best_score - second_score) >= 0.04):
                            hud_slot = st.empty()
                            stat_slot = st.empty()
                            for prog, stg in [(0.15, "1/4 LOCKING TARGET..."), (0.40, "2/4 MAPPING 3D WIREFRAME..."), (0.68, "3/4 ANTI-SPOOF IR CHECK..."), (0.92, "4/4 IDENTITY VERIFIED")]:
                                frame = draw_cinematic_face_hud(img, box, best_user, min(99.9, best_score * 100), live_score, granted=True, scan_progress=prog, stage_text=stg)
                                hud_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=stg)
                                time.sleep(0.32)
                            stat_slot.success(f"ACCESS GRANTED -> Welcome, {best_user}! (Match: {best_score*100:.1f}% | Liveness: {live_score}/100)")
                            time.sleep(0.7)
                            add_security_log(best_user, "Face Login", f"Auto-matched score: {best_score:.2f} | {get_network_info()}")
                            st.session_state.shield_alerts = check_login_shield(best_user, users_db)
                            st.session_state.current_user = best_user
                            st.session_state.ghost_mode = False
                            st.session_state.chat_history = []
                            st.session_state.pending_otp_tx = None
                            st.session_state.failed_attempts = 0
                            st.session_state.last_active_ts = time.time()
                            st.rerun()
                        elif best_user is not None and best_score >= 0.34:
                            top_names = ", ".join(f"{u} ({s:.2f})" for s, u in scores[:2])
                            st.warning(f"Close match between accounts: {top_names}. Select 'Verify: <Your Name>' above so it never opens someone else's account!")
                        else:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            cv2.imwrite(os.path.join(INTRUDERS_DIR, f"intruder_{ts}.jpg"), img)
                            st.session_state.failed_attempts += 1
                            if st.session_state.failed_attempts >= 3:
                                st.session_state.lockout_until = time.time() + 30
                                st.session_state.failed_attempts = 0
                            hud_deny = draw_cinematic_face_hud(img, box, "UNKNOWN", max(0.0, best_score * 100), live_score, granted=False)
                            st.image(cv2.cvtColor(hud_deny, cv2.COLOR_BGR2RGB), caption="SECURITY ALERT: UNKNOWN FACE BLOCKED")
                            st.error(f"ACCESS DENIED: Face not recognized! Intruder photo saved (Best match: {best_score:.2f}).")
                            with st.expander("New webcam or dim light? Verify PIN once to save this face photo"):
                                fix_u = st.selectbox("Your Account", list(users_db.keys()), key="fix_face_u")
                                fix_p = st.text_input("Enter 4-digit PIN", type="password", max_chars=4, key="fix_face_p")
                                if st.button("Verify PIN & Update My Face"):
                                    if users_db[fix_u]["pin"] == fix_p:
                                        ex = users_db[fix_u].get("extra_faces", [])
                                        fp = os.path.join(FACES_DIR, f"{fix_u}_{len(ex)+2}.jpg")
                                        cv2.imwrite(fp, img)
                                        ex.append(fp)
                                        users_db[fix_u]["extra_faces"] = ex[-3:]
                                        save_users(users_db)
                                        add_security_log(fix_u, "Face Sample Added", "Updated face for new webcam/lighting")
                                        st.success("Face updated! Logging you in...")
                                        st.session_state.current_user = fix_u
                                        st.session_state.ghost_mode = False
                                        st.session_state.failed_attempts = 0
                                        st.session_state.last_active_ts = time.time()
                                        st.rerun()
                                    else:
                                        st.error("Wrong PIN!")

    with auth_tab2:
        st.subheader("Create a New Account with Face Scan")
        new_name = st.text_input("Full Name / Username (e.g., Rahul)")
        new_pin = st.text_input("Set 4-digit PIN", type="password", max_chars=4)
        panic_pin = st.text_input("Set 4-digit Panic/Ghost PIN (Default: 0000)", value="0000", type="password", max_chars=4)
        init_deposit = st.number_input("Initial Deposit (INR)", min_value=500.0, value=50000.0, step=1000.0)
        reg_photo = st.camera_input("Take a photo for Face Registration")
        if st.button("Register Account"):
            cname = new_name.strip()
            if not cname or len(new_pin) != 4 or not new_pin.isdigit():
                st.error("Please enter a valid name and a 4-digit numeric PIN.")
            elif cname in users_db:
                st.error("This username already exists! Choose another name.")
            elif reg_photo is None:
                st.error("Please take a photo using the camera first.")
            else:
                img = cv2.imdecode(np.frombuffer(reg_photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if detect_face_box(img) is None:
                    st.error("Face not detected clearly. Please retake the photo.")
                else:
                    fpath = os.path.join(FACES_DIR, f"{cname}.jpg")
                    cv2.imwrite(fpath, img)
                    users_db[cname] = {
                        "pin": new_pin,
                        "panic_pin": panic_pin if len(panic_pin) == 4 and panic_pin.isdigit() else "0000",
                        "face_path": fpath,
                        "extra_faces": [],
                        "account_no": make_account_no(cname),
                        "frozen": False,
                        "budget": 30000.0,
                        "piggy_bank": 0.0,
                        "trusted_net": get_network_info(),
                    }
                    save_users(users_db)
                    save_transactions(cname, pd.DataFrame([{"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Type": "Deposit", "Category": "Initial Deposit", "Amount": float(init_deposit), "Status": "Safe"}]))
                    add_security_log(cname, "Account Created", f"Initial Deposit INR {init_deposit:,.2f} | {get_network_info()}")
                    st.success(f"Account {users_db[cname]['account_no']} created for {cname}!")

    with auth_tab3:
        st.subheader("PIN / Ghost Panic Login")
        if not users_db:
            st.info("No users registered yet.")
        else:
            sel_user = st.selectbox("Select Account", list(users_db.keys()))
            pin_in = st.text_input("Enter 4-digit PIN (or Panic PIN 0000 for Ghost Mode)", type="password")
            if st.button("Login with PIN"):
                if is_locked_out:
                    st.error("PIN Login blocked during 30-second Brute-Force Lockdown.")
                    st.stop()
                user_panic = users_db[sel_user].get("panic_pin", "0000")
                if users_db[sel_user]["pin"] == pin_in:
                    st.session_state.failed_attempts = 0
                    st.session_state.last_active_ts = time.time()
                    add_security_log(sel_user, "PIN Login", f"Logged in via PIN | {get_network_info()}")
                    st.session_state.shield_alerts = check_login_shield(sel_user, users_db)
                    st.session_state.current_user = sel_user
                    st.session_state.ghost_mode = False
                    st.session_state.chat_history = []
                    st.session_state.pending_otp_tx = None
                    st.rerun()
                elif pin_in == user_panic:
                    add_security_log(sel_user, "PANIC GHOST MODE TRIGGERED", f"Decoy account opened! | {get_network_info()}")
                    st.session_state.current_user = sel_user
                    st.session_state.ghost_mode = True
                    st.session_state.shield_alerts = []
                    st.rerun()
                else:
                    st.session_state.failed_attempts += 1
                    add_security_log(sel_user, "Failed PIN Attempt", f"Wrong PIN entered (Attempt {st.session_state.failed_attempts}/3) | {get_network_info()}")
                    if st.session_state.failed_attempts >= 3:
                        st.session_state.lockout_until = time.time() + 30
                        st.session_state.failed_attempts = 0
                        add_security_log(sel_user, "Brute-Force Lockout", "30-second lockdown triggered after 3 failed attempts")
                        st.error("3 Failed Attempts! Account locked for 30 seconds.")
                    else:
                        st.error(f"Wrong PIN! ({3 - st.session_state.failed_attempts} attempt(s) left before 30s lockdown)")

elif st.session_state.ghost_mode:
    uname = st.session_state.current_user
    st.sidebar.title(f"Account: {uname}")
    st.sidebar.metric("Current Balance", "INR 500.00")
    if st.sidebar.button("Emergency Panic Lock"):
        users_db[uname]["frozen"] = True
        save_users(users_db)
        add_security_log(uname, "Emergency Panic Lock", "Card frozen + immediate session termination")
        st.session_state.current_user = None
        st.session_state.ghost_mode = False
        st.session_state.chat_history = []
        st.session_state.pending_otp_tx = None
        st.rerun()
    if st.sidebar.button("Logout"):
        st.session_state.current_user = None
        st.session_state.ghost_mode = False
        st.rerun()

    st.title(f"{uname}'s Banking Dashboard")
    m1, m2, m3 = st.columns(3)
    m1.metric("Available Balance", "INR 500")
    m2.metric("Total Deposits", "INR 1,200")
    m3.metric("Total Spent", "INR 700")

    decoy_df = pd.DataFrame([
        {"Time": "2026-11-22 14:10", "Type": "Deposit", "Category": "Allowance", "Amount": 1200.0, "Status": "Safe"},
        {"Time": "2026-11-23 11:20", "Type": "Withdraw", "Category": "Food", "Amount": 450.0, "Status": "Safe"},
        {"Time": "2026-11-23 18:05", "Type": "Withdraw", "Category": "Travel", "Amount": 250.0, "Status": "Safe"},
    ])
    st.subheader("Recent Transactions")
    st.dataframe(decoy_df, width="stretch")

else:
    uname = st.session_state.current_user
    uinfo = users_db.get(uname, {})
    acc_no = uinfo.get("account_no", make_account_no(uname))
    face_path = uinfo.get("face_path", "")
    is_frozen = bool(uinfo.get("frozen", False))
    user_budget = float(uinfo.get("budget", 30000.0))
    piggy_bal = float(uinfo.get("piggy_bank", 0.0))

    df_tx = load_transactions(uname)
    current_balance = get_balance(df_tx)
    total_income = float(df_tx[df_tx["Type"] == "Deposit"]["Amount"].sum()) if not df_tx.empty else 0.0
    total_expense = float(df_tx[df_tx["Type"].isin(["Withdraw", "Transfer"])]["Amount"].sum()) if not df_tx.empty else 0.0
    alerts_count = int(df_tx["Status"].str.contains("Alert", na=False).sum()) if not df_tx.empty else 0
    savings_ratio = ((total_income - total_expense) / total_income) if total_income > 0 else 0.0
    credit_score = int(max(300, min(900, 550 + savings_ratio * 300 - alerts_count * 40)))

    st.sidebar.title(f"Account: {uname}")
    st.sidebar.caption(f"A/C No: {acc_no} | UPI: {uname.lower()}@aibank")
    if face_path and os.path.exists(face_path):
        st.sidebar.image(face_path, width=120)
    st.sidebar.metric("Current Balance", f"INR {current_balance:,.2f}")
    st.sidebar.metric("Digital Piggy Bank", f"INR {piggy_bal:,.2f}")

    if piggy_bal > 0:
        if st.sidebar.button("Withdraw Piggy Bank to Main"):
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            df_tx = pd.concat([df_tx, pd.DataFrame([{"Time": now_str, "Type": "Deposit", "Category": "Piggy Bank Transfer", "Amount": float(piggy_bal), "Status": "Safe"}])], ignore_index=True)
            save_transactions(uname, df_tx)
            users_db[uname]["piggy_bank"] = 0.0
            save_users(users_db)
            add_security_log(uname, "Piggy Bank Redeemed", f"Transferred INR {piggy_bal:,.2f} to main balance")
            st.rerun()

    freeze_toggle = st.sidebar.toggle("Freeze Debit Card", value=is_frozen)
    if freeze_toggle != is_frozen:
        users_db[uname]["frozen"] = freeze_toggle
        save_users(users_db)
        add_security_log(uname, "Card Status Changed", "Frozen" if freeze_toggle else "Unfrozen")
        st.rerun()

    gemini_key = st.sidebar.text_input("Optional: Gemini API Key", type="password")
    if st.sidebar.button("Logout"):
        st.session_state.current_user = None
        st.session_state.ghost_mode = False
        st.session_state.chat_history = []
        st.session_state.pending_otp_tx = None
        st.rerun()

    st.title(f"{uname}'s Smart Banking Dashboard")
    st.caption(f"Account: {acc_no} | AI Fraud Shield: ACTIVE | SHA-256 Audit Chain: ON | Session Auto-Lock: 15m")
    if st.session_state.shield_alerts:
        st.warning("Network & Odd-Hour Shield Alert: " + " | ".join(st.session_state.shield_alerts))

    card_cls = "bank-card bank-card-frozen" if is_frozen else "bank-card"
    card_status = "FROZEN" if is_frozen else "ACTIVE"
    st.markdown(
        f"""<div class="{card_cls}">
        <div style="display:flex;justify-content:space-between;font-size:13px;opacity:0.85;">
            <span>AI SMART BANK DEBIT CARD</span><span>STATUS: {card_status}</span>
        </div>
        <div style="font-size:20px;letter-spacing:2px;margin:12px 0;font-weight:700;">{make_card_no(uname)}</div>
        <div style="display:flex;justify-content:space-between;font-size:13px;">
            <span>HOLDER: {uname.upper()}</span><span>VALID THRU: 11/30</span><span>UPI: {uname.lower()}@aibank</span>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Available Balance", f"INR {current_balance:,.0f}")
    m2.metric("Piggy Bank Savings", f"INR {piggy_bal:,.0f}")
    m3.metric("Total Spent", f"INR {total_expense:,.0f}")
    m4.metric("Fraud Alerts", f"{alerts_count}")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Transactions & Split",
        "Analytics & Time-Machine",
        "Fraud, Credit, FD & FX",
        "AI Agent & Voice",
        "Security & Shield",
        "Bank Manager",
    ])

    with tab1:
        if is_frozen:
            st.error("Your card is FROZEN! Withdrawals, transfers, and bill payments are blocked until you unfreeze it from the sidebar.")

        if st.session_state.pending_otp_tx is not None:
            ptx = st.session_state.pending_otp_tx
            st.warning(f"2-Step OTP Verification Required for INR {ptx['amount']:,.2f} ({ptx['type']})")
            st.info(f"Demo Security OTP: **{ptx['otp']}** (Enter this code below to confirm)")
            otp_col1, otp_col2, otp_col3 = st.columns([2, 1, 1])
            with otp_col1:
                entered_otp = st.text_input("Enter 4-digit Security OTP", max_chars=4)
            with otp_col2:
                if st.button("Verify & Pay"):
                    if entered_otp == ptx["otp"]:
                        execute_transaction(uname, ptx["type"], ptx["category"], ptx["amount"], df_tx, users_db, ptx.get("receiver"))
                        st.session_state.pending_otp_tx = None
                        st.success("OTP Verified! High-value transaction completed.")
                        st.rerun()
                    else:
                        st.error("Invalid OTP! Transaction declined.")
            with otp_col3:
                if st.button("Cancel OTP"):
                    st.session_state.pending_otp_tx = None
                    st.rerun()

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Deposit / Withdraw")
            t_type = st.selectbox("Transaction Type", ["Deposit", "Withdraw", "Transfer"])
            category = st.selectbox("Category", ["Salary", "Shopping", "Food", "Bills", "Investment", "Other"])
            amount = st.number_input("Amount (INR)", min_value=1.0, step=100.0)
            if st.button("Submit Transaction"):
                if is_frozen and t_type != "Deposit":
                    st.error("Card is frozen! Unfreeze your card first.")
                elif t_type in ["Withdraw", "Transfer"] and amount > current_balance:
                    st.error("Insufficient balance!")
                elif t_type != "Deposit":
                    r_score, r_reasons = analyze_tx_risk(uname, t_type, float(amount), df_tx, st.session_state.shield_alerts)
                    if r_score >= 85:
                        users_db[uname]["frozen"] = True
                        save_users(users_db)
                        add_security_log(uname, "CRITICAL AI Fraud Block", f"Blocked {t_type} INR {amount:,.2f} | Risk {r_score}/100")
                        st.error(f"CRITICAL AI FRAUD BLOCK (Risk {r_score}/100): {', '.join(r_reasons)}. Card auto-frozen!")
                        st.rerun()
                    elif amount >= 25000 or r_score >= 55:
                        st.session_state.pending_otp_tx = {
                            "type": t_type,
                            "category": category,
                            "amount": float(amount),
                            "otp": str(random.randint(1000, 9999)),
                        }
                        add_security_log(uname, "AI Anomaly OTP Gate", f"Risk {r_score}/100 on {t_type} INR {amount:,.2f}")
                        st.rerun()
                    else:
                        execute_transaction(uname, t_type, category, float(amount), df_tx, users_db)
                        st.rerun()
                elif False:
                    st.session_state.pending_otp_tx = {
                        "type": t_type,
                        "category": category,
                        "amount": float(amount),
                        "otp": str(random.randint(1000, 9999)),
                    }
                    st.rerun()
                else:
                    execute_transaction(uname, t_type, category, float(amount), df_tx, users_db)
                    st.rerun()

        with col_b:
            st.subheader("Send Money & Split Bill")
            other_users = [u for u in users_db.keys() if u != uname]
            if not other_users:
                st.info("Register a 2nd user to test live User-to-User transfer & Split Bill!")
            else:
                receiver = st.selectbox("Select Receiver", other_users)
                send_amt = st.number_input("Transfer Amount (INR)", min_value=1.0, step=500.0)
                if st.button("Send Money Now"):
                    if is_frozen:
                        st.error("Card is frozen! Unfreeze your card first.")
                    elif send_amt > current_balance:
                        st.error("Insufficient balance!")
                    elif send_amt >= 25000:
                        st.session_state.pending_otp_tx = {
                            "type": "Transfer",
                            "category": f"To {receiver}",
                            "amount": float(send_amt),
                            "receiver": receiver,
                            "otp": str(random.randint(1000, 9999)),
                        }
                        st.rerun()
                    else:
                        execute_transaction(uname, "Transfer", f"To {receiver}", float(send_amt), df_tx, users_db, receiver=receiver)
                        st.success(f"Sent INR {send_amt:,.2f} to {receiver}!")
                        st.rerun()

                with st.expander("Split a Group Bill Equally"):
                    split_members = st.multiselect("Select Friends to Split With", other_users)
                    total_bill = st.number_input("Total Group Bill (INR)", min_value=100.0, value=1000.0, step=100.0)
                    if st.button("Split & Pay My Share"):
                        share = round(total_bill / (len(split_members) + 1), 2)
                        if is_frozen or share > current_balance or not split_members:
                            st.error("Select at least 1 friend and ensure card is active with enough balance.")
                        else:
                            execute_transaction(uname, "Transfer", f"Split Bill ({len(split_members)+1} way)", share, df_tx, users_db, receiver=split_members[0])
                            st.success(f"Paid your share of INR {share:,.2f}!")
                            st.rerun()

        st.subheader("Quick Bill Pay (Auto Round-Up to Piggy Bank)")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Mobile Recharge (INR 299)"):
                if is_frozen or current_balance < 299:
                    st.error("Card frozen or insufficient balance!")
                else:
                    execute_transaction(uname, "Withdraw", "Bills", 299.0, df_tx, users_db)
                    st.rerun()
        with b2:
            if st.button("Electricity Bill (INR 1,250)"):
                if is_frozen or current_balance < 1250:
                    st.error("Card frozen or insufficient balance!")
                else:
                    execute_transaction(uname, "Withdraw", "Bills", 1250.0, df_tx, users_db)
                    st.rerun()
        with b3:
            if st.button("Wi-Fi / Broadband (INR 799)"):
                if is_frozen or current_balance < 799:
                    st.error("Card frozen or insufficient balance!")
                else:
                    execute_transaction(uname, "Withdraw", "Bills", 799.0, df_tx, users_db)
                    st.rerun()

        st.subheader("Transaction History & Filter")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            filter_type = st.selectbox("Filter by Type", ["All", "Deposit", "Withdraw", "Transfer"])
        with f_col2:
            search_kw = st.text_input("Search Category or Status")

        filtered_df = df_tx.copy()
        if filter_type != "All":
            filtered_df = filtered_df[filtered_df["Type"] == filter_type]
        if search_kw.strip():
            kw = search_kw.strip().lower()
            filtered_df = filtered_df[
                filtered_df["Category"].astype(str).str.lower().str.contains(kw)
                | filtered_df["Status"].astype(str).str.lower().str.contains(kw)
            ]

        st.dataframe(filtered_df.iloc[::-1], width="stretch")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Download Statement (CSV)", data=df_tx.to_csv(index=False).encode("utf-8"), file_name=f"{uname}_statement.csv", mime="text/csv")
        with d2:
            if not df_tx.empty:
                last = df_tx.iloc[-1]
                receipt_txt = (
                    f"=== AI SMART BANK RECEIPT ===\n"
                    f"Account Holder : {uname}\n"
                    f"Account Number : {acc_no}\n"
                    f"Date & Time    : {last['Time']}\n"
                    f"Type           : {last['Type']}\n"
                    f"Category       : {last['Category']}\n"
                    f"Amount         : INR {float(last['Amount']):,.2f}\n"
                    f"Status         : {last['Status']}\n"
                    f"Closing Balance: INR {current_balance:,.2f}\n"
                    f"=============================\n"
                )
                st.download_button("Download Receipt (.txt)", data=receipt_txt.encode("utf-8"), file_name=f"{uname}_receipt.txt", mime="text/plain")
        with d3:
            html_rep = build_html_report(uname, acc_no, current_balance, piggy_bal, total_income, total_expense, credit_score, alerts_count)
            st.download_button("Download Health Report (.html)", data=html_rep.encode("utf-8"), file_name=f"{uname}_report.html", mime="text/html")

    with tab2:
        sav_pct = ((total_income - total_expense) / total_income * 100) if total_income > 0 else 0.0
        avg_tx = float(df_tx["Amount"].mean()) if not df_tx.empty else 0.0
        k1, k2, k3 = st.columns(3)
        k1.metric("Net Savings Rate", f"{sav_pct:.1f}%")
        k2.metric("Average Transaction", f"INR {avg_tx:,.0f}")
        k3.metric("Total Transactions", f"{len(df_tx)}")

        st.subheader("AI Money Leak & Subscription Hunter")
        leaks_df = find_money_leaks(df_tx)
        if leaks_df.empty:
            st.info("No repeated subscriptions or money leaks detected yet. Repeat a bill payment (e.g., INR 299 twice) to see it spotted!")
        else:
            total_yearly_leak = float(leaks_df["Est. Yearly Drain (INR)"].sum())
            st.warning(f"Detected {len(leaks_df)} recurring money leak(s)! Estimated yearly drain: **INR {total_yearly_leak:,.0f}**")
            st.dataframe(leaks_df, width="stretch")

        st.subheader("Monthly Budget Limit & Savings Goal")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            new_budget = st.number_input("Monthly Spending Budget (INR)", min_value=1000.0, value=user_budget, step=1000.0)
            if new_budget != user_budget:
                users_db[uname]["budget"] = float(new_budget)
                save_users(users_db)
            budget_ratio = min(1.0, total_expense / new_budget) if new_budget > 0 else 0.0
            st.progress(budget_ratio)
            if total_expense > new_budget:
                st.error(f"Budget Exceeded! Spent INR {total_expense:,.0f} / INR {new_budget:,.0f}")
            elif budget_ratio >= 0.8:
                st.warning(f"Budget Alert: {budget_ratio * 100:.1f}% used (INR {total_expense:,.0f} / INR {new_budget:,.0f})")
            else:
                st.success(f"Budget Healthy: {budget_ratio * 100:.1f}% used (INR {total_expense:,.0f} / INR {new_budget:,.0f})")

        with b_col2:
            goal_amt = st.number_input("Target Savings Goal (INR)", min_value=1000.0, value=100000.0, step=5000.0)
            prog = min(1.0, max(0.0, current_balance / goal_amt))
            st.progress(prog)
            st.write(f"Goal Achieved: **{prog * 100:.1f}%** (INR {current_balance:,.0f} / INR {goal_amt:,.0f})")

        st.subheader("AI Financial Time-Machine (5-Year Wealth Projection)")
        monthly_save = st.slider("Expected Monthly Savings (INR)", min_value=1000, max_value=50000, value=5000, step=1000)
        tm_rows = []
        for yr in range(0, 6):
            tm_rows.append({"Year": f"Year {yr}", "Path": "Current Habit", "Projected Wealth": round(current_balance + monthly_save * 12 * yr, 0)})
            tm_rows.append({"Year": f"Year {yr}", "Path": "Smart Saver (+8% FD)", "Projected Wealth": round(current_balance * (1.08 ** yr) + (monthly_save * 12) * (((1.08 ** yr) - 1) / 0.08 if yr > 0 else 0), 0)})
            tm_rows.append({"Year": f"Year {yr}", "Path": "Mutual Fund SIP (+12%)", "Projected Wealth": round(current_balance * (1.12 ** yr) + (monthly_save * 12) * (((1.12 ** yr) - 1) / 0.12 if yr > 0 else 0), 0)})
            tm_rows.append({"Year": f"Year {yr}", "Path": "High Spender (-30%)", "Projected Wealth": round(current_balance + (monthly_save * 0.7) * 12 * yr, 0)})
        tm_chart = alt.Chart(pd.DataFrame(tm_rows)).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("Year:N", sort=None, axis=alt.Axis(labelAngle=0, grid=True)),
            y=alt.Y("Projected Wealth:Q", axis=alt.Axis(grid=True)),
            color="Path:N",
            tooltip=["Year", "Path", "Projected Wealth"],
        ).properties(height=280)
        st.altair_chart(tm_chart, width="stretch")

        if not df_tx.empty:
            g1, g2 = st.columns(2)
            with g1:
                st.subheader("Category-wise Breakdown")
                cat_df = df_tx.groupby("Category", as_index=False)["Amount"].sum()
                bars = alt.Chart(cat_df).mark_bar(size=38, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    x=alt.X("Category:N", title="Category", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Amount:Q", title="Amount (INR)", axis=alt.Axis(grid=True)),
                    color=alt.Color("Category:N", legend=None),
                    tooltip=["Category", "Amount"],
                )
                labels = bars.mark_text(dy=-8, color="#f8fafc", fontSize=12).encode(text=alt.Text("Amount:Q", format=",.0f"))
                st.altair_chart((bars + labels).properties(height=300), width="stretch")

            with g2:
                st.subheader("Income vs Expense Share")
                type_df = df_tx.groupby("Type", as_index=False)["Amount"].sum()
                donut = alt.Chart(type_df).mark_arc(innerRadius=55, outerRadius=105).encode(
                    theta=alt.Theta("Amount:Q"),
                    color=alt.Color("Type:N", scale=alt.Scale(range=["#22c55e", "#ef4444", "#f59e0b"])),
                    tooltip=["Type", "Amount"],
                ).properties(height=300)
                st.altair_chart(donut, width="stretch")

            st.subheader("Transaction Flow Graph")
            trend_df = df_tx.reset_index().rename(columns={"index": "Step"})
            trend_df["Step"] = trend_df["Step"] + 1
            line_chart = alt.Chart(trend_df).mark_line(point=True, strokeWidth=3, color="#38bdf8").encode(
                x=alt.X("Step:O", title="Transaction No.", axis=alt.Axis(labelAngle=0, grid=True)),
                y=alt.Y("Amount:Q", title="Amount (INR)", axis=alt.Axis(grid=True)),
                tooltip=["Time", "Type", "Category", "Amount"],
            ).properties(height=270)
            st.altair_chart(line_chart, width="stretch")

            g3, g4 = st.columns(2)
            with g3:
                st.subheader("Cumulative Balance Growth")
                bal_df = trend_df.copy()
                signed_amt = np.where(bal_df["Type"] == "Deposit", bal_df["Amount"], -bal_df["Amount"])
                bal_df["Running Balance"] = signed_amt.cumsum()
                area_chart = alt.Chart(bal_df).mark_area(
                    line={"color": "#00f5d4", "strokeWidth": 3},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[alt.GradientStop(color="rgba(0,245,212,0.55)", offset=0), alt.GradientStop(color="rgba(0,245,212,0.02)", offset=1)],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                ).encode(
                    x=alt.X("Step:O", title="Transaction No.", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Running Balance:Q", title="Balance (INR)", axis=alt.Axis(grid=True)),
                    tooltip=["Time", "Type", "Amount", "Running Balance"],
                ).properties(height=260)
                st.altair_chart(area_chart, width="stretch")

            with g4:
                st.subheader("Security Status Breakdown")
                stat_df = df_tx.groupby("Status", as_index=False).size().rename(columns={"size": "Count"})
                stat_chart = alt.Chart(stat_df).mark_bar(size=42, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    x=alt.X("Status:N", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Count:Q", title="Transactions", axis=alt.Axis(grid=True)),
                    color=alt.Color("Status:N", scale=alt.Scale(range=["#22c55e", "#ef4444", "#f59e0b"])),
                    tooltip=["Status", "Count"],
                ).properties(height=260)
                st.altair_chart(stat_chart, width="stretch")

    with tab3:
        st.subheader("AI Risk & Credit Score Analysis")
        tier = "Prime (Low Risk)" if credit_score >= 750 else ("Standard (Moderate)" if credit_score >= 600 else "Needs Improvement")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Credit Score", f"{credit_score} / 900")
        c2.metric("Credit Tier", tier)
        c3.metric("Personal Loan (3x)", f"INR {max(0.0, current_balance * 3):,.0f}")
        c4.metric("Home Loan Est. (10x)", f"INR {max(0.0, current_balance * 10):,.0f}")
        st.info("AI Credit Tips: Keep High-Value Alerts at 0, maintain a >30% savings rate, and use Digital Piggy Bank round-ups to boost your score.")

        st.subheader("Loan EMI Calculator")
        l_amt = st.number_input("Loan Amount (INR)", min_value=1000.0, value=100000.0, step=5000.0)
        l_rate = st.slider("Annual Interest Rate (%)", min_value=5.0, max_value=24.0, value=10.5, step=0.5)
        l_months = st.slider("Tenure (Months)", min_value=6, max_value=60, value=12, step=6)
        mr = (l_rate / 12) / 100
        emi = (l_amt * mr * ((1 + mr) ** l_months)) / (((1 + mr) ** l_months) - 1)
        st.info(f"Estimated Monthly EMI: **INR {emi:,.2f}** (Total Payable: INR {emi * l_months:,.2f})")

        st.subheader("Fixed Deposit (FD) Return Calculator")
        fd_amt = st.number_input("FD Principal (INR)", min_value=1000.0, value=50000.0, step=5000.0)
        fd_rate = st.slider("FD Interest Rate (% p.a.)", min_value=4.0, max_value=10.0, value=7.2, step=0.2)
        fd_years = st.slider("FD Duration (Years)", min_value=1, max_value=10, value=3)
        fd_maturity = fd_amt * ((1 + fd_rate / 100) ** fd_years)
        st.success(f"Maturity Value: **INR {fd_maturity:,.2f}** (Interest Earned: INR {fd_maturity - fd_amt:,.2f})")

        st.subheader("Live Currency Converter (From INR)")
        rates = {"USD ($)": 0.0119, "EUR (€)": 0.0110, "GBP (£)": 0.0094, "AED": 0.0437, "JPY (¥)": 1.82}
        fx_col1, fx_col2 = st.columns(2)
        with fx_col1:
            inr_conv = st.number_input("INR to Convert", min_value=1.0, value=max(1.0, current_balance), step=500.0)
        with fx_col2:
            target_cur = st.selectbox("Target Currency", list(rates.keys()))
        st.info(f"INR {inr_conv:,.2f} = **{target_cur.split()[0]} {inr_conv * rates[target_cur]:,.2f}**")
        fx_all = pd.DataFrame([{"Currency": k, "Rate (per 1 INR)": v, "Converted Value": round(inr_conv * v, 2)} for k, v in rates.items()])
        st.dataframe(fx_all, width="stretch")

    with tab4:
        st.subheader("Autonomous AI Banking Agent & Voice Assistant")
        st.caption("Ask questions OR give real commands: 'Deposit 2000', 'Withdraw 500 for food', 'Send 300 to ayush', 'Pay wifi bill', 'Freeze my card', 'Audit my account'")
        with st.expander("AI Agent Capabilities & Sample Commands"):
            st.markdown(
                "- **Execute Actions:** `Deposit 5000`, `Withdraw 300 for food`, `Send 500 to ayush`, `Pay wifi bill`, `Freeze my card`, `Redeem piggy bank`\n"
                "- **Live Analytics:** `Audit my account`, `Show my last 5 transactions`, `Check my money leaks`, `emi 100000`, `convert 1000 inr to usd`\n"
                "- **Banking Q&A:** Ask about *Account No / UPI*, *Credit Score*, *Loan Limit*, *NEFT/RTGS/IMPS*, *Compound Interest / SIP*, or *Ghost Panic PIN*."
            )
        if st.session_state.chat_history:
            if st.button("Clear AI Chat History"):
                st.session_state.chat_history = []
                st.rerun()

        ag1, ag2, ag3, ag4 = st.columns(4)
        quick_cmd = None
        with ag1:
            if st.button("Run Full AI Audit"):
                quick_cmd = "Audit my account"
        with ag2:
            if st.button("Last 5 Transactions"):
                quick_cmd = "Show my last 5 transactions"
        with ag3:
            if st.button("Check Money Leaks"):
                quick_cmd = "Check my money leaks"
        with ag4:
            if st.button("Speak Account Summary"):
                summary_speech = (
                    f"Hello {uname}. Your available balance is {current_balance:,.0f} rupees, "
                    f"and your Digital Piggy Bank holds {piggy_bal:,.0f} rupees. "
                    f"Your credit score is {credit_score} out of 900."
                )
                speak_text(summary_speech)

        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(msg)

        if st.session_state.chat_history and st.session_state.chat_history[-1][0] == "assistant":
            if st.button("Listen to Last AI Reply"):
                speak_text(st.session_state.chat_history[-1][1])

        user_prompt = st.chat_input("Ask a question or give an AI Agent command (e.g. Deposit 1000)...")
        active_prompt = quick_cmd or user_prompt
        if active_prompt:
            st.session_state.chat_history.append(("user", active_prompt))
            reply, mutated = run_ai_agent(
                active_prompt, uname, df_tx, users_db, is_frozen, st.session_state.ghost_mode, gemini_key
            )
            st.session_state.chat_history.append(("assistant", reply))
            st.rerun()

    with tab5:
        st.subheader("Add Extra Face Photo (With Glasses / Lab Lighting)")
        st.caption("Add a photo with glasses or in new lighting so Face Scan recognizes you automatically in every situation.")
        new_face_photo = st.camera_input("Capture an additional Face Scan photo")
        if new_face_photo is not None:
            if st.button("Add This Face Photo to My Profile"):
                new_img = cv2.imdecode(np.frombuffer(new_face_photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if detect_face_box(new_img) is None:
                    st.error("Face not detected clearly. Please try again.")
                else:
                    extra_list = uinfo.get("extra_faces", [])
                    idx = len(extra_list) + 2
                    fpath = os.path.join(FACES_DIR, f"{uname}_{idx}.jpg")
                    cv2.imwrite(fpath, new_img)
                    extra_list.append(fpath)
                    users_db[uname]["extra_faces"] = extra_list[-3:]
                    save_users(users_db)
                    add_security_log(uname, "Face Sample Added", "Added extra face photo (glasses/lighting)")
                    st.success("Extra face sample saved! Face Scan will now recognize you automatically.")
                    st.rerun()

        st.subheader("Network & Odd-Hour Security Shield")
        cur_net = get_network_info()
        saved_net = uinfo.get("trusted_net", cur_net)
        st.info(f"Current Network/Device: **{cur_net}** | Trusted Baseline: **{saved_net}**")
        if st.button("Set Current Network as Trusted"):
            users_db[uname]["trusted_net"] = cur_net
            save_users(users_db)
            add_security_log(uname, "Trusted Network Updated", cur_net)
            st.success("Trusted network updated!")

        st.subheader("Unauthorized Face / Intruder Alerts")
        intruder_files = sorted(
            [f for f in os.listdir(INTRUDERS_DIR) if f.lower().endswith((".jpg", ".png"))],
            reverse=True,
        )
        if not intruder_files:
            st.success("No unauthorized face attempts detected.")
        else:
            st.warning(f"Detected {len(intruder_files)} unauthorized face scan attempt(s):")
            cols_int = st.columns(min(3, len(intruder_files)))
            for idx, fname in enumerate(intruder_files[:3]):
                with cols_int[idx]:
                    st.image(os.path.join(INTRUDERS_DIR, fname), caption=fname, width=180)
            if st.button("Clear Intruder Snapshots"):
                for fname in intruder_files:
                    try:
                        os.remove(os.path.join(INTRUDERS_DIR, fname))
                    except Exception:
                        pass
                add_security_log(uname, "Intruder Gallery Cleared", f"Removed {len(intruder_files)} snapshots")
                st.rerun()

        st.subheader("6-Layer AI Defense Architecture")
        defense_df = pd.DataFrame([
            {"Security Layer": "1. Multi-Scale Biometric Face Lock", "Protection": "Prevents unauthorized cross-account logins", "Status": "ACTIVE"},
            {"Security Layer": "2. AI Liveness Anti-Spoofing", "Protection": "Blocks printed/phone-screen photo attacks", "Status": "ACTIVE"},
            {"Security Layer": "3. 3-Strike Brute-Force Lockout", "Protection": "30-second lockdown after 3 failed attempts", "Status": "ACTIVE"},
            {"Security Layer": "4. Behavioral Velocity Fraud AI", "Protection": "Forces OTP (>=55 risk) or auto-freezes (>=85)", "Status": "ACTIVE"},
            {"Security Layer": "5. SHA-256 Tamper-Proof Audit Chain", "Protection": "Cryptographic hash on every security log row", "Status": "ACTIVE"},
            {"Security Layer": "6. Ghost Panic Duress Mode", "Protection": "Opens INR 500 decoy account under threat", "Status": "ACTIVE"},
        ])
        st.dataframe(defense_df, width="stretch")

        st.subheader("AI Security Posture & Tamper-Proof Audit Chain")
        chain_ok, chain_cnt, chain_msg = verify_security_log_chain(uname)
        posture = 50
        if len(uinfo.get("extra_faces", [])) >= 1:
            posture += 15
        if uinfo.get("panic_pin", "0000") != uinfo.get("pin", ""):
            posture += 15
        if saved_net == cur_net:
            posture += 10
        if chain_ok:
            posture += 10
        sp1, sp2, sp3 = st.columns(3)
        sp1.metric("AI Security Posture", f"{posture} / 100")
        sp2.metric("Liveness & Brute-Force Guard", "ACTIVE (3-Strike)")
        sp3.metric("Audit Chain Status", "VERIFIED" if chain_ok else "TAMPERED")
        if chain_ok:
            st.success(chain_msg)
        else:
            st.error(chain_msg)

        st.subheader(f"Security Audit Log ({uname})")
        log_df = load_security_log(uname)
        if log_df.empty:
            st.info("New logins, card freezes, and alerts will appear here automatically.")
        else:
            st.dataframe(log_df.iloc[::-1], width="stretch")

        st.subheader("Change 4-Digit PIN & Panic PIN")
        p1, p2 = st.columns(2)
        with p1:
            old_pin = st.text_input("Current PIN", type="password", max_chars=4)
            new_p = st.text_input("New 4-Digit PIN", type="password", max_chars=4)
            if st.button("Update PIN"):
                if old_pin != uinfo.get("pin", ""):
                    st.error("Current PIN is incorrect!")
                elif len(new_p) != 4 or not new_p.isdigit():
                    st.error("New PIN must be 4 digits.")
                else:
                    users_db[uname]["pin"] = new_p
                    save_users(users_db)
                    add_security_log(uname, "PIN Changed", "User updated 4-digit PIN")
                    st.success("PIN updated successfully!")
        with p2:
            cur_panic = uinfo.get("panic_pin", "0000")
            new_panic = st.text_input("Set Ghost Panic PIN", value=cur_panic, type="password", max_chars=4)
            if st.button("Save Panic PIN"):
                if len(new_panic) != 4 or not new_panic.isdigit() or new_panic == uinfo.get("pin", ""):
                    st.error("Panic PIN must be 4 digits and different from your real PIN.")
                else:
                    users_db[uname]["panic_pin"] = new_panic
                    save_users(users_db)
                    add_security_log(uname, "Panic PIN Updated", "Ghost mode PIN configured")
                    st.success("Ghost Panic PIN saved!")

    with tab6:
        st.subheader("Bank Manager Overview")
        mgr_pin = st.text_input("Enter Manager PIN (Default: 9999)", type="password")
        if mgr_pin == "9999":
            summary_rows = []
            total_bank_funds = 0.0
            total_bank_alerts = 0
            for u, info in users_db.items():
                udf = load_transactions(u)
                ubal = get_balance(udf)
                ualerts = int(udf["Status"].str.contains("Alert", na=False).sum()) if not udf.empty else 0
                total_bank_funds += ubal
                total_bank_alerts += ualerts
                summary_rows.append({
                    "Customer": u,
                    "Account No": info.get("account_no", make_account_no(u)),
                    "Balance (INR)": ubal,
                    "Piggy Bank (INR)": float(info.get("piggy_bank", 0.0)),
                    "Card Status": "Frozen" if info.get("frozen", False) else "Active",
                    "Fraud Alerts": ualerts,
                })
            total_piggy = sum(r["Piggy Bank (INR)"] for r in summary_rows)
            frozen_cnt = sum(1 for r in summary_rows if r["Card Status"] == "Frozen")
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Total Customers", len(summary_rows))
            b2.metric("Bank Liquidity", f"INR {total_bank_funds:,.0f}")
            b3.metric("Piggy Reserves", f"INR {total_piggy:,.0f}")
            b4.metric("Frozen Cards", frozen_cnt)
            b5.metric("Fraud Alerts", total_bank_alerts)
            mgr_df = pd.DataFrame(summary_rows)
            st.dataframe(mgr_df, width="stretch")
            if not mgr_df.empty:
                st.subheader("Customer Liquidity Distribution")
                mgr_chart = alt.Chart(mgr_df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    x=alt.X("Customer:N", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Balance (INR):Q", axis=alt.Axis(grid=True)),
                    color=alt.Color("Card Status:N", scale=alt.Scale(domain=["Active", "Frozen"], range=["#00f5d4", "#ef4444"])),
                    tooltip=["Customer", "Balance (INR)", "Piggy Bank (INR)", "Card Status", "Fraud Alerts"],
                ).properties(height=260)
                st.altair_chart(mgr_chart, width="stretch")
        elif mgr_pin:
            st.error("Invalid Manager PIN!")