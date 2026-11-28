"""
app.py  -  AI-Driven Academic Performance Predictor
Complete Flask web application with real Sign Up / Sign In system.
Users register with their OWN email and password. Stored securely in SQLite.

Usage:
    python app.py
Then open:  http://127.0.0.1:5000
"""

import os, sys, json, io, base64, sqlite3, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from werkzeug.security import generate_password_hash, check_password_hash

from flask import Flask, request, jsonify, redirect, session
from functools import wraps

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(HERE, 'models', 'best_model.pkl')
ENC_PATH    = os.path.join(HERE, 'models', 'encoders.pkl')
SCALER_PATH = os.path.join(HERE, 'models', 'scaler.pkl')
META_PATH   = os.path.join(HERE, 'models', 'metadata.json')
DATA_CLEAN  = os.path.join(HERE, 'data',   'student_data_clean.csv')
DB_PATH     = os.path.join(HERE, 'users.db')

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', os.urandom(24).hex())


# ── Database setup ────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create users table if it does not exist."""
    conn = get_db()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name  TEXT    NOT NULL,
            email      TEXT    NOT NULL UNIQUE,
            password   TEXT    NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()
    print("[OK] Database ready -> users.db")

init_db()


# ── Password hashing ──────────────────────────────────────────────────────────
def hash_pw(password):
    return generate_password_hash(password)

def verify_pw(password, hashed):
    return check_password_hash(hashed, password)


# ── Auth helpers ──────────────────────────────────────────────────────────────
def is_logged_in():
    return session.get('logged_in') is True

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not is_logged_in():
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated


# ── Load ML model ─────────────────────────────────────────────────────────────
try:
    model    = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENC_PATH)
    scaler   = joblib.load(SCALER_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    print("[OK] Model loaded successfully.")
except FileNotFoundError as e:
    print(f"\n[ERROR] {e}")
    print("Run: python generate_data.py -> preprocess.py -> train_models.py first.")
    sys.exit(1)

FEATURE_COLS = meta['feature_cols']

DEPARTMENTS = [
    'Computer Science', 'Software Engineering', 'Information Technology',
    'Cyber Security', 'Data Science',
    'Electrical Engineering', 'Mechanical Engineering', 'Civil Engineering',
    'Chemical Engineering', 'Systems Engineering',
    'Medicine and Surgery', 'Pharmacy', 'Nursing Science', 'Medical Laboratory Science',
    'Law', 'Accounting', 'Business Administration', 'Banking and Finance',
    'Economics', 'Mass Communication', 'Public Administration',
    'Education', 'Agriculture', 'Biochemistry', 'Microbiology',
    'Mathematics', 'Physics', 'Chemistry', 'Statistics',
]
SESSIONS = ['2022/2023', '2023/2024', '2024/2025', '2025/2026']
LEVELS   = [100, 200, 300, 400, 500]


# ── ML helpers ────────────────────────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor='white')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return encoded

def safe_encode(encoder, value, fallback=0):
    try:
        return int(encoder.transform([str(value)])[0])
    except Exception:
        return fallback

def encode_input(form):
    gender_enc  = safe_encode(encoders['Gender'],    form.get('gender',     'Male'))
    dept_enc    = safe_encode(encoders['Department'], form.get('department', 'Computer Science'))
    session_enc = safe_encode(encoders['Session'],    form.get('session',    '2023/2024'))
    raw = np.array([[
        float(form.get('attendance',      70)),
        float(form.get('ca_score',        25)),
        float(form.get('exam_score',      35)),
        float(form.get('cgpa',           3.0)),
        float(form.get('lms_logins',      40)),
        float(form.get('assignment_rate', 0.7)),
        float(form.get('quiz_score',      14)),
        float(gender_enc),
        float(dept_enc),
        float(form.get('level',          200)),
        float(session_enc),
    ]])
    return scaler.transform(raw)

def predict_student(form):
    X         = encode_input(form)
    pred      = model.predict(X)[0]
    proba     = model.predict_proba(X)[0]
    prob_fail = round(float(proba[0]) * 100, 1)
    prob_pass = round(float(proba[1]) * 100, 1)
    risk = ('Low Risk'      if prob_fail < 35 else
            'Moderate Risk' if prob_fail < 65 else
            'High Risk')
    return {
        'result'   : 'PASS' if pred == 1 else 'FAIL',
        'prob_pass': prob_pass,
        'prob_fail': prob_fail,
        'risk'     : risk,
        'pred_int' : int(pred),
    }

def make_gauge(prob_pass, risk):
    from matplotlib.patches import Wedge
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    cx, cy = 0.5, 0.12
    for lo, hi, col in [(0,35,'#e74c3c'),(35,65,'#f39c12'),(65,100,'#2ecc71')]:
        w = Wedge((cx,cy), 0.38, 180-hi*1.8, 180-lo*1.8,
                  width=0.16, facecolor=col, alpha=0.85,
                  transform=ax.transAxes, zorder=2)
        ax.add_patch(w)
    angle = np.deg2rad(180 - prob_pass*1.8)
    x2 = cx + 0.30*np.cos(angle)
    y2 = cy + 0.30*np.sin(angle)
    ax.annotate('', xy=(x2,y2), xytext=(cx,cy),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color='#2E4057', lw=3), zorder=3)
    ax.text(cx, cy+0.34, f'{prob_pass}%', ha='center', va='center',
            fontsize=22, fontweight='bold', color='#2E4057', transform=ax.transAxes)
    ax.text(cx, cy+0.22, 'Probability of Pass', ha='center', va='center',
            fontsize=9, color='#666', transform=ax.transAxes)
    rcol = '#e74c3c' if 'High' in risk else '#f39c12' if 'Moderate' in risk else '#27ae60'
    ax.text(cx, cy+0.56, risk, ha='center', va='center',
            fontsize=13, fontweight='bold', color=rcol, transform=ax.transAxes)
    ax.text(0.10, cy+0.04, 'Fail', ha='center', fontsize=8,
            color='#e74c3c', transform=ax.transAxes)
    ax.text(0.90, cy+0.04, 'Pass', ha='center', fontsize=8,
            color='#27ae60', transform=ax.transAxes)
    return fig_to_b64(fig)

def make_contribution_chart(form):
    X = encode_input(form)
    importances   = model.feature_importances_
    contributions = importances * X[0]
    total = contributions.sum() if contributions.sum() != 0 else 1
    contributions = contributions / total
    labels = ['Attendance','CA Score','Exam Score','CGPA','LMS Logins',
              'Assignment Rate','Quiz Score','Gender','Department','Level','Session']
    idx      = np.argsort(np.abs(contributions))
    s_labels = [labels[i] for i in idx]
    s_vals   = contributions[idx]
    colors   = ['#2ecc71' if v >= 0 else '#e74c3c' for v in s_vals]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(s_labels, s_vals, color=colors, edgecolor='white', height=0.6)
    ax.axvline(0, color='#333', lw=0.8)
    ax.set_xlabel('Relative Contribution', fontsize=10)
    ax.set_title('Feature Contribution for This Student', fontsize=11, fontweight='bold')
    ax.set_facecolor('#fafafa')
    plt.tight_layout()
    return fig_to_b64(fig)

def make_analytics_charts():
    imgs = {}
    try:
        df = pd.read_csv(DATA_CLEAN)
    except Exception:
        return imgs
    importances = model.feature_importances_
    labels = ['Attendance','CA Score','Exam Score','CGPA','LMS Logins',
              'Assignment Rate','Quiz Score','Gender','Department','Level','Session']
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([labels[i] for i in idx], importances[idx],
            color=plt.cm.RdYlGn(np.linspace(0.15,0.85,len(labels))), edgecolor='white')
    ax.set_title('Global Feature Importance', fontweight='bold')
    ax.set_xlabel('Importance Score'); ax.set_facecolor('#fafafa')
    plt.tight_layout(); imgs['fi'] = fig_to_b64(fig)

    dept_pass = df.groupby('Department')['Result'].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    dept_pass.sort_values().plot(kind='barh', ax=ax, color='#2E4057', edgecolor='white')
    ax.set_title('Pass Rate by Department (%)', fontweight='bold')
    ax.set_xlabel('Pass Rate (%)')
    ax.axvline(50, color='red', lw=1.5, linestyle='--', label='50% threshold')
    ax.legend(); ax.set_facecolor('#fafafa')
    plt.tight_layout(); imgs['dept'] = fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df[df['Result']==1]['Attendance_Rate'], bins=30, alpha=0.7,
            color='#2ecc71', label='Pass', edgecolor='white')
    ax.hist(df[df['Result']==0]['Attendance_Rate'], bins=30, alpha=0.7,
            color='#e74c3c', label='Fail', edgecolor='white')
    ax.set_title('Attendance Rate Distribution', fontweight='bold')
    ax.set_xlabel('Attendance Rate (%)'); ax.set_ylabel('Students')
    ax.legend(); ax.set_facecolor('#fafafa')
    plt.tight_layout(); imgs['att'] = fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for res, col, lbl in [(0,'#e74c3c','Fail'),(1,'#2ecc71','Pass')]:
        sub = df[df['Result']==res]
        ax.scatter(sub['CGPA'], sub['CA_Score'], alpha=0.4, color=col, s=12, label=lbl)
    ax.set_xlabel('CGPA'); ax.set_ylabel('CA Score')
    ax.set_title('CGPA vs CA Score by Outcome', fontweight='bold')
    ax.legend(); ax.set_facecolor('#fafafa')
    plt.tight_layout(); imgs['sc'] = fig_to_b64(fig)
    return imgs


# ── Shared CSS ────────────────────────────────────────────────────────────────
AUTH_CSS = """
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif}

/* AUTH PAGES BACKGROUND */
.auth-body{
  min-height:100vh;
  display:flex;
  align-items:center;
  justify-content:center;
  background:linear-gradient(135deg,#2E4057 0%,#048A81 100%);
  padding:1rem;
}

/* AUTH CARD */
.auth-card{
  background:#fff;
  border-radius:16px;
  box-shadow:0 10px 40px rgba(0,0,0,.2);
  padding:2.4rem 2.2rem;
  width:100%;
  max-width:440px;
}

/* LOGO */
.auth-logo{text-align:center;margin-bottom:1.8rem}
.auth-logo .icon{font-size:2.8rem;display:block;margin-bottom:.4rem}
.auth-logo h1{font-size:1.45rem;color:#2E4057;font-weight:800;margin-bottom:.2rem}
.auth-logo p{color:#888;font-size:.88rem}

/* TABS (Sign In / Sign Up) */
.auth-tabs{display:flex;border-radius:8px;overflow:hidden;
           border:1.5px solid #e0e0e0;margin-bottom:1.6rem}
.auth-tab{flex:1;padding:.6rem;text-align:center;text-decoration:none;
          font-size:.92rem;font-weight:600;color:#888;background:#f8f8f8;
          transition:all .2s;border:none;cursor:pointer}
.auth-tab.active{background:#2E4057;color:#fff}
.auth-tab:first-child{border-right:1.5px solid #e0e0e0}

/* FORM FIELDS */
.field{margin-bottom:1rem}
.field label{display:block;font-size:.85rem;color:#444;
             font-weight:600;margin-bottom:.35rem}
.field input{
  width:100%;padding:.65rem .9rem;
  border:1.5px solid #ddd;border-radius:8px;
  font-size:.95rem;transition:border .2s;background:#fff;
}
.field input:focus{outline:none;border-color:#048A81;box-shadow:0 0 0 3px rgba(4,138,129,.1)}
.pw-wrap{position:relative}
.pw-wrap input{padding-right:3rem}
.pw-eye{position:absolute;right:.75rem;top:50%;transform:translateY(-50%);
        background:none;border:none;cursor:pointer;font-size:1.1rem;
        color:#aaa;padding:0;line-height:1}
.pw-eye:hover{color:#048A81}

/* SUBMIT BUTTON */
.auth-btn{
  width:100%;padding:.78rem;
  background:#2E4057;color:#fff;
  border:none;border-radius:8px;
  font-size:1rem;font-weight:700;
  cursor:pointer;margin-top:.3rem;
  transition:background .2s,transform .15s;
}
.auth-btn:hover{background:#048A81;transform:translateY(-1px)}

/* MESSAGES */
.msg-error{background:#fdecea;border:1.5px solid #e74c3c;color:#c0392b;
           border-radius:8px;padding:.7rem 1rem;margin-bottom:1rem;
           font-size:.88rem;display:flex;align-items:center;gap:.5rem}
.msg-success{background:#eafaf1;border:1.5px solid #2ecc71;color:#1a7a4a;
             border-radius:8px;padding:.7rem 1rem;margin-bottom:1rem;
             font-size:.88rem;display:flex;align-items:center;gap:.5rem}

/* PASSWORD STRENGTH */
.pw-strength{margin-top:.4rem;height:5px;border-radius:3px;
             background:#eee;overflow:hidden}
.pw-strength-bar{height:100%;border-radius:3px;width:0%;
                 transition:width .3s,background .3s}
.pw-hint{font-size:.78rem;color:#aaa;margin-top:.3rem}

/* DIVIDER */
.auth-divider{text-align:center;color:#ccc;font-size:.82rem;
              margin:.8rem 0;position:relative}
.auth-divider::before,.auth-divider::after{
  content:'';position:absolute;top:50%;
  width:42%;height:1px;background:#eee}
.auth-divider::before{left:0}
.auth-divider::after{right:0}

/* SWITCH LINK */
.auth-switch{text-align:center;margin-top:1.1rem;font-size:.87rem;color:#888}
.auth-switch a{color:#048A81;font-weight:600;text-decoration:none}
.auth-switch a:hover{text-decoration:underline}

.auth-footer{text-align:center;margin-top:1.2rem;color:#ccc;font-size:.78rem}
</style>
"""

APP_CSS = """
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f0f4f8;color:#222}
nav{background:#2E4057;display:flex;align-items:center;justify-content:space-between;
    padding:0 2rem;height:62px;box-shadow:0 2px 10px rgba(0,0,0,.15)}
.brand{color:#fff;font-size:1.1rem;font-weight:700}
.brand span{color:#54C6EB}
.nav-right{display:flex;align-items:center;gap:.6rem}
nav ul{list-style:none;display:flex;gap:.4rem}
nav ul a{color:rgba(255,255,255,.85);text-decoration:none;padding:.42rem .85rem;
         border-radius:6px;font-size:.9rem;transition:background .2s}
nav ul a:hover,nav ul a.on{background:rgba(255,255,255,.18);color:#fff}
.nav-user{color:rgba(255,255,255,.75);font-size:.85rem;
          background:rgba(255,255,255,.1);padding:.38rem .8rem;border-radius:6px}
.nav-user strong{color:#54C6EB}
.logout-btn{background:rgba(231,76,60,.8);color:#fff;border:none;
            padding:.4rem .85rem;border-radius:6px;font-size:.85rem;
            cursor:pointer;font-weight:600;text-decoration:none;
            display:inline-block;transition:background .2s}
.logout-btn:hover{background:#e74c3c}
main{max-width:1200px;margin:2rem auto;padding:0 1.5rem}
.card{background:#fff;border-radius:10px;box-shadow:0 2px 12px rgba(0,0,0,.08);
      padding:1.6rem;margin-bottom:1.5rem}
.card h2{color:#2E4057;margin-bottom:1rem;font-size:1.12rem;
         border-bottom:2px solid #f0f4f8;padding-bottom:.5rem}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}
.g4{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.5rem}
@media(max-width:860px){.g2{grid-template-columns:1fr}}
@media(max-width:600px){.g4{grid-template-columns:1fr 1fr}}
.stat{background:#fff;border-radius:10px;padding:1.2rem 1.4rem;
      box-shadow:0 2px 12px rgba(0,0,0,.08);text-align:center;
      border-left:5px solid #048A81}
.stat .num{font-size:2rem;font-weight:800;color:#2E4057}
.stat .lbl{font-size:.84rem;color:#666;margin-top:.2rem}
.fg{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
@media(max-width:700px){.fg{grid-template-columns:1fr 1fr}}
.grp{margin-bottom:.4rem}
label{display:block;font-size:.87rem;color:#444;margin-bottom:.3rem;font-weight:600}
input,select{width:100%;padding:.58rem .8rem;border:1.5px solid #ddd;
             border-radius:6px;font-size:.94rem;background:#fff;transition:border-color .2s}
input:focus,select:focus{outline:none;border-color:#048A81}
.btn{display:inline-block;padding:.7rem 1.8rem;border:none;border-radius:7px;
     font-size:1rem;font-weight:700;cursor:pointer;transition:opacity .2s,transform .15s}
.btn:hover{opacity:.88;transform:translateY(-1px)}
.btn-dark{background:#2E4057;color:#fff}
.btn-teal{background:#048A81;color:#fff}
.res-pass{background:#eafaf1;border:2px solid #2ecc71;border-radius:10px;
          padding:1.5rem;text-align:center;margin-bottom:1rem}
.res-fail{background:#fdf1f0;border:2px solid #e74c3c;border-radius:10px;
          padding:1.5rem;text-align:center;margin-bottom:1rem}
.res-label{font-size:2.1rem;font-weight:900}
.c-pass{color:#2ecc71}.c-fail{color:#e74c3c}
.badge{display:inline-block;padding:.3rem 1rem;border-radius:20px;
       font-size:.85rem;font-weight:700;margin-top:.5rem}
.b-low{background:#d5f5e3;color:#1a8a4a}
.b-mod{background:#fef9e7;color:#b7770d}
.b-hi{background:#fdecea;color:#c0392b}
table{width:100%;border-collapse:collapse;font-size:.9rem}
th{background:#2E4057;color:#fff;padding:.7rem 1rem;text-align:left}
td{padding:.6rem 1rem;border-bottom:1px solid #eee}
tr:nth-child(even) td{background:#f7f9fc}
.tb{display:inline-block;padding:.2rem .7rem;border-radius:20px;font-size:.8rem;font-weight:700}
.tb-pass{background:#d5f5e3;color:#1a8a4a}.tb-fail{background:#fdecea;color:#c0392b}
.tb-hi{background:#fdecea;color:#c0392b}.tb-mod{background:#fef9e7;color:#b7770d}
.tb-low{background:#d5f5e3;color:#1a8a4a}
img.ch{width:100%;border-radius:8px;margin-top:.5rem}
.tip{background:#fffbea;border-left:4px solid #f39c12;padding:.7rem 1rem;
     margin-bottom:.5rem;border-radius:0 6px 6px 0;font-size:.91rem;line-height:1.6}
.empty{text-align:center;padding:3rem 1rem;color:#aaa}
.empty .icon{font-size:3rem;margin-bottom:.5rem}
footer{text-align:center;padding:1.5rem;color:#999;font-size:.84rem;margin-top:1rem}
</style>
"""

PW_SCRIPT = """
<script>
function togglePw(id, btn) {
  var inp = document.getElementById(id);
  inp.type = inp.type === 'password' ? 'text' : 'password';
  btn.textContent = inp.type === 'password' ? '👁' : '🙈';
}
function checkStrength() {
  var pw = document.getElementById('password').value;
  var bar = document.getElementById('strength-bar');
  var hint = document.getElementById('strength-hint');
  var score = 0;
  if (pw.length >= 8)           score++;
  if (/[A-Z]/.test(pw))        score++;
  if (/[0-9]/.test(pw))        score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  var levels = [
    ['0%',   '#eee',     ''],
    ['25%',  '#e74c3c',  'Weak'],
    ['50%',  '#f39c12',  'Fair'],
    ['75%',  '#3498db',  'Good'],
    ['100%', '#2ecc71',  'Strong'],
  ];
  bar.style.width      = levels[score][0];
  bar.style.background = levels[score][1];
  hint.textContent     = levels[score][2];
}
</script>
"""

def app_page(title, active, body):
    username  = session.get('username', '')
    full_name = session.get('full_name', username.split('@')[0].title())
    links = [('/', 'Dashboard'), ('/predict', 'Predict Student'),
             ('/batch', 'Batch Upload'), ('/analytics', 'Analytics')]
    nav_items = ''.join(
        f'<li><a href="{h}" class="{"on" if active==h else ""}">{t}</a></li>'
        for h, t in links
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{title} | AI Academic Predictor</title>
{APP_CSS}
</head>
<body>
<nav>
  <div class="brand">&#127891; <span>AI</span> Academic Performance Predictor</div>
  <div class="nav-right">
    <ul>{nav_items}</ul>
    <span class="nav-user">&#128100; <strong>{full_name}</strong></span>
    <a href="/logout" class="logout-btn">Sign Out</a>
  </div>
</nav>
<main>{body}</main>
<footer>AI-Driven Academic Performance Predictor &nbsp;&bull;&nbsp; Python &bull; Scikit-learn &bull; Flask</footer>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
#  AUTH ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    if is_logged_in():
        return redirect('/')

    error = ''
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not email or not password:
            error = 'Please enter your email address and password.'
        else:
            conn = get_db()
            user = conn.execute(
                'SELECT * FROM users WHERE email = ?', (email,)
            ).fetchone()
            conn.close()

            if user and verify_pw(password, user['password']):
                session['logged_in'] = True
                session['user_id']   = user['id']
                session['username']  = user['email']
                session['full_name'] = user['full_name']
                return redirect('/')
            else:
                error = 'Incorrect email address or password. Please try again.'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Sign In | AI Academic Predictor</title>
{AUTH_CSS}
</head>
<body class="auth-body">
<div class="auth-card">
  <div class="auth-logo">
    <span class="icon">&#127891;</span>
    <h1>AI Academic Predictor</h1>
    <p>Sign in to your account</p>
  </div>

  <div class="auth-tabs">
    <a class="auth-tab active" href="/login">Sign In</a>
    <a class="auth-tab" href="/signup">Sign Up</a>
  </div>

  {'<div class="msg-error">&#10007; ' + error + '</div>' if error else ''}

  <form method="POST" action="/login">
    <div class="field">
      <label>Email Address</label>
      <input type="email" name="email" placeholder="Enter your email address"
             required autocomplete="email">
    </div>
    <div class="field">
      <label>Password</label>
      <div class="pw-wrap">
        <input type="password" id="pw1" name="password"
               placeholder="Enter your password" required autocomplete="current-password">
        <button type="button" class="pw-eye" onclick="togglePw('pw1',this)">&#128065;</button>
      </div>
    </div>
    <button type="submit" class="auth-btn">Sign In</button>
  </form>

  <div class="auth-switch">
    Don&apos;t have an account? <a href="/signup">Create one here</a>
  </div>
  <div class="auth-footer">AI-Driven Academic Performance Predictor &bull; Final Year Project</div>
</div>
{PW_SCRIPT}
</body>
</html>"""


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if is_logged_in():
        return redirect('/')

    error   = ''
    success = ''

    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email     = request.form.get('email', '').strip().lower()
        password  = request.form.get('password', '')
        confirm   = request.form.get('confirm_password', '')

        # Validation
        if not full_name or not email or not password or not confirm:
            error = 'All fields are required. Please fill in every field.'
        elif len(full_name) < 2:
            error = 'Please enter your full name (at least 2 characters).'
        elif '@' not in email or '.' not in email:
            error = 'Please enter a valid email address.'
        elif len(password) < 6:
            error = 'Password must be at least 6 characters long.'
        elif password != confirm:
            error = 'Passwords do not match. Please try again.'
        else:
            try:
                conn = get_db()
                conn.execute(
                    'INSERT INTO users (full_name, email, password) VALUES (?, ?, ?)',
                    (full_name, email, hash_pw(password))
                )
                conn.commit()
                conn.close()
                success = f'Account created successfully! Welcome, {full_name}. Please sign in.'
            except sqlite3.IntegrityError:
                error = 'An account with this email address already exists. Please sign in instead.'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Sign Up | AI Academic Predictor</title>
{AUTH_CSS}
</head>
<body class="auth-body">
<div class="auth-card">
  <div class="auth-logo">
    <span class="icon">&#127891;</span>
    <h1>AI Academic Predictor</h1>
    <p>Create your account</p>
  </div>

  <div class="auth-tabs">
    <a class="auth-tab" href="/login">Sign In</a>
    <a class="auth-tab active" href="/signup">Sign Up</a>
  </div>

  {'<div class="msg-error">&#10007; ' + error + '</div>'   if error   else ''}
  {'<div class="msg-success">&#10003; ' + success + '</div>' if success else ''}

  <form method="POST" action="/signup">
    <div class="field">
      <label>Full Name</label>
      <input type="text" name="full_name" placeholder="e.g. John Adebayo"
             required autocomplete="name">
    </div>
    <div class="field">
      <label>Email Address</label>
      <input type="email" name="email" placeholder="e.g. john@gmail.com"
             required autocomplete="email">
    </div>
    <div class="field">
      <label>Password</label>
      <div class="pw-wrap">
        <input type="password" id="password" name="password"
               placeholder="Create a password (min. 6 characters)"
               required autocomplete="new-password"
               oninput="checkStrength()">
        <button type="button" class="pw-eye" onclick="togglePw('password',this)">&#128065;</button>
      </div>
      <div class="pw-strength"><div class="pw-strength-bar" id="strength-bar"></div></div>
      <div class="pw-hint" id="strength-hint"></div>
    </div>
    <div class="field">
      <label>Confirm Password</label>
      <div class="pw-wrap">
        <input type="password" id="pw-confirm" name="confirm_password"
               placeholder="Re-enter your password"
               required autocomplete="new-password">
        <button type="button" class="pw-eye" onclick="togglePw('pw-confirm',this)">&#128065;</button>
      </div>
    </div>
    <button type="submit" class="auth-btn">Create Account</button>
  </form>

  <div class="auth-switch">
    Already have an account? <a href="/login">Sign in here</a>
  </div>
  <div class="auth-footer">AI-Driven Academic Performance Predictor &bull; Final Year Project</div>
</div>
{PW_SCRIPT}
</body>
</html>"""


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')


# ══════════════════════════════════════════════════════════════════════════════
#  PROTECTED ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/')
@login_required
def index():
    try:
        df       = pd.read_csv(DATA_CLEAN)
        total    = len(df)
        passes   = int(df['Result'].sum())
        fails    = total - passes
        pass_pct = round(df['Result'].mean() * 100, 1)
    except Exception:
        total = passes = fails = 0; pass_pct = 0.0

    best = meta['best_model_name']
    acc  = round(meta['results'][best]['Accuracy']  * 100, 2)
    f1   = round(meta['results'][best]['F1_Score']  * 100, 2)
    rec  = round(meta['results'][best]['Recall']    * 100, 2)

    model_rows = ''.join(
        f'<tr><td><strong>{n}</strong></td>'
        f'<td>{r["Accuracy"]*100:.1f}%</td><td>{r["Precision"]*100:.1f}%</td>'
        f'<td>{r["Recall"]*100:.1f}%</td><td>{r["F1_Score"]*100:.1f}%</td></tr>'
        for n, r in meta['results'].items()
    )
    feat_rows = ''
    max_imp = meta['feature_importance'][0]['importance']
    for i, f in enumerate(meta['feature_importance'][:8]):
        bar_w = int(f['importance'] / max_imp * 120)
        feat_rows += (
            f'<tr><td>{i+1}</td><td>{f["feature"]}</td>'
            f'<td><div style="display:flex;align-items:center;gap:8px">'
            f'<div style="width:{bar_w}px;height:14px;background:#2E4057;'
            f'border-radius:3px;min-width:3px"></div>'
            f'<span>{f["importance"]}</span></div></td></tr>'
        )

    body = f"""
<div class="g4">
  <div class="stat"><div class="num">{total:,}</div><div class="lbl">Students in Dataset</div></div>
  <div class="stat" style="border-color:#2ecc71"><div class="num" style="color:#2ecc71">{passes:,}</div><div class="lbl">Passed &mdash; {pass_pct}%</div></div>
  <div class="stat" style="border-color:#e74c3c"><div class="num" style="color:#e74c3c">{fails:,}</div><div class="lbl">Failed &mdash; {round(100-pass_pct,1)}%</div></div>
  <div class="stat" style="border-color:#54C6EB"><div class="num" style="color:#54C6EB">{acc}%</div><div class="lbl">Best Model Accuracy</div></div>
</div>
<div class="g2">
  <div class="card">
    <h2>&#128202; Model Performance Summary</h2>
    <table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
    <tbody>{model_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>&#128269; Top Feature Importances</h2>
    <table><thead><tr><th>Rank</th><th>Feature</th><th>Importance</th></tr></thead>
    <tbody>{feat_rows}</tbody></table>
  </div>
</div>
<div class="card">
  <h2>&#8505;&#65039; About This System</h2>
  <p style="line-height:1.9;color:#444">
    This <strong>AI-Driven Academic Performance Predictor</strong> uses machine learning to forecast
    whether a university student will <strong style="color:#2ecc71">PASS</strong> or
    <strong style="color:#e74c3c">FAIL</strong>. Best model: <strong>{best}</strong> with
    <strong>{acc}%</strong> accuracy, <strong>{f1}%</strong> F1-Score and <strong>{rec}%</strong> Recall.
  </p>
</div>"""
    return app_page('Dashboard', '/', body)


@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    result = gauge_img = contrib_img = None
    suggestions = []
    fd = {}

    if request.method == 'POST':
        fd = request.form.to_dict()
        try:
            result      = predict_student(fd)
            gauge_img   = make_gauge(result['prob_pass'], result['risk'])
            contrib_img = make_contribution_chart(fd)
            att  = float(fd.get('attendance',     70))
            ca   = float(fd.get('ca_score',        25))
            lms  = float(fd.get('lms_logins',      40))
            asgn = float(fd.get('assignment_rate', 0.7))
            cgpa = float(fd.get('cgpa',           3.0))
            if att  < 75:  suggestions.append(f'&#9888; Attendance is {att:.0f}% &mdash; below the 75% minimum. Immediate counselling recommended.')
            if ca   < 20:  suggestions.append(f'&#128218; CA Score ({ca:.0f}/40) is critically low. Supplementary tutoring strongly advised.')
            if lms  < 20:  suggestions.append(f'&#128187; Very low LMS engagement ({int(lms)} logins). Encourage active use of the e-learning portal.')
            if asgn < 0.5: suggestions.append(f'&#128203; Assignment submission rate is {asgn*100:.0f}%. Urgent follow-up required.')
            if cgpa < 2.0: suggestions.append(f'&#128680; CGPA ({cgpa:.2f}) is below the 2.0 pass threshold. Academic probation review advised.')
            if not suggestions:
                suggestions.append('&#10003; Student profile looks healthy. Continue regular monitoring.')
        except Exception as e:
            result = {'error': str(e)}

    if result and 'error' not in result:
        rc   = 'res-pass' if result['result'] == 'PASS' else 'res-fail'
        rlc  = 'c-pass'   if result['result'] == 'PASS' else 'c-fail'
        rbc  = 'b-low' if 'Low' in result['risk'] else 'b-mod' if 'Moderate' in result['risk'] else 'b-hi'
        icon = '&#10003;' if result['result'] == 'PASS' else '&#10007;'
        res_panel = f"""
<div class="{rc}">
  <div class="res-label {rlc}">{icon} {result['result']}</div>
  <div style="margin-top:.6rem;font-size:1rem;color:#333">
    Pass: <strong>{result['prob_pass']}%</strong> &nbsp;|&nbsp; Fail: <strong>{result['prob_fail']}%</strong>
  </div>
  <span class="badge {rbc}">{result['risk']}</span>
</div>
{'<div class="card"><h2>&#128200; Prediction Gauge</h2><img class="ch" src="data:image/png;base64,' + gauge_img + '" alt="gauge"></div>' if gauge_img else ''}
<div class="card"><h2>&#128161; Recommendations</h2>
{''.join(f"<div class='tip'>{s}</div>" for s in suggestions)}</div>"""
    elif result and 'error' in result:
        res_panel = f'<div class="card" style="color:#e74c3c"><strong>Error:</strong> {result["error"]}</div>'
    else:
        res_panel = '<div class="card empty"><div class="icon">&#127891;</div><p>Fill the form and click <strong>Run Prediction</strong>.</p></div>'

    def sel(k, v): return 'selected' if str(fd.get(k,'')) == str(v) else ''
    dept_opts  = ''.join(f'<option value="{d}" {sel("department",d)}>{d}</option>' for d in DEPARTMENTS)
    sess_opts  = ''.join(f'<option value="{s}" {sel("session",s)}>{s}</option>' for s in SESSIONS)
    level_opts = ''.join(f'<option value="{l}" {sel("level",l)}>{l} Level</option>' for l in LEVELS)

    body = f"""
<div class="g2">
  <div class="card">
    <h2>&#127919; Student Prediction Form</h2>
    <form method="POST" action="/predict">
      <div class="fg">
        <div class="grp"><label>Gender</label>
          <select name="gender" required>
            <option value="Male" {sel('gender','Male')}>Male</option>
            <option value="Female" {sel('gender','Female')}>Female</option>
          </select></div>
        <div class="grp"><label>Department</label>
          <select name="department" required>{dept_opts}</select></div>
        <div class="grp"><label>Level</label>
          <select name="level" required>{level_opts}</select></div>
        <div class="grp"><label>Session</label>
          <select name="session" required>{sess_opts}</select></div>
        <div class="grp"><label>Attendance Rate (%)</label>
          <input type="number" name="attendance" min="0" max="100" step="0.1"
                 value="{fd.get('attendance','70')}" placeholder="e.g. 75" required></div>
        <div class="grp"><label>CA Score (0&ndash;40)</label>
          <input type="number" name="ca_score" min="0" max="40" step="0.1"
                 value="{fd.get('ca_score','25')}" placeholder="e.g. 28" required></div>
        <div class="grp"><label>Exam Score (0&ndash;60)</label>
          <input type="number" name="exam_score" min="0" max="60" step="0.1"
                 value="{fd.get('exam_score','35')}" placeholder="e.g. 40" required></div>
        <div class="grp"><label>CGPA (0.00&ndash;5.00)</label>
          <input type="number" name="cgpa" min="0" max="5" step="0.01"
                 value="{fd.get('cgpa','3.0')}" placeholder="e.g. 3.20" required></div>
        <div class="grp"><label>LMS Logins (per semester)</label>
          <input type="number" name="lms_logins" min="0" max="200"
                 value="{fd.get('lms_logins','40')}" placeholder="e.g. 45" required></div>
        <div class="grp"><label>Assignment Rate (0.00&ndash;1.00)</label>
          <input type="number" name="assignment_rate" min="0" max="1" step="0.01"
                 value="{fd.get('assignment_rate','0.70')}" placeholder="e.g. 0.80" required></div>
        <div class="grp"><label>Quiz Score (0&ndash;20)</label>
          <input type="number" name="quiz_score" min="0" max="20" step="0.1"
                 value="{fd.get('quiz_score','14')}" placeholder="e.g. 15" required></div>
      </div>
      <br>
      <button type="submit" class="btn btn-dark">&#128302; Run Prediction</button>
    </form>
  </div>
  <div>{res_panel}</div>
</div>
{'<div class="card"><h2>&#128269; Feature Contribution</h2><img class="ch" src="data:image/png;base64,' + contrib_img + '" alt="contrib"><p style="color:#888;font-size:.87rem;margin-top:.5rem">Green = towards Pass &nbsp;|&nbsp; Red = towards Fail</p></div>' if contrib_img else ''}
"""
    return app_page('Predict Student', '/predict', body)


@app.route('/batch', methods=['GET', 'POST'])
@login_required
def batch():
    summary_html = results_html = error_html = ''
    REQUIRED_COLS = ['StudentID', 'Gender', 'Department', 'Level', 'Session',
                       'Attendance_Rate', 'CA_Score', 'Exam_Score',
                       'CGPA', 'LMS_Logins', 'Assignment_Rate', 'Quiz_Score']

    if request.method == 'POST':
        f = request.files.get('csv_file')

        if not f or f.filename == '':
            error_html = '<div class="batch-error">&#10007; No file selected. Please choose a CSV file and try again.</div>'

        elif not f.filename.lower().endswith('.csv'):
            error_html = '<div class="batch-error">&#10007; Invalid file type. Please upload a <strong>.csv</strong> file only, not Excel (.xlsx) or any other format.</div>'

        else:
            try:
                df = pd.read_csv(f)

                # Check required columns
                missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]

                if missing_cols:
                    mc = ', '.join(missing_cols)
                    error_html = (
                        '<div class="batch-error">'
                        '&#10007; <strong>Your CSV is missing these required columns:</strong><br><br>'
                        '<code style="background:#fff3f3;padding:.4rem .8rem;border-radius:5px;display:inline-block;margin:.3rem 0">'
                        + mc +
                        '</code><br><br>'
                        'Please download the '
                        '<a href="/download_template" style="color:#048A81;font-weight:700">&#11015; CSV Template</a>'
                        ' and fill in your data using that exact format.'
                        '</div>'
                    )

                elif len(df) == 0:
                    error_html = '<div class="batch-error">&#10007; The uploaded CSV file is empty. Please add student records and try again.</div>'

                else:
                    rows = []
                    failed_rows = []

                    for i, row in df.iterrows():
                        try:
                            fm = {
                                'gender'         : str(row.get('Gender',          'Male')),
                                'department'     : str(row.get('Department',      'Computer Science')),
                                'session'        : str(row.get('Session',         '2023/2024')),
                                'level'          : float(row.get('Level',          200)),
                                'attendance'     : float(row.get('Attendance_Rate', 70)),
                                'ca_score'       : float(row.get('CA_Score',        25)),
                                'exam_score'     : float(row.get('Exam_Score',      35)),
                                'cgpa'           : float(row.get('CGPA',           3.0)),
                                'lms_logins'     : float(row.get('LMS_Logins',      40)),
                                'assignment_rate': float(row.get('Assignment_Rate', 0.7)),
                                'quiz_score'     : float(row.get('Quiz_Score',      14)),
                            }
                            p = predict_student(fm)
                            rows.append({
                                'id'  : str(row.get('StudentID', f'Row {i+2}')),
                                'dept': fm['department'],
                                'att' : fm['attendance'],
                                'ca'  : fm['ca_score'],
                                'cgpa': fm['cgpa'],
                                'pred': p['result'],
                                'prob': f"{p['prob_pass']}%",
                                'risk': p['risk'],
                            })
                        except Exception as row_err:
                            failed_rows.append(f"Row {i+2}: {row_err}")

                    if not rows:
                        details = '; '.join(failed_rows[:3])
                        error_html = (
                            '<div class="batch-error">&#10007; <strong>Could not process any rows.</strong> '
                            'Please check your data values and use the template. '
                            'Details: ' + details + '</div>'
                        )
                    else:
                        total     = len(rows)
                        passes    = sum(1 for r in rows if r['pred'] == 'PASS')
                        high_risk = sum(1 for r in rows if r['risk'] == 'High Risk')

                        warn_html = ''
                        if failed_rows:
                            warn_html = (
                                '<div style="background:#fffbea;border-left:4px solid #f39c12;'
                                'padding:.8rem 1rem;border-radius:0 6px 6px 0;margin-bottom:1rem;font-size:.9rem">'
                                '&#9888; ' + str(len(failed_rows)) + ' row(s) were skipped due to invalid values: '
                                + '; '.join(failed_rows[:10]) +
                                (' ...and ' + str(len(failed_rows)-10) + ' more' if len(failed_rows) > 10 else '') +
                                '</div>'
                            )

                        summary_html = (
                            '<div class="g4">'
                            '<div class="stat"><div class="num">' + str(total) + '</div><div class="lbl">Total Processed</div></div>'
                            '<div class="stat" style="border-color:#2ecc71"><div class="num" style="color:#2ecc71">' + str(passes) + '</div>'
                            '<div class="lbl">Predicted Pass (' + str(round(passes/total*100, 1)) + '%)</div></div>'
                            '<div class="stat" style="border-color:#e74c3c"><div class="num" style="color:#e74c3c">' + str(total-passes) + '</div>'
                            '<div class="lbl">Predicted Fail</div></div>'
                            '<div class="stat" style="border-color:#f39c12"><div class="num" style="color:#f39c12">' + str(high_risk) + '</div>'
                            '<div class="lbl">High Risk</div></div>'
                            '</div>' + warn_html
                        )

                        trs = ''
                        for r in rows:
                            pred_cls = 'tb-pass' if r['pred'] == 'PASS' else 'tb-fail'
                            risk_cls = 'tb-hi' if r['risk'] == 'High Risk' else 'tb-mod' if r['risk'] == 'Moderate Risk' else 'tb-low'
                            trs += (
                                '<tr>'
                                '<td><strong>' + r['id'] + '</strong></td>'
                                '<td>' + r['dept'] + '</td>'
                                '<td>' + str(r['att']) + '%</td>'
                                '<td>' + str(r['ca']) + '</td>'
                                '<td>' + str(r['cgpa']) + '</td>'
                                '<td><span class="tb ' + pred_cls + '">' + r['pred'] + '</span></td>'
                                '<td>' + r['prob'] + '</td>'
                                '<td><span class="tb ' + risk_cls + '">' + r['risk'] + '</span></td>'
                                '</tr>'
                            )

                        results_html = (
                            '<div class="card">'
                            '<h2>&#128203; Batch Prediction Results &mdash; ' + str(total) + ' student(s) processed</h2>'
                            '<div style="overflow-x:auto">'
                            '<table><thead><tr>'
                            '<th>Student ID</th><th>Department</th><th>Attendance</th>'
                            '<th>CA Score</th><th>CGPA</th><th>Prediction</th>'
                            '<th>Pass Prob.</th><th>Risk Level</th>'
                            '</tr></thead><tbody>' + trs + '</tbody></table>'
                            '</div></div>'
                        )

            except Exception as e:
                error_html = (
                    '<div class="batch-error">&#10007; <strong>Failed to read the CSV file.</strong> '
                    'Make sure the file is saved as a proper CSV (comma-separated values), '
                    'not as an Excel file. Error: ' + str(e) + '</div>'
                )

    batch_css = """<style>
.batch-error{background:#fdecea;border:2px solid #e74c3c;border-radius:10px;
             padding:1.2rem 1.5rem;margin-bottom:1.5rem;color:#c0392b;line-height:1.9}
.template-tip{background:#e8f8f5;border:2px solid #048A81;border-radius:10px;
              padding:1.2rem 1.5rem;margin-bottom:1.5rem}
.template-tip h3{color:#048A81;margin-bottom:.5rem;font-size:1rem}
.template-tip p{color:#444;font-size:.9rem;line-height:1.7;margin-bottom:.8rem}
</style>"""

    body = (
        batch_css +
        '<div class="template-tip">'
        '<h3>&#11015; Step 1 &mdash; Download the CSV Template First</h3>'
        '<p>Download the template, fill in your student data in Excel or Google Sheets, '
        'then save it as <strong>CSV</strong> format before uploading. '
        '<strong>Do not rename or remove any column headings.</strong></p>'
        '<a href="/download_template" class="btn btn-teal" style="display:inline-block;text-decoration:none">'
        '&#11015; Download CSV Template (batch_template.csv)'
        '</a>'
        '</div>'

        '<div class="card">'
        '<h2>&#128194; Step 2 &mdash; Upload Your Completed CSV File</h2>'
        '<p style="color:#555;margin-bottom:1.2rem;line-height:1.8">'
        'Your CSV must use these exact column names (already in the template):<br>'
        '<code style="background:#f0f4f8;padding:.3rem .8rem;border-radius:5px;'
        'font-size:.84rem;display:inline-block;margin-top:.5rem">'
        'StudentID &nbsp; Gender &nbsp; Department &nbsp; Level &nbsp; Session &nbsp; '
        'Attendance_Rate &nbsp; CA_Score &nbsp; Exam_Score &nbsp; CGPA &nbsp; '
        'LMS_Logins &nbsp; Assignment_Rate &nbsp; Quiz_Score'
        '</code>'
        '</p>'
        '<form method="POST" action="/batch" enctype="multipart/form-data">'
        '<div style="display:flex;gap:1rem;align-items:center;flex-wrap:wrap">'
        '<input type="file" name="csv_file" accept=".csv" required '
        'style="flex:1;min-width:220px;padding:.65rem;border:2px dashed #ccc;border-radius:8px">'
        '<button type="submit" class="btn btn-teal">&#9889; Run Batch Prediction</button>'
        '</div>'
        '</form>'
        '</div>'

        + error_html
        + summary_html
        + results_html
    )
    return app_page('Batch Upload', '/batch', body)


@app.route('/download_template')
@login_required
def download_template():
    """Serve a ready-to-fill CSV template for batch upload."""
    from flask import Response
    lines = [
        'StudentID,Gender,Department,Level,Session,Attendance_Rate,CA_Score,Exam_Score,CGPA,LMS_Logins,Assignment_Rate,Quiz_Score',
        'STU00001,Male,Computer Science,200,2023/2024,75.00,25.00,38.00,3.20,45,0.75,14.00',
        'STU00002,Female,Law,300,2024/2025,88.00,32.00,48.00,3.80,60,0.90,17.00',
        'STU00003,Male,Accounting,100,2023/2024,55.00,15.00,22.00,2.10,10,0.40,8.00',
        'STU00004,Female,Medicine and Surgery,400,2025/2026,95.00,38.00,56.00,4.70,90,0.97,19.00',
        'STU00005,Male,Economics,200,2024/2025,60.00,18.00,28.00,2.50,20,0.50,10.00',
    ]
    csv_data = '\n'.join(lines) + '\n'
    return Response(
        csv_data,
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=batch_template.csv'}
    )


@app.route('/analytics')
@login_required
def analytics():
    imgs = make_analytics_charts()
    def ic(title, key):
        if key in imgs:
            return f'<div class="card"><h2>{title}</h2><img class="ch" src="data:image/png;base64,{imgs[key]}" alt="{title}"></div>'
        return ''
    cv_rows = ''.join(
        f'<tr><td><strong>{n}</strong></td><td>{cv["mean"]*100:.2f}%</td>'
        f'<td>&plusmn;{cv["std"]*100:.2f}%</td>'
        f'<td>{meta["results"][n]["Accuracy"]*100:.2f}%</td>'
        f'<td>{meta["results"][n]["F1_Score"]*100:.2f}%</td></tr>'
        for n, cv in meta['cv_results'].items()
    )
    body = f"""
<div class="g2">
  {ic('&#128269; Global Feature Importance','fi')}
  {ic('&#127963; Pass Rate by Department','dept')}
</div>
<div class="g2">
  {ic('&#128197; Attendance Distribution','att')}
  {ic('&#128200; CGPA vs CA Score','sc')}
</div>
<div class="card">
  <h2>&#128202; Cross-Validation &amp; Test Results</h2>
  <table><thead><tr><th>Model</th><th>CV Mean Acc.</th><th>Std Dev</th><th>Test Accuracy</th><th>Test F1</th></tr></thead>
  <tbody>{cv_rows}</tbody></table>
</div>"""
    return app_page('Analytics', '/analytics', body)


@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    return jsonify(predict_student(request.get_json(force=True)))


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  AI-Driven Academic Performance Predictor")
    print("  Open your browser:  http://127.0.0.1:5000")
    print("  Sign up with your own email and password")
    print("="*55 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
