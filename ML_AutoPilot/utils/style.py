"""Aurora Glass look. CSS is kept here, inside Python."""
import streamlit as st

from utils.session_manager import STEPS

SUBTITLES = ["Choose a CSV or sample", "Explore and visualise", "Fix data problems",
             "Encode and scale", "Pick target and split", "Train and compare",
             "Tune hyperparameters", "Export report and model"]
GRADIENT = "linear-gradient(120deg,#2563EB,#8B5CF6 60%,#D946EF)"
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700&display=swap');
h1,h2,h3,.brand,.hero b{font-family:'Outfit',sans-serif}
.stApp{background:radial-gradient(ellipse at 15% 0%,#2a1a5e 0,transparent 45%),
 radial-gradient(ellipse at 95% 20%,#0c3f56 0,transparent 40%),#0B0E23}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#10132C;border-right:1px solid #262B55}
.brand{display:flex;gap:14px;align-items:center;font-size:1.7rem;font-weight:700}
.logo{display:grid;place-items:center;width:52px;height:52px;border-radius:14px;background:GRAD;
 box-shadow:0 0 24px #8b5cf680;font-size:1.6rem}
.side{font-size:1.2rem}.side .logo{width:42px;height:42px;font-size:1.2rem}
.muted{color:#9AA3C7;font-size:.9rem}
.hero{border:1px solid #6d5bd066;border-radius:18px;padding:24px 28px;margin:6px 0 4px;
 background:linear-gradient(110deg,#1b2458cc,#3b1d6ecc);backdrop-filter:blur(10px);
 border-top:3px solid #8B5CF6}
.hero b{font-size:1.5rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stMetric"]{background:#141936b3;
 border-radius:16px;border-color:#2d6f9366}
[data-testid="stMetric"]{border:1px solid #2d3566;padding:12px 16px}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #22D3EE99;background:#0e1430}
button[kind="primary"]{background:GRAD;border:0}
[data-testid="stSidebar"] [class*="st-key-nav"] button{background:transparent;border:0;
 justify-content:flex-start;text-align:left;gap:12px;padding:6px}
[class*="st-key-nav"] button::before{display:grid;place-items:center;min-width:34px;height:34px;
 border-radius:50%;border:1px solid #3a427a;background:#171B3A;font-size:.8rem}
[class*="st-key-nav"] button p{font-size:.88rem;line-height:1.35}
""".replace("GRAD", GRADIENT)


def apply():
    rules = []
    for i in range(len(STEPS)):
        done = i in st.session_state.done
        rules.append(f'.st-key-nav{i} button::before{{content:"{"✓" if done else f"{i + 1:02d}"}"}}')
        if done:
            rules.append(f".st-key-nav{i} button::before{{border-color:#34D399;color:#34D399}}")
    active = st.session_state.step
    rules.append(f".st-key-nav{active} button::before{{background:{GRADIENT};color:#fff;"
                 "box-shadow:0 0 16px #8b5cf6}")
    st.html(f"<style>{CSS}{''.join(rules)}</style>")
