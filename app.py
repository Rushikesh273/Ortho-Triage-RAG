import streamlit as st

from utils.slm_rag import SLM, index_info, start_warmup
from utils.status import model_status
from utils.store import stats
from utils.ui import inject_css

st.set_page_config(page_title="OrthoTriage-RAG", page_icon="🦴", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

# Load the guideline index and the model in a background thread, once per process,
# so no page has to wait for it.
start_warmup()


@st.cache_data(ttl=20, show_spinner=False)
def cached_status():
    return model_status()


def sidebar():
    with st.sidebar:
        st.markdown("### 🦴 OrthoTriage-RAG")
        st.caption("Orthopaedic triage support for remote health camps")
        ok, msg = cached_status()
        st.session_state["model_ok"] = ok
        (st.success if ok else st.warning)(msg, icon="🧠" if ok else "⚠️")
        info = index_info()
        if info.get("ready"):
            mode = "hybrid search" if info["dense"] else "keyword search"
            st.info(f"{info['passages']:,} guideline passages · {mode}", icon="📚")
        else:
            st.info("Loading the guideline library…", icon="📚")
        try:
            s = stats()
            if s["waiting"]:
                st.markdown(f"**{s['waiting']}** waiting for review "
                            f"({s['waiting_high']} high)")
        except Exception:
            st.caption("Patient database unavailable.")
        st.caption(f"Model: `{SLM}` · runs locally, no data leaves this computer")


pages = [
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/intake.py", title="Patient intake", icon="💬"),
    st.Page("views/patients.py", title="Patients", icon="🏥"),
]
nav = st.navigation(pages)
sidebar()
nav.run()
