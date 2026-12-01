import streamlit as st

from utils.slm_rag import SLM, TOP_K, index_info, warmup_state
from utils.store import stats
from utils.ui import html_block

html_block("""
<div class="ot-hero">
  <h1>🦴 OrthoTriage-RAG</h1>
  <p>Retrieval-augmented decision support for orthopaedic triage at remote health camps.
  Volunteers describe a patient in plain language; a local small language model checks the case
  against Indian (MoHFW), NICE and BOA guidelines and suggests an urgency level with evidence.
  A clinician makes the final decision.</p>
</div>
""")
st.write("")

s = stats()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Patients today", s["today"])
k2.metric("Waiting for review", s["waiting"],
          delta=f"{s['waiting_high']} high" if s["waiting_high"] else None, delta_color="inverse")
k3.metric("Reviewed", s["reviewed"])
k4.metric("AI–clinician agreement", f"{s['agreement']:.0%}" if s["agreement"] is not None else "–")

c1, c2 = st.columns(2)
c1.page_link("views/intake.py", label="Start a patient intake", icon="💬", width="stretch")
c2.page_link("views/patients.py", label="Open the patient queue", icon="🏥", width="stretch")

st.markdown("#### How it works")
steps = [
    ("Describe", "Type what happened in your own words. Rule-based NLP picks out age, site, pain, "
                 "mechanism, symptoms and warning signs, and understands negations like “no numbness”."),
    ("Confirm", "A short form arrives already filled in from your description. Check it, add the name "
                "and blood type, and submit. Arrival time is recorded automatically."),
    ("Triage with evidence", f"Hybrid search (BM25 + embeddings) finds the {TOP_K} most relevant guideline "
                             "passages. The model assigns urgency and cites sentences, which code checks "
                             "against the PDF. Safety rules can only raise urgency."),
    ("Review", "The assistant explains what to do now, what to watch for and when to refer. You can keep "
               "asking questions. A clinician reviews every patient blind, then confirms or changes the AI."),
]
cols = st.columns(4)
for i, (col, (title, text)) in enumerate(zip(cols, steps), 1):
    col.markdown(f'<div class="ot-step"><span class="n">{i}</span><h4>{title}</h4><p>{text}</p></div>',
                 unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.3, 1])
with left:
    st.markdown("#### Knowledge library")
    info = index_info()
    if info.get("ready"):
        rows = [{"Guideline": k, "Passages": v} for k, v in sorted(info["sources"].items())]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(f"{info['passages']:,} passages · "
                   + ("hybrid retrieval (keywords + sentence embeddings)" if info["dense"]
                      else "keyword retrieval (embedding model not available)"))
    else:
        w = warmup_state()
        st.info("The guideline library is loading in the background"
                + (f" ({w['detail']})" if w.get("detail") else "") + ". This takes a few seconds "
                "the first time and is cached afterwards.", icon="⏳")
        if st.button("Refresh"):
            st.rerun()
with right:
    st.markdown("#### Safety design")
    st.markdown(
        "- Warning signs (poor circulation, numbness, open fracture, pelvic injury, …) **always** mean High.\n"
        "- Pain ≥ 5/10, a fall, deformity or inability to bear weight mean **at least Medium**.\n"
        "- **Low** is only given when the model's guideline citations are verified.\n"
        "- If the model is unavailable, the case is kept at **High** for a clinician.\n"
        f"- Everything runs locally with `{SLM}` via Ollama: no patient data leaves the computer."
    )

st.warning("Academic prototype for decision support. It does not replace a clinician, and the "
           "urgency rules have not been clinically validated.", icon="⚠️")
