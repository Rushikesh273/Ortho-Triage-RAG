"""
Patients: the clinician's queue.

Waiting patients are listed most urgent first. A clinician opens a patient, records their own
urgency without seeing the AI's (blind step), then sees the AI's suggestion with its evidence
and the assistant's written assessment, and confirms or changes it. Changing it needs a reason.
"""

import pandas as pd
import streamlit as st

from utils.slm_rag import LEVELS, SOURCE_LABELS, pretty_label
from utils.store import (delete_all_cases, delete_case, export_rows, pending_cases, reopen_case,
                         reviewed_cases, save_review, stats)
from utils.timefmt import ago, duration_between, fmt_clock, fmt_time
from utils.ui import badge, chips, esc, html_block, source_quote

if "open_case" not in st.session_state:
    st.session_state.open_case = None


# ---------- helpers ----------

def _who(c: dict) -> str:
    d = c["details"]
    bits = [f"{d.get('age', '?')} y", d.get("sex", "")]
    if c.get("blood_type") and c["blood_type"] != "Unknown":
        bits.append(f"blood {c['blood_type']}")
    return " · ".join(b for b in bits if b)


def _site(c: dict) -> str:
    d, ex = c["details"], c["extracted"]
    site = d.get("site") or ex.get("injury_site") or "site not recorded"
    side = d.get("side") or ex.get("side") or ""
    return f"{side.capitalize() + ' ' if side else ''}{site}"


def _flags(c: dict) -> list:
    return c["details"].get("flags") or c["extracted"].get("red_flags") or []


def matches(c: dict, query: str) -> bool:
    if not query:
        return True
    q = query.lower()
    hay = " ".join([c["patient_name"], c["id"][:8], c.get("note") or "", _site(c)]).lower()
    return q in hay


# ---------- review panel ----------

def ai_panel(c: dict):
    html_block(f'<div class="ot-head"><b>AI suggestion</b> {badge(c["urgency"])} '
               f'<span class="ot-muted">{esc(SOURCE_LABELS.get(c["source"], c["source"]))}</span></div>')
    if c.get("floor_terms"):
        html_block(chips(["warning: " + t for t in c["floor_terms"]], warn=True))
    if c.get("model_urgency") and c["model_urgency"] != c["urgency"]:
        st.caption(f"The AI model alone suggested {c['model_urgency']}; the safety rules raised it.")
    if c.get("reason"):
        st.caption(f"Check result: {c['reason']}")
    if c.get("missing_info"):
        st.markdown("**Still to check:** " + " ".join(f"• {q}" for q in c["missing_info"]))
    if c.get("summary"):
        with st.expander("Assistant's assessment for the volunteer", expanded=True):
            st.markdown(c["summary"])
    if c["justification"]:
        st.markdown("**Verified guideline evidence**")
        html_block("".join(source_quote(None, pretty_label(j["label"]),
                                        f"{j['claim']} — “{j.get('evidence', '')}”")
                           for j in c["justification"]))
    if c.get("sources"):
        with st.expander(f"Guideline passages used ({len(c['sources'])})"):
            html_block("".join(source_quote(s.get("n"), s["label"], s["text"]) for s in c["sources"]))


# ---------- delete dialogs ----------

@st.dialog("Delete this record?")
def confirm_delete(c: dict):
    status = "reviewed" if c.get("clinician_urgency") else "waiting for review"
    st.markdown(f"**{esc(c['patient_name'])}** · case `{c['id'][:8]}` · {status}  \n"
                f"Arrived {fmt_time(c['created_at'])}")
    st.caption("The patient, the AI result, the chat transcript and any review are removed. "
               "This cannot be undone.")
    a, b = st.columns(2)
    if a.button("Delete", type="primary", key=f"confirm_del_{c['id']}", width="stretch"):
        delete_case(c["id"])
        if st.session_state.get("open_case") == c["id"]:
            st.session_state.open_case = None
        st.session_state.flash = f"Deleted {c['patient_name']} (case {c['id'][:8]})."
        st.rerun()
    if b.button("Cancel", key=f"cancel_del_{c['id']}", width="stretch"):
        st.rerun()


@st.dialog("Clear all records?")
def confirm_clear(total: int, waiting: int, reviewed: int):
    st.markdown(f"This deletes **all {total} patient records** ({waiting} waiting, {reviewed} reviewed).")
    st.caption("A backup copy of the database is saved to data/backups/ first, so test data can be "
               "recovered if this was a mistake.")
    sure = st.checkbox("I understand, delete everything", key="confirm_clear_ok")
    a, b = st.columns(2)
    if a.button("Clear all records", type="primary", disabled=not sure, key="confirm_clear_btn",
                width="stretch"):
        n, backup = delete_all_cases()
        st.session_state.open_case = None
        st.session_state.flash = f"Deleted {n} records." + (f" Backup: {backup.name}" if backup else "")
        st.rerun()
    if b.button("Cancel", key="cancel_clear", width="stretch"):
        st.rerun()


def delete_button(c: dict, col):
    if col.button("🗑️", key=f"del_{c['id']}", help="Delete this record", width="stretch"):
        confirm_delete(c)


def review_panel(c: dict):
    cid = c["id"]
    st.markdown(f"**Volunteer's description**  \n{c['note']}")
    flags = _flags(c)
    if flags:
        html_block(chips(flags, warn=True))
    convo = c.get("conversation") or []
    if len(convo) > 2:
        with st.expander(f"Chat transcript ({len(convo)} messages)"):
            for m in convo:
                who = "Assistant" if m.get("role") == "assistant" else "Volunteer"
                st.markdown(f"**{who}** · {fmt_clock(m.get('at'))}  \n{m.get('text', '')}")
                st.divider()

    st.markdown("##### Step 1 · Your urgency (AI result hidden)")
    blind = st.radio("Your urgency for this patient", LEVELS, index=None, horizontal=True,
                     key=f"blind_{cid}", label_visibility="collapsed")
    if blind is None:
        st.caption("Choose a level first. This blind step lets the project measure how often the "
                   "AI agrees with an independent clinical judgement.")
        return

    st.markdown("##### Step 2 · Compare with the AI and decide")
    ai_panel(c)
    left, right = st.columns([1, 2])
    final = left.selectbox("Final urgency", LEVELS, index=LEVELS.index(blind), key=f"final_{cid}")
    notes = right.text_area("Clinical notes (required if you differ from the AI)", key=f"notes_{cid}",
                            height=90)
    overriding = final != c["urgency"]
    if overriding:
        st.warning(f"You are changing the AI's suggestion ({c['urgency']} → {final}). Add a short reason.")

    if st.button("Save review", type="primary", key=f"save_{cid}"):
        if overriding and not notes.strip():
            st.error("Please add a reason for changing the AI's suggestion.")
        elif save_review(cid, blind, final, notes.strip()):
            st.session_state.open_case = None
            st.session_state.flash = f"Review saved for {c['patient_name']} ({final})."
            st.rerun()
        else:
            st.error("This patient was already reviewed (perhaps in another window). Refreshing.")
            st.rerun()


# ---------- cards ----------

def waiting_card(c: dict):
    cid = c["id"]
    is_open = st.session_state.open_case == cid
    with st.container(key=f"card-{c['urgency']}-{cid}"):
        a, b, btn, dbtn = st.columns([3.2, 3, 1, 0.45])
        a.markdown(f"{badge(c['urgency'])} &nbsp;**{esc(c['patient_name'])}**  \n"
                   f"<span class='ot-muted'>{esc(_who(c))}</span>", unsafe_allow_html=True)
        updated = f" · updated {ago(c['updated_at'])}" if c.get("updated_at") else ""
        b.markdown(f"**{esc(_site(c))}** · pain {c['details'].get('pain', '?')}/10  \n"
                   f"<span class='ot-muted'>arrived {fmt_clock(c['created_at'])} · waiting "
                   f"{ago(c['created_at']).replace(' ago', '')}{updated}</span>", unsafe_allow_html=True)
        if btn.button("Close" if is_open else "Review", key=f"open_{cid}",
                      type="secondary" if is_open else "primary", width="stretch"):
            st.session_state.open_case = None if is_open else cid
            st.rerun()
        delete_button(c, dbtn)
        flags = _flags(c)
        if flags and not is_open:
            html_block(chips(flags, warn=True))
        if is_open:
            st.divider()
            review_panel(c)


def reviewed_card(c: dict):
    agree = c["clinician_urgency"] == c["urgency"]
    with st.container(key=f"card-{c['clinician_urgency']}-{c['id']}"):
        a, b, btn, dbtn = st.columns([3.2, 3, 1, 0.45])
        a.markdown(f"{badge(c['clinician_urgency'], 'Final: ' + c['clinician_urgency'])} "
                   f"&nbsp;**{esc(c['patient_name'])}**  \n<span class='ot-muted'>{esc(_who(c))} · "
                   f"{esc(_site(c))}</span>", unsafe_allow_html=True)
        wait = duration_between(c["created_at"], c["reviewed_at"])
        b.markdown(f"AI suggested **{c['urgency']}** {'✅ agreed' if agree else '✏️ changed'} · "
                   f"first choice {c['blind_urgency'] or '–'}  \n<span class='ot-muted'>arrived "
                   f"{fmt_time(c['created_at'])} · reviewed after {wait or '–'}</span>",
                   unsafe_allow_html=True)
        if btn.button("Reopen", key=f"reopen_{c['id']}", width="stretch",
                      help="Move back to the waiting list (for a review saved by mistake)"):
            reopen_case(c["id"])
            st.session_state.flash = f"{c['patient_name']} is back in Reviews left."
            st.rerun()
        delete_button(c, dbtn)
        if c["clinician_notes"]:
            st.caption(f"Notes: {c['clinician_notes']}")


# ---------- page ----------

st.title("🏥 Patients")
st.caption("Most urgent first. Open a patient to review them; your decision is saved with the time.")

flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash, icon="✅")

s = stats()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Waiting", s["waiting"], help="Patients without a clinician decision")
k2.metric("High urgency waiting", s["waiting_high"])
k3.metric("Reviewed", s["reviewed"])
k4.metric("AI–clinician agreement",
          f"{s['agreement']:.0%}" if s["agreement"] is not None else "–",
          help="Share of reviewed patients where the clinician's final level matched the AI's")

f1, f2, f3, f4 = st.columns([2.2, 2, 1.2, 1.4])
query = f1.text_input("Search", placeholder="Name, case ID, site or description",
                      label_visibility="collapsed")
levels = f2.multiselect("Urgency", LEVELS, default=LEVELS, label_visibility="collapsed")
rows = export_rows()
f3.download_button("⬇️ Export CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                   file_name="orthotriage_patients.csv", mime="text/csv", width="stretch",
                   disabled=not rows)
if f4.button("🧹 Clear all records", width="stretch", disabled=not rows,
             help="Delete every patient record, for example to remove test data"):
    confirm_clear(s["total"], s["waiting"], s["reviewed"])

waiting = [c for c in pending_cases() if c["urgency"] in levels and matches(c, query)]
done = [c for c in reviewed_cases() if c["clinician_urgency"] in levels and matches(c, query)]

tab_wait, tab_done = st.tabs([f"Reviews left ({len(waiting)})", f"Reviewed ({len(done)})"])

with tab_wait:
    if not waiting:
        st.info("No patients are waiting for review." if not query else "No waiting patient matches the search.")
        st.page_link("views/intake.py", label="Start a patient intake", icon="💬")
    for c in waiting:
        waiting_card(c)

with tab_done:
    if not done:
        st.info("No reviews yet.")
    else:
        if s["blind_agreement"] is not None:
            wait = f"{int(s['median_wait_min'])} min" if s["median_wait_min"] is not None else "–"
            st.caption(f"Blind agreement (clinician's first choice vs AI): {s['blind_agreement']:.0%} · "
                       f"cases where the AI was lower than the clinician: {s['under_triage']} · "
                       f"median time to review: {wait}")
    for c in done:
        reviewed_card(c)
