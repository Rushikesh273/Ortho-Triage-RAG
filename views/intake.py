"""
Patient intake: a chat assistant.

Flow
  1. The volunteer describes a patient in their own words.
  2. The assistant reads it (rule-based NLP), says what it understood, and shows a short form
     that is already filled in from the description, to confirm the details.
  3. On submit: triage (hybrid RAG + SLM + safety rules) with live progress, then a detailed,
     streamed answer with guideline citations. The patient is saved with the arrival time.
  4. The conversation continues about that patient: questions are answered from the guidelines,
     new findings re-triage the case, and "new patient" starts the next one.
"""

from datetime import datetime

import streamlit as st

from utils import chat
from utils.nlp import RED_FLAG_LABELS, SITES, looks_clinical
from utils.slm_rag import LEVELS, SOURCE_LABELS, URGENCY_RANK, pretty_label, triage_note
from utils.store import (find_recent_duplicate, get_case, save_case, set_conversation, set_summary,
                         update_triage)
from utils.timefmt import fmt_clock
from utils.ui import badge, chips, esc, html_block, source_quote

BLOOD_TYPES = ["Unknown", "O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]
SEX_OPTIONS = ["Male", "Female", "Other"]
SIDE_OPTIONS = ["Not stated", "Left", "Right", "Both"]
NONE_OPTION = "None of the above"
FLAG_OPTIONS = [NONE_OPTION] + RED_FLAG_LABELS
MIN_WORDS = 3
MIN_NAME = 2

WELCOME = (
    "Hi, I'm **OrthoTriage**. Tell me about the patient in your own words: what happened, "
    "where it hurts and anything you've noticed. For example, *\"patient came in, fell off a "
    "scooter onto his right wrist, it's swollen and he can't move his fingers much\"*.\n\n"
    "I'll fill in a short form from your description for you to check, triage the patient against "
    "the MoHFW, NICE and BOA guidelines, and save them for a clinician. After that you can ask me "
    "anything about the patient or tell me if something changes."
)


# ---------- state ----------

def reset_chat():
    st.session_state.messages = [{"role": "assistant", "text": WELCOME, "kind": "welcome",
                                  "at": _now()}]
    st.session_state.stage = "idle"
    st.session_state.pending_text = ""
    st.session_state.prefill = {}
    st.session_state.active_case = None
    st.session_state.form_id = st.session_state.get("form_id", 0) + 1
    st.session_state.pop("to_triage", None)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def add_message(msg: dict):
    msg.setdefault("at", _now())
    case = st.session_state.active_case
    if case and "case_id" not in msg:
        msg["case_id"] = case["id"]
    st.session_state.messages.append(msg)
    if msg.get("case_id"):
        try:
            set_conversation(msg["case_id"], [m for m in st.session_state.messages
                                              if m.get("case_id") == msg["case_id"]])
        except Exception:
            pass   # the transcript is a convenience; never block the chat on it


def start_new_patient(text: str):
    """Leave the current patient and open the confirmation form for a new one."""
    st.session_state.active_case = None
    st.session_state.pending_text = text
    st.session_state.prefill = chat.prefill_from_text(text)
    st.session_state.pending_index = len(st.session_state.messages) - 1   # the user's message
    st.session_state.stage = "details"
    st.session_state.form_id += 1


if "messages" not in st.session_state:
    reset_chat()


# ---------- rendering ----------

def result_header(m: dict) -> str:
    r = m["result"]
    parts = [badge(r.urgency)]
    if m.get("previous_urgency") and m["previous_urgency"] != r.urgency:
        parts.append(f'<span class="ot-muted">raised from {esc(m["previous_urgency"])}</span>')
    parts.append(f"<b>{esc(m.get('patient', 'Patient'))}</b>")
    if m.get("arrived"):
        parts.append(f'<span class="ot-muted">arrived {esc(m["arrived"])}</span>')
    if m.get("case_id"):
        parts.append(f'<span class="ot-muted">· case {esc(m["case_id"][:8])}</span>')
    head = f'<div class="ot-head">{" ".join(parts)}</div>'
    if r.floor_terms:
        head += f'<div>{chips(["warning: " + t for t in r.floor_terms], warn=True)}</div>'
    return head


def show_sources(sources: list):
    if not sources:
        return
    cited = sources[0].get("cited", False)
    title = f"📚 Guideline sources ({len(sources)})" if cited else f"📚 Guidelines consulted ({len(sources)})"
    with st.expander(title):
        html_block("".join(source_quote(s["n"], s["label"], s["text"]) for s in sources))


def show_decision(r):
    with st.expander("🔍 How this level was decided"):
        st.markdown(f"**Basis:** {SOURCE_LABELS.get(r.source, r.source)}")
        rows = []
        if r.model_urgency:
            rows.append(f"- AI model's own assessment: **{r.model_urgency}**")
        if r.floor_terms:
            rows.append(f"- Warning signs found: {', '.join(r.floor_terms)} → High")
        if r.source == "nlp_minimum_raised_slm":
            rows.append("- Pain ≥ 5/10, a fall, deformity or inability to bear weight → at least Medium")
        if r.source == "capped_no_red_flags":
            rows.append("- No red flag reported and pain ≤ 5/10 → not High; the AI's concerns became "
                        "the questions under *Missing information*")
        if r.source == "slm_unverified":
            rows.append("- The AI's citations could not be confirmed → kept at Medium or above")
        if r.reason:
            rows.append(f"- Check result: {r.reason}")
        if r.missing_info:
            rows.append("- Open questions from the triage engine: " + " ".join(r.missing_info))
        if rows:
            st.markdown("\n".join(rows))
        if r.justification:
            st.markdown("**Verified evidence** (the quoted sentence is taken from the PDF by code, "
                        "not written by the model):")
            html_block("".join(
                source_quote(None, pretty_label(j["label"]), f"{j['claim']} — “{j['evidence']}”")
                for j in r.justification))
        ex = {k: v for k, v in (r.extracted or {}).items() if v not in ("", None, [])}
        if ex:
            st.markdown("**What the NLP extracted**")
            st.json(ex, expanded=False)
        if r.timings_ms:
            t = r.timings_ms
            st.caption("Timings: " + " · ".join(f"{k.replace('_ms', '')} {v/1000:.1f}s" for k, v in t.items()))


def show_message(m: dict):
    avatar = "🦴" if m["role"] == "assistant" else "🧑‍⚕️"
    with st.chat_message(m["role"], avatar=avatar):
        if m.get("result") is not None:
            html_block(result_header(m))
        st.markdown(m["text"])
        show_sources(m.get("sources") or [])
        if m.get("result") is not None:
            show_decision(m["result"])
            if m["result"].needs_review:
                st.caption("🩺 A clinician must confirm this before any treatment decision.")


# ---------- the confirmation form ----------

def details_form():
    fid = st.session_state.form_id
    pre = st.session_state.prefill or {}
    with st.chat_message("assistant", avatar="🦴"):
        understood = chat.detected_summary(pre) if pre else ""
        if understood:
            st.markdown(f"Got it. Here's what I picked up: **{understood}**. "
                        "I've filled the form in from that, so please check it, add the name, and submit.")
        else:
            st.markdown("Thanks. Please fill in the details below and submit.")
        if pre.get("flags"):
            st.warning("I noticed possible warning signs and ticked them: "
                       + ", ".join(pre["flags"]) + ". Untick any that are wrong.", icon="⚠️")
        if pre.get("negated"):
            st.caption("Noted as absent: " + ", ".join(pre["negated"]))

        with st.form(f"case_form_{fid}", border=True):
            name = st.text_input("Patient name or ID *", key=f"name_{fid}", max_chars=60,
                                 placeholder="e.g. Ravi Kumar or Camp-042")
            c1, c2, c3 = st.columns(3)
            age = c1.slider("Age", 0, 100, int(pre["age"]) if pre.get("age") is not None else 30,
                            key=f"age_{fid}")
            sex_index = SEX_OPTIONS.index(pre["sex"]) if pre.get("sex") in SEX_OPTIONS else None
            sex = c2.radio("Sex *", SEX_OPTIONS, index=sex_index, horizontal=True, key=f"sex_{fid}")
            blood = c3.selectbox("Blood type (for handover)", BLOOD_TYPES, key=f"blood_{fid}")

            c4, c5, c6 = st.columns([2, 1.2, 2])
            site_index = SITES.index(pre["site"]) if pre.get("site") in SITES else None
            site = c4.selectbox("Injury site *", SITES, index=site_index, key=f"site_{fid}",
                                placeholder="Choose the main injured area")
            side_pre = (pre.get("side") or "").capitalize()
            side = c5.selectbox("Side", SIDE_OPTIONS,
                                index=SIDE_OPTIONS.index(side_pre) if side_pre in SIDE_OPTIONS else 0,
                                key=f"side_{fid}")
            pain_default = int(pre["pain"]) if pre.get("pain") is not None else 5
            pain = c6.slider("Pain score (0 none – 10 worst)", 0, 10, pain_default, key=f"pain_{fid}",
                             help="Detected from the description" if pre.get("pain") is not None
                             else "Not stated in the description; please ask the patient")

            flags = st.multiselect(
                "Warning signs * (choose 'None of the above' if none apply)", FLAG_OPTIONS,
                default=[f for f in pre.get("flags", []) if f in FLAG_OPTIONS], key=f"flags_{fid}",
            )
            extra = st.text_area("Anything else? (optional)", key=f"extra_{fid}", height=70,
                                 max_chars=1000,
                                 placeholder="e.g. time of injury, allergies, medicines, what you've done so far")
            dup_ok = st.checkbox("This is a separate visit (save even if a similar record exists)",
                                 key=f"dup_{fid}")
            b1, b2, _ = st.columns([1.3, 1.2, 3])
            submit = b1.form_submit_button("Triage and save", type="primary")
            cancel = b2.form_submit_button("Cancel")

        if cancel:
            st.session_state.stage = "idle"
            st.session_state.form_id += 1
            add_message({"role": "assistant", "kind": "info",
                         "text": "No problem, I've cancelled that one and nothing was saved. "
                                 "Describe the next patient whenever you're ready."})
            st.rerun()

        if submit:
            chosen = list(flags)
            problems = []
            if len(name.strip()) < MIN_NAME:
                problems.append("the patient's name or ID")
            if sex is None:
                problems.append("sex")
            if site is None:
                problems.append("the injury site")
            if not chosen:
                problems.append("the warning signs (or 'None of the above')")
            if problems:
                st.error("Please add " + ", ".join(problems) + ".")
                return
            if NONE_OPTION in chosen and len(chosen) > 1:
                st.error("'None of the above' can't be combined with other warning signs.")
                return
            full_text = st.session_state.pending_text + (" " + extra.strip() if extra.strip() else "")
            if not dup_ok:
                dup = find_recent_duplicate(name, full_text)
                if dup:
                    st.error(f"{dup['patient_name']} was already saved at {fmt_clock(dup['created_at'])} "
                             "with the same description. Tick 'This is a separate visit' to save again.")
                    return
            red = [] if NONE_OPTION in chosen else chosen
            side_value = "" if side == "Not stated" else side.lower()
            st.session_state.to_triage = {
                "message_indexes": [st.session_state.get("pending_index", -1)],
                "text": full_text,
                "extra": extra.strip(),
                "form": {"age": int(age), "sex": sex, "injury_site": site, "side": side_value,
                         "mechanism": pre.get("mechanism", ""), "pain_score": int(pain),
                         "red_flags": red},
                "patient": {"name": name.strip(), "age": int(age), "sex": sex, "blood": blood,
                            "site": site, "side": side_value, "pain": int(pain), "flags": red},
            }
            st.session_state.stage = "idle"
            st.session_state.form_id += 1
            st.rerun()


# ---------- actions ----------

def _stream_into_chat(passages, gen, offline_fn) -> tuple:
    """Stream an answer into the current chat bubble. Returns (clean text, sources)."""
    text = st.write_stream(chat.run_stream(gen, offline_fn))
    if not isinstance(text, str):
        text = "".join(str(x) for x in (text or []))
    clean, sources = chat.finalize(text, passages)
    show_sources(sources)
    return clean, sources


def run_triage(job: dict):
    patient, form = job["patient"], job["form"]
    if job["extra"]:
        add_message({"role": "user", "text": job["extra"]})
        show_message(st.session_state.messages[-1])
    arrived_dt = datetime.now()
    with st.chat_message("assistant", avatar="🦴"):
        with st.status("Triaging…", expanded=True) as status:
            result = triage_note(job["text"], form=form, progress=lambda s: status.write(f"• {s}"))
            case_id = save_case(job["text"], result, patient,
                                created_at=arrived_dt.isoformat(timespec="seconds"))
            status.update(label=f"Triage complete: {result.urgency} urgency · saved as case {case_id[:8]}",
                          state="complete", expanded=False)

        st.session_state.active_case = {
            "id": case_id, "name": patient["name"], "note": job["text"], "urgency": result.urgency,
            "extracted": result.extracted, "form": form, "patient": patient, "site": patient["site"],
            "created_at": arrived_dt.isoformat(timespec="seconds"),
        }
        msg = {"role": "assistant", "kind": "triage", "result": result, "patient": patient["name"],
               "arrived": fmt_clock(arrived_dt.isoformat()), "case_id": case_id}
        html_block(result_header(msg))
        passages, gen, offline = chat.stream_case_summary(result, patient)
        text, sources = _stream_into_chat(passages, gen, offline)
        show_decision(result)
        st.caption(f"Saved to **Patients**. Ask me anything about {patient['name']}, tell me if "
                   "something changes, or describe the next patient.")
    msg.update(text=text, sources=sources)
    # Link the volunteer's description (and any extra note) to this patient's transcript.
    for i in job.get("message_indexes", []):
        if 0 <= i < len(st.session_state.messages):
            st.session_state.messages[i]["case_id"] = case_id
    if job["extra"]:
        st.session_state.messages[-1]["case_id"] = case_id
    try:
        set_summary(case_id, text, sources)
    except Exception:
        pass
    add_message(msg)


def run_update(text: str):
    case = st.session_state.active_case
    stored = get_case(case["id"])
    if stored is None or stored.get("clinician_urgency"):
        add_message({"role": "assistant", "kind": "info",
                     "text": f"{case['name']} has already been reviewed by a clinician, so I can't change "
                             "that record. If this is a new visit, describe it as a new patient."})
        st.session_state.active_case = None
        st.rerun()

    from utils.nlp import suggest_red_flags
    new_flags = [f for f in suggest_red_flags(text) if f not in case["form"]["red_flags"]]
    form = dict(case["form"], red_flags=case["form"]["red_flags"] + new_flags)
    note = f"{case['note']} Update: {text}"
    old = case["urgency"]
    with st.chat_message("assistant", avatar="🦴"):
        with st.status("Re-triaging with the new information…", expanded=True) as status:
            result = triage_note(note, form=form, progress=lambda s: status.write(f"• {s}"))
            if URGENCY_RANK[result.urgency] < URGENCY_RANK[old]:
                result.urgency = old       # an update never lowers urgency; a clinician can
                result.reason = "; ".join(x for x in [result.reason, f"kept at the earlier level ({old})"] if x)
                result.needs_review = True
            patient = dict(case["patient"], flags=form["red_flags"])
            update_triage(case["id"], note, result, details=patient)
            label = (f"Urgency raised: {old} → {result.urgency}" if result.urgency != old
                     else f"Urgency unchanged: {result.urgency}")
            status.update(label=label, state="complete", expanded=False)
        case.update(note=note, urgency=result.urgency, extracted=result.extracted, form=form,
                    patient=patient)
        msg = {"role": "assistant", "kind": "triage", "result": result, "patient": case["name"],
               "previous_urgency": old, "case_id": case["id"]}
        html_block(result_header(msg))
        passages, gen, offline = chat.stream_update(result, old, text, patient)
        answer, sources = _stream_into_chat(passages, gen, offline)
        show_decision(result)
    msg.update(text=answer, sources=sources)
    add_message(msg)
    try:
        set_summary(case["id"], answer, sources)
    except Exception:
        pass


def run_answer(text: str, intent: str):
    case = st.session_state.active_case
    history = [m for m in st.session_state.messages if m.get("kind") != "welcome"][:-1]
    with st.chat_message("assistant", avatar="🦴"):
        if intent == "smalltalk":
            passages, gen, offline = chat.stream_smalltalk(text, history)
        else:
            with st.spinner("Searching the guidelines…"):
                passages, gen, offline = chat.stream_followup(text, case, history)
        answer, sources = _stream_into_chat(passages, gen, offline)
    add_message({"role": "assistant", "kind": "answer", "text": answer, "sources": sources})


def handle_prompt(text: str):
    case = st.session_state.active_case
    add_message({"role": "user", "text": text})
    show_message(st.session_state.messages[-1])

    intent = chat.detect_intent(text, case)
    if intent == "new_patient":
        if len(text.split()) < MIN_WORDS or not looks_clinical(text):
            add_message({"role": "assistant", "kind": "info",
                         "text": "Could you tell me a bit more? I need at least what happened and "
                                 "where it hurts, for example *\"fell from a bike onto the left knee\"*."})
            st.rerun()
        start_new_patient(text)
        st.rerun()
    elif intent == "update" and case:
        run_update(text)
    else:
        run_answer(text, intent)


# ---------- page ----------

model_ok = st.session_state.get("model_ok", True)

top_l, top_r = st.columns([4, 1.4])
with top_l:
    st.title("💬 Patient intake")
    st.caption(f"{datetime.now():%A %d %B %Y} · each patient is time-stamped when you submit them")
with top_r:
    st.write("")
    if st.button("➕ New patient", width="stretch", help="Finish with the current patient"):
        st.session_state.active_case = None
        st.session_state.stage = "idle"
        add_message({"role": "assistant", "kind": "info",
                     "text": "Ready for the next patient. Describe them whenever you're ready."})
        st.rerun()
    st.button("🗑️ Clear chat", width="stretch", on_click=reset_chat,
              help="Clears this conversation. Saved patients stay in Patients.")

if not model_ok:
    st.warning("The language model is offline. Triage still runs with the safety rules and the "
               "guideline search, and answers are built from guideline extracts. Start Ollama for "
               "full AI answers.", icon="⚠️")

case = st.session_state.active_case
if case:
    html_block(f'<div class="ot-head"><span class="ot-muted">Talking about</span> <b>{esc(case["name"])}</b> '
               f'{badge(case["urgency"])} <span class="ot-muted">· {esc(case.get("site", ""))} · '
               f'questions and new findings go to this patient</span></div>')

for m in st.session_state.messages:
    show_message(m)

job = st.session_state.pop("to_triage", None)
if job:
    run_triage(job)

if st.session_state.stage == "details":
    details_form()

if case:
    placeholder = f"Ask about {case['name']}, report a change, or describe a new patient…"
else:
    placeholder = "Describe the patient, e.g. fell down the stairs onto his left elbow, pain 6/10"
prompt = st.chat_input(placeholder, disabled=st.session_state.stage == "details", max_chars=2000)
if prompt and prompt.strip():
    handle_prompt(prompt.strip())
