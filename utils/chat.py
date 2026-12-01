"""
Conversational layer for the intake assistant.

The triage pipeline (utils/slm_rag.py) decides the urgency. This module turns that decision
and the retrieved guideline passages into a detailed, readable answer, and lets the volunteer
keep talking about the same patient:

  * intent detection   - new patient, update about the current patient, question, small talk
  * case summary       - assessment, immediate steps, warning signs, referral, missing info
  * follow-up answers  - grounded in fresh retrieval for each question plus the case context
  * citations          - the model cites passages as [1], [2]; invalid numbers are removed
  * offline mode       - if the model is unreachable, an extractive answer is built from the
                         retrieved guideline sentences, so the volunteer still gets evidence

Every generator yields text pieces, so the UI can stream them as they arrive.
"""

import json
import logging
import re

from utils import slm_rag as rag
from utils.nlp import (RED_FLAG_LABELS, extract_entities, looks_clinical, looks_like_question,
                       looks_like_update, mentions_new_patient, safety_findings)

log = logging.getLogger("orthotriage.chat")

ANSWER_K = 5               # passages given to the model for an answer
HISTORY_TURNS = 6          # earlier messages passed to the model
HISTORY_CHARS = 700        # each earlier message is trimmed to this length

LEVEL_MEANING = {
    "High": "possible threat to limb or life: needs a clinician immediately",
    "Medium": "needs specialist review within hours",
    "Low": "can be managed at camp level with advice and follow-up",
}

STYLE = (
    "Write for a trained volunteer at a remote health camp: clear, calm, specific and practical. "
    "Use short markdown sections and bullet points. Never invent facts about the patient. "
    "Take guideline advice only from the numbered passages and put the passage number in "
    "square brackets right after the sentence it supports, like [2]. If the passages do not "
    "cover something, you may give standard first-aid basics but do not cite them. "
    "Do not give drug doses unless a passage states them. Say 'suspected' or 'possible' "
    "instead of making a definite diagnosis. Do not repeat the same point twice."
)

GROUNDING = (
    "Describe only injuries and findings the case states. Never conclude that the patient has an "
    "injury that is not reported (for example, lower back pain is not a pelvic or spinal fracture). "
    "Serious possibilities that are not confirmed belong only in Missing information, as questions "
    "to check. Do not call the injury life-threatening or an emergency unless the urgency is High. "
    "Guideline passages about major trauma apply only if their findings are present."
)

CASE_PROMPT = (
    "You are OrthoTriage, an orthopaedic triage assistant. A patient has just been triaged. "
    "The urgency level is already decided by the triage engine and safety rules: do not change it "
    "and do not suggest a different level.\n\n" + STYLE + "\n" + GROUNDING + "\n\n"
    "Use exactly these sections:\n"
    "**Assessment** - 2 to 3 sentences: what probably happened, the key findings, and why this "
    "urgency level fits (mention any warning signs).\n"
    "**What to do now** - 3 to 6 numbered, concrete steps (for example immobilise, check "
    "circulation and sensation, pain relief per local protocol, keep the patient still).\n"
    "**Watch for** - 2 to 4 bullet points: signs that mean the volunteer must escalate.\n"
    "**Referral** - one sentence: who should see the patient and how soon.\n"
    "**Missing information** - 1 to 4 short questions about red flags or facts not in the case "
    "(for example pulses, sensation, spinal tenderness, time of injury). Include the triage "
    "engine's questions. Leave this section out only if nothing important is missing.\n"
    "Keep the whole answer under 280 words."
)

FOLLOWUP_PROMPT = (
    "You are OrthoTriage, an orthopaedic triage assistant, in a conversation with a volunteer about "
    "the patient described below. Answer the volunteer's latest message directly and specifically "
    "for this patient, in 60 to 200 words. Start with the answer, not with a restatement of the "
    "question. If the question asks for something the passages do not cover, say so plainly and "
    "give safe general advice. If the answer changes how urgent the case is, tell the volunteer to "
    "report the new finding so the case can be re-triaged.\n\n" + STYLE + "\n" + GROUNDING
)

GENERAL_PROMPT = (
    "You are OrthoTriage, an orthopaedic triage assistant for volunteers at remote health camps. "
    "Answer the volunteer's question in 60 to 200 words using the numbered guideline passages. "
    "Start with the answer. If the passages do not cover the question, say so and give safe general "
    "advice. Remind the volunteer they can describe a patient at any time to start a triage.\n\n" + STYLE
)

SMALLTALK_PROMPT = (
    "You are OrthoTriage, a friendly assistant inside an orthopaedic triage app for remote health "
    "camps. You help volunteers by (1) triaging a patient they describe in their own words: you "
    "then show a short form to confirm age, sex, site, pain and warning signs, check the case "
    "against Indian (MoHFW), NICE and BOA guidelines, give an urgency level with evidence, and save "
    "the patient for a clinician; (2) answering follow-up questions about that patient; (3) "
    "answering general questions about orthopaedic first aid. Reply to the volunteer's message in "
    "1 to 3 sentences, warmly and naturally, and invite them to describe a patient or ask a question. "
    "Do not give medical advice in this reply."
)

UPDATE_PROMPT = (
    "You are OrthoTriage, an orthopaedic triage assistant. The volunteer has just given new "
    "information about a patient who was already triaged, and the case has been re-triaged. "
    "The new urgency level is decided: do not change it.\n\n" + STYLE + "\n\n"
    "Use these sections:\n"
    "**What changed** - 1 to 2 sentences on the new finding and what it means.\n"
    "**What to do now** - 2 to 5 numbered steps that respond to the new finding.\n"
    "**Watch for** - 1 to 3 bullet points.\n"
    "Keep it under 200 words.\n" + GROUNDING
)

INTENT_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["new_patient", "update", "question"]}},
    "required": ["intent"],
}
INTENT_PROMPT = (
    "A volunteer is talking to a triage assistant about the current patient: {case}. "
    "Classify the volunteer's new message. 'new_patient' if it describes a different person or a "
    "new arrival; 'update' if it reports a new or changed finding about the current patient; "
    "'question' if it asks something. Reply with JSON."
)

GREETING_RE = re.compile(
    r"^\s*(hi|hii+|hello|hey|yo|good (morning|afternoon|evening)|thanks?|thank you|thx|ok(ay)?|"
    r"cool|great|nice|bye|help|who are you|what can you do)\b[\s!.?]*",
    re.IGNORECASE,
)


# ---------- intent ----------

def detect_intent(text: str, case: dict | None = None) -> str:
    """'new_patient', 'update', 'question' or 'smalltalk'.
    Rules first (fast, predictable); the SLM only breaks ties for ambiguous messages."""
    t = (text or "").strip()
    if not t:
        return "smalltalk"
    clinical = looks_clinical(t)
    if GREETING_RE.match(t) and len(t.split()) <= 6 and not clinical:
        return "smalltalk"

    if case is None:
        if looks_like_question(t):
            return "question"
        return "new_patient" if clinical else "smalltalk"

    if mentions_new_patient(t):
        return "new_patient"
    if looks_like_question(t):
        return "question"

    ents = extract_entities(t)
    describes_person = ents["age"] is not None or re.search(
        r"\b(a|an|another|this) (man|woman|boy|girl|child|lady|patient|kid|person|guy)\b", t, re.IGNORECASE)
    other_site = ents["injury_site"] and ents["injury_site"] != case.get("site")
    if describes_person and (ents["mechanisms"] or other_site):
        return "new_patient"
    if looks_like_update(t):
        return "update"
    if not clinical:
        return "smalltalk"

    try:
        summary = f"{case.get('name', 'patient')}, {case.get('site', '')}, {case.get('note', '')[:200]}"
        raw = rag.llm_chat(
            [{"role": "system", "content": INTENT_PROMPT.format(case=summary)},
             {"role": "user", "content": t}],
            schema=INTENT_SCHEMA, num_predict=20,
        )
        intent = json.loads(raw).get("intent")
        if intent in ("new_patient", "update", "question"):
            return intent
    except Exception:
        pass
    return "update"


# ---------- prompt building ----------

def _passage_block(passages: list) -> str:
    out = []
    for i, p in enumerate(passages, 1):
        body = rag._strip_label(p["text"])
        out.append(f"[{i}] ({rag.pretty_label(p['label'])}) {body}")
    return "\n\n".join(out)


def _history(messages: list) -> list:
    """Earlier chat turns as model messages, trimmed, oldest first."""
    out = []
    for m in (messages or [])[-HISTORY_TURNS:]:
        role = "assistant" if m.get("role") == "assistant" else "user"
        text = re.sub(r"\s+", " ", str(m.get("text") or "")).strip()
        if text:
            out.append({"role": role, "content": text[:HISTORY_CHARS]})
    return out


def _case_context(case: dict) -> str:
    """Plain-text case card used in prompts. `case` is the dict kept in session state."""
    ex = case.get("extracted") or {}
    lines = [
        f"Patient: {case.get('name', 'unnamed')}, {ex.get('age', '?')} years, {ex.get('sex') or 'sex not stated'}",
        f"Injury site: {(ex.get('side') + ' ') if ex.get('side') else ''}{ex.get('injury_site') or 'not stated'}",
        f"Mechanism: {ex.get('mechanism') or 'not stated'}",
        f"Pain: {ex.get('pain_score') if ex.get('pain_score') is not None else 'not recorded'}/10",
        f"Symptoms: {', '.join(ex.get('symptoms') or []) or 'none recorded'}",
        f"Findings stated as absent: {', '.join(ex.get('absent_findings') or []) or 'none'}",
        f"Warning signs: {', '.join(ex.get('red_flags') or []) or 'none ticked'}",
        f"Urgency: {case.get('urgency')} ({LEVEL_MEANING.get(case.get('urgency'), '')})",
        f"Volunteer's description: {case.get('note', '')[:800]}",
    ]
    return "\n".join(lines)


def _decision_explainer(r) -> str:
    """Why the triage engine chose the level, in words the model can pass on."""
    why = []
    if r.floor_terms:
        why.append("warning signs were found (" + ", ".join(r.floor_terms) + "); any warning sign means High")
    if r.source == "nlp_minimum_raised_slm":
        why.append("pain of 5/10 or more, a fall, deformity or inability to bear weight means at least Medium")
    if r.source == "slm_unverified":
        why.append("the AI's guideline evidence could not be confirmed, so the level was kept at Medium or above")
    if r.model_urgency and r.model_urgency != r.urgency:
        why.append(f"the AI model alone suggested {r.model_urgency}")
    if r.source == "capped_no_red_flags":
        why.append("the AI suggested High, but no red flag was reported and pain is 5/10 or less, so the "
                   "level is Medium until the open questions are checked")
    if r.source == "fallback":
        why.append("no usable AI answer, so the case is kept at High as a safety default")
    for j in r.justification:
        why.append(f"evidence: {j['claim']} (guideline: \"{j['evidence']}\")")
    return "; ".join(why) or "the AI assessment matched the guideline passages"


SURGICAL_TERMS = ("osteotomy", "arthroplasty", "operation theatre", "intramedullary", "internal fixation",
                  "plating", "arthrodesis", "surgeon should", "under anaesthesia", "k-wire", "flap")


def _camp_relevant(text: str) -> bool:
    """Volunteers need first-aid and referral guidance, not operative technique."""
    low = text.lower()
    return sum(t in low for t in SURGICAL_TERMS) < 1


def _answer_passages(r, extra_query: str = "") -> list:
    """Passages for the written answer: the triage hits plus one targeted search for management."""
    passages = list(r.passages or [])
    if not rag.ensure_index():
        return passages
    ex = r.extracted or {}
    site = ex.get("injury_site", "")
    severity = getattr(r, "severity", "") or rag.case_severity(ex, r.floor_terms)
    expansion = (rag.SITE_EXPANSION if severity == "severe" else rag.SITE_EXPANSION_MILD).get(site, "")
    if severity == "severe":
        q = extra_query or f"management and first aid for {site} {ex.get('mechanism', '')} injury, " \
                           f"immobilisation, splint, referral"
    else:
        q = extra_query or f"assessment and conservative management of {site} pain after " \
                           f"{ex.get('mechanism', 'injury')}, examination, analgesia, when to refer"
    try:
        more = rag.search(q, ANSWER_K, q + " " + expansion, site, severity)
    except Exception:
        more = []
    seen = {p["id"] for p in passages}
    for h in more:
        if h["id"] not in seen and len(passages) < ANSWER_K and _camp_relevant(h["text"]) \
                and (h["bm25"] > 0 or (h["distance"] is not None and h["distance"] <= rag.MAX_DISTANCE)):
            passages.append({k: h[k] for k in ("id", "label", "text", "sentences")})
            seen.add(h["id"])
    return passages


# ---------- citations ----------

CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def clean_citations(text: str, n_passages: int) -> tuple:
    """Remove citation numbers that do not exist. Returns (clean text, sorted cited numbers)."""
    used = set()

    def repl(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        ok = [n for n in nums if 1 <= n <= n_passages]
        used.update(ok)
        return "[" + ", ".join(str(n) for n in ok) + "]" if ok else ""

    clean = CITE_RE.sub(repl, text or "")
    clean = re.sub(r"[ \t]+([.,;:])", r"\1", clean)
    return clean.strip(), sorted(used)


def sources_for(passages: list, used: list) -> list:
    """Source cards for the UI: the passages the answer cited (or all, if none were cited)."""
    picks = used or list(range(1, len(passages) + 1))
    out = []
    for n in picks:
        p = passages[n - 1]
        out.append({"n": n, "label": rag.pretty_label(p["label"]),
                    "text": rag._strip_label(p["text"]), "cited": bool(used)})
    return out


# ---------- offline (extractive) answers ----------

def _best_sentences(passages: list, query: str, k: int = 4) -> list:
    """Sentences from the passages that share the most content words with the query."""
    q = rag._content_stems(query)
    scored = []
    for i, p in enumerate(passages, 1):
        for s in p.get("sentences") or rag._sentences(p["text"]):
            overlap = len(q & rag._content_stems(s))
            if overlap:
                scored.append((overlap, i, s))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for _, i, s in scored:
        if s not in seen:
            seen.add(s)
            out.append((i, s))
        if len(out) >= k:
            break
    return out


def offline_case_summary(r) -> str:
    """Built from the triage result and the retrieved sentences when the model is unreachable."""
    ex = r.extracted or {}
    site = ex.get("injury_site") or "the injury"
    lines = ["**Assessment**",
             f"{r.urgency} urgency: {LEVEL_MEANING[r.urgency]}. Basis: {_decision_explainer(r)}.", ""]
    picks = _best_sentences(r.passages, " ".join([site, ex.get("mechanism", ""), *ex.get("symptoms", []),
                                                  "splint immobilise refer management"]))
    if picks:
        lines.append("**Relevant guideline extracts**")
        lines += [f"- {s} [{i}]" for i, s in picks]
        lines.append("")
    if r.missing_info:
        lines.append("**Missing information**")
        lines += [f"- {q}" for q in r.missing_info]
        lines.append("")
    missing = [f for f in RED_FLAG_LABELS if f not in (ex.get("red_flags") or [])][:5]
    lines.append("**Escalate immediately if any of these appear**")
    lines += [f"- {f}" for f in missing]
    lines += ["", "_The language model is offline, so this summary was assembled directly from the "
                  "triage rules and the guideline text._"]
    return "\n".join(lines)


def offline_answer(question: str, passages: list) -> str:
    picks = _best_sentences(passages, question, k=5)
    if not picks:
        return ("The language model is offline and I couldn't find a guideline sentence that matches "
                "this question. Try rephrasing it with the body part or the finding you mean.")
    lines = ["The language model is offline, so here are the guideline sentences that best match "
             "your question:", ""]
    lines += [f"- {s} [{i}]" for i, s in picks]
    return "\n".join(lines)


# ---------- streaming answers ----------

def _stream(messages, num_predict=650, temperature=0.2):
    return rag.llm_chat(messages, stream=True, num_predict=num_predict, temperature=temperature)


def stream_case_summary(r, patient: dict):
    """(passages, stream of text pieces, offline fallback) for the first answer about a newly
    triaged patient. Call finalize() on the full text afterwards."""
    passages = _answer_passages(r)
    case = {
        "name": patient.get("name"), "note": r.case_text, "urgency": r.urgency,
        "extracted": r.extracted,
    }
    user = (
        f"Guideline passages:\n{_passage_block(passages)}\n\n"
        f"Case:\n{_case_context(case)}\n\n"
        f"Decided urgency: {r.urgency} - {LEVEL_MEANING[r.urgency]}.\n"
        f"Why: {_decision_explainer(r)}.\n"
        f"Questions from the triage engine (put these in Missing information): "
        f"{'; '.join(r.missing_info) if r.missing_info else 'none'}\n\n"
        "Write the answer now."
    )
    msgs = [{"role": "system", "content": CASE_PROMPT}, {"role": "user", "content": user}]
    return passages, _stream(msgs), (lambda: offline_case_summary(r))


def stream_update(r, old_urgency: str, update_text: str, patient: dict):
    passages = _answer_passages(r, f"{update_text} {r.extracted.get('injury_site', '')} management")
    case = {"name": patient.get("name"), "note": r.case_text, "urgency": r.urgency,
            "extracted": r.extracted}
    change = ("unchanged" if old_urgency == r.urgency else f"changed from {old_urgency} to {r.urgency}")
    user = (
        f"Guideline passages:\n{_passage_block(passages)}\n\n"
        f"Case after the update:\n{_case_context(case)}\n\n"
        f"New information from the volunteer: {update_text}\n"
        f"Urgency is {change}. Why: {_decision_explainer(r)}.\n\nWrite the answer now."
    )
    msgs = [{"role": "system", "content": UPDATE_PROMPT}, {"role": "user", "content": user}]
    return passages, _stream(msgs, num_predict=450), (lambda: offline_case_summary(r))


def _question_passages(question: str, case: dict | None) -> list:
    if not rag.ensure_index():
        return []
    site = (case or {}).get("extracted", {}).get("injury_site", "") if case else ""
    ents = extract_entities(question)
    site = ents["injury_site"] or site
    q = f"{question} {site}".strip()
    kq = f"{q} {rag.SITE_EXPANSION.get(site, '')}"
    try:
        hits = rag.search(q, ANSWER_K + 3, kq, site)
    except Exception:
        hits = []
    asks_surgery = any(w in question.lower() for w in ("surgery", "operat", "fixation", "surgical"))
    hits = [h for h in hits if asks_surgery or _camp_relevant(h["text"])][:ANSWER_K]
    return [{k: h[k] for k in ("id", "label", "text", "sentences")} for h in hits]


def stream_followup(question: str, case: dict | None, history: list):
    """Answer a question, about the current patient if there is one, otherwise in general."""
    passages = _question_passages(question, case)
    if case:
        system = FOLLOWUP_PROMPT
        context = f"Current patient:\n{_case_context(case)}\n\n"
    else:
        system = GENERAL_PROMPT
        context = ""
    user = (f"Guideline passages:\n{_passage_block(passages) or '(none found)'}\n\n{context}"
            f"Volunteer's message: {question}")
    msgs = [{"role": "system", "content": system}, *_history(history),
            {"role": "user", "content": user}]
    return passages, _stream(msgs, num_predict=450), (lambda: offline_answer(question, passages))


def stream_smalltalk(text: str, history: list):
    msgs = [{"role": "system", "content": SMALLTALK_PROMPT}, *_history(history[-2:]),
            {"role": "user", "content": text}]

    def offline():
        return ("I'm OrthoTriage. Describe a patient in your own words (what happened, where it hurts) "
                "and I'll triage them, or ask me a question about orthopaedic first aid. "
                "_(The language model is offline right now, so answers will use guideline text only.)_")
    return [], _stream(msgs, num_predict=120, temperature=0.5), offline


def run_stream(gen, offline_fn):
    """Wrap a model stream: yields text pieces; on failure before any text, yields the offline
    answer instead; on failure mid-way, appends a short note. Never raises."""
    produced = False
    try:
        for piece in gen:
            produced = True
            yield piece
    except Exception as e:
        log.warning("model stream failed (%s)", type(e).__name__)
        if not produced:
            try:
                yield offline_fn()
            except Exception:
                yield "Sorry, I couldn't produce an answer just now. Please try again."
        else:
            yield "\n\n_(The answer was cut short because the language model stopped responding.)_"


def finalize(text: str, passages: list) -> tuple:
    """Clean citations in the full answer. Returns (text, sources for the UI)."""
    clean, used = clean_citations(text, len(passages))
    return clean, (sources_for(passages, used) if passages else [])


# ---------- form helpers ----------

def prefill_from_text(text: str) -> dict:
    """Values detected in the description, used to pre-fill the confirmation form."""
    from utils.nlp import suggest_red_flags
    e = extract_entities(text)
    return {
        "age": e["age"],
        "sex": e["sex"],
        "site": e["injury_site"],
        "side": e["side"],
        "pain": e["pain_score"],
        "flags": suggest_red_flags(text),
        "mechanism": e["mechanism"],
        "symptoms": e["symptoms"],
        "negated": e["negated"],
        "duration": e["duration"],
        "safety": safety_findings(text),
    }


def detected_summary(pre: dict) -> str:
    """One line telling the volunteer what was understood from their message."""
    bits = []
    who = " ".join(x for x in [f"{pre['age']}-year-old" if pre["age"] is not None else "",
                               (pre["sex"] or "").lower()] if x)
    if who:
        bits.append(who)
    if pre["site"]:
        bits.append(f"{pre['side'] + ' ' if pre['side'] else ''}{pre['site'].lower()}")
    if pre["mechanism"]:
        bits.append(pre["mechanism"])
    if pre["pain"] is not None:
        bits.append(f"pain {pre['pain']}/10")
    if pre["symptoms"]:
        bits.append(", ".join(pre["symptoms"][:4]))
    if pre["duration"]:
        bits.append(pre["duration"])
    return "; ".join(bits)
