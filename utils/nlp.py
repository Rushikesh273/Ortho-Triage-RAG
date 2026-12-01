"""
Rule-based NLP for free-text field notes.

Runs before the SLM, so numbers, negations and safety findings never depend on the model:
  * entity extraction: age, sex, pain score, duration, side, body site, mechanism
  * symptom extraction from a lexicon, with negation handling ("no swelling" is not a symptom)
  * safety keywords that can raise urgency, with negation handling
  * mapping of findings to the red-flag checklist, so the intake form can be pre-filled
  * light intent cues used by the chat (question, new patient, update)
"""

import re

# ---------- shared vocabulary ----------

RED_FLAG_LABELS = [
    "open fracture or wound near a fracture",
    "numbness, tingling or weakness",
    "cold, pale, blue or grey limb",
    "weak or absent pulse",
    "heavy bleeding",
    "shock, fainting or confusion",
    "pelvic injury",
    "dislocated joint",
    "suspected compartment syndrome",
    "unable to bear weight or move the limb",
    "deformity",
]

SITES = ["Shoulder", "Elbow", "Wrist / Hand", "Hip", "Thigh / Femur", "Knee",
         "Lower leg", "Ankle / Foot", "Spine / Back", "Pelvis", "Other"]

NEGATION_CUES = {
    "no", "not", "without", "denies", "denied", "nil", "never", "nor", "neither",
    "cannot", "can't", "isn't", "wasn't", "doesn't", "don't", "absent",
}
CLAUSE_BREAK = re.compile(r"[.;,:!?]| but | however | although | except ", re.IGNORECASE)

SITE_PATTERNS = [
    (r"\bshoulders?\b|\bcollar ?bone|\bclavicle|\bupper arm|\bhumerus", "Shoulder"),
    (r"\belbows?\b", "Elbow"),
    (r"\bwrists?\b|\bhands?\b|\bfingers?\b|\bthumbs?\b|\bforearms?\b|\bradius\b|\bulna\b|\bpalm\b|\bknuckles?\b",
     "Wrist / Hand"),
    (r"\bhips?\b|\bgroin", "Hip"),
    (r"\bthighs?\b|\bfemur|\bfemoral", "Thigh / Femur"),
    (r"\bknees?\b|\bkneecap|\bpatella", "Knee"),
    (r"\bshins?\b|\btibia|\bfibula|\blower leg|\bcalf\b|\bcalves\b", "Lower leg"),
    (r"\bankles?\b|\bfoot\b|\bfeet\b|\btoes?\b|\bheels?\b", "Ankle / Foot"),
    (r"\bspine|\bspinal|\bneck\b|\b(?:lower |upper )?back (?:pain|injury|ache)|\b(?:lower|upper|mid|middle) back\b"
     r"|\bback region\b|\bbackache|\bon (?:his|her|their) back\b"
     r"|\bvertebra\w*|\bcervical|\blumbar|\bcoccyx|\btailbone",
     "Spine / Back"),
    (r"\bpelvi(?:s|c)\b|\bbuttocks?\b|\brear end\b", "Pelvis"),
]

MECHANISM_PATTERNS = [
    (r"\bfell\b|\bfall(?:en|ing|s)?\b|\bslipped|\btripped|\bfrom (?:a |the )?(?:height|ladder|tree|roof|stairs)",
     "fall"),
    (r"road traffic|\brta\b|motor ?bike|motorcycle|\bbike\b|car crash|collision|collided|\bvehicle\b|"
     r"\baccident\b|\bscooter\b|\bauto\b|rickshaw|\btruck\b|\bbus\b",
     "road traffic accident"),
    (r"\bfootball|\bcricket|\bsports?\b|\bkick(?:ed)?\b|\btackle|\bplaying|\bkabaddi|\brunning", "sports injury"),
    (r"\btwist\w*|\brolled (?:his|her|their|the) ankle|\bsprain\w*", "twisting injury"),
    (r"\bhit by|\bstruck|\bblow\b|\bassault\w*|\bpunch\w*|\bbeaten|\bfell on (?:him|her)|\bheavy object",
     "direct blow"),
    (r"\bcrush\w*|\btrapped|\bpinned", "crush injury"),
    (r"\bmachine|\bblade|\bcut by|\bsickle|\baxe\b", "cutting or machinery injury"),
]

AGE_RE = re.compile(
    r"\b(\d{1,3})\s*-?\s*(?:years?|yrs?|y/?o|yo)\b|\bage[ds]?[:\s]+(\d{1,3})\b",
    re.IGNORECASE,
)
MALE_RE = re.compile(r"\b(man|male|boy|gentleman|he|him|his|mr)\b", re.IGNORECASE)
FEMALE_RE = re.compile(r"\b(woman|female|girl|lady|she|her|mrs|ms)\b", re.IGNORECASE)
PAIN_RES = [
    re.compile(r"\b(\d{1,2})\s*/\s*10\b"),
    re.compile(r"\b(\d{1,2})\s+out of\s+10\b", re.IGNORECASE),
    re.compile(r"\bpain(?:\s+score)?\s*(?:is|of|at|=|:)?\s*(\d{1,2})\b(?!\s*(?:hours?|days?|mins?|years?))",
               re.IGNORECASE),
]
SIDE_RE = re.compile(r"\b(left|right|both|bilateral)\b", re.IGNORECASE)
DURATION_RE = re.compile(
    r"(?:since\s+|for\s+)?((?:\d+|one|two|three|four|five|six|seven|several|a few|an?|half an?)\s+"
    r"(?:minutes?|mins?|hours?|hrs?|days?|weeks?|months?)(?:\s+ago)?)\b"
    r"|\b(yesterday|this morning|last night|today|just now)\b",
    re.IGNORECASE,
)

# Symptom lexicon: pattern -> canonical phrase. Negated mentions are dropped.
SYMPTOM_PATTERNS = [
    (r"\bswell\w*|\bswollen", "swelling"),
    (r"\bbruis\w*", "bruising"),
    (r"\bdeform\w*|\bout of shape|\bbent the wrong way|\bodd angle|\bmisshapen|\blooks? shorter|"
     r"\bshortened|\bturned out(?:wards)?|\brotated", "deformity"),
    (r"\btender\w*", "tenderness"),
    (r"\bsevere pain|\bimmense pain|\bexcruciating|\bunbearable|\bintense pain|\bscreaming", "severe pain"),
    (r"\bmild pain|\bslight pain|\bminor pain", "mild pain"),
    (r"\b(?:unable|not able|can'?t|cannot|could not|couldn'?t) (?:to )?(?:bear weight|stand|walk|put weight)",
     "unable to bear weight"),
    (r"\blimp\w*", "limping"),
    (r"\b(?:unable|not able|can'?t|cannot|could not) (?:to )?(?:move|lift|bend|straighten|use)",
     "reduced movement"),
    (r"\bwound|\blaceration|\bcut\b|\bgash", "wound"),
    (r"\bbleed\w*|\bblood loss", "bleeding"),
    (r"\bcrepitus|\bgrating|\bcrunch\w*", "crepitus"),
    (r"\bunstable|\binstability|\bgiving way|\bgives way", "instability"),
    (r"\block(?:ed|ing)\b", "joint locking"),
    (r"\bstiff\w*", "stiffness"),
    (r"\bnumb\w*|\bcan'?t feel|\bno feeling|\bloss of sensation", "numbness"),
    (r"\btingl\w*|\bpins and needles", "tingling"),
    (r"\bweak(?:ness)?\b(?! pulse)", "weakness"),
    (r"\bcold (?:limb|hand|foot|leg|arm|toes?|fingers?)|\b(?:foot|hand|leg|arm|limb) (?:is |feels )?cold",
     "cold limb"),
    (r"\bpale\b|\bpallor", "pale skin"),
    (r"\bdizz\w*|\blight[- ]headed", "dizziness"),
    (r"\bvomit\w*|\bnause\w*", "nausea or vomiting"),
    (r"\bhead (?:injury|wound|knock)|\bhit (?:his|her|their) head|\bconcussion", "head injury"),
    (r"\bconfus\w*|\bdrowsy|\bdisoriented", "confusion"),
    (r"\bclick\w*|\bpop(?:ped)?\b|\bsnap(?:ped)?\b", "pop or snap at injury"),
]

# Safety keywords that can raise urgency to High. Whole-word matches, negation checked
# separately. Broad on purpose: over-triage is the safer error. Needs clinical sign-off.
SAFETY_FLOOR_RE = re.compile("|".join([
    r"\bopen (?:fracture|wound)\b",
    r"\bbone (?:is )?(?:visible|sticking out|poking (?:out|through)|exposed)\b",
    r"\bnumb(?:ness)?\b", r"\btingl\w*", r"\bpins and needles\b",
    r"\bcan'?t feel (?:his|her|their|the) (?:hand|foot|fingers?|toes?|leg|arm)\b",
    r"\bweak pulse\b|\bno pulse\b|\babsent pulse\b|\bpulseless\b|\bpulse (?:is )?(?:weak|absent|not felt)\b",
    r"\bunable to (?:bear weight|walk|move|stand)\b|\bcannot (?:bear weight|walk|stand|move)\b"
    r"|\bcan'?t (?:bear weight|walk|stand)\b|\bnot able to (?:bear weight|walk|stand)\b"
    r"|\b(?:could not|couldn'?t) (?:bear weight|walk|stand)\b",
    r"\bblue\b|\bgr[ae]y\b|\bcold (?:limb|hand|foot|leg|arm|toes?|fingers?)\b"
    r"|\b(?:foot|hand|leg|arm|limb) (?:is |feels |looks )?(?:cold|blue|pale|white)\b",
    r"\bshock\b|\bfaint\w*|\bpassed out\b|\bunconscious\b|\bdizzy\b|\bconfused\b|\bunresponsive\b",
    r"\bspurting\b|\bsquirting\b|\bbleeding (?:heavily|badly|a lot|won'?t stop|profusely)\b"
    r"|\bsevere bleeding\b|\bheavy bleeding\b|\buncontrolled bleeding\b",
    # A pelvic *site* is not a red flag on its own; suspected fracture or instability is.
    r"\bpelvic (?:fracture|instability|ring)\b|\bunstable pelvis\b|\bpelvis (?:is )?unstable\b",
    r"\bdislocat\w*", r"\btourniquet\b|\bamputat\w*",
    r"\btense (?:calf|thigh|forearm|leg|arm|limb|swelling|muscles?)\b|\bcompartment syndrome\b"
    r"|\bpain out of proportion\b",
    r"\bloss of consciousness\b|\blost consciousness\b|\bknocked out\b|\bblacked out\b",
    r"\bparaly\w*|\bloss of bladder\b|\bcan'?t move (?:his|her|their) legs\b",
]), re.IGNORECASE)

# Which red-flag label a safety keyword or symptom suggests (used to pre-fill the form).
_FLAG_HINTS = [
    (r"open|bone|wound", "open fracture or wound near a fracture"),
    (r"numb|tingl|pins|feel|weak(?:ness)?$|paraly|bladder", "numbness, tingling or weakness"),
    (r"blue|gr[ae]y|cold|pale|white", "cold, pale, blue or grey limb"),
    (r"pulse", "weak or absent pulse"),
    (r"bleed|spurt|squirt|tourniquet|amputat", "heavy bleeding"),
    (r"shock|faint|passed|unconscious|consciousness|knocked|blacked|dizzy|confus|unresponsive",
     "shock, fainting or confusion"),
    (r"pelvi", "pelvic injury"),
    (r"dislocat", "dislocated joint"),
    (r"tense|compartment|proportion", "suspected compartment syndrome"),
    (r"unable|cannot|can'?t|not able|could|bear weight", "unable to bear weight or move the limb"),
    (r"deform", "deformity"),
]

QUESTION_START = re.compile(
    r"^\s*(what|how|why|when|where|which|who|should|can|could|is|are|do|does|did|will|would|"
    r"shall|may|explain|tell me|any|give me)\b",
    re.IGNORECASE,
)
NEW_PATIENT_RE = re.compile(
    r"\b(new|next|another|second|other) (patient|case|person)\b|\bpatient (?:came|comes|walked|was brought)"
    r"|\b(came|come|walked|brought) in\b|\bhas arrived\b|\bjust arrived\b",
    re.IGNORECASE,
)
UPDATE_RE = re.compile(
    r"\b(now|update|also|again|started|starting|became|become|getting|worse|worsening|developed|"
    r"re-?check(?:ed)?|on re-?examination|after splint\w*|still)\b",
    re.IGNORECASE,
)


# ---------- helpers ----------

def _ordered_labels(text, patterns):
    """Labels in the order they first appear in the text, without duplicates."""
    hits = []
    for pattern, label in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            hits.append((m.start(), label))
    seen, out = set(), []
    for _, label in sorted(hits):
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def _negated(text, pos):
    """True if a negation cue appears shortly before pos, in the same clause."""
    clause = CLAUSE_BREAK.split(text[:pos])[-1]
    words = re.findall(r"[a-z']+", clause.lower())[-4:]
    return any(w in NEGATION_CUES for w in words)


def safety_findings(note: str) -> list:
    """Safety keywords that are not negated, e.g. 'no numbness' returns []."""
    found = set()
    for m in SAFETY_FLOOR_RE.finditer(note or ""):
        if not _negated(note, m.start()):
            found.add(m.group(0).lower())
    return sorted(found)


def extract_symptoms(note: str) -> list:
    """Canonical symptom phrases found in the note, negated mentions removed, in text order."""
    text = note or ""
    hits = []
    for pattern, label in SYMPTOM_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            if not _negated(text, m.start()):
                hits.append((m.start(), label))
                break
    seen, out = set(), []
    for _, label in sorted(hits):
        if label not in seen:
            seen.add(label)
            out.append(label)
    if "severe pain" in out and "mild pain" in out:
        out.remove("mild pain")
    return out


def negated_findings(note: str) -> list:
    """Findings the note explicitly rules out, e.g. 'no numbness' -> ['numbness'].
    Useful context for the model: a stated normal finding is information."""
    text = note or ""
    out = []
    for pattern, label in SYMPTOM_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            if _negated(text, m.start()) and label not in out:
                out.append(label)
                break
    return out


def suggest_red_flags(note: str) -> list:
    """Red-flag checklist labels suggested by the note, for pre-filling the form."""
    terms = safety_findings(note) + [s for s in extract_symptoms(note) if s in ("deformity", "cold limb",
                                                                                "pale skin", "numbness",
                                                                                "tingling")]
    flags = []
    for term in terms:
        for pattern, label in _FLAG_HINTS:
            if re.search(pattern, term) and label not in flags:
                flags.append(label)
                break
    return [f for f in RED_FLAG_LABELS if f in flags]


def _first_pain(text: str):
    for rx in PAIN_RES:
        m = rx.search(text)
        if m:
            value = int(m.group(1))
            if 0 <= value <= 10:
                return value
    return None


def extract_entities(note: str) -> dict:
    text = note or ""

    age = None
    m = AGE_RE.search(text)
    if m:
        value = int(m.group(1) or m.group(2))
        if 0 <= value <= 100:
            age = value

    # Strong words (man/woman) beat pronouns; pronouns only decide when nothing else does.
    strong_m = re.search(r"\b(man|male|boy|gentleman|mr)\b", text, re.IGNORECASE)
    strong_f = re.search(r"\b(woman|female|girl|lady|mrs|ms)\b", text, re.IGNORECASE)
    if strong_m and not strong_f:
        sex = "Male"
    elif strong_f and not strong_m:
        sex = "Female"
    else:
        males, females = bool(MALE_RE.search(text)), bool(FEMALE_RE.search(text))
        sex = "Male" if males and not females else "Female" if females and not males else ""

    dm = DURATION_RE.search(text)
    duration = (dm.group(1) or dm.group(2)) if dm else ""
    sm = SIDE_RE.search(text)
    side = sm.group(1).lower() if sm else ""
    if side == "bilateral":
        side = "both"
    sites = _ordered_labels(text, SITE_PATTERNS)
    mechanisms = _ordered_labels(text, MECHANISM_PATTERNS)

    return {
        "age": age,
        "sex": sex,
        "pain_score": _first_pain(text),
        "duration": duration,
        "side": side,
        "injury_site": sites[0] if sites else "",
        "sites": sites,
        "mechanism": mechanisms[0] if mechanisms else "",
        "mechanisms": mechanisms,
        "symptoms": extract_symptoms(text),
        "negated": negated_findings(text),
    }


# ---------- chat intent cues ----------

def looks_like_question(text: str) -> bool:
    t = (text or "").strip()
    return t.endswith("?") or bool(QUESTION_START.match(t))


def mentions_new_patient(text: str) -> bool:
    return bool(NEW_PATIENT_RE.search(text or ""))


def looks_like_update(text: str) -> bool:
    """Clinical news about the current patient: an update cue or a new finding."""
    t = text or ""
    return bool(UPDATE_RE.search(t)) or bool(safety_findings(t)) or bool(extract_symptoms(t))


def looks_clinical(text: str) -> bool:
    """Does the text describe an injury at all? Used to spot greetings and off-topic messages."""
    e = extract_entities(text)
    return bool(e["sites"] or e["mechanisms"] or e["symptoms"] or safety_findings(text)
                or re.search(r"\b(injur\w*|fractur\w*|broke\w*|pain\w*|hurt\w*|sprain\w*|patient)\b",
                             text or "", re.IGNORECASE))
