"""
OrthoTriage-RAG triage pipeline (NLP + hybrid RAG + SLM).

triage_note() never raises. Every failure path returns a result that fails safe for
clinician review and records the reason.

Pipeline
  1. Validate and clamp the structured form (age, pain, sex, site, side, flags).
  2. Build one case description from the form and the free text.
  3. Rule-based NLP (utils/nlp.py): numbers, site, mechanism, symptoms, negations, safety keywords.
  4. Optional SLM extraction (Ollama), only when no form is given (CLI / batch use).
     With a form, the rule-based NLP already has everything, which saves one model call.
  5. Hybrid retrieval over the PDFs in knowledge/sources: BM25 + dense (NumPy cosine), fused
     with reciprocal rank fusion, with site-aware query expansion and re-ranking.
     Falls back to BM25 only if the embedding model is unavailable.
  6. SLM triage. Each justification cites a passage ID and a sentence number. The evidence
     text is taken from that sentence by code, so the model cannot invent a quote.
  7. Verification per point: unsupported points are dropped, supported ones are kept.
  8. Decision (rules can only raise urgency):
       - warning signs or safety keywords  -> High
       - pain 5/10 or more, or a fall      -> at least Medium
       - no verified guideline evidence    -> at least Medium (Low needs evidence)
       - no usable model answer            -> High (fail safe)

The index is cached in data/index_cache.pkl and rebuilt only when the sources change.
"""

import hashlib
import json
import logging
import os
import pickle
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import ollama
except Exception:  # pragma: no cover - the app still starts and reports the problem
    ollama = None

from pypdf import PdfReader

from utils.bm25 import BM25
from utils.nlp import (RED_FLAG_LABELS, SAFETY_FLOOR_RE, SITES, extract_entities,  # noqa: F401
                       safety_findings)

log = logging.getLogger("orthotriage")

# ---------- configuration ----------

ROOT = Path(__file__).resolve().parent.parent
KB_FILE = ROOT / "knowledge" / "ortho_guideline.txt"   # optional extra passages
SOURCES_DIR = ROOT / "knowledge" / "sources"           # PDFs read directly
CACHE_FILE = ROOT / "data" / "index_cache.pkl"

SLM = os.environ.get("ORTHO_SLM", "llama3.2:3b")
EMBED_MODEL = os.environ.get("ORTHO_EMBED", "all-MiniLM-L6-v2")
OLLAMA_TIMEOUT_S = 120
KEEP_ALIVE = "30m"
NUM_CTX = 4096
TOP_K = 4
RRF_K = 60
SITE_BOOST = 0.006          # added to the fused score when a passage mentions the injured site
MAX_DISTANCE = 0.65         # dense cosine distance; the best hit must be under this
MAX_WORDS = 80              # passage size for PDF text
MIN_WORDS = 15              # drop headers, page numbers and fragments
MIN_SENTENCE_WORDS = 4      # shorter fragments cannot be cited
MAX_SENTENCES = 40          # sentences shown per passage
MIN_SHARED_STEMS = 2        # claim and evidence must share at least this many content stems
MIN_SHARED_FRACTION = 0.3   # ...and these must be at least this share of the claim's stems
MAX_NOTE_CHARS = 3000
MILD_PAIN_MAX = 5           # pain at or below this, with no red flag, cannot be High
SEVERITY_PENALTY = 0.008    # subtracted from major-trauma passages for mild/moderate cases
MAX_MISSING = 3             # follow-up questions the triage engine may ask
MAX_SYMPTOMS = 8
MAX_JUSTIFICATION = 3

URGENCY_RANK = {"Low": 0, "Medium": 1, "High": 2}
LEVELS = ["High", "Medium", "Low"]
SEXES = ("Male", "Female", "Other")
SIDES = ("left", "right", "both")

SOURCE_LABELS = {
    "slm": "AI assessment backed by guideline evidence",
    "slm_unverified": "AI assessment (evidence not confirmed, so kept at Medium or above)",
    "nlp_minimum_raised_slm": "Pain or fall rule raised the AI's urgency",
    "safety_floor_overrode_slm": "Warning sign rule raised the AI's urgency",
    "safety_floor_no_slm": "Warning sign rule (AI unavailable)",
    "fallback": "Fail-safe High (no usable AI answer)",
    "capped_no_red_flags": "AI suggested High, but no red flag was reported and pain is 5/10 or less, "
                           "so Medium; unconfirmed risks moved to Missing information",
}

# Words added to the keyword query so short notes still reach the right guideline sections.
SITE_EXPANSION = {
    "Shoulder": "shoulder dislocation clavicle fracture proximal humerus sling",
    "Elbow": "elbow supracondylar fracture dislocation olecranon radial head",
    "Wrist / Hand": "wrist distal radius fracture scaphoid hand forearm",
    "Hip": "hip fracture fracture neck of femur trochanteric elderly fall",
    "Thigh / Femur": "femur femoral shaft fracture thigh traction splint",
    "Knee": "knee ligament patella tibial plateau effusion",
    "Lower leg": "tibia fibula tibial fracture lower leg compartment",
    "Ankle / Foot": "ankle fracture sprain Ottawa foot weight bearing",
    "Spine / Back": "spine spinal injury cervical immobilisation thoracolumbar",
    "Pelvis": "pelvic fracture pelvic binder pelvic ring haemorrhage",
}
# For mild or moderate cases without red flags, steer retrieval to assessment and
# conservative-management guidance instead of major-trauma protocols.
SITE_EXPANSION_MILD = {
    "Shoulder": "shoulder sprain soft tissue examination sling conservative X-ray",
    "Elbow": "elbow examination sling conservative X-ray",
    "Wrist / Hand": "wrist sprain scaphoid tenderness examination splint conservative X-ray",
    "Hip": "hip pain examination weight bearing X-ray",
    "Thigh / Femur": "thigh contusion examination weight bearing",
    "Knee": "knee sprain ligament examination Ottawa knee rules conservative",
    "Lower leg": "lower leg contusion examination weight bearing",
    "Ankle / Foot": "ankle sprain Ottawa ankle rules weight bearing conservative",
    "Spine / Back": "back pain conservative treatment assessment low risk examination analgesia",
    "Pelvis": "pelvis hip pain examination weight bearing conservative",
}
ASSESSMENT_TERMS = "assessment examination conservative management analgesia advice"
MAJOR_TRAUMA_TERMS = ("haemorrhage", "hemorrhage", "resuscitation", "life-threatening", "life threatening",
                      "massive transfusion", "pelvic binder", "major trauma", "polytrauma", "damage control",
                      "tourniquet", "in-line spinal immobilisation", "full in-line", "trauma team",
                      "hypovolaemic", "airway", "catastrophic")

SITE_TERMS = {
    "Shoulder": ("shoulder", "clavic", "humer"),
    "Elbow": ("elbow", "supracondylar", "olecranon", "radial head"),
    "Wrist / Hand": ("wrist", "radius", "scaphoid", "hand", "forearm", "colles"),
    "Hip": ("hip", "neck of femur", "femoral neck", "trochanter"),
    "Thigh / Femur": ("femur", "femoral", "thigh"),
    "Knee": ("knee", "patell", "tibial plateau", "ligament"),
    "Lower leg": ("tibia", "fibula", "lower leg", "lower limb", "leg"),
    "Ankle / Foot": ("ankle", "foot", "malleol", "calcane", "ottawa"),
    "Spine / Back": ("spine", "spinal", "cervical", "vertebr", "thoracolumbar"),
    "Pelvis": ("pelvi", "acetabul", "sacr"),
}
FLAG_EXPANSION = {
    "open fracture or wound near a fracture": "open fracture wound antibiotics debridement",
    "numbness, tingling or weakness": "nerve injury neurological deficit sensation",
    "cold, pale, blue or grey limb": "vascular injury ischaemia limb perfusion",
    "weak or absent pulse": "absent pulse vascular injury arterial",
    "heavy bleeding": "haemorrhage bleeding control tourniquet",
    "shock, fainting or confusion": "shock haemorrhage resuscitation",
    "pelvic injury": "pelvic fracture binder",
    "dislocated joint": "dislocation reduction",
    "suspected compartment syndrome": "compartment syndrome fasciotomy pressure",
    "unable to bear weight or move the limb": "unable to bear weight fracture",
    "deformity": "deformity displaced fracture splint",
}

STOPWORDS = {
    "that", "this", "with", "from", "have", "been", "were", "they", "their", "there",
    "should", "would", "could", "about", "when", "which", "into", "also", "only",
    "each", "such", "than", "then", "will", "must", "does", "patient", "case", "give",
    "plan", "check", "after", "before", "under", "over", "show", "unlikely", "likely",
    "serious", "given", "mechanism", "symptoms", "present", "possible", "needs", "need",
    "suggest", "suggests", "indicate", "indicates", "because", "urgency", "level", "high",
    "medium", "while", "being", "these", "those", "other", "where", "what",
}

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "injury_site": {"type": "string"},
        "mechanism": {"type": "string"},
        "symptoms": {"type": "array", "items": {"type": "string"}},
        "red_flags": {"type": "array", "items": {"type": "string", "enum": RED_FLAG_LABELS}},
    },
    "required": ["injury_site", "mechanism", "symptoms", "red_flags"],
}

EXTRACT_PROMPT = (
    "You extract orthopaedic facts from a case description written by a volunteer. "
    "Copy only what the text states. Negated findings (for example 'no numbness') "
    "must NOT appear in red_flags. For red_flags, choose only from the allowed labels, "
    "or return an empty list if none apply. Symptoms are short phrases copied from the text. "
    "Use an empty string when the injury site or mechanism is not stated."
)

# Urgency definitions are a DRAFT for an academic prototype.
TRIAGE_PROMPT = (
    "You are the triage engine of OrthoTriage, a decision-support tool for orthopaedic injuries "
    "at remote health camps. Decide an urgency level from the case facts, justify it with "
    "sentences from the numbered guideline passages, and list what still needs checking.\n\n"
    "STRICT GROUNDING:\n"
    "- Use only findings the case explicitly states: symptoms, the pain score (0-10) and ticked "
    "warning signs. Findings stated as absent ('no numbness') are normal.\n"
    "- Never assume an injury that is not stated. Lower back pain is not a pelvic or spinal "
    "fracture; a fall is a mechanism, not a finding. A serious injury that is only possible "
    "goes into missing_information as a question to check, not into the urgency.\n"
    "- Guideline passages about major trauma describe what to do IF those findings are present. "
    "Do not treat them as evidence that this patient has them.\n\n"
    "URGENCY:\n"
    "- High: an explicitly reported red flag: open fracture or bone visible, numbness, tingling or "
    "weakness, cold, pale or blue limb, weak or absent pulse, heavy bleeding, shock or loss of "
    "consciousness, unable to bear weight or move the limb, obvious deformity, dislocation, "
    "suspected compartment syndrome; or severe pain (7/10 or more) with deformity.\n"
    "- Medium: pain 5/10 or more, a fall or other injury mechanism, swelling or tenderness that needs "
    "an examination or X-ray within hours, and no red flag.\n"
    "- Low: minor sprain, strain or bruise, pain 4/10 or less, the patient uses the limb normally, "
    "no red flag.\n"
    "If pain is 5/10 or less and no red flag is reported, the answer is Low or Medium, never High.\n\n"
    "OUTPUT: JSON with urgency, justification (1 to 3 points: a short claim linking a case finding "
    "to the guideline, the chunk_id, and the number n of the [S n] sentence that supports it; reuse "
    "key words from that sentence), missing_information (0 to 3 short questions about red flags "
    "the case does not mention), and insufficient_guidance (true only if no passage is about this "
    "kind of injury).\n\n"
    "EXAMPLE 1\n"
    "Case: 45 year old man fell down a flight of stairs, lower back pain 4/10, walking, no numbness.\n"
    "Passage [chunk_A] [S1] Back pain not responding to conservative treatment for more than "
    "6 weeks needs further evaluation.\n"
    '{"urgency": "Medium", "justification": [{"claim": "back pain after a fall is managed with '
    'conservative treatment first", "chunk_id": "chunk_A", "sentence": 1}], "missing_information": '
    '["Is there tenderness over the middle of the spine?", "Any numbness or weakness in the legs?", '
    '"Any change in bladder or bowel control?"], "insufficient_guidance": false}\n\n'
    "EXAMPLE 2\n"
    "Case: 40 year old man fell from a ladder, lower leg deformity, foot cold and grey, weak pulse "
    "at the ankle, pain 9/10.\n"
    "Passage [chunk_B] [S2] A cold or pale foot with a weak pulse after a leg fracture is an "
    "emergency needing immediate referral.\n"
    '{"urgency": "High", "justification": [{"claim": "cold pale foot with weak pulse after a leg '
    'fracture is an emergency", "chunk_id": "chunk_B", "sentence": 2}], "missing_information": '
    '["Is there an open wound over the fracture?"], "insufficient_guidance": false}\n\n'
    "The examples show the format only. Cite only the passages and chunk_ids given for the real case."
)


@dataclass
class TriageResult:
    urgency: str            # final level after the rules
    source: str             # key in SOURCE_LABELS
    extracted: dict
    justification: list     # each item: claim, chunk_id, label, evidence (the cited sentence)
    abstained: bool         # True when the model gave no usable answer
    reason: str
    needs_review: bool
    retrieved: list = field(default_factory=list)   # id, label, distance (stored in the DB)
    timings_ms: dict = field(default_factory=dict)
    floor_terms: list = field(default_factory=list)   # warning signs or keywords found
    model_urgency: str = ""                           # what the model said before the rules
    passages: list = field(default_factory=list)      # id, label, text (for the chat answer)
    query: str = ""
    case_text: str = ""
    missing_info: list = field(default_factory=list)  # questions about unconfirmed risks
    severity: str = ""


# ---------- Ollama client ----------

_client = None


def get_client():
    global _client
    if _client is None:
        if ollama is None:
            raise RuntimeError("the ollama Python package is not installed")
        _client = ollama.Client(timeout=OLLAMA_TIMEOUT_S)
    return _client


def _content(resp) -> str:
    """Message text from an Ollama response or stream chunk (object or dict style)."""
    msg = getattr(resp, "message", None)
    if msg is None and isinstance(resp, dict):
        msg = resp.get("message")
    if msg is None:
        return ""
    text = getattr(msg, "content", None)
    if text is None and isinstance(msg, dict):
        text = msg.get("content")
    return text or ""


def llm_chat(messages, *, schema=None, temperature=0.0, num_predict=400, stream=False):
    """One call to the local SLM. Returns the text, or a generator of text pieces if stream."""
    kwargs = dict(
        model=SLM,
        messages=messages,
        options={"temperature": temperature, "num_predict": num_predict, "num_ctx": NUM_CTX},
        keep_alive=KEEP_ALIVE,
    )
    if schema is not None:
        kwargs["format"] = schema
    if not stream:
        return _content(get_client().chat(**kwargs))

    def gen():   # the connection is opened on first iteration, so errors surface there
        for chunk in get_client().chat(stream=True, **kwargs):
            piece = _content(chunk)
            if piece:
                yield piece
    return gen()


# ---------- embeddings (optional; falls back to BM25) ----------

_embedder = None
_embedder_error = ""
_embed_lock = threading.Lock()


def _get_embedder():
    global _embedder, _embedder_error
    with _embed_lock:
        if _embedder is None and not _embedder_error:
            try:
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                from sentence_transformers import SentenceTransformer
                try:   # use the local copy if it was downloaded before (no network check)
                    _embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
                except Exception:
                    _embedder = SentenceTransformer(EMBED_MODEL)
            except Exception as e:
                _embedder_error = f"embedding model unavailable ({type(e).__name__}); keyword search only"
                log.warning(_embedder_error)
    return _embedder


def _embed(texts):
    """Normalised embeddings as a float32 array, or None if no embedding model is available."""
    model = _get_embedder()
    if model is None:
        return None
    return np.asarray(model.encode(list(texts), normalize_embeddings=True, batch_size=64),
                      dtype=np.float32)


# ---------- knowledge base ----------

def _chunk_text(text: str, label: str) -> list:
    """Split page text into passages of up to MAX_WORDS words, each with a source label."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        sw = sentence.split()
        for i in range(0, len(sw), MAX_WORDS):
            pieces.append(sw[i:i + MAX_WORDS])

    passages, cur = [], []
    for piece in pieces:
        if cur and len(cur) + len(piece) > MAX_WORDS:
            passages.append(cur)
            cur = []
        cur = cur + piece
    if cur:
        passages.append(cur)

    return [f"[Source: {label}] {' '.join(p)}" for p in passages if len(p) >= MIN_WORDS]


def _is_index_page(text: str) -> bool:
    """Skip book indexes and contents pages: they are word lists with many page numbers."""
    words = text.split()
    if len(words) < 20:
        return False
    numbers = sum(1 for w in words if re.fullmatch(r"\d+([–-]\d+)?", w.strip(",.;:")))
    head = " ".join(words[:6]).lower()
    return "index" in head or "contents" in head or numbers / len(words) > 0.15


def _is_reference_page(text: str) -> bool:
    """Skip bibliography pages: many 'et al' and years, little clinical guidance."""
    etal = len(re.findall(r"\bet al\b", text, re.IGNORECASE))
    years = len(re.findall(r"\b(?:19|20)\d\d\b", text))
    words = max(1, len(text.split()))
    return etal >= 4 or (years >= 8 and years / words > 0.03)


def _is_reference_chunk(text: str) -> bool:
    """A passage that is mostly citations (journal names, 'et al', year:volume)."""
    cites = len(re.findall(r"\b(?:19|20)\d\d\s*[;:]\s*\d", text)) + len(re.findall(r"\bet al\b", text))
    return cites >= 2 or bool(re.search(r"\bJ (?:Bone|Orthop|Trauma|Pediatr|Am Acad)\b", text))


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "", " ".join(line.split()).lower()).strip()


def _repeated_lines(page_texts: list) -> set:
    """Running headers and footers: lines that appear on many pages of the same PDF."""
    counts = Counter()
    for text in page_texts:
        counts.update({_norm_line(l) for l in text.splitlines() if _norm_line(l)})
    threshold = max(3, int(0.3 * len(page_texts)))
    return {line for line, n in counts.items() if n >= threshold and len(line) < 120}


def _pdf_passages(warnings: list) -> list:
    """Read every PDF in knowledge/sources. Unreadable files or pages are skipped and reported."""
    out = []
    if not SOURCES_DIR.exists():
        warnings.append("knowledge/sources folder is missing")
        return out
    for pdf in sorted(SOURCES_DIR.glob("*.pdf")):
        try:
            reader = PdfReader(str(pdf))
        except Exception as e:
            warnings.append(f"could not open {pdf.name} ({type(e).__name__})")
            continue
        name = pdf.stem.replace("_", " ")
        pages = []
        for n, page in enumerate(reader.pages, 1):
            try:
                pages.append((n, page.extract_text() or ""))
            except Exception:
                warnings.append(f"could not read {pdf.name} page {n}")
        repeated = _repeated_lines([t for _, t in pages])
        for n, text in pages:
            if _is_index_page(text) or _is_reference_page(text):
                continue
            kept = [l for l in text.splitlines() if _norm_line(l) not in repeated]
            out += [c for c in _chunk_text("\n".join(kept), f"{name}, page {n}")
                    if not _is_reference_chunk(c)]
    return out


def _draft_passages() -> list:
    """Extra passages from knowledge/ortho_guideline.txt, if the file exists and is readable."""
    if not KB_FILE.exists():
        return []
    try:
        text = KB_FILE.read_text(encoding="utf-8")
    except Exception:
        return []
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _tokens(text: str) -> list:
    return re.findall(r"[a-z]+", (text or "").lower())


def _label_of(passage: str) -> str:
    m = re.search(r"\[Source:\s*(.*?)\]", passage)
    return m.group(1) if m else "guideline passage"


def _strip_label(passage: str) -> str:
    return re.sub(r"^\[Source:[^\]]*\]\s*", "", passage)


def _sentences(passage: str) -> list:
    """Split a passage into numbered sentences. Sentence n is shown to the model as [S n]."""
    body = _strip_label(passage)
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\s+(?=•)|\s+(?=\d+\.\d+(?:\.\d+)?\s)", body)]
    # Questions (e.g. research recommendations) are not guidance, so they cannot be cited.
    return [s for s in parts
            if len(s.split()) >= MIN_SENTENCE_WORDS and not s.rstrip().endswith("?")][:MAX_SENTENCES]


def pretty_label(label: str) -> str:
    """'orthoguidelines1, page 12' -> 'MoHFW STG Orthopaedics, p. 12' for display."""
    names = {
        "orthoguidelines1": "MoHFW STG – Orthopaedics",
        "orthoguidelines2": "MoHFW STG – Major Trauma",
        "orthoguidelines3": "BOA/BAPRAS – Open Fractures of the Lower Limb",
        "nice ng38 fractures": "NICE NG38 – Non-complex Fractures",
    }
    m = re.match(r"(.*?),\s*page\s*(\d+)", label or "")
    if not m:
        return label or "guideline passage"
    return f"{names.get(m.group(1).strip(), m.group(1).strip())}, p. {m.group(2)}"


def _fingerprint() -> str:
    """Changes when a PDF, the extra text file, or the chunking settings change."""
    parts = [f"model={EMBED_MODEL}", f"chunk={MAX_WORDS},{MIN_WORDS}", "filters=v4"]
    if SOURCES_DIR.exists():
        for pdf in sorted(SOURCES_DIR.glob("*.pdf")):
            s = pdf.stat()
            parts.append(f"{pdf.name}:{s.st_size}:{int(s.st_mtime)}")
    if KB_FILE.exists():
        s = KB_FILE.stat()
        parts.append(f"{KB_FILE.name}:{s.st_size}:{int(s.st_mtime)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


@dataclass
class _Index:
    fp: str
    ids: list
    texts: dict
    labels: dict
    emb: object          # normalised float32 matrix, or None (keyword search only)
    bm25: object
    warnings: list


_INDEX_FIELDS = ("fp", "ids", "texts", "labels", "emb", "bm25", "warnings")
_INDEX = None
_INDEX_ERROR = "index not built yet"
_index_lock = threading.RLock()


def _save_cache(idx: _Index):
    """Write the cache atomically. A failed write does not stop triage."""
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_FILE.with_name(CACHE_FILE.name + ".tmp")
        tmp.write_bytes(pickle.dumps({k: getattr(idx, k) for k in _INDEX_FIELDS}))
        tmp.replace(CACHE_FILE)
    except Exception as e:
        log.warning("could not write index cache (%s)", type(e).__name__)


def build_index() -> int:
    """Read the sources, build dense and keyword indexes, and cache them. Raises if no passages."""
    global _INDEX
    warnings = []
    chunks = _pdf_passages(warnings) + _draft_passages()
    if not chunks:
        raise RuntimeError("no passages found; check knowledge/sources has PDFs with selectable text")

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    texts = dict(zip(ids, chunks))
    labels = {cid: _label_of(c) for cid, c in zip(ids, chunks)}

    emb = None
    try:
        emb = _embed([_strip_label(c) for c in chunks])
    except Exception as e:
        warnings.append(f"dense index skipped ({type(e).__name__}); keyword search only")
    if emb is None and _embedder_error:
        warnings.append(_embedder_error)

    bm25 = BM25([_tokens(_strip_label(c)) for c in chunks])
    idx = _Index(_fingerprint(), ids, texts, labels, emb, bm25, warnings)
    _INDEX = idx
    _save_cache(idx)
    return len(ids)


def _embeddings_installed() -> bool:
    """True if sentence-transformers can be imported (a keyword-only cache is then rebuilt)."""
    if _embedder_error:
        return False
    import importlib.util
    return importlib.util.find_spec("sentence_transformers") is not None


def ensure_index() -> bool:
    """Load the cached index if the sources have not changed, otherwise rebuild it.
    Returns True when an index is ready. Never raises. Safe to call from several threads."""
    global _INDEX, _INDEX_ERROR
    with _index_lock:
        try:
            fp = _fingerprint()
            if _INDEX is not None and _INDEX.fp == fp:
                return True
            if CACHE_FILE.exists():
                try:
                    payload = pickle.loads(CACHE_FILE.read_bytes())
                    if isinstance(payload, dict) and set(payload) == set(_INDEX_FIELDS) \
                            and payload["fp"] == fp and payload["ids"] \
                            and isinstance(payload["bm25"], BM25) \
                            and not (payload["emb"] is None and _embeddings_installed()):
                        _INDEX = _Index(**payload)
                        _INDEX_ERROR = ""
                        return True
                except Exception:
                    pass  # damaged or old cache: rebuild below
            build_index()
            _INDEX_ERROR = ""
            return True
        except Exception as e:
            _INDEX = None
            _INDEX_ERROR = f"guideline index unavailable ({type(e).__name__}: {e})"
            log.error(_INDEX_ERROR)
            return False


def index_info() -> dict:
    """Facts about the index for the dashboard."""
    if _INDEX is None:
        return {"ready": False, "error": _INDEX_ERROR}
    per_source = Counter(pretty_label(l).split(",")[0] for l in _INDEX.labels.values())
    return {
        "ready": True,
        "passages": len(_INDEX.ids),
        "dense": _INDEX.emb is not None,
        "sources": dict(per_source),
        "warnings": list(_INDEX.warnings),
    }


def index_status() -> str:
    """Short human-readable status for the UI or the demo."""
    info = index_info()
    if not info["ready"]:
        return info["error"]
    msg = f"{info['passages']} passages indexed"
    msg += " (hybrid: keywords + embeddings)" if info["dense"] else " (keyword search only)"
    if info["warnings"]:
        msg += "; " + "; ".join(info["warnings"][:3])
    return msg


# ---------- retrieval ----------

def _site_bonus(text: str, site: str) -> float:
    terms = SITE_TERMS.get(site or "", ())
    low = text.lower()
    return SITE_BOOST if any(t in low for t in terms) else 0.0


def _major_trauma(text: str) -> bool:
    low = text.lower()
    return sum(t in low for t in MAJOR_TRAUMA_TERMS) >= 2


def search(query: str, k: int = TOP_K, keyword_query: str = "", site: str = "",
           severity: str = "") -> list:
    """Hybrid retrieval: BM25 keywords and dense embeddings, fused with reciprocal rank fusion,
    then a small bonus for passages about the injured site. For mild or moderate cases,
    major-trauma protocol passages are pushed down so standard assessment guidance wins.
    Requires a loaded index."""
    idx = _INDEX
    if idx is None:
        return []
    n = len(idx.ids)
    bm = np.asarray(idx.bm25.get_scores(_tokens(keyword_query or query)), dtype=float)
    b_order = np.argsort(-bm, kind="stable")
    b_rank = np.empty(n, dtype=int)
    b_rank[b_order] = np.arange(n)

    d_rank, dist = None, None
    if idx.emb is not None:
        try:
            q = _embed([query])
            if q is not None:
                sims = idx.emb @ q[0]
                d_order = np.argsort(-sims, kind="stable")
                d_rank = np.empty(n, dtype=int)
                d_rank[d_order] = np.arange(n)
                dist = 1.0 - sims
        except Exception as e:
            log.warning("dense retrieval failed (%s); using keyword search only", type(e).__name__)
            d_rank, dist = None, None

    fused = 1.0 / (RRF_K + b_rank)
    if d_rank is not None:
        fused = fused + 1.0 / (RRF_K + d_rank)
    # Only re-rank a shortlist; a passage with no keyword or semantic match gets no bonus.
    shortlist = np.argsort(-fused, kind="stable")[: max(40, k * 8)]
    scored = []
    for i in shortlist:
        cid = idx.ids[i]
        if bm[i] <= 0 and (dist is None or dist[i] > MAX_DISTANCE):
            bonus = 0.0
        else:
            bonus = _site_bonus(idx.texts[cid], site)
        if severity in ("mild", "moderate") and _major_trauma(idx.texts[cid]):
            bonus -= SEVERITY_PENALTY
        scored.append((fused[i] + bonus, i))
    scored.sort(key=lambda x: -x[0])

    out, seen_text = [], set()
    for _, i in scored:
        cid = idx.ids[i]
        body = _strip_label(idx.texts[cid])
        key = body[:120]
        if key in seen_text:        # duplicate passages (same text on two pages)
            continue
        seen_text.add(key)
        out.append({
            "id": cid,
            "text": idx.texts[cid],
            "label": idx.labels[cid],
            "sentences": _sentences(idx.texts[cid]),
            "bm25": round(float(bm[i]), 3),
            "distance": round(float(dist[i]), 4) if dist is not None else None,
        })
        if len(out) >= k:
            break
    return out


def _retrieve(query: str) -> list:
    """Backwards-compatible helper used by older scripts."""
    return search(query)


def _relevant(hits: list) -> bool:
    """Gate: the best dense match must be close enough. Without embeddings, require a keyword match."""
    if not hits:
        return False
    dists = [h["distance"] for h in hits if h["distance"] is not None]
    if dists:
        return min(dists) <= MAX_DISTANCE
    return max(h["bm25"] for h in hits) > 0


SEVERE_SYMPTOMS = ("deformity", "unable to bear weight", "severe pain", "numbness", "cold limb", "pale skin",
                   "head injury", "confusion")


def case_severity(ex: dict, floor_terms=()) -> str:
    """'severe' (a red flag or severe pain), 'mild' (pain <= 5/10 or unrecorded, nothing
    worrying), otherwise 'moderate'. Only stated findings count; the mechanism alone does not."""
    if floor_terms or ex.get("red_flags"):
        return "severe"
    pain = ex.get("pain_score")
    symptoms = ex.get("symptoms") or []
    if (pain is not None and pain >= 7) or any(sym in symptoms for sym in SEVERE_SYMPTOMS):
        return "severe"
    if pain is None or pain <= MILD_PAIN_MAX:
        return "mild"
    return "moderate"


def build_queries(ex: dict, severity: str = "") -> tuple:
    """(natural-language query for embeddings, expanded keyword query for BM25).
    The expansion depends on severity, so a 4/10 fall retrieves assessment guidance,
    not catastrophic trauma protocols."""
    severity = severity or case_severity(ex)
    site = ex.get("injury_site") or ""
    parts = []
    if site and site != "Other":
        parts.append(f"{site} injury")
    if ex.get("mechanism"):
        parts.append(f"after {ex['mechanism']}")
    if ex.get("symptoms"):
        parts.append("with " + ", ".join(ex["symptoms"][:MAX_SYMPTOMS]))
    if ex.get("red_flags"):
        parts.append("warning signs: " + ", ".join(ex["red_flags"]))
    pain = ex.get("pain_score")
    if pain is not None:
        parts.append("severe pain" if pain >= 7 else "moderate pain" if pain >= 4 else "mild pain")
    natural = " ".join(parts).strip()

    if severity == "severe":
        extra = [SITE_EXPANSION.get(site, "")]
        extra += [FLAG_EXPANSION.get(f, "") for f in ex.get("red_flags") or []]
    else:
        extra = [SITE_EXPANSION_MILD.get(site, ""), ASSESSMENT_TERMS]
    keyword = " ".join([natural] + [e for e in extra if e]).strip()
    return natural, keyword


# ---------- input cleaning ----------

def _to_int(value, lo, hi):
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, n))


def _clean_text(value, max_chars: int) -> str:
    if value is None:
        return ""
    return str(value).strip()[:max_chars]


def _clean_form(form) -> dict:
    f = form if isinstance(form, dict) else {}
    flags = []
    for x in (f.get("red_flags") or []):
        if isinstance(x, str) and x in RED_FLAG_LABELS and x not in flags:
            flags.append(x)
    sex = f.get("sex") if f.get("sex") in SEXES else ""
    side = str(f.get("side") or "").lower()
    return {
        "present": bool(f),
        "age": _to_int(f.get("age"), 0, 100),
        "sex": sex,
        "site": _clean_text(f.get("injury_site"), 60),
        "side": side if side in SIDES else "",
        "pain": _to_int(f.get("pain_score"), 0, 10),
        "mechanism": _clean_text(f.get("mechanism"), 200),
        "flags": flags,
    }


def _form_text(c: dict) -> str:
    """Turn the validated form into sentences the NLP and safety rules can read."""
    parts = []
    who = f"{c['age']} year old " if c["age"] is not None else ""
    sex = c["sex"].lower() if c["sex"] else "patient"
    parts.append(f"{who}{sex}.")
    if c["site"] and c["site"] != "Other":
        side = f"{c['side']} " if c["side"] in ("left", "right") else "both " if c["side"] == "both" else ""
        parts.append(f"Injury site: {side}{c['site']}.")
    if c["mechanism"]:
        parts.append(f"Mechanism: {c['mechanism']}.")
    if c["pain"] is not None:
        parts.append(f"Pain {c['pain']}/10.")
    if c["flags"]:
        parts.append("Warning signs: " + "; ".join(c["flags"]) + ".")
    return " ".join(parts)


# ---------- SLM calls (every response is parsed and validated) ----------

def _parse_json(raw) -> dict:
    raw = (raw or "").strip()
    try:
        data = json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise ValueError("model did not return JSON")
        data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("model JSON is not an object")
    return data


def _llm_list(value, max_items: int) -> list:
    if not isinstance(value, list):
        return []
    out = []
    for x in value:
        s = str(x).strip()[:120]
        if s and s not in out:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _extract_llm(text: str) -> dict:
    raw = llm_chat(
        [{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": text}],
        schema=EXTRACT_SCHEMA, num_predict=300,
    )
    return _parse_json(raw)


def _triage_schema(hits: list) -> dict:
    """Schema for the model's answer. Each citation is a passage ID plus a sentence number."""
    max_s = max((len(h["sentences"]) for h in hits), default=1) or 1
    return {
        "type": "object",
        "properties": {
            "urgency": {"type": "string", "enum": ["High", "Medium", "Low"]},
            "justification": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "chunk_id": {"type": "string", "enum": [h["id"] for h in hits]},
                        "sentence": {"type": "integer", "minimum": 1, "maximum": max_s},
                    },
                    "required": ["claim", "chunk_id", "sentence"],
                },
            },
            "missing_information": {"type": "array", "items": {"type": "string"}},
            "insufficient_guidance": {"type": "boolean"},
        },
        "required": ["urgency", "justification", "missing_information", "insufficient_guidance"],
    }


def _validate_triage(data: dict) -> dict:
    urgency = data.get("urgency")
    if isinstance(urgency, str):
        urgency = urgency.strip().capitalize()
    if urgency not in URGENCY_RANK:
        raise ValueError("invalid urgency value")
    raw_points = data.get("justification") or []
    if not isinstance(raw_points, list):
        raise ValueError("justification is not a list")

    points, seen = [], set()
    for p in raw_points:
        if not isinstance(p, dict):
            continue
        try:
            sentence = int(p.get("sentence"))
        except (TypeError, ValueError):
            sentence = -1
        chunk_id = str(p.get("chunk_id") or "").strip()
        key = (chunk_id, sentence)
        if key in seen:
            continue                      # drop repeated citations of the same sentence
        seen.add(key)
        points.append({
            "claim": str(p.get("claim") or "").strip(),
            "chunk_id": chunk_id,
            "sentence": sentence,
        })
        if len(points) >= MAX_JUSTIFICATION:
            break

    missing = []
    for q in data.get("missing_information") or []:
        q = " ".join(str(q).split())[:160]
        if len(q.split()) >= 3 and q not in missing:
            missing.append(q if q.endswith("?") else q + "?")
        if len(missing) >= MAX_MISSING:
            break

    return {
        "insufficient_guidance": data.get("insufficient_guidance") is True,
        "urgency": urgency,
        "justification": points,
        "missing_information": missing,
    }


def _case_facts(extracted: dict, case_text: str) -> str:
    facts = {k: v for k, v in extracted.items() if v not in ("", None, [], {})}
    return (f"Case description: {case_text[:1200]}\n"
            f"Extracted facts: {json.dumps(facts, ensure_ascii=False)}")


def _classify(extracted: dict, hits: list, case_text: str = "") -> dict:
    block = []
    for h in hits:
        lines = "\n".join(f"[S{i}] {s}" for i, s in enumerate(h["sentences"], 1))
        block.append(f"[{h['id']}] ({pretty_label(h['label'])})\n{lines}")
    raw = llm_chat(
        [
            {"role": "system", "content": TRIAGE_PROMPT},
            {"role": "user", "content": "Passages:\n" + "\n\n".join(block)
                                        + "\n\n" + _case_facts(extracted, case_text)},
        ],
        schema=_triage_schema(hits), num_predict=550,
    )
    return _validate_triage(_parse_json(raw))


# ---------- verification ----------

def _content_stems(text: str) -> set:
    """Crude stems (first 5 letters) of content words, so 'fractures' matches 'fracture'."""
    return {w[:5] for w in re.findall(r"[a-z]+", (text or "").lower())
            if len(w) > 3 and w not in STOPWORDS}


def _shares_content(claim: str, sentence: str) -> bool:
    """The claim must share at least MIN_SHARED_STEMS content stems with the cited sentence,
    and those must make up at least MIN_SHARED_FRACTION of the claim's content stems."""
    c = _content_stems(claim)
    if not c:
        return False
    shared = c & _content_stems(sentence)
    return len(shared) >= MIN_SHARED_STEMS and len(shared) / len(c) >= MIN_SHARED_FRACTION


def _check_point(p: dict, hits_by_id: dict) -> str:
    """'' if the point cites a real sentence that relates to its claim, else the problem."""
    cid = p["chunk_id"]
    hit = hits_by_id.get(cid)
    if hit is None:
        return f"cites unknown passage {cid}"
    sents = hit["sentences"]
    if not (1 <= p["sentence"] <= len(sents)):
        return f"cites missing sentence {p['sentence']} in {cid}"
    if not p["claim"]:
        return f"empty claim for {cid}"
    if not _shares_content(p["claim"], sents[p["sentence"] - 1]):
        return f"claim not supported by sentence {p['sentence']} of {cid}"
    return ""


def _verify_points(parsed: dict, hits_by_id: dict) -> tuple:
    """(verified points, list of problems). Bad points are dropped, good ones kept."""
    good, problems = [], []
    for p in parsed.get("justification") or []:
        problem = _check_point(p, hits_by_id)
        if problem:
            problems.append(problem)
        else:
            good.append(p)
    return good, problems


def _verify(parsed: dict, hits_by_id: dict) -> str:
    """'' if every citation is valid (kept for scripts and tests that use the strict check)."""
    points = parsed.get("justification") or []
    if not points:
        return "no justification given"
    for p in points:
        problem = _check_point(p, hits_by_id)
        if problem:
            return problem
    return ""


# ---------- decision ----------

def _nlp_minimum(ex: dict) -> str:
    """Draft rule: pain 5/10 or more, or a fall, cannot be rated Low."""
    pain = ex.get("pain_score")
    if pain is not None and pain >= 5:
        return "Medium"
    if "fall" in (ex.get("mechanism") or "").lower():
        return "Medium"
    if any(s in (ex.get("symptoms") or []) for s in ("deformity", "unable to bear weight", "severe pain")):
        return "Medium"
    return "Low"


def _max_level(*levels) -> str:
    return max((l for l in levels if l in URGENCY_RANK), key=URGENCY_RANK.get, default="High")


def _decide(slm_level, floor: bool, minimum: str = "Low", verified: bool = True):
    """Rules can raise urgency, never lower it. Returns (urgency, source)."""
    if slm_level is None:
        return ("High", "safety_floor_no_slm") if floor else ("High", "fallback")
    if floor and URGENCY_RANK[slm_level] < URGENCY_RANK["High"]:
        return "High", "safety_floor_overrode_slm"
    if not verified:
        return _max_level(slm_level, "Medium", minimum), "slm_unverified"
    if URGENCY_RANK[slm_level] < URGENCY_RANK[minimum]:
        return minimum, "nlp_minimum_raised_slm"
    return slm_level, "slm"


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _merge(text: str, llm: dict, c: dict) -> dict:
    """Form values are authoritative. Rule-based NLP fills gaps. The SLM adds free-text detail."""
    ents = extract_entities(text)
    mech_llm = _clean_text(llm.get("mechanism"), 200)
    mechanism = c["mechanism"] or ents["mechanism"] or mech_llm

    if c["site"] and c["site"] != "Other":
        site = c["site"]
    else:
        site = ents["injury_site"] or _clean_text(llm.get("injury_site"), 60)

    if c["present"]:
        red = list(c["flags"])
    elif safety_findings(text):
        red = [f for f in _llm_list(llm.get("red_flags"), 20) if f in RED_FLAG_LABELS]
    else:
        red = []

    symptoms = list(ents["symptoms"])
    for s in _llm_list(llm.get("symptoms"), MAX_SYMPTOMS):
        if s.lower() not in (x.lower() for x in symptoms):
            symptoms.append(s)

    return {
        "age": c["age"] if c["age"] is not None else ents["age"],
        "sex": c["sex"] or ents["sex"],
        "pain_score": c["pain"] if c["pain"] is not None else ents["pain_score"],
        "duration": ents["duration"],
        "side": c["side"] or ents["side"],
        "injury_site": site,
        "mechanism": mechanism,
        "symptoms": symptoms[:MAX_SYMPTOMS],
        "absent_findings": ents["negated"],
        "red_flags": red,
    }


def _fallback(reason: str) -> TriageResult:
    return TriageResult(
        urgency="High", source="fallback", extracted={}, justification=[], abstained=True,
        reason=reason, needs_review=True,
    )


# ---------- pipeline ----------

def _triage(note: str, form, progress=None, use_llm_extract=None) -> TriageResult:
    def step(label):
        if progress:
            try:
                progress(label)
            except Exception:
                pass

    t_all = time.perf_counter()
    timings, notes = {}, []

    note = _clean_text(note, MAX_NOTE_CHARS)
    c = _clean_form(form)
    text = (_form_text(c) + " " + note).strip() if c["present"] else note
    if not text:
        return _fallback("no description given; sent to a clinician")

    step("Reading the description (rule-based NLP)")
    llm = {}
    if use_llm_extract is None:
        use_llm_extract = not c["present"]
    if use_llm_extract:
        t = time.perf_counter()
        try:
            llm = _extract_llm(text)
        except Exception as e:
            notes.append(f"extraction model unavailable ({type(e).__name__})")
        timings["extract_ms"] = _ms(t)

    extracted = _merge(text, llm, c)
    # Safety keywords are read from the volunteer's own words plus the ticked warning signs,
    # never from the form's site line ("Injury site: Pelvis" is not a red flag).
    floor_terms = sorted(set(safety_findings(note)) | set(c["flags"]))
    floor = bool(floor_terms)
    minimum = _nlp_minimum(extracted)
    severity = case_severity(extracted, floor_terms)
    natural_q, keyword_q = build_queries(extracted, severity)
    if not natural_q:
        natural_q = keyword_q = note[:500]

    def finish(slm_level, reason="", hits=(), justification=None, verified=True, missing=(), capped=False,
               model_level=None):
        urgency, source = _decide(slm_level, floor, minimum, verified)
        if capped and urgency == "Medium" and not floor:
            source = "capped_no_red_flags"
        abstained = slm_level is None
        timings["total_ms"] = _ms(t_all)
        return TriageResult(
            urgency=urgency,
            source=source,
            extracted=extracted,
            justification=justification or [],
            abstained=abstained,
            reason="; ".join(x for x in [*notes, reason] if x),
            needs_review=abstained or urgency == "High" or not verified or capped,
            retrieved=[{k: h[k] for k in ("id", "label", "distance")} for h in hits],
            timings_ms=timings,
            floor_terms=floor_terms,
            model_urgency=model_level or slm_level or "",
            passages=[{k: h[k] for k in ("id", "label", "text", "sentences")} for h in hits],
            query=natural_q,
            case_text=text,
            missing_info=list(missing),
            severity=severity,
        )

    step("Searching the guideline library (BM25 + embeddings)")
    if not ensure_index():
        return finish(None, _INDEX_ERROR)

    t = time.perf_counter()
    try:
        hits = search(natural_q, TOP_K, keyword_q, extracted["injury_site"], severity)
    except Exception as e:
        return finish(None, f"retrieval failed ({type(e).__name__})")
    timings["retrieval_ms"] = _ms(t)

    if not _relevant(hits):
        return finish(None, "no guideline passage is close to this case (possibly out of scope)", hits)

    step(f"Assessing urgency with the local model ({SLM})")
    t = time.perf_counter()
    try:
        parsed = _classify(extracted, hits, text)
    except Exception as e:
        return finish(None, f"AI model error ({type(e).__name__})", hits)
    timings["classify_ms"] = _ms(t)

    step("Checking every citation against the guideline text")
    hits_by_id = {h["id"]: h for h in hits}
    good, problems = _verify_points(parsed, hits_by_id)

    justification = []
    for p in good:
        hit = hits_by_id[p["chunk_id"]]
        justification.append({
            "claim": p["claim"],
            "chunk_id": p["chunk_id"],
            "label": hit["label"],
            "evidence": hit["sentences"][p["sentence"] - 1],
        })

    # Calibration: without an explicit red flag, mild or moderate pain cannot be High.
    # The model's worry is kept, as questions for the volunteer, instead of escalating.
    level, capped = parsed["urgency"], False
    pain = extracted.get("pain_score")
    if level == "High" and not floor and severity == "mild" and (pain is None or pain <= MILD_PAIN_MAX):
        level, capped = "Medium", True

    reason = ""
    if capped:
        reason = "AI suggested High without a reported red flag; set to Medium pending the checks listed"
    elif parsed["insufficient_guidance"] and not justification:
        reason = "the retrieved guidelines do not directly address this case"
    elif problems and not justification:
        reason = f"citations could not be confirmed ({problems[0]})"
    elif problems:
        reason = f"{len(problems)} unsupported citation(s) removed"
    return finish(level, reason, hits, justification, verified=bool(justification),
                  missing=parsed["missing_information"], capped=capped, model_level=parsed["urgency"])


def triage_note(note: str = "", form: dict | None = None, progress=None,
                use_llm_extract: bool | None = None) -> TriageResult:
    """Public entry point. Accepts free text, a structured form, or both.
    progress(label) is called at each stage (used by the UI to show live steps).
    Never raises. Any unexpected failure fails safe to High for clinician review."""
    try:
        return _triage(note, form, progress, use_llm_extract)
    except Exception as e:
        log.exception("triage failed unexpectedly")
        return _fallback(f"internal error ({type(e).__name__}); sent to a clinician")


# ---------- warm-up (runs in the background so pages load instantly) ----------

_warm = {"state": "idle", "detail": ""}
_warm_lock = threading.Lock()


def _warm_worker():
    try:
        _warm.update(state="loading", detail="loading the guideline index")
        ensure_index()
        _warm.update(detail="loading the language model into memory")
        try:
            get_client().generate(model=SLM, prompt="", keep_alive=KEEP_ALIVE)
        except Exception as e:
            log.warning("model warm-up failed (%s)", type(e).__name__)
        _warm.update(state="ready", detail="")
    except Exception as e:  # pragma: no cover
        _warm.update(state="error", detail=str(e))


def start_warmup() -> dict:
    """Start loading the index and the model once per process, without blocking the page."""
    with _warm_lock:
        if _warm["state"] == "idle":
            _warm["state"] = "loading"
            threading.Thread(target=_warm_worker, daemon=True, name="ortho-warmup").start()
    return dict(_warm)


def warmup_state() -> dict:
    return dict(_warm)


# ---------- demo ----------

DEMO_CASES = {
    "shoulder, moderate (negated numbness)": (
        "35 year old man fell from standing height onto his left shoulder. "
        "Pain 6/10, can move the arm a little, no numbness."
    ),
    "leg with cold foot": (
        "40 year old man, fell from a ladder. Lower leg deformity, foot is cold and "
        "looks grey, weak pulse at the ankle. Pain 9/10."
    ),
    "ankle sprain": (
        "22 year old woman twisted her right ankle playing football. Mild swelling, "
        "can walk with a limp, pain 3/10, no numbness, toes warm and pink."
    ),
    "out of scope": "30 year old woman with a toothache for three days.",
}

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ensure_index()
    print(index_status(), "\n")
    for label, case_text in DEMO_CASES.items():
        r = triage_note(case_text)
        print("=" * 70)
        print("CASE:", label)
        print("Extracted:", r.extracted)
        print("Safety findings:", r.floor_terms or "-")
        print("Urgency:", r.urgency, "| model said:", r.model_urgency or "-",
              "| source:", SOURCE_LABELS.get(r.source, r.source))
        print("Needs review:", r.needs_review, "| reason:", r.reason or "-")
        for j in r.justification:
            print(f"  - {j['claim']}  [{pretty_label(j['label'])}]")
            print(f"    evidence: {j['evidence']}")
        print("Timings:", r.timings_ms, "\n")
