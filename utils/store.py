"""
SQLite storage for patients, AI results, chat transcripts and clinician reviews.

One file (data/cases.db), no server. Older databases are upgraded in place: missing columns
are added the first time the app connects, and existing rows keep working.
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path

DB_FILE = Path(__file__).resolve().parent.parent / "data" / "cases.db"

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    created_at TEXT,
    note TEXT,
    urgency TEXT,
    source TEXT,
    needs_review INTEGER,
    extracted TEXT,
    justification TEXT,
    reason TEXT,
    blind_urgency TEXT,
    clinician_urgency TEXT,
    clinician_notes TEXT
)
"""

NEW_COLUMNS = {
    "patient_name": "TEXT",
    "blood_type": "TEXT",
    "details": "TEXT",
    "reviewed_at": "TEXT",
    "summary": "TEXT",           # the assistant's written answer for the case
    "sources": "TEXT",           # guideline passages behind that answer
    "conversation": "TEXT",      # chat transcript for this patient
    "updated_at": "TEXT",        # last re-triage after an update
    "model_urgency": "TEXT",     # what the AI said before the safety rules
    "floor_terms": "TEXT",       # warning signs that set the level
    "timings": "TEXT",
    "missing_info": "TEXT",      # questions the triage engine wants checked
}

JSON_FIELDS = (("extracted", {}), ("justification", []), ("details", {}), ("sources", []),
               ("conversation", []), ("floor_terms", []), ("timings", {}),
               ("missing_info", []))

LEVEL_ORDER = "CASE urgency WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END"

_migrated_for = None
_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect():
    global _migrated_for
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    with _lock:
        if _migrated_for != str(DB_FILE):          # schema check once per process and file
            conn.execute(BASE_SCHEMA)
            existing = {r["name"] for r in conn.execute("PRAGMA table_info(cases)")}
            for col, typ in NEW_COLUMNS.items():
                if col not in existing:
                    conn.execute(f"ALTER TABLE cases ADD COLUMN {col} {typ}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cases_pending ON cases(clinician_urgency, urgency, created_at)")
            try:
                conn.execute("PRAGMA journal_mode=WAL")   # readers do not block the writer
            except sqlite3.DatabaseError:
                pass
            conn.commit()
            _migrated_for = str(DB_FILE)
    return conn


def _run(sql, params=(), fetch=False):
    conn = _connect()
    try:
        with conn:
            cur = conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()] if fetch else cur.rowcount
    finally:
        conn.close()


def _decode(row: dict) -> dict:
    for key, default in JSON_FIELDS:
        try:
            row[key] = json.loads(row[key]) if row.get(key) else default
        except (TypeError, ValueError):
            row[key] = default
    if not row.get("patient_name"):
        row["patient_name"] = "Unnamed patient"
    return row


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------- writes ----------

def save_case(description: str, result, patient: dict, created_at: str | None = None,
              summary: str = "", sources: list | None = None, conversation: list | None = None) -> str:
    """Save one patient. The arrival time is stored automatically unless one is passed in."""
    case_id = str(uuid.uuid4())
    _run(
        "INSERT INTO cases (id, created_at, note, urgency, source, needs_review, extracted, "
        "justification, reason, patient_name, blood_type, details, summary, sources, conversation, "
        "model_urgency, floor_terms, timings, missing_info) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            case_id,
            created_at or _now_iso(),
            description,
            result.urgency,
            result.source,
            int(result.needs_review),
            _dump(result.extracted),
            _dump(result.justification),
            result.reason,
            patient["name"],
            patient.get("blood") or "Unknown",
            _dump(patient),
            summary,
            _dump(sources or []),
            _dump(conversation or []),
            getattr(result, "model_urgency", "") or "",
            _dump(getattr(result, "floor_terms", []) or []),
            _dump(getattr(result, "timings_ms", {}) or {}),
            _dump(getattr(result, "missing_info", []) or []),
        ),
    )
    return case_id


def update_triage(case_id: str, description: str, result, details: dict | None = None) -> bool:
    """Store a re-triage after the volunteer adds information. Only for cases not yet reviewed."""
    sets = ("note=?, urgency=?, source=?, needs_review=?, extracted=?, justification=?, reason=?, "
            "model_urgency=?, floor_terms=?, timings=?, missing_info=?, updated_at=?")
    params = [description, result.urgency, result.source, int(result.needs_review),
              _dump(result.extracted), _dump(result.justification), result.reason,
              result.model_urgency or "", _dump(result.floor_terms or []), _dump(result.timings_ms or {}),
              _dump(getattr(result, "missing_info", []) or []), _now_iso()]
    if details is not None:
        sets += ", details=?"
        params.append(_dump(details))
    params.append(case_id)
    return _run(f"UPDATE cases SET {sets} WHERE id=? AND clinician_urgency IS NULL", params) > 0


def set_summary(case_id: str, summary: str, sources: list):
    _run("UPDATE cases SET summary=?, sources=? WHERE id=?", (summary, _dump(sources or []), case_id))


def set_conversation(case_id: str, messages: list):
    """Store the chat transcript for a patient (role, text, time)."""
    clean = [{"role": m.get("role"), "text": m.get("text", ""), "at": m.get("at", "")}
             for m in messages if m.get("text")]
    _run("UPDATE cases SET conversation=? WHERE id=?", (_dump(clean), case_id))


def save_review(case_id: str, blind: str, final: str, notes: str) -> bool:
    """The review time is stored automatically. Returns False if the case was already reviewed."""
    return _run(
        "UPDATE cases SET blind_urgency=?, clinician_urgency=?, clinician_notes=?, reviewed_at=? "
        "WHERE id=? AND clinician_urgency IS NULL",
        (blind, final, notes, _now_iso(), case_id),
    ) > 0


def reopen_case(case_id: str) -> bool:
    """Undo a review (for mistakes). The case goes back to the waiting list."""
    return _run(
        "UPDATE cases SET blind_urgency=NULL, clinician_urgency=NULL, clinician_notes=NULL, "
        "reviewed_at=NULL WHERE id=?", (case_id,)) > 0


def delete_case(case_id: str) -> bool:
    """Delete one patient record by case ID (waiting or reviewed). Returns False if not found."""
    return _run("DELETE FROM cases WHERE id=?", (case_id,)) > 0


def backup_database() -> Path | None:
    """Copy the database to data/backups/ (consistent even while the app is running)."""
    if not DB_FILE.exists():
        return None
    folder = DB_FILE.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"cases_backup_{datetime.now():%Y%m%d_%H%M%S}.db"
    src = _connect()
    try:
        dst = sqlite3.connect(target)
        with dst:
            src.backup(dst)
        dst.close()
    finally:
        src.close()
    return target


def delete_all_cases(backup: bool = True) -> tuple:
    """Delete every patient record (to reset test data). A backup is made first unless
    backup=False. Returns (number deleted, backup path or None)."""
    path = backup_database() if backup else None
    n = _run("DELETE FROM cases")
    return n, path


# ---------- reads ----------

def get_case(case_id: str) -> dict | None:
    rows = _run("SELECT * FROM cases WHERE id=?", (case_id,), fetch=True)
    return _decode(rows[0]) if rows else None


def pending_cases() -> list:
    rows = _run(f"SELECT * FROM cases WHERE clinician_urgency IS NULL ORDER BY {LEVEL_ORDER}, created_at",
                fetch=True)
    return [_decode(r) for r in rows]


def reviewed_cases() -> list:
    rows = _run("SELECT * FROM cases WHERE clinician_urgency IS NOT NULL ORDER BY reviewed_at DESC",
                fetch=True)
    return [_decode(r) for r in rows]


def all_cases() -> list:
    return [_decode(r) for r in _run("SELECT * FROM cases ORDER BY created_at DESC", fetch=True)]


def find_recent_duplicate(name: str, note: str, minutes: int = 15) -> dict | None:
    """A waiting case with the same name and description saved in the last few minutes."""
    rows = _run("SELECT * FROM cases WHERE clinician_urgency IS NULL AND lower(patient_name)=lower(?) "
                "ORDER BY created_at DESC LIMIT 5", (name.strip(),), fetch=True)
    now = datetime.now()
    for r in rows:
        try:
            age_min = (now - datetime.fromisoformat(r["created_at"])).total_seconds() / 60
        except (TypeError, ValueError):
            continue
        if age_min <= minutes and _similar(r["note"] or "", note):
            return _decode(r)
    return None


def _similar(a: str, b: str, threshold: float = 0.75) -> bool:
    """Same description give or take a few words (e.g. 'next patient,' added in front)."""
    import re
    ta, tb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return False
    return len(ta & tb) / min(len(ta), len(tb)) >= threshold


def stats() -> dict:
    """Numbers for the dashboard."""
    rows = _run("SELECT urgency, clinician_urgency, blind_urgency, created_at, reviewed_at, source "
                "FROM cases", fetch=True)
    today = datetime.now().date().isoformat()
    waiting = [r for r in rows if r["clinician_urgency"] is None]
    reviewed = [r for r in rows if r["clinician_urgency"] is not None]

    def count(level, items):
        return sum(1 for r in items if r["urgency"] == level)

    agree = sum(1 for r in reviewed if r["clinician_urgency"] == r["urgency"])
    blind_agree = sum(1 for r in reviewed if r["blind_urgency"] and r["blind_urgency"] == r["urgency"])
    rank = {"Low": 0, "Medium": 1, "High": 2}
    under = sum(1 for r in reviewed if rank.get(r["urgency"], 2) < rank.get(r["clinician_urgency"], 0))
    waits = []
    for r in reviewed:
        try:
            waits.append((datetime.fromisoformat(r["reviewed_at"]) -
                          datetime.fromisoformat(r["created_at"])).total_seconds() / 60)
        except (TypeError, ValueError):
            pass
    return {
        "total": len(rows),
        "waiting": len(waiting),
        "waiting_high": count("High", waiting),
        "waiting_medium": count("Medium", waiting),
        "waiting_low": count("Low", waiting),
        "reviewed": len(reviewed),
        "today": sum(1 for r in rows if (r["created_at"] or "").startswith(today)),
        "agreement": (agree / len(reviewed)) if reviewed else None,
        "blind_agreement": (blind_agree / len(reviewed)) if reviewed else None,
        "under_triage": under,
        "median_wait_min": sorted(waits)[len(waits) // 2] if waits else None,
        "evidence_backed": sum(1 for r in rows if r["source"] in ("slm", "nlp_minimum_raised_slm")),
    }


def export_rows() -> list:
    """Flat rows for a CSV download (no internal JSON)."""
    out = []
    for c in all_cases():
        d, ex = c["details"], c["extracted"]
        out.append({
            "case_id": c["id"][:8],
            "patient": c["patient_name"],
            "arrived": c["created_at"],
            "age": d.get("age", ex.get("age")),
            "sex": d.get("sex", ex.get("sex")),
            "blood_type": c.get("blood_type"),
            "site": d.get("site", ex.get("injury_site")),
            "side": d.get("side", ex.get("side")),
            "pain": d.get("pain", ex.get("pain_score")),
            "warning_signs": "; ".join(d.get("flags") or ex.get("red_flags") or []),
            "description": c["note"],
            "ai_urgency": c["urgency"],
            "ai_basis": c["source"],
            "clinician_first_choice": c["blind_urgency"],
            "clinician_final": c["clinician_urgency"],
            "clinician_notes": c["clinician_notes"],
            "reviewed_at": c["reviewed_at"],
        })
    return out
