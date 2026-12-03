# OrthoTriage-RAG

**A Retrieval-Augmented Generation framework for clinical decision support and patient screening in remote health camps.**
SDG 3 (Good Health and Well-Being) · SDG 10 (Reduced Inequalities)

Volunteers at a camp describe a patient in plain language to a chat assistant. The system extracts the
clinical facts with rule-based NLP, retrieves the most relevant passages from four orthopaedic guideline
PDFs (MoHFW India, NICE, BOA), and a local small language model (Llama 3.2 3B via Ollama) assigns an
urgency level with citations that are verified against the PDF text. The assistant then writes a detailed,
cited answer (what to do now, what to watch for, when to refer) and keeps the conversation going about the
same patient. Clinicians review every patient in a queue: blind first, then compared with the AI.

---

## 1. How to run

**Requirements:** Python 3.10 or newer, and [Ollama](https://ollama.com) installed.

```powershell
# 1. From the project folder
# example : if our project folder is in D drive
cd "D:\Ortho Triage- RAG"

# 2. Install the Python packages (once)
pip install -r requirements.txt

# 3. Download the language model (once, about 2 GB)
ollama pull llama3.2:3b

# 4. Start the app (Ollama must be running: open the Ollama app, or run `ollama serve`)
streamlit run app.py
```

The browser opens at http://localhost:8501.

- **First start:** the guideline library (about 1,500 passages) is indexed in the background, which takes
  about 1 minute the first time. The pages open immediately; the index is cached in `data/index_cache.pkl`
  and loads in about a second afterwards.
- If `ollama serve` says *"Only one usage of each socket address"*, Ollama is already running. That's fine.
- **Without Ollama** the app still works. Triage uses the safety rules and guideline search, and answers
  are built from guideline extracts. A banner says so.

**Optional checks**

```powershell
python -m pytest tests -q        # 19 automated tests, no Ollama needed
python -m utils.slm_rag          # runs 4 demo cases through the full pipeline in the terminal
```

To use a bigger model (better answers, slower): `ollama pull llama3.1:8b`, then set
`ORTHO_SLM=llama3.1:8b` before `streamlit run app.py`.

---

## 2. Using the app

| Page | What it does |
|---|---|
| **Home** | Live dashboard (patients today, waiting, reviewed, AI-clinician agreement), how the pipeline works, the knowledge library, and the safety design. |
| **Patient intake** | Chat assistant. Describe a patient → a form appears pre-filled from your words (age, sex, site, side, pain, warning signs) → submit → live triage steps → a streamed, cited answer. Then ask follow-up questions, report changes (*"now his toes are numb"* re-triages the case), or describe the next patient. |
| **Patients** | Clinician queue, most urgent first, with waiting time. Open a patient → choose your urgency blind → see the AI's level, its verified evidence, the assistant's assessment and the chat transcript → confirm or change (a reason is required). Search, filter, export CSV, reopen a review or delete a duplicate. |

**Demo script (5 minutes)**
1. Intake: *"patient came in, 40 year old man fell from a ladder, right lower leg looks deformed, foot is cold and grey, weak pulse, pain 9/10"*. The form arrives pre-filled with three warning signs ticked. Add a name and submit. Result: **High**, with cited first-aid steps.
2. Ask: *"what splint should I use for him?"* The answer is grounded in the guidelines and specific to this patient.
3. Report: *"now his toes are numb too"*. The case is re-triaged and the record updated.
4. Next: *"next patient, 22 year old woman twisted her left ankle playing football, mild swelling, can walk, pain 3/10, no numbness"*. Note that "no numbness" is understood as absent. Result: Low or Medium.
5. Patients: review both cases blind, then compare with the AI.

---

## 3. Architecture

```
Volunteer message
   │
   ├─ Intent detection (rules, SLM only for ties): new patient / update / question / small talk
   │
   ├─ Rule-based NLP (utils/nlp.py)
   │     age, sex, pain, side, duration, site, mechanism, symptoms, negation ("no numbness"),
   │     safety keywords  ──► pre-fills the confirmation form
   │
   ├─ Hybrid retrieval (utils/slm_rag.py)
   │     BM25 (utils/bm25.py) + sentence embeddings (all-MiniLM-L6-v2), reciprocal rank fusion,
   │     site-aware query expansion and re-ranking, headers/indexes/references stripped from PDFs
   │
   ├─ SLM triage (Ollama, JSON schema)
   │     urgency + justification points, each citing [passage, sentence number]
   │     → code copies the cited sentence from the PDF and checks it supports the claim
   │       (unsupported points are dropped; the model cannot invent a quote)
   │
   ├─ Decision rules (can only raise urgency)
   │     warning sign → High · pain ≥5, fall, deformity, can't bear weight → ≥ Medium
   │     no verified evidence → ≥ Medium · no model answer → High
   │
   ├─ Answer generation (utils/chat.py, streamed)
   │     Assessment / What to do now / Watch for / Referral / Missing information,
   │     with [n] citations checked against the passages shown
   │
   └─ SQLite (utils/store.py): patient, arrival time, AI result, answer, sources, transcript,
         clinician's blind and final decision, review time
```

| File | Purpose |
|---|---|
| `app.py` | Entry point: navigation, theme, sidebar status, background warm-up |
| `views/home.py` | Dashboard |
| `views/intake.py` | Chat assistant and the confirmation form |
| `views/patients.py` | Clinician queue and review |
| `utils/slm_rag.py` | Index, hybrid retrieval, SLM triage, verification, decision rules |
| `utils/chat.py` | Intent, prompts, streamed answers, citations, offline answers |
| `utils/nlp.py` | Rule-based entity, symptom, negation and safety extraction |
| `utils/bm25.py` | NumPy BM25 keyword ranking |
| `utils/store.py` | SQLite storage, migrations, stats, export |
| `utils/ui.py` | Shared CSS, urgency badges, source cards |
| `knowledge/sources/*.pdf` | The four guideline PDFs (add more PDFs here; the index rebuilds automatically) |
| `tests/` | Unit tests for the NLP rules and urgency logic (run without a model) |

---

## 4. Limitations

- Academic prototype for decision support. It does not replace a clinician, and the urgency rules and safety
  keywords are not clinically validated.
- A 3B model is fast enough for a laptop but can misread complex cases. That is why the rules and the
  citation checks exist, and why a clinician reviews every patient.
- The guidelines are hospital-oriented. Some camp-level first-aid topics are covered thinly, and the
  assistant says so when the passages don't cover a question.
- Single computer with SQLite, not a multi-site production deployment.
- The test suite covers the NLP and urgency rules only. It does not test the retrieval, the model's answers,
  or the user interface.

Maintenance: `python -m utils.admin_clean` lists old test rows with no patient name (`--apply` removes them
after making a backup).
