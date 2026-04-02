# 🤖 AI Interview Preparation Platform (v2)

A modular, production-grade AI-powered interview preparation system built with Python, FastAPI, LangChain, ChromaDB, SQLite, and Streamlit.

---

## 📐 Project Structure

```
ai_interview_platform/
├── backend/
│   ├── main.py                          # FastAPI app — registers all routers, runs startup tasks
│   ├── config.py                        # Central settings loaded from .env (pydantic-settings)
│   │
│   ├── routers/
│   │   ├── resume_router.py             # POST /resume/upload-and-analyze, /analyze-text; GET /history
│   │   ├── assessment_router.py         # POST /assessment/start, /answer; GET /hint
│   │   ├── candidate_router.py          # POST /candidate/register; GET /insights, /{email}
│   │   ├── roadmap_router.py            # GET /roadmap/progress, /suggest; POST /complete
│   │   ├── communication_router.py      # POST /communication/evaluate-voice, /evaluate, /behavioral; GET /history, /question
│   │   └── analytics_router.py          # GET /analytics/summary, /scores
│   │
│   ├── services/
│   │   ├── resume_service.py            # Direct LLM resume screening — NO RAG, full text in one prompt
│   │   ├── adaptive_difficulty.py       # Pure logic difficulty adjustment (no LLM)
│   │   └── communication_eval.py        # Voice transcription (Whisper) + LLM communication scoring
│   │
│   ├── rag/
│   │   ├── chroma_client.py             # ChromaDB singleton + collection factory
│   │   ├── resume_rag.py                # UNUSED for screening — kept for reference only
│   │   ├── assessment_rag.py            # RAG for DSA question retrieval + answer evaluation
│   │   ├── memory_rag.py                # RAG for candidate memory storage + insight generation
│   │   └── roadmap_rag.py               # RAG for roadmap topic retrieval + study suggestions
│   │
│   ├── models/
│   │   ├── candidate.py                 # Candidate + CandidateSession ORM
│   │   ├── assessment.py                # AssessmentAttempt ORM
│   │   ├── roadmap.py                   # RoadmapProgress ORM
│   │   └── score_tracking.py            # ServiceScore + ResumeAnalysis + CommunicationAssessment ORM
│   │
│   ├── schemas/
│   │   └── schemas.py                   # All Pydantic v2 request/response models
│   ├── db/
│   │   └── database.py                  # SQLAlchemy engine, session factory, init_db()
│   ├── utils/
│   │   └── resume_parser.py             # PDF/DOCX/TXT file parser
│   └── data/
│       └── dsa_questions.json           # 100 DSA questions with difficulty, tags, hints, rubrics
│
├── frontend/
│   └── streamlit_app.py                 # Full Streamlit UI (7 pages)
│
├── scripts/
│   └── setup.sh                         # One-command bootstrap
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Setup

```bash
git clone <repo>
cd ai_interview_platform
chmod +x scripts/setup.sh && ./scripts/setup.sh
```

### 2. Configure

```bash
# Edit .env
OPENAI_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

### 3. Run Backend

```bash
source venv/bin/activate
uvicorn backend.main:app --reload
# API at http://localhost:8000
# Swagger UI at http://localhost:8000/docs
```

### 4. Run Frontend

```bash
streamlit run frontend/streamlit_app.py
# UI at http://localhost:8501
```

---

## 📦 Modules — How Each One Actually Works

---

### 1. Analytics Dashboard

A dedicated Streamlit page (`📊 Analytics Dashboard`) that calls `GET /analytics/summary` — one endpoint that aggregates everything.

**What it shows:**
- Overall Health Score (weighted composite: assessment 40% + resume 30% + communication 30%)
- 6 KPI cards: resumes analysed, questions solved, accuracy %, communication sessions, topics done, roadmap %
- Score Trends chart — all services plotted on one timeline
- Per-service breakdown with sparklines, radar charts, difficulty distribution
- Weak and strong topic tags (derived from assessment history)
- Activity feed — latest 15 scored events with improvement indicators

**Score tracking:** every interaction across every service writes a row to `service_scores` (unified) and to service-specific tables (`resume_analyses`, `communication_assessments`). The dashboard reads from these.

---

### 2. Resume Screening — Direct LLM (no RAG, no vector DB)

**How it works now:**

| Step | What happens |
|------|-------------|
| Upload | File parsed to plain text via `resume_parser.py` (PDF/DOCX/TXT) |
| Analyze | Full resume text + full JD passed in **one single LLM prompt** |
| Output | Score 0–100, matched skills, missing skills, red flags, recommendation |

No chunking. No embeddings. No ChromaDB. No similarity search.
The old `rag/resume_rag.py` file is kept in the codebase but is **not called anywhere** — all resume logic now goes through `services/resume_service.py`.

**Why the change:** Resumes are short (< 4000 tokens). RAG added complexity without accuracy benefit. Direct LLM gives cleaner, more holistic analysis.

**Endpoints:**
- `POST /resume/upload-and-analyze` — upload file + JD → immediate analysis
- `POST /resume/analyze-text` — re-analyze stored resume against a new JD (no re-upload needed)
- `GET /resume/history` — all past analyses with scores

---

### 3. Technical Assessment Engine (RAG — active)

ChromaDB is still used here because the dataset is large (100 questions) and retrieval needs to be filtered by difficulty + semantic similarity.

**Flow:**
1. On startup, all 100 DSA questions are embedded into ChromaDB `dsa_questions` (idempotent)
2. `GET /assessment/start` → RAG retrieves next question by difficulty + topic similarity, excluding already-asked IDs
3. Candidate submits answer → LLM evaluates against the question's rubric (rubric fetched from dataset, not ChromaDB)
4. Score, feedback, strengths, weaknesses returned
5. Adaptive difficulty recalculates based on last 3 scores

**Adaptive difficulty rules (pure logic, no LLM):**
```
avg score > 7.5  over last 3  →  advance difficulty
avg score < 4.0  over last 3  →  revert difficulty
2 consecutive failures        →  drop difficulty immediately
```

---

### 4. Candidate Memory & Insight Engine (RAG — active)

Every submitted answer is embedded and stored in ChromaDB `candidate_memory` with metadata (difficulty, tags, score, correctness).

When the candidate requests insights (`GET /candidate/insights`):
1. RAG retrieves the 15 most relevant past attempts (filtered by weak performance)
2. LLM generates: weak topics, strong topics, recurring mistakes, improvement plan, readiness prediction

---

### 5. Roadmap-Based Learning (RAG — active)

24 topics across 3 stages are embedded in ChromaDB `roadmap_topics`.

When suggestions are requested (`GET /roadmap/suggest`):
1. Weak concepts fetched from candidate memory RAG
2. ChromaDB retrieves relevant uncompleted roadmap topics
3. LLM generates personalised top-3 study recommendations

Auto-advances candidate stage when all topics in current stage are marked complete.

---

### 6. Communication Evaluation — Voice + Text

**No RAG.** Pure LLM scoring.

Two input modes:

| Mode | Flow |
|------|------|
| 🎤 Voice | Upload audio (WebM/MP3/WAV/OGG/M4A) → OpenAI Whisper transcribes → transcript shown → LLM evaluates |
| 📝 Text | Type or paste response → LLM evaluates directly |

**Scores (0–10 each):** Grammar · Clarity · Confidence · Technical Articulation · Conciseness

Also detects filler words (um, uh, like) in transcribed voice answers.

**Additional:** STAR-method behavioral answer evaluator scores Situation / Task / Action / Result separately.

All assessments saved to `communication_assessments` table with mode, transcript, and all dimension scores.

---

## 🔌 API Reference

### Candidate
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/candidate/register` | Register or login (idempotent) |
| GET | `/candidate/{email}` | Fetch profile |
| GET | `/candidate/insights` | RAG-based insight report |

### Resume (Direct LLM — no RAG)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/resume/upload-and-analyze` | Upload file + JD → instant analysis |
| POST | `/resume/analyze-text` | Re-analyze stored resume with new JD |
| GET | `/resume/history` | All past analyses |

### Assessment
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/assessment/start` | Start session, get adaptive question |
| POST | `/assessment/answer` | Submit answer, get evaluation |
| GET | `/assessment/hint` | Get hint (level 1–3) |

### Roadmap
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/roadmap/progress` | Stage-by-stage completion status |
| POST | `/roadmap/complete` | Mark topic complete |
| GET | `/roadmap/suggest` | RAG-powered study recommendations |

### Communication
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/communication/evaluate-voice` | Upload audio → transcribe → evaluate |
| POST | `/communication/evaluate` | Text-based evaluation |
| POST | `/communication/behavioral` | STAR method evaluation |
| GET | `/communication/question` | Generate a spoken interview question |
| GET | `/communication/history` | All past assessments |

### Analytics
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/analytics/summary` | All KPIs + trends in one call |
| GET | `/analytics/scores` | Time-series scores per service |

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | required | OpenAI key (used for LLM + Whisper) |
| `LLM_MODEL` | `gpt-4o-mini` | LLM for all text generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embeddings (free, no API cost) |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Where ChromaDB stores vector data |
| `DATABASE_URL` | `sqlite:///./interview_platform.db` | SQLite path |

---

## 🏗️ Where RAG Is Used (and Where It Isn't)

| Module | RAG? | Storage | Reason |
|--------|------|---------|--------|
| Resume Screening | ❌ No | SQLite only | Resume fits in one prompt; direct LLM is faster and simpler |
| Technical Assessment | ✅ Yes | ChromaDB `dsa_questions` | 100 questions need semantic retrieval + difficulty filtering |
| Candidate Memory | ✅ Yes | ChromaDB `candidate_memory` | History-based reasoning over many attempts |
| Adaptive Difficulty | ❌ No (logic only) | SQLite reads | Pure scoring rules; no LLM or vector search needed |
| Roadmap Suggestions | ✅ Yes | ChromaDB `roadmap_topics` | Topic similarity + weak area matching |
| Communication Eval | ❌ No | SQLite only | Single LLM call is sufficient; no retrieval needed |
| Analytics Dashboard | ❌ No | SQLite reads | Pure aggregation from relational tables |

---

## 📊 ChromaDB Collections (active)

| Collection | Contents | Used by |
|------------|----------|---------|
| `dsa_questions` | 100 DSA questions with rubrics | Assessment engine |
| `candidate_memory` | All answers + scores + feedback | Insight engine |
| `roadmap_topics` | 24 learning topics across 3 stages | Roadmap suggestions |

> Note: `resume_chunks` collection no longer exists. Resume data is stored in SQLite only.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Uvicorn |
| LLM | LangChain + OpenAI GPT-4o-mini |
| Voice Transcription | OpenAI Whisper API |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local, free) |
| Vector DB | ChromaDB (assessment + memory + roadmap only) |
| Relational DB | SQLAlchemy + SQLite |
| Score Tracking | `service_scores` + `resume_analyses` + `communication_assessments` tables |
| Frontend | Streamlit + Plotly |
| Validation | Pydantic v2 |

---

## 📝 License

MIT
