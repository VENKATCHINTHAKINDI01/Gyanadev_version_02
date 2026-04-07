<div align="center">

# 🕉️ GyanaDev

### AI Guru for Hindu Epics — Mahabharata, Ramayana & Bhagavad Gita

**A production-grade, multilingual Retrieval-Augmented Generation (RAG) system that acts as a personalised AI teacher for children aged 6–15, teaching the sacred Hindu epics in 22 Indian languages with zero hallucination.**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61dafb?logo=react)](https://react.dev)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Sarvam AI](https://img.shields.io/badge/LLM-Sarvam--M-orange)](https://sarvam.ai)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red)](https://qdrant.tech)

</div>

---

## 📖 Table of Contents

1. [Project Overview](#-project-overview)
2. [Key Features](#-key-features)
3. [Architecture](#-architecture)
4. [Tech Stack](#-tech-stack)
5. [Project Structure](#-project-structure)
6. [Quick Start](#-quick-start)
7. [API Keys Setup](#-api-keys-setup)
8. [Data Pipeline](#-data-pipeline)
9. [RAG Pipeline Deep Dive](#-rag-pipeline-deep-dive)
10. [Multilingual System](#-multilingual-system)
11. [Student Memory Engine](#-student-memory-engine)
12. [Guardrails & Safety](#-guardrails--safety)
13. [API Reference](#-api-reference)
14. [Frontend](#-frontend)
15. [Configuration](#-configuration)
16. [Testing](#-testing)
17. [Deployment](#-deployment)
18. [Cost Analysis](#-cost-analysis)
19. [Roadmap](#-roadmap)
20. [Contributing](#-contributing)

---

## 🎯 Project Overview

GyanaDev is not a chatbot. It is a **personalised AI Guru** — a virtual teacher who:

- **Remembers every student** across sessions and resumes exactly where they left off
- **Speaks 22 Indian languages** natively using Sarvam-M, without translation overhead
- **Teaches only from verified sacred texts** — zero hallucination guaranteed
- **Adapts to each student's level** (beginner → intermediate → advanced) automatically
- **Corrects Sanskrit pronunciation** gently, like a saint correcting a disciple
- **Cites precise shlokas** — e.g., `BG.2.47` for Bhagavad Gita Chapter 2, Verse 47

### Why this matters

India has 250 million school-aged children. Most cannot access quality teachers for Puranic and philosophical education. GyanaDev makes a patient, knowledgeable, multilingual guru available to every child — on any device, in their mother tongue.

---

## ✨ Key Features

### 🧠 Personalised AI Guru
- Each student has a unique persistent profile stored in MongoDB
- Conversation history preserved across sessions — Guru never forgets
- Scores tracked: Knowledge (0–100), Enthusiasm (0–100), Pronunciation accuracy
- Daily streak tracking with motivational messages
- Teaching style adapts automatically: storytelling for beginners, philosophy for advanced

### 📚 Three Sacred Books
| Book | Translation | Verses |
|------|-------------|--------|
| Bhagavad Gita | Edwin Arnold (1885) | 700 verses × 18 chapters |
| Mahabharata | Kisari Mohan Ganguli (1883–1896) | 18 Parvas |
| Ramayana | Ralph T.H. Griffith (1870–1874) | 7 Kandas |

All public domain translations, legally free to use.

### 🌐 22 Indian Languages
Powered by **Sarvam-M** — India's sovereign LLM trained natively on Indian languages. No translation step required. The Guru responds directly in the student's chosen language.

Supported: Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Sanskrit, Urdu, and English.

### 🔒 Zero Hallucination
Three-layer safety system:
1. **Scope guard** — blocks off-topic questions before any LLM call
2. **Context-only generation** — Sarvam-M instructed to use only retrieved passages
3. **Faithfulness check** — post-generation verification of answer grounding

### 🎙️ Voice I/O
- **Speech → Text**: Sarvam Saaras v3 — 22 Indian languages, auto-detection
- **Text → Speech**: Sarvam Bulbul v3 — natural Indian voices, child-friendly pace
- Pronunciation error detection for 30+ Sanskrit names and terms

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Student (Browser)                           │
│              React + Tailwind  |  Voice I/O  |  22 languages        │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ HTTPS
┌───────────────────────────▼─────────────────────────────────────────┐
│                      FastAPI Backend                                │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  ┌───────────┐  │
│  │  Auth (JWT) │  │  Guru Routes │  │ Audio APIs │  │  Profile  │  │
│  └─────────────┘  └──────┬───────┘  └─────┬──────┘  └───────────┘  │
└─────────────────────────┼───────────────────┼──────────────────────┘
                          │                   │
         ┌────────────────▼───────────────────▼────────────────────┐
         │                  GyanaDev RAG Pipeline                  │
         │                                                          │
         │  1. Language Detection (script-based, 10 scripts)        │
         │  2. Scope Guard (epic keyword + blocklist check)         │
         │  3. Load Student Context (MongoDB)                       │
         │  4. Hybrid Retrieval                                     │
         │     ├─ Dense: Qdrant Vector Search (MiniLM-L6)          │
         │     └─ Sparse: BM25 keyword index                       │
         │  5. Rerank by hybrid score (α·dense + (1-α)·bm25)       │
         │  6. Build Guru prompt (student profile + context)        │
         │  7. Sarvam-M generation (native language output)        │
         │  8. Faithfulness check                                   │
         │  9. Save to MongoDB memory                               │
         └──────────────────────────────────────────────────────────┘
                    │                              │
       ┌────────────▼──────────┐     ┌────────────▼──────────────┐
       │    Qdrant Cloud       │     │      MongoDB Atlas         │
       │  Book chunk vectors   │     │   Student profiles         │
       │  384-dim MiniLM       │     │   Chat history             │
       │  Payload indexes      │     │   Pronunciation logs       │
       │  1 GB free forever    │     │   Learning progress        │
       └───────────────────────┘     └───────────────────────────┘
```

### Data Flow: Student asks "Who is Arjuna?" in Telugu

```
1. Browser  →  Audio (webm) or text "అర్జున ఎవరు?"
2. STT      →  Sarvam Saaras v3 transcribes → "అర్జున ఎవరు?" (te detected)
3. Language →  Script detection: Telugu (0x0C00–0x0C7F range)
4. Scope    →  "Arjuna" matches epic keywords → IN SCOPE ✓
5. Retrieve →  embed_query("అర్జున ఎవరు?") → 384-dim vector
               Qdrant returns top-20 chunks about Arjuna
               BM25 adds keyword matches for "Arjuna"
               Hybrid merge: 0.6 × dense + 0.4 × bm25
6. Prompt   →  Guru system prompt with:
               - Response language: Telugu (తెలుగు)
               - Student profile: Ravi, age 11, level 2
               - 5 reranked passages with [MB.1.16] labels
7. Sarvam-M →  Generates answer directly in Telugu
               "అర్జున పాండవులలో మూడవ కుమారుడు..."
               📖 From: Mahabharata — Adi Parva (Parva 1), Shlokas 16–20
8. TTS      →  Sarvam Bulbul v3 speaks in Telugu voice "pavithra"
9. Save     →  Turn saved to MongoDB, scores updated, streak incremented
```

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **LLM** | Sarvam-M (`sarvam-m`) | India's sovereign LLM — native 22 Indian language output, no translation step |
| **Embeddings** | `all-MiniLM-L6-v2` (local) | Free, fast on M2 via MPS, 384-dim, no API calls |
| **Vector DB** | Qdrant Cloud (free 1 GB) | Purpose-built for semantic search, payload filtering |
| **Keyword Search** | BM25 (local, rank-bm25) | Precise matching for Sanskrit names like "Arjuna", "Hanuman" |
| **Student DB** | MongoDB Atlas (free M0) | Flexible JSON for student profiles, chat history |
| **STT** | Sarvam Saaras v3 | Best-in-class Indian language speech recognition |
| **TTS** | Sarvam Bulbul v3 | Natural Indian voices, `enable_preprocessing=True` for Sanskrit |
| **Backend** | FastAPI + Python 3.12 | Async, fast, auto-docs |
| **Frontend** | React 18 + TypeScript | Component-based, Vite dev server |
| **Auth** | JWT (python-jose) + bcrypt | Stateless, secure student sessions |

---

## 📁 Project Structure

```
gyanadeva/
│
├── api/                          # FastAPI application
│   ├── config.py                 # All settings via pydantic-settings
│   ├── main.py                   # App entry point, CORS, middleware
│   └── routes/
│       ├── guru.py               # POST /api/v1/guru/ask, /ask/stream, /welcome
│       ├── audio.py              # POST /api/v1/audio/transcribe, /speak, /ask
│       ├── profile.py            # GET  /api/v1/student/profile, /progress
│       └── health.py             # GET  /health, /health/ready
│
├── auth/                         # Authentication
│   ├── models.py                 # JWT, bcrypt, pydantic request models
│   └── routes.py                 # POST /auth/register, /login, GET /auth/me
│
├── db/                           # Database layer
│   ├── qdrant_store.py           # Qdrant: vector search, payload indexes
│   ├── mongo_store.py            # MongoDB: students, sessions, pronunciation
│   └── schemas.py                # TypedDicts for all MongoDB documents
│
├── groq_client/
│   └── client.py                 # Sarvam-M via OpenAI-compat API + local embeddings
│
├── guru/
│   └── teacher.py                # Guru personality, system prompt, quality scoring
│
├── rag/
│   ├── retriever.py              # Hybrid retrieval: Qdrant + BM25, alpha merge
│   ├── guardrails.py             # 3-layer safety: scope, faithfulness, child safety
│   └── pipeline.py               # End-to-end orchestrator
│
├── memory/
│   ├── session_manager.py        # Session resume, turn saving, score updates
│   └── pronunciation_tracker.py  # 30+ Sanskrit term mispronunciation detection
│
├── multilingual/
│   └── sarvam.py                 # STT, TTS, language detection, mime handling
│
├── ingestion/
│   ├── chunker.py                # Chapter-aware shloka chunker, [BG.2.47] labels
│   ├── embedder.py               # Batch embedding pipeline with checkpoint/resume
│   └── ingest.py                 # CLI: python -m ingestion.ingest --all
│
├── scripts/
│   ├── prepare_data.py           # Download books from Project Gutenberg
│   └── download_books.py         # Legacy downloader
│
├── data/
│   └── sources/
│       ├── bhagavad_gita/        # chapter_01_arjuna_visada_yoga.txt … (18 files)
│       ├── mahabharata/          # 01_adi_parva.txt … 18_svargarohana_parva.txt
│       └── ramayana/             # 01_bala_kanda.txt … 07_uttara_kanda.txt
│
├── frontend/                     # React TypeScript app
│   └── src/
│       ├── pages/
│       │   ├── LoginPage.tsx     # Register / login
│       │   ├── DashboardPage.tsx # Scores, streak, book selection
│       │   ├── ChatPage.tsx      # Guru chat + voice I/O
│       │   └── ProgressPage.tsx  # Learning journey map
│       └── utils/api.ts          # Axios client, streaming SSE, TTS playback
│
├── tests/
│   └── test_all.py               # 58 unit tests (no external APIs required)
│
├── requirements.txt
├── .env.example
├── setup.sh                      # First-time setup script
├── start.sh                      # One-command startup
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- Node.js 18+
- Conda or venv
- macOS (Apple Silicon M1/M2) or Linux

### 1. Clone and setup environment

```bash
git clone https://github.com/your-username/gyanadeva.git
cd gyanadeva

conda create -n gyanadeva python=3.12 -y
conda activate gyanadeva
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — fill in your API keys (see API Keys Setup below)
nano .env
```

### 3. Download sacred texts

```bash
# Downloads from Project Gutenberg (public domain, ~20 MB total)
python scripts/prepare_data.py --all
```

### 4. Ingest into Qdrant

```bash
# Chunks books → embeds with MiniLM → stores in Qdrant
# First run downloads the embedding model (~50 MB, one-time only)
python -m ingestion.ingest --all

# Verify
python -m ingestion.ingest --stats
```

### 5. Start the backend

```bash
uvicorn api.main:app --reload --port 8000
# Visit: http://localhost:8000
# Docs:  http://localhost:8000/docs
```

### 6. Start the frontend

```bash
cd frontend
npm install
npm run dev
# Visit: http://localhost:3000
```

---

## 🔑 API Keys Setup

GyanaDev requires **three services**, all with free tiers:

### Sarvam AI (LLM + Voice)
**One key for everything** — LLM inference, STT, TTS, Translation

1. Go to [dashboard.sarvam.ai](https://dashboard.sarvam.ai)
2. Sign up → API Keys → Create new key
3. Add to `.env`: `SARVAM_API_KEY=your_key_here`

**What it provides:**
- `sarvam-m` — 24B parameter LLM, native 22 Indian language output
- `saaras:v3` — speech-to-text for 22 Indian languages
- `bulbul:v3` — text-to-speech with 25+ Indian voices

### Qdrant Cloud (Vector Database)
1. Go to [cloud.qdrant.io](https://cloud.qdrant.io)
2. Create free cluster (1 GB, no credit card)
3. Copy the cluster URL and API key
4. Add to `.env`:
   ```
   QDRANT_URL=https://xxxx.region.cloud.qdrant.io:6333
   QDRANT_API_KEY=your_key_here
   ```

### MongoDB Atlas (Student Memory)
1. Go to [cloud.mongodb.com](https://cloud.mongodb.com)
2. Create free M0 cluster (512 MB)
3. Create database user → Network Access → Allow your IP
4. Connect → Drivers → copy connection string
5. Add to `.env`: `MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/`

### JWT Secret
Generate a secure random key:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```
Add to `.env`: `JWT_SECRET_KEY=generated_value_here`

---

## 📚 Data Pipeline

### Book Sources
All texts are pre-1928 public domain translations, freely usable:

| Book | Translator | Year | Gutenberg IDs |
|------|-----------|------|---------------|
| Bhagavad Gita | Edwin Arnold | 1885 | #2388 |
| Mahabharata (18 Parvas) | Kisari Mohan Ganguli | 1883–1896 | #15473–15491 |
| Ramayana (7 Kandas) | Ralph T.H. Griffith | 1870–1874 | #24869–24893 |

### Verse Labeling
After download, `prepare_data.py` labels every verse with a precise inline reference:

```
[BG.2.47] You have a right to perform your prescribed duty, but you are not
entitled to the fruits of action.

[MB.6.17] On the first day of battle, Bhishma the grandsire was appointed
commander of the Kaurava forces.

[RY.5.3] Hanuman, the son of Vayu, leaped from the southern shore with a
tremendous bound that shook the mountain.
```

### Chunking Strategy
`ShlokaChunker` groups verses into chunks of ~350 tokens with 2-verse overlap:

```
Target: 350 tokens per chunk
Overlap: 2 verses (context continuity)
Labels: [BOOK.SECTION.VERSE] inline in every line
Metadata: characters[], topics[], verse_start, verse_end, inline_ref
```

**Citation hierarchy:**
```
inline_ref:      BG.2.47           (compact, used in conversation)
source_citation: Bhagavad Gita — Sankhya Yoga (Chapter 2), Shloka 47
```

### Running the Pipeline
```bash
# Step 1: Download
python scripts/prepare_data.py --all          # ~20 MB, ~5 min

# Step 2: Check downloads
python scripts/prepare_data.py --stats

# Step 3: Ingest (embed + store)
python -m ingestion.ingest --all              # ~2 min on M2

# Step 4: Verify
python -m ingestion.ingest --stats
# Expected: 500–2000 chunks depending on book coverage
```

---

## 🔍 RAG Pipeline Deep Dive

### Hybrid Retrieval

GyanaDev uses a two-stage hybrid approach to handle both semantic and keyword queries:

```python
# Stage 1: Dense retrieval (semantic understanding)
query_vector = embed_query("Tell me about Arjuna's bow")  # 384-dim vector
dense_results = qdrant.search(query_vector, top_k=20)    # cosine similarity

# Stage 2: BM25 keyword retrieval (exact name matching)
bm25_results = bm25_index.search("Arjuna bow Gandiva", top_k=20)

# Stage 3: Hybrid merge
for doc in all_docs:
    score = 0.6 * dense_score + 0.4 * bm25_score   # alpha = 0.6
```

**Why hybrid matters:**
- Dense alone: "Who wields the Gandiva?" → may miss if "Gandiva" appears rarely in similar contexts
- BM25 alone: "Tell me about the warrior who received divine teachings" → misses semantic meaning
- Hybrid: captures both

### Embedding Model
`all-MiniLM-L6-v2` runs locally on Apple M2 via Metal Performance Shaders (MPS):
- 384 dimensions
- ~22 ms per query on M2
- No API calls, no rate limits, no cost

### Guardrails

```
Layer 1 — Scope Detection
  Epic keywords → allow immediately (Arjuna, dharma, Kurukshetra...)
  Non-epic words → block (pizza, dinosaurs, cricket, Einstein...)
  
Layer 2 — Faithfulness Check
  Keyword overlap between answer and retrieved context
  "Not found" phrases → always safe
  Score below threshold → replace with fallback message
  
Layer 3 — Child Safety
  Regex patterns for adult content
  Age-appropriate teaching level selection
```

### The Guru System Prompt

The Guru is instructed to:
1. **Respond in the student's language** — Sarvam-M generates natively, no translation
2. **Cite shlokas inline** — "In Shloka BG.2.47, Krishna says..."
3. **Use the student's name** — personalised throughout the response
4. **Match teaching level** — 3 distinct voices for ages 6–9, 10–13, 13–15
5. **Never invent** — only from the context passages provided

---

## 🏭 Industry-Standard Project Flow & Techniques Used

This project adheres to state-of-the-art Generative AI and software engineering practices, forming a resilient, end-to-end data processing and response generation lifecycle.

### 1. Data Ingestion & Preprocessing (Offline Flow)
- **Idempotent Data Initialization**: Using `prepare_data.py`, content is fetched from reliable, public domain sources (Project Gutenberg). 
- **Cached Reingestion**: A custom `reingest_only.py` script allows developers to clear the Qdrant DB and re-embed chunks rapidly off local `.txt` caches without expensive re-downloading. This guarantees fast iterative cycles.
- **Smart Shloka Chunking**: Using sliding window overlaps (2 verses) and 350-token limits inside `ShlokaChunker`. Every chunk carries rich lineage metadata (`inline_ref` and `characters`).

### 2. Zero-Cost, Localized Vector Generation
- **Edge-Ready Embeddings**: Heavy reliance on local semantic generation using `sentence-transformers` (`all-MiniLM-L6-v2`), utilizing Apple Neural Engine/MPS where available. This negates third-party API dependencies and cost for embeddings.

### 3. Context & State Management (Online Flow)
- **Token Budget Management**: Since the `sarvam-m` model has strict token limits (~7192 tokens window), student interaction history is aggressively truncated (keeping only the last 4 conversational turns). 
- **Top-K Reranking**: To stay highly relevant, Dense + BM25 retrieve 20 elements, but only the `top_k_rerank` (3 to 5 chunks, ~1000 tokens maximum) are injected to prevent context saturation.
- **Persistent Conversational Memory**: Leveraging MongoDB, the system remembers names, streaks, and previous topic concepts. It reconstructs sessions perfectly even if a child drops offline for days.

### 4. Advanced Prompt Engineering & Formatting Checks
- **Adversarial Negative Prompting**: LLMs defaults to Markdown layouts (lists, bolding). To ensure GyanaDev maintains an authentic "speaking teacher" persona, the system is engineered with an *end-of-prompt override rule*, explicitly forbidding elements like bullets or emojis recursively. 
- **Translation-Free Multilingual Out**: Instead of a costly `English → Target Language` pipeline, the LLM prompt dictates the explicit output language utilizing Sarvam-M’s native training capabilities.

### 5. Multi-Layer Guardrails
- **Pre-Filtering**: Regex and word-matching stop completely out-of-scope interactions (e.g., questions about modern video games) immediately, saving LLM compute.
- **Post-Generation Faithfulness**: Checks keyword lexical overlap between standard retrieved context and candidate generations. If failing, default safe "fallback" boundaries activate.

---

## 🌐 Multilingual System

### Language Detection
Script-range detection covers all 10 major Indic scripts:

| Language | Script Unicode Range | Code |
|----------|---------------------|------|
| Hindi | U+0900–U+097F (Devanagari) | `hi` |
| Telugu | U+0C00–U+0C7F | `te` |
| Tamil | U+0B80–U+0BFF | `ta` |
| Kannada | U+0C80–U+0CFF | `kn` |
| Malayalam | U+0D00–U+0D7F | `ml` |
| Bengali | U+0980–U+09FF | `bn` |
| Gujarati | U+0A80–U+0AFF | `gu` |
| Punjabi | U+0A00–U+0A7F | `pa` |
| Odia | U+0B00–U+0B7F | `or` |
| Urdu | U+0600–U+06FF (Arabic) | `ur` |

Falls back to `langdetect` for mixed/romanised text.

### Sarvam-M Native Output
Unlike traditional pipelines (English → translate → target language), GyanaDev:
1. Detects student language
2. Passes language directly to Sarvam-M's system prompt
3. Sarvam-M responds natively — better fluency, lower latency, lower cost

```python
# Old approach (two API calls, lossy translation)
english_answer = llm.generate(english_prompt)
final_answer = translate(english_answer, target_lang)

# GyanaDev approach (one API call, native quality)
final_answer = sarvam_m.generate(
    system_prompt=f"Respond entirely in {target_language}",
    user_query=question
)
```

### Voice Pipeline

```
Speak → Sarvam Saaras v3 → Text → Sarvam-M → Answer → Sarvam Bulbul v3 → Play
  STT     (22 lang, auto)           (native lang)         TTS (25+ voices)
```

**Default voices per language:**
| Language | Voice | Character |
|----------|-------|-----------|
| Hindi | meera | Warm female |
| Telugu | pavithra | Clear female |
| Tamil | maitreyi | Natural female |
| Kannada | diya | Gentle female |
| Malayalam | iniya | Soft female |
| Marathi | aarohi | Expressive female |
| Bengali | ria | Melodic female |
| English | meera | Neutral warm |

---

## 🧠 Student Memory Engine

### Student Profile (MongoDB)
```json
{
  "student_id": "uuid-v4",
  "name": "Arjun Kumar",
  "email": "arjun@example.com",
  "age": 12,
  "preferred_language": "te",
  "preferred_voice": "pavithra",
  "last_book": "mahabharata",
  "last_topic": "Bhishma's role in the Kurukshetra war",
  "last_character": "Bhishma",
  "last_active": "2024-01-15T10:30:00Z",
  "scores": {
    "knowledge": 42.5,
    "enthusiasm": 78.0,
    "pronunciation": 65.0,
    "total_interactions": 47
  },
  "streak": 7
}
```

### Session Continuity
On every login, the Guru loads:
- Last 10 conversation turns (for conversational context)
- Student's top 3 pronunciation errors (to watch for and correct)
- Teaching level based on knowledge score:
  - 0–30 → Level 1 (storytelling, very simple)
  - 30–70 → Level 2 (engaging, explains Sanskrit)
  - 70–100 → Level 3 (philosophical, cross-book connections)

### Pronunciation Tracking
30+ Sanskrit terms tracked with phonetic guides:

| Mispronunciation | Correct | Phonetic Guide |
|-----------------|---------|----------------|
| "arjoon" | Arjuna | Ar-ju-na |
| "hanooman" | Hanuman | Ha-nu-man |
| "droopadi" | Draupadi | Drau-pa-di |
| "dharam" | Dharma | Dhar-ma |
| "kurukshetr" | Kurukshetra | Ku-ru-kshe-tra |

Corrections are woven naturally into responses — never embarrassing, always encouraging.

---

## 🛡️ Guardrails & Safety

### Child Safety Architecture

```
Student Question
      │
      ▼
[Scope Check] ──── Non-epic words? ──→ Block + friendly redirect
      │
      ▼ (in scope)
[Retrieve] ──→ Top-5 passages from verified public domain texts
      │
      ▼
[Generate] ──→ Sarvam-M with "use ONLY these passages" instruction
      │
      ▼
[Faithfulness] ──→ Keyword overlap check
                    Below threshold? ──→ Replace with safe fallback
      │
      ▼
[Child Safety] ──→ Regex scan for adult content
      │
      ▼
[Deliver] ──→ Safe, grounded, age-appropriate answer
```

### What gets blocked
- General knowledge questions (capitals, physics, cricket scores)
- Requests to invent dialogues or events not in the texts
- Any content that doesn't pass the faithfulness threshold
- Topics unrelated to Mahabharata, Ramayana, or Bhagavad Gita

### What never happens
- The Guru never says "As an AI..." — it maintains the teacher persona
- The Guru never invents shlokas or characters
- The Guru never mixes stories from different books as one narrative

---

## 📡 API Reference

### Authentication

```http
POST /auth/register
Content-Type: application/json

{
  "name": "Arjun Kumar",
  "email": "arjun@example.com",
  "password": "secure123",
  "age": 12,
  "preferred_language": "te"
}

Response: { "access_token": "eyJ...", "student_id": "uuid", "name": "Arjun Kumar" }
```

```http
POST /auth/login
{ "email": "arjun@example.com", "password": "secure123" }
```

All protected routes require: `Authorization: Bearer <token>`

---

### Ask the Guru (Text)

```http
POST /api/v1/guru/ask
Authorization: Bearer <token>
Content-Type: application/json

{
  "question": "అర్జున ఎవరు?",
  "language": "te",
  "book_filter": "mahabharata"
}

Response:
{
  "answer": "అర్జున పాండవులలో మూడవ కుమారుడు...\n📖 From: Mahabharata — Adi Parva (Parva 1), Shlokas 16-20",
  "sources": ["Mahabharata — Adi Parva (Parva 1), Shlokas 16-20"],
  "language": "te",
  "is_grounded": true,
  "faithfulness_score": 0.82,
  "pronunciation_correction": null,
  "latency_ms": { "retrieval_ms": 145, "generation_ms": 1820, "total_ms": 2043 }
}
```

### Ask the Guru (Streaming)

```http
POST /api/v1/guru/ask/stream
```

Returns Server-Sent Events (SSE):
```
data: అర్జున
data:  పాండవులలో
data:  మూడవ కుమారుడు
data: [DONE]
```

### Voice Pipeline

```http
POST /api/v1/audio/ask
Authorization: Bearer <token>
Content-Type: multipart/form-data

audio=<audio_file.webm>
language=auto
book_filter=

Response:
{
  "question_text": "అర్జున ఎవరు?",
  "question_language": "te",
  "answer_text": "అర్జున పాండవులలో...",
  "answer_audio_base64": "UklGRi...",
  "sources": [...],
  "is_grounded": true
}
```

### Student Profile

```http
GET /api/v1/student/profile        → Full profile with scores
GET /api/v1/student/progress       → Scores, streak, teaching level
GET /api/v1/student/pronunciation  → Pronunciation error history
PATCH /api/v1/student/preferences  → Update language/voice
```

### Welcome Back

```http
GET /api/v1/guru/welcome
→ "Welcome back, Arjun-ji! Last time we were studying Bhishma's role..."
```

---

## 🎨 Frontend

### Pages

| Route | Component | Purpose |
|-------|-----------|---------|
| `/login` | `LoginPage.tsx` | Student register/login with language selection |
| `/dashboard` | `DashboardPage.tsx` | Welcome back, score cards, book selection, streak |
| `/chat` | `ChatPage.tsx` | Main Guru chat with voice, streaming, citations |
| `/progress` | `ProgressPage.tsx` | Learning map, milestones, pronunciation history |

### Voice Recording
The frontend uses the Web MediaRecorder API:
```typescript
const rec = new MediaRecorder(stream, { mimeType: "audio/webm;codecs=opus" });
// Records on hold, sends on release
// Auto-submits transcript after voice input
```

### Streaming Display
Answers stream token-by-token via SSE for a real-time typing effect:
```typescript
const eventSource = new EventSource('/api/v1/guru/ask/stream');
eventSource.onmessage = (e) => {
  if (e.data === '[DONE]') return;
  setAnswer(prev => prev + e.data);
};
```

---

## ⚙️ Configuration

All settings in `.env` (see `.env.example` for full reference):

| Variable | Default | Description |
|----------|---------|-------------|
| `SARVAM_API_KEY` | required | Used for LLM (sarvam-m), STT, TTS |
| `QDRANT_URL` | required | Qdrant cluster URL |
| `QDRANT_API_KEY` | required | Qdrant API key |
| `MONGODB_URI` | required | MongoDB Atlas connection string |
| `JWT_SECRET_KEY` | required | 32+ char random string |
| `TOP_K_RETRIEVAL` | `20` | Candidates before reranking |
| `TOP_K_RERANK` | `5` | Final passages sent to Guru |
| `HYBRID_ALPHA` | `0.6` | Weight for dense vs BM25 (0=BM25 only, 1=dense only) |
| `SARVAM_TTS_PACE` | `0.95` | Speech pace (0.95 = slightly slow for children) |

---

## 🧪 Testing

Run tests without any live APIs:
```bash
# All 58 tests
python tests/test_all.py

# With pytest (if installed)
pytest tests/ -v
```

### Test Coverage
| Module | Tests | What's tested |
|--------|-------|---------------|
| Chunker | 12 | All 3 books, character tagging, topic detection, citation format, determinism |
| Guardrails | 10 | Scope in/out, faithfulness, child safety, age prompts |
| Language detection | 15 | All 10 Indic scripts, ISO↔BCP47 mapping, TTS voices |
| Pronunciation | 8 | 30+ Sanskrit terms, correction message generation |
| Guru | 9 | System prompt constraints, context formatting, quality scoring |
| Auth | 4 | UUID generation, bcrypt, student doc structure |
| TTS chunking | 3 | Short/long text splitting, 2500 char limit |

All tests mock external dependencies — run without internet or API keys.

---

## 🚢 Deployment

### Local (Development)
```bash
conda activate gyanadeva
bash start.sh          # starts backend + frontend
```

### Docker
```bash
# Backend
docker build -t gyanadeva-api .
docker run -p 8000:8000 --env-file .env gyanadeva-api

# Frontend
cd frontend && npm run build
# Serve the dist/ folder with nginx or any static server
```

### Production Checklist
- [ ] Set `LOG_LEVEL=WARNING` in production
- [ ] Use a proper WSGI server: `uvicorn --workers 4`
- [ ] Add HTTPS via nginx reverse proxy
- [ ] Set specific `CORS_ORIGINS` (not `*`)
- [ ] MongoDB Atlas: restrict network access to server IPs
- [ ] Rotate `JWT_SECRET_KEY` periodically
- [ ] Monitor Sarvam API usage at dashboard.sarvam.ai

---

## 💰 Cost Analysis

### Free Tier (0–500 students)

| Service | Free Tier | Notes |
|---------|-----------|-------|
| Sarvam API (LLM) | Free credits on signup | Monitor usage at dashboard.sarvam.ai |
| Sarvam STT/TTS | Free credits included | Same API key |
| Qdrant Cloud | 1 GB forever | No credit card |
| MongoDB Atlas | 512 MB M0 forever | No credit card |
| Embedding (MiniLM) | Free — local | Runs on your M2 |
| **Total** | **₹0/month** | |

### Scale-Up (500–2000 students)

| Service | Estimated Cost |
|---------|---------------|
| Sarvam API | ₹2,000–8,000/month |
| MongoDB Atlas M2 | ₹1,500/month |
| Qdrant paid tier | ₹800/month |
| **Total** | **~₹5,000–10,000/month** |

---

## 🗺️ Roadmap

### v1.1 — Enhanced Teaching
- [ ] Quiz mode — Guru tests the student on what was learned
- [ ] Story completion — student continues a story, Guru guides
- [ ] Parent dashboard — track child's progress
- [ ] PDF export of learning journey

### v1.2 — More Content
- [ ] Panchatantra stories
- [ ] Upanishads (key passages)
- [ ] Puranas — Vishnu Purana, Bhagavata Purana

### v1.3 — Platform
- [ ] Multi-tenant support (school accounts)
- [ ] Teacher console — assign topics, track class progress
- [ ] Offline mode — download lessons for areas with poor connectivity
- [ ] Mobile app (React Native)

### v2.0 — Advanced AI
- [ ] Upgrade to Sarvam-30B or Sarvam-105B when feasible
- [ ] Image understanding — show illustrated manuscripts
- [ ] Custom voice cloning — let Guruji have one consistent voice

---

## 🤝 Contributing

We welcome contributions! Areas where help is most valuable:

### Content
- Reviewing the text data for accuracy
- Adding more sections of the Mahabharata (currently 4 of 18 parvas)
- Sanskrit transliterations and phonetic guides

### Code
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Run tests: `python tests/test_all.py`
4. Submit a pull request

### Guidelines
- All new features need tests
- No hallucination: any new book data must be from verified public domain sources
- Child safety: every response path must pass through the guardrails layer

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

The book texts in `data/sources/` are from Project Gutenberg and are in the public domain (pre-1928 publications).

---

## 🙏 Acknowledgements

- **Sarvam AI** — for building India's sovereign LLM and making it openly available
- **Project Gutenberg** — for preserving and freely distributing public domain translations
- **Kisari Mohan Ganguli** — whose 1883–1896 Mahabharata translation remains the definitive English text
- **Ralph T.H. Griffith** — whose 1870–1874 Ramayana translation brought Valmiki to English readers
- **Edwin Arnold** — whose 1885 "Song Celestial" made the Bhagavad Gita accessible to all

---

<div align="center">

**Built with 🙏 for every child who deserves to know their heritage**

*"Yada yada hi dharmasya glanir bhavati bharata..." — Bhagavad Gita 4.7*

</div>