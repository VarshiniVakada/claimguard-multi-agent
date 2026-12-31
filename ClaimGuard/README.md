# ClaimGuard

**AI-Powered Consumer Claim Assessment & Evidence Verification System**

ClaimGuard is a final-year major project built with the **MERN stack** (`MongoDB`, `Express.js`, `React.js`, `Node.js`) and a **Python + FastAPI** AI/NLP microservice powered by **PyMuPDF**, **python-docx**, **Sentence Transformers**, **FAISS**, **Natural Language Inference (NLI)**, and **Ollama** (local, free, offline LLM).

## Main Research Contribution: Evidence Sufficiency Gateway

The system compares three approaches on the exact same consumer complaint:
1. **Ordinary LLM (No Retrieval)** — Generates an assessment from the complaint text alone.
2. **Basic RAG Pipeline** — Retrieves similar document chunks using Sentence Transformers + FAISS and feeds them to the LLM.
3. **Complete ClaimGuard** — Adds evidence ranking, source reliability scoring, NLI contradiction detection, and the **Evidence Sufficiency Gateway** (`SUFFICIENT`, `PARTIAL`, `CONTRADICTORY`, `INSUFFICIENT`).

## Folder Structure

```text
ClaimGuard/
├── frontend/                  # React.js (Vite) web application
├── backend/                   # Node.js + Express.js REST API
│   ├── src/
│   │   ├── config/            # DB and app configuration
│   │   ├── models/            # Mongoose schemas
│   │   ├── controllers/       # Request handlers
│   │   ├── routes/            # Express route definitions
│   │   ├── middleware/        # Auth, upload, error middleware
│   │   └── services/          # AI microservice client & helpers
│   └── uploads/               # Uploaded PDF / DOCX consumer documents
├── ai-service/                # Python + FastAPI AI/NLP microservice
│   ├── app/
│   │   ├── routes/            # FastAPI endpoints
│   │   ├── services/          # Extraction, embeddings, FAISS, reliability, NLI, Ollama
│   │   ├── models/            # Pydantic request/response schemas
│   │   ├── pipelines/         # Approach 1, Approach 2, Approach 3 pipelines
│   │   └── utils/             # Shared helpers
│   └── vector_store/          # Local FAISS indexes
├── sample-data/
│   ├── documents/             # Sample PDF/DOCX evidence files
│   └── complaints/            # Sample complaint JSON test cases
└── docs/                      # Architecture notes & evaluation results
```

## Service Ports (Planned)

| Component | Technology | Default URL |
|---|---|---|
| Frontend | React.js (Vite) | `http://localhost:5173` |
| Backend API | Node.js + Express | `http://localhost:5000` |
| AI Service | Python + FastAPI | `http://localhost:8000` |
| Local LLM | Ollama | `http://localhost:11434` |
| Database | MongoDB Atlas | Cloud URI in `backend/.env` |

## Current Progress

- [x] Phase 1: Folder structure, `.gitignore`, README, and environment setup
- [x] Phase 2: Backend Express + MongoDB Atlas foundation
- [x] Phase 3: Authentication (JWT + bcrypt)
- [x] Phase 4: Complaints & Document Upload API
- [x] Phase 5: Python FastAPI & Document Extraction
- [x] Phase 6: Claim Extraction, Embeddings & FAISS (Basic RAG)
- [x] Phase 7: Reliability, NLI Contradiction Detection & Evidence Sufficiency Gateway
- [x] Phase 8: Backend ↔ AI Integration & 3-Approach Comparison
- [ ] Phase 9: React.js Frontend & Comparison UI
- [ ] Phase 10: Evaluation Dataset, Metrics & Testing
