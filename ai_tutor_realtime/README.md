# StudyMate — Real-time AI Tutor

A minimal FastAPI application with static browser files. There is no Node, Vite, Next.js, database, login, or paid API requirement.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENROUTER_API_KEY for general-topic LLM + photo OCR
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000. Without an OpenRouter key, the verified SymPy equation lesson and the text tutor shell still work. Add a free OpenRouter key for general-subject lessons and photo OCR. The configured default is `openrouter/free`; the backend calls only `/chat/completions`.

## Architecture

- `backend/main.py`: FastAPI JSON APIs, OpenRouter chat-completions/OCR, Edge TTS WebSockets, lesson WebSocket state machine.
- `backend/solver.py`: restricted SymPy equation solver, graph intersection calculation, AST-validated 3-second Python subprocess, verified lesson builder, position state.
- `frontend/index.html`, `frontend/app.js`, `frontend/styles.css`: plain static HTML/CSS/JS with CDN KaTeX, JSXGraph and Mermaid; drawing uses native canvas.
- Voice input uses browser SpeechRecognition and RMS microphone energy for barge-in. Browser speechSynthesis is the TTS fallback.

## Verification

```bash
pytest -q
```

The sandbox is a restricted subprocess with an AST allowlist and timeout, not a hardened operating-system container. Do not expose it to untrusted public traffic without additional OS-level isolation (e.g. seccomp/container limits).

## Limits

OpenRouter free-model availability and Edge TTS require internet access. Browser speech recognition support varies by browser and operating system. Offline fallback speech requires an installed browser voice. The deterministic SymPy fallback covers one-variable polynomial equations, derivatives and indefinite integrals; broader subjects use the configured free LLM when available.
