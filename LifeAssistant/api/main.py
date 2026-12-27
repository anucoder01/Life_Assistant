# api/main.py — optimized for low latency

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import shutil
import uuid
import traceback
import json
import re
import secrets
import time
import io
import zipfile
import tempfile
import sqlite3

from config import FACES_DIR, UPLOADS_DIR
from embeddings.vector_store import VectorStore
from memory.long_term_memory import MemoryStore
from retriever.retriever import Retriever
from llm.generator import LLMGenerator
from decision.decision_support import DecisionSupport
from ingest.pdf_loader import load_pdf
from ingest.note_loader import load_note
from ingest.schedule_loader import load_schedule

app = FastAPI(title="Life Assistant API", version="3.1.0")

_allowed_origins = [o.strip() for o in os.getenv("LIFEASSISTANT_ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5500,http://localhost:5500").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_allowed_origins, allow_credentials=True, allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["Content-Type", "Authorization", "X-Username"])
MAX_UPLOAD_BYTES = int(os.getenv("LIFEASSISTANT_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
MAX_BACKUP_BYTES = int(os.getenv("LIFEASSISTANT_MAX_BACKUP_BYTES", str(100 * 1024 * 1024)))
ALLOW_DEV_BYPASS = os.getenv("LIFEASSISTANT_ALLOW_DEV_BYPASS", "0").lower() in {"1", "true", "yes"}
_sessions = {}
SESSION_SECONDS = 8 * 60 * 60
ALLOWED_EXTENSIONS = {"pdf", "txt", "md", "json", "docx", "csv", "ics"}

memory_store = MemoryStore()
llm = LLMGenerator()

@app.middleware("http")
async def require_session(request: Request, call_next):
    if request.method == "OPTIONS" or request.url.path in {"/health", "/"} or request.url.path.startswith("/auth/"):
        return await call_next(request)
    token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    username = request.headers.get("X-Username", "").strip().lower()
    session = _sessions.get(token)
    if not session or session["expires"] < time.time() or session["username"] != username:
        return JSONResponse(status_code=401, content={"detail": "Session expired or invalid. Please authenticate again."})
    return await call_next(request)
_vector_stores = {}


def normalize(username: str) -> str:
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]{1,40}", username):
        raise HTTPException(status_code=400, detail="Username must contain only letters, numbers, underscores, or hyphens.")
    return username


def get_vector_store(username: str) -> VectorStore:
    username = normalize(username)
    if username not in _vector_stores:
        _vector_stores[username] = VectorStore(username)
    return _vector_stores[username]


# ── Pre-warm DeepFace at startup ──────────────────────────
# This loads FaceNet model into memory when server starts,
# so the FIRST face scan is fast instead of taking 3+ seconds.
@app.on_event("startup")
async def startup_event():
    print("\nPre-warming face recognition model...")
    try:
        from face_auth.authenticate import get_model, load_registered_faces
        get_model()           # Load FaceNet into memory
        load_registered_faces()  # Cache face encodings
        print("Face model ready\n")
    except Exception as e:
        print(f"Face model pre-warm failed: {e}\n")


# ── Request models ────────────────────────────────────────

class ChatRequest(BaseModel):
    username: str
    message: str
    conversation_id: Optional[str] = None
    save_to_memory: bool = True
    conversation_history: List[dict] = Field(default_factory=list)

class TaskRequest(BaseModel):
    title: Optional[str] = None
    due_date: Optional[str] = None
    priority: Optional[str] = None
    completed: Optional[bool] = None

class MemoryRequest(BaseModel):
    query: str
    response: str

class PinRequest(BaseModel):
    pinned: bool

class UserSettingsRequest(BaseModel):
    save_to_memory: bool
    minimum_relevance: float
    memory_retention_days: int = 0
    event_reminder_minutes: int = 15
    daily_briefing_time: str = ""

class SourceChunk(BaseModel):
    filename: str
    page: int = None
    text: str
    score: float
    reason: str = ""

class ChatResponse(BaseModel):
    response: str
    sources: List[str]
    source_chunks: List[SourceChunk] = []
    intent: str
    interaction_id: Optional[int] = None

class FaceAuthRequest(BaseModel):
    image_base64: str

class FaceRegisterRequest(BaseModel):
    username: str
    images_base64: List[str]


# ── Face Auth Endpoints ───────────────────────────────────

@app.post("/auth/verify-face")
async def verify_face(request: FaceAuthRequest):
    """Fast browser-based face auth — model pre-loaded at startup."""
    try:
        import time
        t0 = time.time()
        from face_auth.authenticate import authenticate_from_image
        username = authenticate_from_image(request.image_base64)
        elapsed = round((time.time() - t0) * 1000)
        print(f"   Auth took: {elapsed}ms")

        if username:
            token = secrets.token_urlsafe(32)
            _sessions[token] = {"username": normalize(username), "expires": time.time() + SESSION_SECONDS}
            return {"status": "authenticated", "username": normalize(username), "token": token, "expires_in": SESSION_SECONDS, "latency_ms": elapsed}
        raise HTTPException(status_code=401, detail="Face not recognized.")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/auth/dev-session")
async def create_dev_session(request: Request):
    if not ALLOW_DEV_BYPASS:
        raise HTTPException(status_code=403, detail="Development username login is disabled.")
    payload = await request.json()
    username = normalize(str(payload.get("username", "")))
    token = secrets.token_urlsafe(32)
    _sessions[token] = {"username": username, "expires": time.time() + SESSION_SECONDS}
    return {"username": username, "token": token, "expires_in": SESSION_SECONDS}

@app.post("/auth/logout")
async def logout_session(request: Request):
    token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    _sessions.pop(token, None)
    return {"status": "success"}

@app.post("/auth/register-browser")
async def register_face_browser(request: FaceRegisterRequest):
    try:
        from face_auth.register_face import register_from_images
        username = normalize(request.username)
        result = register_from_images(username, request.images_base64)
        if result["success"]:
            return result
        raise HTTPException(status_code=400, detail=result["message"])
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/auth/registered-users")
async def get_registered_users():
    from config import FACES_DIR
    users = [f.stem for f in FACES_DIR.glob("*.npy")]
    return {"registered_users": users}


@app.post("/auth/authenticate")
async def authenticate():
    """Legacy webcam auth."""
    try:
        from face_auth.authenticate import authenticate as face_auth
        username = face_auth(timeout_seconds=15)
        if username:
            return {"status": "authenticated", "username": username}
        raise HTTPException(status_code=401, detail="Face not recognized.")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Serve Uploaded Files ──────────────────────────────────

@app.get("/files/{username}/{filename}")
async def get_uploaded_file(username: str, filename: str):
    username = normalize(username)
    filename = os.path.basename(filename)  # security: prevent path traversal
    file_path = UPLOADS_DIR / username / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)


# ── Ingest ────────────────────────────────────────────────

@app.post("/ingest")
async def ingest_file(username: str = Form(...), file: UploadFile = File(...)):
    username = normalize(username)
    filename = os.path.basename(file.filename or "").strip()
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if not filename or suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Supported file types: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024*1024)} MB upload limit.")
    user_dir = UPLOADS_DIR / username
    user_dir.mkdir(parents=True, exist_ok=True)
    file_path = user_dir / filename
    try:
        file_path.write_bytes(content)
        documents = _load_documents(file_path, suffix, content, username)
        vs = get_vector_store(username)
        vs.delete_source(filename)
        count = vs.add_documents(documents)
        if suffix == "json":
            memory_store.replace_schedule_events(username, filename, _parse_schedule_events(content))
        return {"status": "success", "filename": filename, "chunks_ingested": count, "status_detail": "indexed"}
    except HTTPException: raise
    except Exception as e:
        file_path.unlink(missing_ok=True)
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Could not process {filename}: {e}")


def _text_documents(text: str, filename: str, username: str, file_type: str, source_path=None):
    from ingest.pdf_loader import chunk_text
    chunks = chunk_text(text)
    timestamp = os.path.getmtime(source_path or (UPLOADS_DIR / username / filename))
    return [{"text": chunk, "metadata": {"source": filename, "type": file_type, "user": username, "chunk_id": i, "total_chunks": len(chunks), "timestamp": timestamp}} for i, chunk in enumerate(chunks)]


def _load_documents(file_path, suffix: str, content: bytes, username: str):
    filename = os.path.basename(file_path)
    if suffix == "pdf": return load_pdf(str(file_path), username)
    if suffix in {"txt", "md"}: return load_note(str(file_path), username)
    if suffix == "json": return load_schedule(str(file_path), username)
    if suffix == "docx":
        from docx import Document
        return _text_documents("\n".join(p.text for p in Document(str(file_path)).paragraphs), filename, username, "docx", file_path)
    if suffix == "csv":
        import csv
        with open(file_path, encoding="utf-8-sig", newline="") as handle:
            text = "\n".join(", ".join(row) for row in csv.reader(handle))
        return _text_documents(text, filename, username, "csv", file_path)
    from icalendar import Calendar
    calendar = Calendar.from_ical(content)
    lines = [f"{e.get('summary', 'Event')} | {e.get('dtstart')} | {e.get('dtend', '')} | {e.get('description', '')}" for e in calendar.walk("VEVENT")]
    return _text_documents("\n".join(lines), filename, username, "calendar", file_path)


def _parse_schedule_events(content: bytes):
    data = json.loads(content.decode("utf-8-sig"))
    items = data.get("schedule", data if isinstance(data, list) else []) if isinstance(data, (dict, list)) else []
    events = []
    for item in items:
        if not isinstance(item, dict):
            continue
        date = str(item.get("date", ""))[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        events.append({"date": date, "time": str(item.get("time", "")),
                       "title": str(item.get("task") or item.get("title") or item.get("event") or "Schedule event"),
                       "details": json.dumps(item, ensure_ascii=False)})
    return events

@app.delete("/sources/{username}/{filename}")
async def delete_source(username: str, filename: str):
    username, filename = normalize(username), os.path.basename(filename)
    path = UPLOADS_DIR / username / filename
    removed = get_vector_store(username).delete_source(filename)
    path.unlink(missing_ok=True)
    memory_store.delete_schedule_source(username, filename)
    return {"status": "success", "filename": filename, "chunks_removed": removed}

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def event_generator():
        import time
        t0 = time.time()
        try:
            username = normalize(request.username)
            query = request.message
            conversation_id = request.conversation_id or str(uuid.uuid4())

            # Decision support
            decision = DecisionSupport(username)
            decision_result = decision.process(query)
            enriched_query = decision_result["enriched_query"]

            # Retrieve ONCE — fixed the double retrieval bug
            vs = get_vector_store(username)
            retriever = Retriever(username, vs, memory_store)
            preferences = memory_store.get_user_preferences(username)
            retrieved = retriever.retrieve(enriched_query, minimum_relevance=preferences["minimum_relevance"])  # single call
            context = retriever.build_context_from_retrieved(retrieved)
            if not retrieved["sources"]:
                context += "\n\nNo personal document matched this question strongly. State clearly that you could not find it in the user's documents and ask whether they want a general answer."
            sources = retrieved["sources"]

            print(f"   Retrieval: {round((time.time()-t0)*1000)}ms | "
                  f"Context: {len(context)} chars | Sources: {sources}")

            # Extract source chunks for frontend preview
            source_chunks = []
            for r in retrieved.get("raw_results", []):
                if r.get("adjusted_score", r["relevance_score"]) >= retrieved.get("minimum_relevance", 0.35):
                    source_chunks.append({
                        "filename": r["metadata"].get("source", "unknown"),
                        "page": r["metadata"].get("page"),
                        "text": r.get("text", ""),
                        "score": round(r.get("adjusted_score", r["relevance_score"]), 3),
                        "reason": f"Matched this query with relevance {r.get('adjusted_score', r['relevance_score']):.3f}; minimum is {retrieved['minimum_relevance']:.2f}."
                    })

            # Send sources immediately
            yield f"data: {json.dumps({'type': 'sources', 'data': sources, 'chunks': source_chunks, 'intent': decision_result['intent']})}\n\n"
            history = [dict(m) for m in request.conversation_history]
            full_response = ""

            for chunk in llm.generate_stream(
                query=enriched_query, context=context,
                username=username, conversation_history=history
            ):
                full_response += chunk
                yield f"data: {json.dumps({'type': 'chunk', 'text': chunk})}\n\n"

            # Save to memory
            interaction_id = None
            if request.save_to_memory and preferences["save_to_memory"]:
                interaction_id = memory_store.save_interaction(
                    username=username, query=query, response=full_response,
                    tags=[decision_result["intent"]], session_id=conversation_id
                )
            memory_store.save_conversation(username, conversation_id, query, query, full_response)

            total = round((time.time() - t0) * 1000)
            print(f"   Total response time: {total}ms")

            yield f"data: {json.dumps({'type': 'done', 'interaction_id': interaction_id, 'conversation_id': conversation_id})}\n\n"

        except Exception as e:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        username = normalize(request.username)
        query = request.message
        conversation_id = request.conversation_id or str(uuid.uuid4())

        decision = DecisionSupport(username)
        decision_result = decision.process(query)
        enriched_query = decision_result["enriched_query"]

        vs = get_vector_store(username)
        retriever = Retriever(username, vs, memory_store)
        preferences = memory_store.get_user_preferences(username)
        retrieved = retriever.retrieve(enriched_query, minimum_relevance=preferences["minimum_relevance"])
        context = retriever.build_context_from_retrieved(retrieved)
        if not retrieved["sources"]:
            context += "\n\nNo personal document matched this question strongly. State clearly that you could not find it in the user's documents and ask whether they want a general answer."
        sources = retrieved["sources"]

        history = [dict(m) for m in request.conversation_history]
        response_text = llm.generate(
            query=enriched_query, context=context,
            username=username, conversation_history=history
        )

        interaction_id = None
        if request.save_to_memory and preferences["save_to_memory"]:
            interaction_id = memory_store.save_interaction(
                username=username, query=query, response=response_text,
                tags=[decision_result["intent"]], session_id=conversation_id
            )
        memory_store.save_conversation(username, conversation_id, query, query, response_text)

        source_chunks = []
        for r in retrieved.get("raw_results", []):
            if r.get("adjusted_score", r["relevance_score"]) >= retrieved.get("minimum_relevance", 0.35):
                source_chunks.append({
                    "filename": r["metadata"].get("source", "unknown"),
                    "page": r["metadata"].get("page"),
                    "text": r.get("text", ""),
                    "score": round(r.get("adjusted_score", r["relevance_score"]), 3),
                    "reason": f"Matched this query with relevance {r.get('adjusted_score', r['relevance_score']):.3f}; minimum is {retrieved['minimum_relevance']:.2f}."
                })

        return ChatResponse(
            response=response_text, sources=sources,
            source_chunks=source_chunks,
            intent=decision_result["intent"], interaction_id=interaction_id
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")


# ── Other endpoints ───────────────────────────────────────

@app.get("/debug/{username}")
async def debug_user(username: str):
    username = normalize(username)
    vs = get_vector_store(username)
    count = vs.collection.count()
    test_results = vs.query("summary overview experience skills", top_k=3)
    return {
        "username": username, "total_chunks": count,
        "sources": vs.get_sources(),
        "test_retrieval": [
            {"score": round(r["relevance_score"], 3),
             "source": r["metadata"].get("source"),
             "text_preview": r["text"][:100]}
            for r in test_results
        ]
    }

@app.get("/memory/{username}")
async def get_memory(username: str, limit: int = 20):
    username = normalize(username)
    return {
        "memories": memory_store.get_recent_memories(username, limit=limit),
        "summary": memory_store.get_memory_summary(username)
    }

@app.get("/settings/{username}")
async def get_user_settings(username: str):
    return {"settings": memory_store.get_user_preferences(normalize(username))}

@app.put("/settings/{username}")
async def update_user_settings(username: str, request: UserSettingsRequest):
    username = normalize(username)
    if not 0.0 <= request.minimum_relevance <= 1.0:
        raise HTTPException(status_code=400, detail="Minimum relevance must be between 0 and 1.")
    if not 0 <= request.memory_retention_days <= 36500:
        raise HTTPException(status_code=400, detail="Memory retention must be 0 (unlimited) or a positive number of days.")
    if not 0 <= request.event_reminder_minutes <= 1440:
        raise HTTPException(status_code=400, detail="Calendar reminder lead time must be between 0 and 1440 minutes.")
    if request.daily_briefing_time and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", request.daily_briefing_time):
        raise HTTPException(status_code=400, detail="Daily briefing time must use 24-hour HH:MM format, or be blank to disable it.")
    settings = memory_store.update_user_preferences(username, request.save_to_memory,
        request.minimum_relevance, request.memory_retention_days,
        request.event_reminder_minutes, request.daily_briefing_time)
    pruned = memory_store.prune_expired_memories(username)
    return {"settings": settings, "expired_memories_removed": pruned}

@app.get("/diagnostics/ocr")
async def ocr_diagnostics():
    executable = shutil.which("tesseract")
    try:
        import pytesseract
        try:
            version = str(pytesseract.get_tesseract_version())
            available = True
        except Exception as exc:
            version = None
            available = False
            error = str(exc)
        else:
            error = None
        return {"ready": available, "python_package": True,
                "executable": executable or pytesseract.pytesseract.tesseract_cmd,
                "version": version, "error": error,
                "help": "Install the Tesseract application and add it to PATH, or configure pytesseract.pytesseract.tesseract_cmd."}
    except ImportError:
        return {"ready": False, "python_package": False, "executable": executable,
                "version": None, "error": "The pytesseract Python package is not installed.",
                "help": "Install project requirements and the Tesseract application."}

@app.get("/diagnostics/{username}")
async def system_diagnostics(username: str):
    username = normalize(username)
    try:
        with sqlite3.connect(memory_store.db_path) as conn:
            conn.execute("SELECT 1").fetchone()
        database = {"ready": True}
    except Exception as exc:
        database = {"ready": False, "error": str(exc)}
    try:
        store = get_vector_store(username)
        vector_db = {"ready": True, "chunks": store.collection.count(), "sources": len(store.get_sources())}
    except Exception as exc:
        vector_db = {"ready": False, "error": str(exc)}
    preferences = memory_store.get_user_preferences(username)
    ocr = await ocr_diagnostics()
    return {"database": database, "vector_store": vector_db, "ocr": ocr,
            "face_auth": {"registered": (FACES_DIR / f"{username}.npy").is_file()},
            "llm": {"configured": bool(llm.providers), "providers": [name for name, _ in llm.providers]},
            "retrieval": {"minimum_relevance": preferences["minimum_relevance"]}}

@app.delete("/memory/{username}")
async def clear_memory(username: str):
    memory_store.clear_user_memory(normalize(username))
    return {"status": "success"}

@app.get("/sources/{username}")
async def get_sources(username: str):
    username = normalize(username)
    vs = get_vector_store(username)
    return {"username": username, "sources": vs.get_sources()}

@app.get("/conversations/{username}")
async def conversations(username: str): return {"conversations": memory_store.list_conversations(normalize(username))}

@app.get("/conversations/{username}/{conversation_id}")
async def conversation_detail(username: str, conversation_id: str): return {"conversation_id": conversation_id, "messages": memory_store.get_conversation(normalize(username), conversation_id)}

@app.delete("/conversations/{username}/{conversation_id}")
async def remove_conversation(username: str, conversation_id: str):
    memory_store.delete_conversation(normalize(username), conversation_id)
    return {"status": "success"}

@app.put("/memory/{username}/{memory_id}")
async def edit_memory(username: str, memory_id: int, request: MemoryRequest):
    if not memory_store.update_memory(normalize(username), memory_id, request.query, request.response): raise HTTPException(status_code=404, detail="Memory not found")
    return {"status": "success"}

@app.put("/memory/{username}/{memory_id}/pin")
async def pin_memory(username: str, memory_id: int, request: PinRequest):
    if not memory_store.set_memory_pinned(normalize(username), memory_id, request.pinned): raise HTTPException(status_code=404, detail="Memory not found")
    return {"status": "success", "pinned": request.pinned}

@app.delete("/memory/{username}/{memory_id}")
async def remove_memory(username: str, memory_id: int):
    if not memory_store.delete_memory(normalize(username), memory_id): raise HTTPException(status_code=404, detail="Memory not found")
    return {"status": "success"}

@app.get("/tasks/{username}")
async def tasks(username: str): return {"tasks": memory_store.list_tasks(normalize(username))}

@app.post("/tasks/{username}")
async def create_task(username: str, request: TaskRequest):
    if not request.title or not request.title.strip(): raise HTTPException(status_code=400, detail="Task title cannot be empty.")
    if request.priority not in {None, "low", "medium", "high"}: raise HTTPException(status_code=400, detail="Priority must be low, medium, or high.")
    return {"id": memory_store.add_task(normalize(username), request.title.strip(), request.due_date or "", request.priority or "medium"), "status": "success"}

@app.put("/tasks/{username}/{task_id}")
async def update_task(username: str, task_id: int, request: TaskRequest):
    username = normalize(username)
    if request.title is not None and not request.title.strip(): raise HTTPException(status_code=400, detail="Task title cannot be empty.")
    if request.priority is not None and request.priority not in {"low", "medium", "high"}: raise HTTPException(status_code=400, detail="Priority must be low, medium, or high.")
    if not memory_store.update_task(username, task_id, request.completed,
                                    request.title.strip() if request.title is not None else None,
                                    request.due_date, request.priority): raise HTTPException(status_code=404, detail="Task not found")
    return {"status": "success"}

@app.delete("/tasks/{username}/{task_id}")
async def remove_task(username: str, task_id: int):
    if not memory_store.delete_task(normalize(username), task_id): raise HTTPException(status_code=404, detail="Task not found")
    return {"status": "success"}

@app.get("/calendar/{username}")
async def calendar_events(username: str, start: Optional[str] = None, end: Optional[str] = None):
    username = normalize(username)
    events = []
    for task in memory_store.list_tasks(username):
        if task.get("due_date"):
            events.append({"id": f"task-{task['id']}", "title": task["title"], "date": task["due_date"][:10], "kind": "task", "priority": task.get("priority", "medium"), "completed": bool(task.get("completed"))})
    for event in memory_store.list_schedule_events(username):
        events.append({"id": f"schedule-{event['id']}", "title": event["title"], "date": event["event_date"], "time": event["event_time"], "kind": "event", "source": event["source"]})
    user_dir = UPLOADS_DIR / username
    if user_dir.exists():
        for path in user_dir.glob("*.ics"):
            try:
                from icalendar import Calendar
                for event in Calendar.from_ical(path.read_bytes()).walk("VEVENT"):
                    start_value = event.decoded("DTSTART")
                    local_start = start_value.astimezone() if getattr(start_value, "tzinfo", None) else start_value
                    event_date = local_start.date().isoformat() if hasattr(local_start, "date") else str(local_start)[:10]
                    event_time = local_start.strftime("%H:%M") if hasattr(local_start, "hour") else ""
                    events.append({"id": f"ics-{path.name}-{event.get('uid', event_date)}", "title": str(event.get("summary", "Calendar event")), "date": event_date, "time": event_time, "kind": "event", "source": path.name})
            except Exception:
                continue
    if start: events = [e for e in events if e["date"] >= start]
    if end: events = [e for e in events if e["date"] <= end]
    return {"events": sorted(events, key=lambda e: (e["date"], e["title"]))}

@app.get("/briefing/{username}")
async def daily_briefing(username: str):
    username = normalize(username)
    today = time.strftime("%Y-%m-%d")
    tasks = [t for t in memory_store.list_tasks(username) if t.get("due_date", "")[:10] == today and not t.get("completed")]
    events = [e for e in memory_store.list_schedule_events(username) if e["event_date"] == today]
    return {"date": today, "tasks_due": tasks, "events": events,
            "open_task_count": sum(not t.get("completed") for t in memory_store.list_tasks(username)),
            "document_count": len(get_vector_store(username).get_sources())}

@app.get("/export/{username}")
async def export_user_data(username: str, include_files: bool = False):
    username = normalize(username)
    data = memory_store.export_user_data(username)
    data["sources"] = get_vector_store(username).get_sources()
    if not include_files:
        return data
    archive = io.BytesIO()
    user_dir = UPLOADS_DIR / username
    included_files = []
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("lifeassistant-backup.json", json.dumps(data, ensure_ascii=False, indent=2))
        if user_dir.exists():
            for path in user_dir.iterdir():
                if path.is_file() and path.name == os.path.basename(path.name):
                    bundle.write(path, f"documents/{path.name}")
                    included_files.append(path.name)
    archive.seek(0)
    return StreamingResponse(archive, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{username}-lifeassistant-export.zip"',
                 "X-Exported-Files": str(len(included_files))})

@app.post("/restore/{username}")
async def restore_user_backup(username: str, file: UploadFile = File(...)):
    username = normalize(username)
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Choose a LifeAssistant ZIP backup.")
    raw_archive = await file.read(MAX_BACKUP_BYTES + 1)
    if len(raw_archive) > MAX_BACKUP_BYTES:
        raise HTTPException(status_code=413, detail="Backup exceeds the configured upload limit.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw_archive))
        infos = archive.infolist()
        if len(infos) > 501 or sum(i.file_size for i in infos) > 300 * 1024 * 1024:
            raise ValueError("Backup contains too many or too much uncompressed data.")
        names = [i.filename for i in infos]
        if names.count("lifeassistant-backup.json") != 1:
            raise ValueError("Backup manifest is missing or duplicated.")
        payload = json.loads(archive.read("lifeassistant-backup.json").decode("utf-8"))
        if not isinstance(payload, dict) or any(not isinstance(payload.get(key, []), list)
                for key in ("memories", "conversations", "tasks", "schedule_events")):
            raise ValueError("Backup data has an invalid structure.")
        settings = payload.get("settings", {})
        if not isinstance(settings, dict): raise ValueError("Backup settings have an invalid structure.")
        threshold = float(settings.get("minimum_relevance", 0.35))
        retention = int(settings.get("memory_retention_days", 0))
        event_lead = int(settings.get("event_reminder_minutes", 15))
        briefing_time = str(settings.get("daily_briefing_time", ""))
        if not 0 <= threshold <= 1 or not 0 <= retention <= 36500 or not 0 <= event_lead <= 1440:
            raise ValueError("Backup settings contain out-of-range values.")
        if briefing_time and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", briefing_time):
            raise ValueError("Backup briefing time must use HH:MM format.")
        prepared_files = []
        seen = set()
        with tempfile.TemporaryDirectory(prefix="lifeassistant-restore-") as staging:
            for info in infos:
                if info.filename == "lifeassistant-backup.json": continue
                parts = info.filename.replace("\\", "/").split("/")
                if len(parts) != 2 or parts[0] != "documents" or not parts[1] or parts[1] in {".", ".."}:
                    raise ValueError("Backup contains an unsafe file path.")
                filename = parts[1]
                if filename != os.path.basename(filename) or ":" in filename:
                    raise ValueError("Backup contains an unsafe filename.")
                suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
                if suffix not in ALLOWED_EXTENSIONS or filename.lower() in seen:
                    raise ValueError(f"Unsupported or duplicate file in backup: {filename}")
                seen.add(filename.lower())
                content = archive.read(info)
                staged_path = Path(staging) / filename
                staged_path.write_bytes(content)
                documents = _load_documents(staged_path, suffix, content, username)
                prepared_files.append((filename, content, suffix, documents))
        archive.close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid backup: {exc}") from exc

    store = get_vector_store(username)
    for source in store.get_sources(): store.delete_source(source)
    user_dir = UPLOADS_DIR / username
    shutil.rmtree(user_dir, ignore_errors=True)
    user_dir.mkdir(parents=True, exist_ok=True)
    for filename, content, suffix, documents in prepared_files:
        (user_dir / filename).write_bytes(content)
        if documents: store.add_documents(documents)
        if suffix == "json":
            memory_store.replace_schedule_events(username, filename, _parse_schedule_events(content))
    memory_store.restore_user_data(username, payload)
    return {"status": "restored", "files": len(prepared_files),
            "tasks": len(payload.get("tasks", [])), "memories": len(payload.get("memories", []))}

@app.delete("/account/{username}")
async def delete_user_data(username: str):
    username = normalize(username)
    conversations = memory_store.list_conversations(username)
    for conversation in conversations: memory_store.delete_conversation(username, conversation["id"])
    memory_store.clear_user_memory(username)
    memory_store.clear_schedule_events(username)
    for task in memory_store.list_tasks(username): memory_store.delete_task(username, task["id"])
    store = get_vector_store(username)
    for source in store.get_sources():
        store.delete_source(source)
        memory_store.delete_schedule_source(username, source)
    import shutil as _shutil
    _shutil.rmtree(UPLOADS_DIR / username, ignore_errors=True)
    return {"status": "success"}

@app.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "index.html"))

@app.get("/health")
async def health():
    return {"status": "ok", "model": "groq/llama-3.3-70b",
            "streaming": True, "browser_face_auth": True}

if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT)
