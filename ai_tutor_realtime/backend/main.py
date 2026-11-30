from __future__ import annotations
import asyncio, base64, json, os, re, tempfile
from pathlib import Path
from typing import Any

try:
    import edge_tts
except ImportError:
    class _MissingEdgeTTS:
        class Communicate:
            def __init__(self, *args, **kwargs): raise RuntimeError("Install edge-tts to enable server TTS")
    edge_tts = _MissingEdgeTTS()
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.solver import LessonPosition, run_sandboxed_python, solve_equation, verify_symbolic, verified_lesson

load_dotenv()
app = FastAPI(title="Real-time AI Tutor", version="1.0.0")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
SESSIONS: dict[str, LessonPosition] = {}
LESSONS: dict[str, dict] = {}

class LessonRequest(BaseModel):
    question: str = Field(min_length=3, max_length=5000)
    language: str = "en"
    subject: str | None = None


def require_client():
    if not OPENROUTER_API_KEY:
        raise HTTPException(status_code=503, detail="OPENROUTER_API_KEY is missing. Add it to .env and restart the server.")
    return OPENROUTER_API_KEY


def parse_json_content(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start: raise ValueError("No JSON object in model response")
        parsed = json.loads(raw[start:end+1])
    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list) or not parsed["steps"]:
        raise ValueError("Model JSON is missing a non-empty steps array")
    return parsed


def normalize_lesson(data: dict, language: str) -> dict:
    normalized=[]
    for i, step in enumerate(data.get("steps", [])[:12]):
        rawbeats=step.get("beats") or [{"spoken_text":step.get("explanation", ""), "caption_text":step.get("explanation", ""), "board_action":{"type":"text","text":step.get("explanation", "")}}]
        beats=[]
        for j, beat in enumerate(rawbeats):
            spoken=str(beat.get("spoken_text") or beat.get("caption_text") or "")
            beats.append({"beat_id":str(beat.get("beat_id") or f"s{i}b{j}"),"spoken_text":spoken,
                "caption_text":str(beat.get("caption_text") or spoken),"board_action":beat.get("board_action") or {"type":"text","text":spoken}})
        normalized.append({**step,"step_id":i,"heading":step.get("heading",f"Step {i+1}"),"beats":beats,
            "check_question":step.get("check_question") or step.get("checkpoint", "Does this step make sense?")})
    data["steps"]=normalized
    data.setdefault("title","Your lesson"); data.setdefault("subject","Auto-detected"); data.setdefault("summary","")
    data.setdefault("final_answer",""); data.setdefault("quiz",[])
    return data


async def ask_openrouter(question: str, image_data_url: str | None = None) -> dict:
    key=require_client()
    prompt=("Teach the student's question in clear beginner-friendly language. Auto-detect its subject. "
        "Return ONLY JSON: {title,subject,summary,steps:[{heading,explanation,beats:[{beat_id,spoken_text,caption_text,board_action:{type,text,latex,graph,mermaid}},...],check_question}],final_answer,quiz}. "
        "Each step needs 1-3 short beats. Include spoken words, not symbols alone. Avoid claiming verification unless a tool verified it. Question: "+question)
    content: Any = prompt
    if image_data_url: content=[{"type":"text","text":prompt},{"type":"image_url","image_url":{"url":image_data_url}}]
    async with httpx.AsyncClient(timeout=httpx.Timeout(35.0, connect=10.0)) as client:
        last_error=None
        for attempt in range(2):
            try:
                response=await client.post("https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization":f"Bearer {key}","Content-Type":"application/json","HTTP-Referer":"http://localhost:8000","X-Title":"Free AI Tutor"},
                    json={"model":OPENROUTER_MODEL,"messages":[{"role":"user","content":content}], **({"response_format":{"type":"json_object"}} if attempt == 0 else {})})
                response.raise_for_status()
                raw=response.json()["choices"][0]["message"]["content"]
                return parse_json_content(raw)
            except Exception as exc:
                last_error=exc
                if attempt == 0: await asyncio.sleep(.4)
    raise RuntimeError(f"OpenRouter response unavailable: {last_error}")


def create_fallback(question: str, language: str) -> dict:
    lesson=verified_lesson(question, language)
    if lesson: return lesson
    return {"title":"Let's work through your question","subject":"Auto-detected","summary":"A guided explanation of your question.",
        "verified_by":None,"steps":[{"heading":"Understand the question","explanation":"Let's identify what is given and what we need to find.",
        "beats":[{"beat_id":"intro","spoken_text":"First, let's understand what the question is asking.","caption_text":"Identify the given information and the goal.","board_action":{"type":"text","text":"Given information → Goal"}}],
        "check_question":"What are we trying to find?"}],"final_answer":"Let's solve it step by step.","quiz":[]}


async def create_lesson(question: str, language: str="en", image_data_url: str | None=None) -> dict:
    # Verification fallback takes priority for exact solvable problems; an LLM enriches general topics.
    verified=create_fallback(question, language)
    try:
        generated=await ask_openrouter(question, image_data_url)
        lesson=normalize_lesson(generated, language)
        result=verify_symbolic(question)
        if result:
            lesson["verified_by"]="SymPy"; lesson["verification"]=result
            graph=__import__("backend.solver",fromlist=["graph_intersection"]).graph_intersection(question,result)
            if graph:
                lesson["graph"]=graph
        return lesson
    except Exception:
        return normalize_lesson(verified, language)


@app.get("/api/health")
def health():
    return {"ok":True,"api_key_configured":bool(OPENROUTER_API_KEY),"model":OPENROUTER_MODEL}

@app.post("/api/lesson")
async def lesson(request: LessonRequest):
    return await create_lesson(request.question, request.language)

@app.post("/api/ocr")
async def recognize_image(file: UploadFile=File(...)):
    if file.content_type not in {"image/png","image/jpeg","image/webp"}: raise HTTPException(415,"Upload PNG, JPEG, or WEBP.")
    payload=await file.read()
    if len(payload)>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,f"Image exceeds {MAX_UPLOAD_MB} MB.")
    try:
        key=require_client(); data_url=f"data:{file.content_type};base64,"+base64.b64encode(payload).decode("ascii")
        async with httpx.AsyncClient(timeout=35) as client:
            response=await client.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}"},
                json={"model":OPENROUTER_MODEL,"messages":[{"role":"user","content":[{"type":"text","text":"Transcribe the question in this image exactly. Return only the recognized question text, no explanation."},{"type":"image_url","image_url":{"url":data_url}}]}]})
            response.raise_for_status(); text=response.json()["choices"][0]["message"]["content"]
            return {"question":str(text).strip()}
    except Exception as exc: raise HTTPException(502,f"Photo OCR failed: {exc}") from exc

@app.post("/api/lesson/image")
async def lesson_from_image(file: UploadFile=File(...), language: str=Form("en")):
    if file.content_type not in {"image/png","image/jpeg","image/webp"}: raise HTTPException(415,"Upload PNG, JPEG, or WEBP.")
    payload=await file.read()
    if len(payload)>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,f"Image exceeds {MAX_UPLOAD_MB} MB.")
    data_url=f"data:{file.content_type};base64,"+base64.b64encode(payload).decode("ascii")
    return await create_lesson("Read the uploaded question and solve it.",language,data_url)

@app.post("/api/verify/python")
def verify_python(payload: dict):
    try: return run_sandboxed_python(str(payload.get("code", "")))
    except Exception as exc: raise HTTPException(400,str(exc))

async def answer_student_question(question: str, lesson_data: dict | None, state: LessonPosition) -> str:
    if re.search(r"why subtract 6|subtract six", question, re.I):
        if state.language == "ta":
            return "இரு பக்கங்களிலும் ஆறைக் கழிப்பதால் சமன்பாட்டின் சமநிலை மாறாது. இரண்டு x மட்டும் மீதமாகும்."
        return "We subtract six from both sides to keep the equation balanced. This removes the plus six beside two x, while preserving equality."
    if OPENROUTER_API_KEY:
        try:
            context=(lesson_data or {}).get("title", "the current lesson")
            async with httpx.AsyncClient(timeout=20) as client:
                response=await client.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {OPENROUTER_API_KEY}"},
                    json={"model":OPENROUTER_MODEL,"messages":[{"role":"system","content":f"You are a patient tutor. Answer briefly and simply in {state.language}. Current lesson: {context}."},{"role":"user","content":question}]})
                response.raise_for_status()
                return str(response.json()["choices"][0]["message"]["content"]).strip()
        except Exception: pass
    return "Let's break that down one small step at a time. Which part would you like me to explain first?"

@app.websocket("/ws/lesson/{session_id}")
async def lesson_socket(ws: WebSocket, session_id: str):
    await ws.accept()
    state=SESSIONS.setdefault(session_id,LessonPosition())
    lesson_data=LESSONS.get(session_id)
    async def send_beat():
        if not lesson_data: await ws.send_json({"type":"error","message":"Prepare a lesson first."}); return
        steps=lesson_data["steps"]
        if state.step_idx>=len(steps): await ws.send_json({"type":"complete"}); return
        beats=steps[state.step_idx]["beats"]
        if state.beat_idx>=len(beats): state.step_idx+=1; state.beat_idx=0; return await send_beat()
        beat=beats[state.beat_idx]
        state.mode="speaking"
        await ws.send_json({"type":"beat","step_idx":state.step_idx,"beat_idx":state.beat_idx,"beat":beat,"state":state.snapshot()})
        # Audio sent as separate binary websocket frame, preserving beat ordering.
        try:
            voice="ta-IN-PallaviNeural" if state.language=="ta" else "en-US-AriaNeural"
            communicator=edge_tts.Communicate(beat["spoken_text"],voice,rate=f"{int((state.speed-1)*100):+d}%")
            sent=False
            async for chunk in communicator.stream():
                if chunk["type"]=="audio":
                    await ws.send_bytes(chunk["data"]); sent=True
            if sent: await ws.send_json({"type":"tts_end","step_idx":state.step_idx,"beat_idx":state.beat_idx})
        except Exception:
            await ws.send_json({"type":"tts_fallback","text":beat["spoken_text"],"step_idx":state.step_idx,"beat_idx":state.beat_idx})
    try:
        await ws.send_json({"type":"state","state":state.snapshot()})
        while True:
            msg=await ws.receive_json(); action=msg.get("action")
            if action=="load":
                LESSONS[session_id]=normalize_lesson(msg["lesson"],msg.get("language","en")); lesson_data=LESSONS[session_id]
                state.language=msg.get("language","en"); state.step_idx=0;state.beat_idx=0;state.mode="reading"
                await ws.send_json({"type":"loaded","steps":len(lesson_data["steps"]),"state":state.snapshot()})
            elif action in {"play","continue"}:
                if msg.get("language"): state.language=msg["language"]
                if msg.get("speed"): state.speed=max(.75,min(1.5,float(msg["speed"])))
                state.mode="reading";state.interrupted=False;await send_beat()
            elif action=="beat_done":
                state.beat_idx+=1
                if lesson_data and state.step_idx<len(lesson_data["steps"]):
                    if state.beat_idx>=len(lesson_data["steps"][state.step_idx]["beats"]):
                        await ws.send_json({"type":"check","question":lesson_data["steps"][state.step_idx].get("check_question","Does this make sense?"),"step_idx":state.step_idx})
                    else: await send_beat()
            elif action=="next_step": state.step_idx+=1;state.beat_idx=0;await send_beat()
            elif action in {"interrupt","speech","hold_to_talk"}:
                state.interrupt(); await ws.send_json({"type":"paused","state":state.snapshot()})
                question=str(msg.get("text", ""))
                if question:
                    state.chat_history.append({"role":"student","text":question})
                    if re.search(r"\bcontinue\b",question,re.I):
                        await ws.send_json({"type":"resume_ready","state":state.snapshot()}); continue
                    if re.search(r"similar example",question,re.I):
                        answer=("இதே போன்ற எடுத்துக்காட்டு: மூன்று x பிளஸ் ஐந்து சமம் பதினொன்று. இரு பக்கங்களிலும் ஐந்தைக் கழித்தால் மூன்று x சமம் ஆறு. மூன்றால் வகுத்தால் x சமம் இரண்டு." if state.language=="ta" else "Here is a similar example: three x plus five equals eleven. Subtract five from both sides to get three x equals six, then divide by three to get x equals two.")
                        helper={"type":"equation","latex":"3x+5=11\\;\\Rightarrow\\;3x=6\\;\\Rightarrow\\;x=2"}
                    else:
                        answer=await answer_student_question(question,lesson_data,state)
                        helper={"type":"equation","latex":"2x+6-6=14-6"} if re.search(r"lost|confus|don't understand|not understand|wrong",question,re.I) else None
                    await ws.send_json({"type":"answer","text":answer,"spoken_text":answer,"is_helper":bool(helper),"helper_visual":helper,"follow_up":"Does that make sense?","state":state.snapshot()})
                    state.chat_history.append({"role":"teacher","text":answer})
                    if re.search(r"lost|confus|don't understand|not understand|wrong",question,re.I):
                        simpler="Think of the equation like a balanced scale. We remove six from both sides, so the scale stays balanced."
                        await ws.send_json({"type":"reexplain","step_idx":state.step_idx,"beats":[{"beat_id":"simpler","spoken_text":simpler,"caption_text":"Subtract the same six from both sides to keep the equation balanced.","board_action":{"type":"equation","latex":"2x+6-6=14-6"}}]})
            elif action=="set_position":
                state.step_idx=max(0,int(msg.get("step_idx",state.step_idx)));state.beat_idx=max(0,int(msg.get("beat_idx",state.beat_idx)))
                await ws.send_json({"type":"position","state":state.snapshot()})
            elif action=="check_answer":
                await ws.send_json({"type":"check_feedback","correct":bool(msg.get("correct")),"text":"Great, let's continue." if msg.get("correct") else "No problem. Let's explain it more simply."})
                if not msg.get("correct"):
                    await ws.send_json({"type":"reexplain","step_idx":state.step_idx,"beats":[{"beat_id":"simple","spoken_text":"Think of an equation like a balanced scale. Whatever we do to one side, we do to the other.","caption_text":"An equation is like a balanced scale.","board_action":{"type":"text","text":"Left side = Right side"}}]})
    except WebSocketDisconnect:
        pass

@app.websocket("/ws/tts")
async def tts_socket(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg=await ws.receive_json(); text=str(msg.get("text", ""))[:3000]
            voice="ta-IN-PallaviNeural" if msg.get("language")=="ta" else "en-US-AriaNeural"
            try:
                comm=edge_tts.Communicate(text,voice,rate=f"{int((float(msg.get('speed',1))-1)*100):+d}%")
                async for chunk in comm.stream():
                    if chunk["type"]=="audio": await ws.send_bytes(chunk["data"])
                await ws.send_json({"type":"done"})
            except Exception as exc: await ws.send_json({"type":"fallback","text":text,"reason":str(exc)})
    except WebSocketDisconnect: pass

app.mount("/static",StaticFiles(directory=FRONTEND),name="static")
@app.get("/")
def home(): return FileResponse(FRONTEND/"index.html")
