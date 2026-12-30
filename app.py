"""Web server. Run with: python app.py"""
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median

from dotenv import load_dotenv

load_dotenv()  # has to run before agent/db are imported, they read env vars at import time

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.security import HTTPBasic, HTTPBasicCredentials  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import agent  # noqa: E402
import db  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_):
    db.init()
    if not os.getenv("LLM_API_KEY"):
        logging.warning("LLM_API_KEY is not set, the agent won't be able to reply. See .env.example")
    yield


app = FastAPI(title="Pocket Bazaar support", lifespan=lifespan)
basic = HTTPBasic()


def staff_only(cred: HTTPBasicCredentials = Depends(basic)):
    password = os.getenv("DASHBOARD_PASSWORD", "")
    if not password or not secrets.compare_digest(cred.password.encode(), password.encode()):
        raise HTTPException(401, "Wrong password", {"WWW-Authenticate": "Basic"})


def need_session(sid):
    session = db.get_session(sid)
    if not session:
        raise HTTPException(404, "Unknown chat session")
    return session


def need_ticket(tid):
    ticket = db.one("SELECT * FROM tickets WHERE id=?", tid)
    if not ticket:
        raise HTTPException(404, "No such ticket")
    return ticket


# ---------- customer side ----------

class ChatIn(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


class RatingIn(BaseModel):
    session_id: str
    good: bool


@app.get("/")
def chat_page():
    return FileResponse(STATIC / "chat.html")


@app.post("/api/session")
def start_session():
    return {"session_id": db.new_session(), "greeting": agent.GREETING}


@app.post("/api/chat")
def chat(body: ChatIn):
    session = need_session(body.session_id)
    text = body.message.strip()
    if not text:
        raise HTTPException(422, "Message is empty")

    def events():
        if session["human_active"]:
            # A person has taken over, so just deliver the message and keep the bot out of it.
            db.save_message(session["id"], "user", text)
            yield json.dumps({"type": "with_human"}) + "\n"
            return
        for event in agent.run_turn(session["id"], text):
            yield json.dumps(event) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/api/messages")
def messages(session_id: str, after: int = 0):
    session = need_session(session_id)
    return {"messages": db.visible_messages(session_id, after), "human_active": bool(session["human_active"]),
            "greeting": agent.GREETING}


@app.post("/api/rating")
def rating(body: RatingIn, background: BackgroundTasks):
    session = need_session(body.session_id)
    db.run("UPDATE sessions SET rating=? WHERE id=?", int(body.good), session["id"])
    if not body.good and session["rating"] is None:  # one lesson per chat is enough
        background.add_task(agent.draft_lesson, session["id"], "bad rating")
    return {"ok": True}


# ---------- staff side ----------

class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class LessonIn(BaseModel):
    approve: bool


@app.get("/dashboard", dependencies=[Depends(staff_only)])
def dashboard_page():
    return FileResponse(STATIC / "dashboard.html")


@app.get("/api/admin/overview", dependencies=[Depends(staff_only)])
def overview():
    tickets = db.query("SELECT * FROM tickets ORDER BY status='escalated' DESC, updated_at DESC")
    times = [t["first_ms"] for t in db.query("SELECT first_ms FROM turns ORDER BY id DESC LIMIT 100")]
    ratings = [s["rating"] for s in db.query("SELECT rating FROM sessions WHERE rating IS NOT NULL")]
    return {
        "tickets": tickets,
        "stats": {
            "waiting": sum(t["status"] == "escalated" for t in tickets),
            "open": sum(t["status"] in ("open", "in_progress", "waiting_on_customer") for t in tickets),
            "resolved": sum(t["status"] == "resolved" for t in tickets),
            "no_human_needed": round(100 * sum(not t["handoff_reason"] for t in tickets) / len(tickets)) if tickets else None,
            "first_reply_ms": round(median(times)) if times else None,
            "happy": round(100 * sum(ratings) / len(ratings)) if ratings else None,
        },
        "lessons": db.query("SELECT * FROM lessons WHERE status != 'rejected' ORDER BY status='pending' DESC, id DESC"),
    }


@app.get("/api/admin/tickets/{tid}", dependencies=[Depends(staff_only)])
def ticket_detail(tid: str):
    ticket = need_ticket(tid)
    return {
        "ticket": ticket,
        "notes": db.query("SELECT * FROM ticket_notes WHERE ticket_id=? ORDER BY id", tid),
        "transcript": db.visible_messages(ticket["session_id"]),
    }


@app.post("/api/admin/tickets/{tid}/reply", dependencies=[Depends(staff_only)])
def human_reply(tid: str, body: TextIn):
    ticket = need_ticket(tid)
    if ticket["status"] != "escalated":
        raise HTTPException(409, "Only escalated tickets can be answered from here")
    # The LLM sees this as an assistant message, so it knows what was said if it takes over again.
    db.save_message(ticket["session_id"], "human", body.text,
                    {"role": "assistant", "content": f"[Human teammate] {body.text}"})
    db.run("UPDATE sessions SET human_active=1 WHERE id=?", ticket["session_id"])
    db.add_note(tid, "Replied to the customer.", "human")
    return {"ok": True}


@app.post("/api/admin/tickets/{tid}/resolve", dependencies=[Depends(staff_only)])
def resolve(tid: str, body: TextIn, background: BackgroundTasks):
    ticket = need_ticket(tid)
    if ticket["status"] == "resolved":
        raise HTTPException(409, "Already resolved")
    db.run("UPDATE tickets SET status='resolved' WHERE id=?", tid)
    db.add_note(tid, f"Resolved: {body.text}", "human")
    # hand the chat back to the bot
    db.run("UPDATE sessions SET human_active=0, frustration=0 WHERE id=?", ticket["session_id"])
    if ticket["handoff_reason"]:
        background.add_task(agent.draft_lesson, ticket["session_id"], tid, body.text)
    return {"ok": True}


@app.post("/api/admin/lessons/{lesson_id}", dependencies=[Depends(staff_only)])
def review_lesson(lesson_id: int, body: LessonIn):
    db.run("UPDATE lessons SET status=? WHERE id=?", "approved" if body.approve else "rejected", lesson_id)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
