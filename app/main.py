from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.database import ChatMessage, Ticket, get_session, init_db
from app.triage_service import process_helpdesk_turn

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="FastAPI-Powered AI IT Helpdesk & Ticket Triage Service",
    version="0.4.0",
    lifespan=lifespan,
)


class HelpdeskMessageRequest(BaseModel):
    session_id: str = Field(..., min_length=1, examples=["emp-101-session-1"])
    employee_name: str = Field(..., min_length=1, examples=["Ezgi Yenice"])
    message: str = Field(..., min_length=2, examples=["VPN baglanmiyor ve Outlook senkronize olmuyor."])


class TriageResponse(BaseModel):
    session_id: str
    reply_steps: list[str]
    category: str
    priority: str
    escalated_to_ticket: bool
    ticket_id: Optional[int] = None
    quick_replies: list[str] = []


class TicketStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(Open|Resolved)$", examples=["Resolved"])


class TicketStatsResponse(BaseModel):
    total_tickets: int
    open_tickets: int
    resolved_tickets: int
    by_priority: dict[str, int]
    by_category: dict[str, int]


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "FastAPI-Powered AI IT Helpdesk & Ticket Triage Service"}


@app.post("/api/v1/helpdesk/chat", response_model=TriageResponse)
def handle_helpdesk_message(
    payload: HelpdeskMessageRequest,
    session: Session = Depends(get_session),
):
    result = process_helpdesk_turn(
        session=session,
        session_id=payload.session_id,
        employee_name=payload.employee_name,
        message=payload.message,
    )
    return TriageResponse(**result)


@app.get("/api/v1/helpdesk/sessions/{session_id}/history", response_model=list[ChatMessage])
def get_session_history(session_id: str, session: Session = Depends(get_session)):
    messages = session.exec(
        select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id.asc())
    ).all()
    return messages


@app.get("/api/v1/tickets/stats", response_model=TicketStatsResponse)
def get_ticket_stats(session: Session = Depends(get_session)):
    tickets = session.exec(select(Ticket)).all()
    open_count = sum(1 for t in tickets if t.status == "Open")
    resolved_count = sum(1 for t in tickets if t.status == "Resolved")
    priority_counts = dict(Counter(t.priority for t in tickets))
    category_counts = dict(Counter(t.category for t in tickets))

    return TicketStatsResponse(
        total_tickets=len(tickets),
        open_tickets=open_count,
        resolved_tickets=resolved_count,
        by_priority=priority_counts,
        by_category=category_counts,
    )


@app.get("/api/v1/tickets", response_model=list[Ticket])
def list_tickets(
    priority: Optional[str] = None,
    status: Optional[str] = None,
    session: Session = Depends(get_session),
):
    query = select(Ticket)
    if priority:
        query = query.where(Ticket.priority == priority)
    if status:
        query = query.where(Ticket.status == status)
    return session.exec(query.order_by(Ticket.id.desc())).all()


@app.patch("/api/v1/tickets/{ticket_id}", response_model=Ticket)
def update_ticket_status(
    ticket_id: int,
    payload: TicketStatusUpdate,
    session: Session = Depends(get_session),
):
    ticket = session.get(Ticket, ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    ticket.status = payload.status
    session.add(ticket)
    session.commit()
    session.refresh(ticket)
    return ticket