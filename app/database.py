from datetime import datetime, timedelta, timezone
from typing import Optional
from sqlalchemy import Column, DateTime
from sqlmodel import Field, SQLModel, Session, create_engine

DATABASE_URL = "sqlite:///./fastdesk.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


SLA_HOURS_BY_PRIORITY: dict[str, int] = {
    "Critical": 2,
    "High": 4,
    "Medium": 8,
    "Low": 24,
}


def compute_due_at(priority: str, created_at: Optional[datetime] = None) -> tuple[int, datetime]:
    base_time = created_at or utc_now()
    sla_hours = SLA_HOURS_BY_PRIORITY.get(priority, 8)
    return sla_hours, base_time + timedelta(hours=sla_hours)


class ChatMessage(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)
    employee_name: str
    role: str  # "user" veya "assistant"
    content: str
    created_at: datetime = Field(
        default_factory=utc_now,
        sa_column=Column(DateTime, nullable=False),
    )


class Ticket(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    ticket_code: str = Field(default="", index=True)
    session_id: str = Field(index=True)
    employee_name: str
    category: str
    assigned_team: str = Field(default="General IT & Operations")
    priority: str
    sla_hours: int = Field(default=8)
    due_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))
    summary: str
    issue_description: str
    agent_brief: str = Field(default="")
    resolution_notes: Optional[str] = Field(default=None)
    status: str = Field(default="Open")  # Open, Resolved
    created_at: datetime = Field(
        default_factory=utc_now,
        sa_column=Column(DateTime, nullable=False),
    )


def init_db() -> None:
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session