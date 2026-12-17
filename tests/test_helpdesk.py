import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.database import get_session
from app.main import app


@pytest.fixture(name="client")
def client_fixture():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(test_engine)

    def override_get_session():
        with Session(test_engine) as session:
            yield session

    app.dependency_overrides[get_session] = override_get_session
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_health_check(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_triage_and_auto_escalation(client: TestClient):
    # 1. Ilk mesaj: KB veya AI uzerinden cozum adimlari donmeli, ticket acilmamali
    res1 = client.post(
        "/api/v1/helpdesk/chat",
        json={
            "session_id": "test-session-1",
            "employee_name": "Ezgi Yenice",
            "message": "VPN baglanmiyor, ag erisimi yok.",
        },
    )
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["escalated_to_ticket"] is False
    assert data1["ticket_id"] is None
    assert len(data1["reply_steps"]) >= 1

    # 2. Ikinci mesaj: 'cozulmedi' dendiginde otomatik ticket olusturulmali
    res2 = client.post(
        "/api/v1/helpdesk/chat",
        json={
            "session_id": "test-session-1",
            "employee_name": "Ezgi Yenice",
            "message": "Adimlari denedim ama cozulmedi.",
        },
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["escalated_to_ticket"] is True
    assert data2["ticket_id"] == 1

    # 3. Sohbet gecmisi 4 mesaj icermeli (2 user + 2 assistant)
    hist_res = client.get("/api/v1/helpdesk/sessions/test-session-1/history")
    assert hist_res.status_code == 200
    assert len(hist_res.json()) == 4


def test_ticket_lifecycle_and_stats(client: TestClient):
    client.post(
        "/api/v1/helpdesk/chat",
        json={
            "session_id": "test-session-2",
            "employee_name": "Kerem Demir",
            "message": "Yazici calismiyor, ticket ac lutfen.",
        },
    )

    stats_before = client.get("/api/v1/tickets/stats").json()
    assert stats_before["total_tickets"] == 1
    assert stats_before["open_tickets"] == 1
    assert stats_before["resolved_tickets"] == 0

    patch_res = client.patch("/api/v1/tickets/1", json={"status": "Resolved"})
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "Resolved"

    stats_after = client.get("/api/v1/tickets/stats").json()
    assert stats_after["open_tickets"] == 0
    assert stats_after["resolved_tickets"] == 1

def test_sanitize_llm_output_clamps_instead_of_dropping():
    import json
    from app.triage_service import _sanitize_llm_output

    raw = json.dumps({
        "category": "Bilinmeyen Kategori",
        "priority": "high",
        "summary": "VPN Bağlantı Hatası",
        "steps": ["a", "b", "c", "d", "e", "f", "g"],
        "agent_brief": "x" * 900,
    })
    result = _sanitize_llm_output(raw)
    assert result is not None
    assert result["category"] == "General IT"
    assert result["priority"] == "High"
    assert len(result["steps"]) == 5
    assert len(result["agent_brief"]) == 450

    assert _sanitize_llm_output("bozuk json {") is None
    assert _sanitize_llm_output(json.dumps({"summary": "x", "steps": ["tek"]})) is None


def test_chat_falls_back_to_kb_when_gemini_fails(client: TestClient, monkeypatch):
    import app.triage_service as ts

    monkeypatch.setattr(ts, "classify_with_gemini", lambda *a, **k: None)
    res = client.post(
        "/api/v1/helpdesk/chat",
        json={
            "session_id": "test-session-3",
            "employee_name": "Ezgi Yenice",
            "message": "Outlook senkronize olmuyor",
        },
    )
    assert res.status_code == 200
    assert res.json()["category"] == "Email & Account"


def test_kb_match_prefers_latest_message_over_history():
    from app.triage_service import fallback_kb_match

    history = "VPN baglanmiyor ag erisimi yok Wi-Fi bağlı ama internete çıkmıyor"
    assert fallback_kb_match("Outlook / şifre sorunu", history)["category"] == "Email & Account"
    assert fallback_kb_match("Yazıcı çalışmıyor", history)["category"] == "Hardware & Peripherals"
    assert fallback_kb_match("PIN / PUK kodu soruyor", history)["category"] == "Onboarding & SIM"
    # "ag" artik "baglanti" kelimesinin icinde eslesmiyor
    assert fallback_kb_match("Sağol bağlantı tamam", "")["category"] == "General IT"


def test_ticket_uses_latest_issue_and_returns_quick_replies(client: TestClient, monkeypatch):
    import app.triage_service as ts

    monkeypatch.setattr(ts, "classify_with_gemini", lambda *a, **k: None)

    def say(text):
        res = client.post(
            "/api/v1/helpdesk/chat",
            json={"session_id": "s-mix", "employee_name": "Ezgi", "message": text},
        )
        assert res.status_code == 200
        return res.json()

    first = say("Outlook / şifre sorunu")
    say("Yazıcı çalışmıyor")
    assert say("Yeniden başlattım ama sorun sürüyor")["category"] == "Hardware & Peripherals"
    assert "Çözülmedi, kayıt aç" in first["quick_replies"]
    say("Çözülmedi, kayıt aç")
    say("Açık Kayıtlarımı Gör")
    say("SIM kart / hat çalışmıyor")
    data = say("Çözülmedi, kayıt aç")
    assert data["escalated_to_ticket"] is True
    assert data["category"] == "Onboarding & SIM"

    ticket = client.get("/api/v1/tickets").json()[0]
    assert ticket["category"] == "Onboarding & SIM"
    assert "Outlook" not in ticket["issue_description"]
    assert "Açık Kayıtlarımı Gör" not in ticket["issue_description"]

    stats = client.get("/api/v1/tickets/stats").json()
    assert stats["total_tickets"] == 2  # yazici + SIM


def test_each_quick_reply_gets_its_own_answer():
    from app.triage_service import fallback_kb_match

    chips = [
        "Şifremi unuttum / hesabım kilitlendi",
        "2FA / doğrulama kodu gelmiyor",
        "Wi-Fi bağlı ama internete/VPN'e çıkmıyor",
        "SIM / eSIM hiç çekmiyor",
        "PIN / PUK kodu soruyor",
        "Outlook senkronize olmuyor",
    ]
    summaries = {fallback_kb_match(c, "")["summary"] for c in chips}
    assert len(summaries) == len(chips)


def test_diger_button_asks_for_description(client: TestClient):
    res = client.post(
        "/api/v1/helpdesk/chat",
        json={"session_id": "s-diger", "employee_name": "Ezgi", "message": "Diğer"},
    )
    data = res.json()
    assert data["escalated_to_ticket"] is False
    assert data["reply_steps"] == ["Tabii, yaşadığın sorunu kısaca yazar mısın?"]
