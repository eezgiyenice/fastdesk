import csv
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.database import ChatMessage, Ticket, compute_due_at, utc_now

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "it_kb.csv"

logger = logging.getLogger("fastdesk.triage")

ALLOWED_CATEGORIES = {
    "Network & Access",
    "Email & Account",
    "Hardware & Peripherals",
    "Onboarding & SIM",
    "General IT",
}
ALLOWED_PRIORITIES = {"Low", "Medium", "High", "Critical"}

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TIMEOUT_MS = 20_000  # Gemini cevap vermezse istek sonsuza kadar beklemesin
GEMINI_ATTEMPTS = 2  # 503/429 gibi gecici hatalarda bir kez daha dene

TEAM_BY_CATEGORY: dict[str, str] = {
    "Network & Access": "Network & Security Ops",
    "Email & Account": "Identity & Messaging Ops",
    "Hardware & Peripherals": "Workplace & Endpoint Support",
    "Onboarding & SIM": "Service Desk & Telecom Ops",
    "General IT": "General IT & Operations",
}


def resolve_assigned_team(category: str) -> str:
    return TEAM_BY_CATEGORY.get(category, "General IT & Operations")


def _normalize_text(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    cleaned = text.translate(tr_map).lower()
    return re.sub(r"[^a-z0-9\s]", " ", cleaned)


def build_quick_replies(category: str, escalated: bool, resolved_chat: bool = False) -> list[str]:
    if escalated:
        return ["Açık Kayıtlarımı Gör", "Yeni Sorun Bildir"]
    if resolved_chat:
        return ["Yeni Sorun Bildir", "Açık Kayıtlarımı Gör"]

    chips_by_category: dict[str, list[str]] = {
        "Network & Access": [
            "Wi-Fi bağlı ama internete/VPN'e çıkmıyor",
            "Çözülmedi, kayıt aç",
            "Sorunum çözüldü",
        ],
        "Onboarding & SIM": [
            "SIM / eSIM hiç çekmiyor",
            "PIN / PUK kodu soruyor",
            "Çözülmedi, kayıt aç",
        ],
        "Email & Account": [
            "Şifremi unuttum / hesabım kilitlendi",
            "2FA / doğrulama kodu gelmiyor",
            "Çözülmedi, kayıt aç",
        ],
        "Hardware & Peripherals": [
            "Yeniden başlattım ama sorun sürüyor",
            "Çözülmedi, kayıt aç",
            "Sorunum çözüldü",
        ],
    }
    return chips_by_category.get(
        category,
        ["Çözülmedi, kayıt aç", "Açık Kayıtlarımı Gör", "Sorunum çözüldü"],
    )


class LLMClassification(BaseModel):
    # Not: Gemini semasi "examples" alanini kabul etmiyor; izinli degerler description'da.
    category: str = Field(
        ...,
        description="Network & Access | Email & Account | Hardware & Peripherals | Onboarding & SIM | General IT",
    )
    priority: str = Field(..., description="Low | Medium | High | Critical")
    summary: str = Field(..., description="3-7 kelimelik Türkçe özet, ör. VPN Bağlantı Hatası")
    steps: list[str] = Field(..., min_length=2, max_length=5)
    agent_brief: str = Field(
        default="Kullanıcı temel adımları denedi; servis logları, oturum durumu ve yetki/donanım koşulları incelenmeli.",
        max_length=450,
    )


def load_kb() -> list[dict]:
    if not KB_PATH.exists():
        return []
    with KB_PATH.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _keyword_score(keyword: str, tokens: list[str]) -> int:
    """Anahtar kelimeyi tam kelime (veya kelime oneki) olarak arar.

    Eskiden "ag" gibi kisa anahtarlar "baglanmiyor" icinde de bulunuyordu.
    """
    kw_tokens = keyword.split()
    if not kw_tokens:
        return 0
    if len(kw_tokens) > 1:  # "yeni personel" gibi cok kelimeli anahtarlar
        joined = " ".join(tokens)
        return 2 if f" {keyword} " in f" {joined} " else 0
    if keyword in tokens:
        return 2
    if len(keyword) >= 3 and any(tok.startswith(keyword) for tok in tokens):
        return 1  # sifre -> sifremi, outlook -> outlooku
    return 0


def fallback_kb_match(message: str, history_text: str) -> dict:
    msg_tokens = _normalize_text(message).split()
    history_tokens = _normalize_text(history_text).split()
    tokens = set(msg_tokens) | set(history_tokens)
    kb_items = load_kb()

    def best_match(search_tokens: list[str]) -> tuple[Optional[dict], int]:
        best_item, best_score = None, 0
        for item in kb_items:
            raw_keywords = [
                " ".join(_normalize_text(k).split())
                for k in item.get("issue_keywords", "").split(",")
                if k.strip()
            ]
            score = sum(_keyword_score(kw, search_tokens) for kw in raw_keywords)
            if score > best_score:
                best_item, best_score = item, score
        return best_item, best_score

    # Once sadece son mesaja bak; eslesme yoksa onceki mesajlara don
    best_item, best_score = best_match(msg_tokens)
    if best_score == 0:
        best_item, best_score = best_match(history_tokens)

    if best_item and best_score > 0:
        raw_steps = [
            s.strip()
            for s in best_item["solution_steps"].split("|")
            if s.strip()
        ]
        steps = raw_steps + [
            "İşe yaramazsa 'Çözülmedi, kayıt aç' butonuna basabilir veya 'çözülmedi' yazabilirsiniz."
        ]
        return {
            "category": best_item["category"],
            "priority": best_item["default_priority"],
            "summary": best_item["summary"],
            "steps": steps,
            "agent_brief": (
                f"KB eşleşmesi ({best_item['category']}). Olası kök neden: {best_item['summary']} "
                f"ile ilgili bağlantı/oturum veya yapılandırma problemi. İlk kontrol: {raw_steps[0] if raw_steps else 'Logları inceleyin.'}"
            ),
        }

    if any(
        w in tokens
        for w in {"sim", "esim", "hat", "sebeke", "pin", "puk", "arama", "sms", "operator"}
    ):
        return {
            "category": "Onboarding & SIM",
            "priority": "High",
            "summary": "SIM Kart ve Kurumsal Hat Sorunu",
            "steps": [
                "Cihazda Uçak Modunu 10 saniye açıp kapatın ve şebeke/operatör seçimini Otomatik moda alın.",
                "SIM kart yuvasını kontrol edin veya cihazda eSIM profilinin aktif ve seçili olduğunu doğrulayın.",
                "PIN/PUK kilidi veya hat askıda kalma durumu varsa 'Çözülmedi, kayıt aç' ile destek kaydı oluşturun.",
            ],
            "agent_brief": "Kurumsal SIM/eSIM/hat sorunu bildirildi; operatör hat durumu, SIM/eSIM profili ve PIN/PUK kilidi kontrol edilmeli.",
        }

    clean_msg = message.strip()
    return {
        "category": "General IT",
        "priority": "Medium",
        "summary": f"IT Destek Talebi: {clean_msg[:45]}",
        "steps": [
            f"'{clean_msg}' sorununun yaşandığı uygulama veya cihazda ağ bağlantısını ve oturum durumunu kontrol edin.",
            "Uygulamayı tamamen kapatıp açın veya cihazı yeniden başlatarak sorunun tekrarlayıp tekrarlamadığını test edin.",
            "Devam ederse 'Çözülmedi, kayıt aç' butonuna basarak IT ekibine kayıt iletebilirsiniz.",
        ],
        "agent_brief": f"Özel talep ('{clean_msg[:80]}'); kullanıcıdan hata kodu, cihaz/OS bilgisi ve etkilenen kapsam netleştirilmeli.",
    }


def classify_with_gemini(message: str, history_text: str) -> Optional[dict]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    kb_rows = load_kb()
    kb_context = json.dumps(kb_rows, ensure_ascii=False)

    prompt = f"""
Sen canlı destek hattında çalışan kıdemli bir kurumsal IT Service Desk uzmanısın (Trendyol/kurumsal canlı destek üslubu gibi nazik, net, samimi ama profesyonel). Kullanıcının bildirdiği sorunu analiz edip adım adım çözüme götüren Türkçe yanıtlar üreteceksin.

Kategoriler:
- "Network & Access": VPN, Wi-Fi, internet, ağ/şebeke, DNS, firewall veya uzak erişim sorunları
- "Email & Account": Outlook, kurumsal e-posta, hesap kilidi, parola sıfırlama, 2FA/MFA, oturum sorunları
- "Hardware & Peripherals": Laptop, masaüstü, yazıcı, monitör, klavye, mouse, şarj/batarya, ses/görüntü donanım arızaları
- "Onboarding & SIM": Yeni işe başlayan kullanıcı talepleri, SIM kart, eSIM, PIN/PUK, kurumsal hat/operatör aktivasyonu
- "General IT": Yukarıdaki 4 kategoriye tam girmeyen kurumsal yazılım veya destek talepleri

Bilgi Tabanı (KB):
{kb_context}

Önceki Kullanıcı Mesajları:
{history_text or "Yok"}

Kullanıcının Son Mesajı:
{message}

Yazım ve Sınıflandırma Kuralları:
1. Konuya göre en doğru `category` değerini seç ("SIM kart", "eSIM", "hat", "PIN/PUK", "operatör" için kesinlikle "Onboarding & SIM").
2. Etki ve aciliyete göre `priority` değerini ("Low", "Medium", "High", "Critical") belirle.
3. `summary` alanını Türkçe, net ve öz (3-7 kelime) yaz.
4. `steps` listesine 3-4 adet, kısa, anlaşılır ve sırayla uygulanabilir canlı destek adımı yaz; son adımda düzelmezse "Çözülmedi, kayıt aç" diyerek kayıt oluşturabileceğini nazikçe belirt.
5. `agent_brief` alanına destek ekibi için olası kök neden ve ilk kontrol noktalarını özetleyen net bir Türkçe not yaz.
6. Tüm metinlerde düzgün Türkçe karakter (ç, ğ, ı, İ, ö, ş, ü) kullan.
"""

    try:
        # Paket yuklu degilse uygulama cokmesin, KB fallback ile devam etsin
        from google import genai
        from google.genai import types
    except ImportError:
        logger.warning("google-genai paketi yuklu degil; KB fallback kullaniliyor.")
        return None

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    )

    for attempt in range(1, GEMINI_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=LLMClassification,
                    temperature=0.25,
                ),
            )
            result = _sanitize_llm_output(response.text)
            if result:
                return result
            logger.warning("Gemini gecersiz/bos cevap dondu (deneme %s): %r", attempt, response.text)
        except Exception as exc:
            logger.warning("Gemini istegi basarisiz (deneme %s): %s", attempt, exc)

        if attempt < GEMINI_ATTEMPTS:
            time.sleep(1.5)

    return None


def _sanitize_llm_output(raw_text: Optional[str]) -> Optional[dict]:
    """Gemini cevabini kati dogrulama yerine duzelterek kabul eder.

    Eskiden agent_brief 450 karakteri ya da steps 5 maddeyi astiginda
    ValidationError olusuyor ve cevap sessizce cope gidiyordu.
    """
    if not raw_text:
        return None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    steps = [str(s).strip() for s in (data.get("steps") or []) if str(s).strip()]
    summary = str(data.get("summary") or "").strip()
    if len(steps) < 2 or not summary:
        return None

    category = str(data.get("category") or "").strip()
    if category not in ALLOWED_CATEGORIES:
        category = "General IT"

    priority = str(data.get("priority") or "").strip().capitalize()
    if priority not in ALLOWED_PRIORITIES:
        priority = "Medium"

    agent_brief = str(data.get("agent_brief") or "").strip()
    if not agent_brief:
        agent_brief = LLMClassification.model_fields["agent_brief"].default

    return {
        "category": category,
        "priority": priority,
        "summary": summary[:120],
        "steps": steps[:5],
        "agent_brief": agent_brief[:450],
    }


# Sorun anlatmayan, sadece akisi yoneten mesajlar (butonlar dahil)
CONTROL_MESSAGES = {
    "cozulmedi kayit ac",
    "cozulmedi",
    "acik kayitlarimi gor",
    "yeni sorun bildir",
    "diger",
    "sorunum cozuldu",
    "tekrar dene",
    "yeniden baslattim ama sorun suruyor",
}


RESTART_FOLLOW_UP = "yeniden baslattim ama sorun suruyor"

ADVANCED_STEPS_BY_CATEGORY: dict[str, list[str]] = {
    "Network & Access": [
        "Başka bir ağda (ör. telefon hotspot'u) sorunun devam edip etmediğini deneyin; devam etmiyorsa sorun kurum ağındadır.",
        "VPN istemcisinin güncel olduğunu kontrol edin ve aldığınız hata mesajının ekran görüntüsünü alın.",
        "Düzelmezse 'Çözülmedi, kayıt aç' butonuyla kayıt açın; ekran görüntüsü ekibin işini hızlandırır.",
    ],
    "Hardware & Peripherals": [
        "Cihazı tamamen kapatın, şarj/güç kablosunu çıkarıp 30 saniye bekleyin ve tekrar açın.",
        "Aygıt Yöneticisi'nde ilgili cihazın yanında sarı uyarı işareti olup olmadığını kontrol edin; varsa sürücüyü güncelleyin.",
        "Düzelmezse 'Çözülmedi, kayıt aç' butonuyla kayıt açın; cihazın model ve seri numarasını eklemeniz faydalı olur.",
    ],
}
DEFAULT_ADVANCED_STEPS = [
    "Sorunun ne zaman başladığını ve ekranda gördüğünüz hata mesajını not edin.",
    "Düzelmezse 'Çözülmedi, kayıt aç' butonuyla kayıt açın; IT ekibi sizinle iletişime geçecek.",
]


def _is_control_message(text: str) -> bool:
    return " ".join(_normalize_text(text).split()) in CONTROL_MESSAGES


def _has_own_kb_match(text: str) -> bool:
    tokens = _normalize_text(text).split()
    for item in load_kb():
        for kw in item.get("issue_keywords", "").split(","):
            kw = " ".join(_normalize_text(kw).split())
            if kw and _keyword_score(kw, tokens) > 0:
                return True
    return False


def find_issue_for_ticket(message: str, user_history_msgs: list[str]) -> tuple[str, list[str]]:
    """Kaydin hangi soruna ait oldugunu bulur.

    Son mesaj kendi basina bir sorun anlatiyorsa ("Yazici calismiyor, kayit ac")
    onu kullanir; sadece "cozulmedi" gibi bir mesajsa geriye dogru giderek
    en son bildirilen sorunu ve ondan sonraki ek mesajlari dondurur.
    """
    if not _is_control_message(message) and _has_own_kb_match(message):
        return message.strip(), []

    follow_ups: list[str] = []
    for prev in reversed(user_history_msgs):
        if _is_control_message(prev):
            if " ".join(_normalize_text(prev).split()) == RESTART_FOLLOW_UP:
                follow_ups.insert(0, prev)
            continue
        if any(k in _normalize_text(prev) for k in {"kayitlarim", "acik kayit"}):
            continue
        return prev, follow_ups

    return message.strip(), []


def process_helpdesk_turn(
    session: Session,
    session_id: str,
    employee_name: str,
    message: str,
) -> dict:
    recent_msgs = session.exec(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.desc())
        .limit(8)
    ).all()
    recent_msgs = list(reversed(recent_msgs))

    user_msg = ChatMessage(
        session_id=session_id,
        employee_name=employee_name,
        role="user",
        content=message,
    )
    session.add(user_msg)
    session.commit()

    norm_msg = _normalize_text(message).strip()

    # 1) Kullanıcı açık kayıtlarını / durumunu soruyorsa
    if any(k in norm_msg for k in {"kayitlarim", "acik kayit", "durum", "inc "}):
        open_tickets = session.exec(
            select(Ticket)
            .where(Ticket.status == "Open")
            .order_by(Ticket.id.desc())
            .limit(5)
        ).all()
        if open_tickets:
            lines = [
                f"{t.ticket_code} — {t.summary} ({t.assigned_team}, {t.priority})"
                for t in open_tickets
            ]
            reply_steps = ["İşte şu an açık olan destek kayıtların:"] + lines
        else:
            reply_steps = [
                "Şu an açık bir destek kaydın görünmüyor.",
                "Yeni bir sorun yaşarsan buradan yazabilirsin.",
            ]
        assistant_msg = ChatMessage(
            session_id=session_id,
            employee_name=employee_name,
            role="assistant",
            content=" ".join(reply_steps),
        )
        session.add(assistant_msg)
        session.commit()
        return {
            "session_id": session_id,
            "reply_steps": reply_steps,
            "category": "General IT",
            "priority": "Low",
            "escalated_to_ticket": False,
            "ticket_id": None,
            "quick_replies": ["Yeni Sorun Bildir", "Çözülmedi, kayıt aç"],
        }

    # 2) Kullanıcı sorunun çözüldüğünü belirtiyorsa
    resolved_triggers = {"sorunum cozuldu", "cozuldu", "hallettim", "tesekkurler", "sagol", "saol"}
    if norm_msg in resolved_triggers or any(
        norm_msg.startswith(t + " ") for t in resolved_triggers
    ):
        reply_steps = [
            f"Harika {employee_name}, sorunun çözüldüğüne çok sevindim!",
            "Başka bir konuda desteğe ihtiyacın olursa buradayım.",
        ]
        assistant_msg = ChatMessage(
            session_id=session_id,
            employee_name=employee_name,
            role="assistant",
            content=" ".join(reply_steps),
        )
        session.add(assistant_msg)
        session.commit()
        return {
            "session_id": session_id,
            "reply_steps": reply_steps,
            "category": "General IT",
            "priority": "Low",
            "escalated_to_ticket": False,
            "ticket_id": None,
            "quick_replies": build_quick_replies("General IT", escalated=False, resolved_chat=True),
        }

    # 3) "Yeni Sorun Bildir" / "Diğer" butonu
    if " ".join(norm_msg.split()) in {"yeni sorun bildir", "diger"}:
        reply_steps = ["Tabii, yaşadığın sorunu kısaca yazar mısın?"]
        session.add(ChatMessage(
            session_id=session_id,
            employee_name=employee_name,
            role="assistant",
            content=reply_steps[0],
        ))
        session.commit()
        return {
            "session_id": session_id,
            "reply_steps": reply_steps,
            "category": "General IT",
            "priority": "Low",
            "escalated_to_ticket": False,
            "ticket_id": None,
            "quick_replies": [],
        }

    # 4) Normal triage veya ticket eskalasyonu
    user_history_msgs = [
        m.content.strip()
        for m in recent_msgs
        if m.role == "user" and m.content.strip()
    ]
    history_text = " ".join(user_history_msgs)
    escalate_triggers = [
        "cozulmedi",
        "ticket",
        "kayit ac",
        "devam ediyor",
        "olmadi",
    ]
    should_escalate = any(t in norm_msg for t in escalate_triggers)

    if should_escalate:
        # Kayit, butonun/mesajin ait oldugu son soruna gore acilir
        issue_text, follow_ups = find_issue_for_ticket(message, user_history_msgs)
        triage_data = classify_with_gemini(issue_text, " ".join(follow_ups)) or fallback_kb_match(
            issue_text, ""
        )
    elif _is_control_message(message):
        # Buton mesajlari ("Yeniden baslattim...") son bildirilen soruna aittir
        issue_text, _ = find_issue_for_ticket(message, user_history_msgs)
        triage_data = classify_with_gemini(f"{issue_text} | {message}", "")
        if not triage_data:
            triage_data = fallback_kb_match(issue_text, "")
            if " ".join(norm_msg.split()) == RESTART_FOLLOW_UP:
                triage_data["steps"] = ADVANCED_STEPS_BY_CATEGORY.get(
                    triage_data["category"], DEFAULT_ADVANCED_STEPS
                )
    else:
        triage_data = classify_with_gemini(message, history_text) or fallback_kb_match(
            message, history_text
        )

    ticket_id = None
    if should_escalate:
        parts = [issue_text] + follow_ups
        if message.strip() != issue_text:
            parts.append(f"Son mesaj: {message.strip()}")
        full_issue = " | ".join(parts)

        now = utc_now()
        sla_hours, due_at = compute_due_at(triage_data["priority"], now)
        assigned_team = resolve_assigned_team(triage_data["category"])

        ticket = Ticket(
            ticket_code="PENDING",
            session_id=session_id,
            employee_name=employee_name,
            category=triage_data["category"],
            assigned_team=assigned_team,
            priority=triage_data["priority"],
            sla_hours=sla_hours,
            due_at=due_at,
            summary=triage_data["summary"],
            issue_description=full_issue,
            agent_brief=triage_data.get("agent_brief", ""),
            status="Open",
            created_at=now,
        )
        session.add(ticket)
        session.commit()
        session.refresh(ticket)

        ticket.ticket_code = f"INC-{1000 + (ticket.id or 1)}"
        session.add(ticket)
        session.commit()
        session.refresh(ticket)

        ticket_id = ticket.id
        reply_steps = [
            f"Sorununuz için {ticket.ticket_code} (#{ticket.id}) numaralı destek kaydını hemen oluşturdum.",
            f"İlgili ekip ({ticket.assigned_team}) {ticket.sla_hours} saatlik SLA süresi içinde inceleyecek.",
        ]
    else:
        reply_steps = triage_data["steps"]

    assistant_msg = ChatMessage(
        session_id=session_id,
        employee_name=employee_name,
        role="assistant",
        content=" ".join(reply_steps),
    )
    session.add(assistant_msg)
    session.commit()

    return {
        "session_id": session_id,
        "reply_steps": reply_steps,
        "category": triage_data["category"],
        "priority": triage_data["priority"],
        "escalated_to_ticket": should_escalate,
        "ticket_id": ticket_id,
        "quick_replies": build_quick_replies(triage_data["category"], escalated=should_escalate),
    }