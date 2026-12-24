import logging
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import os
import yaml
from dotenv import load_dotenv
from datetime import datetime, timezone
import urllib.parse
from pymongo import MongoClient
import asyncio
import time  # Added for timing logs

from livekit.agents import JobContext, WorkerOptions, cli
from livekit.agents.llm import function_tool
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.plugins import google, silero
from livekit.plugins.deepgram import STT
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from livekit import api
from livekit import rtc

# ----------------- Load YAML Prompt -----------------
with open("prompt.yaml", encoding="utf-8") as fh:
    SYSTEM_PROMPT: str = yaml.safe_load(fh)["system"]

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("acmevoice-real-estate")

load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")
if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY must be set as an environment variable.")

# ---------------- MongoDB (env-driven) ----------------
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "AcmeaiPharma@123")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_DB = os.getenv("MONGO_DB", "realestate_db")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "realestate_sessions")

_u = urllib.parse.quote_plus(MONGO_USER)
_p = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"

def _utcnow() -> datetime:
    """Timezone-aware UTC now (preferred over deprecated utcnow)."""
    return datetime.now(timezone.utc)

def _utc_iso(dt: Optional[datetime] = None) -> str:
    """ISO-8601 string with Z suffix (UTC)."""
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")

def _hms(total_seconds: int) -> str:
    """Format seconds to HH:MM:SS (hours can exceed 24)."""
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _build_transcript_from_history(session: AgentSession["UserData"]) -> List[Dict[str, Any]]:
    """Export full user/assistant turns from LiveKit history."""
    hist = session.history.to_dict()
    items = hist.get("items", [])
    transcript = []
    turn = 1
    for it in items:
        role = it.get("role")
        content = it.get("content")
        if role in ("user", "assistant") and content:
            transcript.append({
                "id": it.get("id"),
                "role": role,
                "text": content,
                "turn": turn,
            })
            turn += 1
    return transcript

def save_session_to_mongo(session: AgentSession["UserData"], room_name: str) -> Optional[str]:
    """Persist transcripts + SIP attributes including duration."""
    try:
        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            db = client[MONGO_DB]
            collection = db[MONGO_COLLECTION]

            started_dt = session.userdata.started_at_dt or _utcnow()
            ended_dt = _utcnow()
            duration_seconds = int((ended_dt - started_dt).total_seconds())

            doc = {
                "session_id": str(uuid.uuid4()),
                "room": {"name": room_name},
                "agent_identity": os.getenv("AGENT_IDENTITY"),
                "language_preference": session.userdata.language_preference.value,
                "sip": {
                    "attributes": session.userdata.sip_attrs or {},
                    "status": (session.userdata.sip_attrs or {}).get("sip.callStatus"),
                    "phoneNumber": (session.userdata.sip_attrs or {}).get("sip.phoneNumber"),
                    "callID": (session.userdata.sip_attrs or {}).get("sip.callID"),
                    "trunkID": (session.userdata.sip_attrs or {}).get("sip.trunkID"),
                    "trunkPhoneNumber": (session.userdata.sip_attrs or {}).get("sip.trunkPhoneNumber"),
                    "ruleID": (session.userdata.sip_attrs or {}).get("sip.ruleID"),
                },
                "transcript": _build_transcript_from_history(session),
                "started_at": _utc_iso(started_dt),
                "ended_at": _utc_iso(ended_dt),
                "duration": {
                    "seconds": duration_seconds,
                    "hms": _hms(duration_seconds),
                },
            }

            res = collection.insert_one(doc)
            logger.info(f"[Mongo] Insert OK, _id={res.inserted_id}")
            return str(res.inserted_id)
    except Exception as e:
        logger.error(f"[Mongo] Failed to save session: {e}")
        return None

# ---------------- FastAPI app for token generation ----------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/getToken")
def get_token(identity: Optional[str] = None, name: str = "User", room: Optional[str] = None):
    identity = identity or f"user-{uuid.uuid4()}"
    room_name = room or f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    return {"room": room_name, "token": jwt}

# ----------------- Data Models -----------------
class Language(Enum):
    ENGLISH = "english"
    HINDI = "hindi"

@dataclass
class Note:
    id: str
    role: str
    content: str
    timestamp: str
    language: Optional[str] = None

@dataclass
class UserData:
    ctx: Optional[JobContext] = None
    notes: List[Note] = field(default_factory=list)
    user_name: Optional[str] = None
    language_preference: Language = Language.ENGLISH
    sip_attrs: Dict[str, str] = field(default_factory=dict)
    started_at: Optional[str] = None
    started_at_dt: Optional[datetime] = None
    greeted: bool = False  # New flag to track if greeting was sent

RunContext_T = RunContext[UserData]

# ----------------- STT Setup -----------------
stt = STT(
    model="nova-2",
    language="multi",
    api_key=DEEPGRAM_API_KEY,
)

# ----------------- Acmevoice Agent -----------------
class AcmevoiceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=SYSTEM_PROMPT,
            stt=stt,
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=google.TTS(
                voice_name="hi-IN-Chirp3-HD-Sulafat",
                language="hi-IN",
            ),
            vad=silero.VAD.load(
                activation_threshold=0.4,
    min_silence_duration=0.2,
    min_speech_duration=0.03,
    prefix_padding_duration=0.3
            )
        )

    async def _set_language_directive(self, lang_pref: Language):
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.items = [i for i in chat_ctx.items if not (i.role == "system" and "respond in" in i.content)]

        if lang_pref == Language.HINDI:
            chat_ctx.add_message(role="system", content="You should now respond in Hindi.")
            self.tts.voice_name = "hi-IN-Chirp3-HD-Sulafat"
            self.tts.language = "hi-IN"
        else:
            chat_ctx.add_message(role="system", content="You should now respond in English.")
            self.tts.voice_name = "chirp3-en-US-Neural2-C"
            self.tts.language = "en-US"

        await self.update_chat_ctx(chat_ctx)

    async def on_enter(self) -> None:
        start_time = time.perf_counter()  # Timing start for on_enter
        # Check if greeting was already sent
        if self.session.userdata.greeted:
            logger.info("Greeting already sent, skipping on_enter greeting")
            return

        chat_ctx = self.chat_ctx.copy()
        if not any(i.role == "system" for i in chat_ctx.items):
            chat_ctx.add_message(role="system", content=SYSTEM_PROMPT)
            await self.update_chat_ctx(chat_ctx)

        greet = "Hello! Welcome to Jadara Real Estate. I'm Acmevoice, your AI assistant. Would you like to continue in English or Hindi?"
        greet_start = time.perf_counter()  # Timing for say()
        await self.session.say(greet)
        logger.info(f"TTS say() for greeting took {time.perf_counter() - greet_start:.2f} seconds")
        chat_ctx.add_message(role="assistant", content=greet)
        await self.update_chat_ctx(chat_ctx)
        self.session.userdata.greeted = True  # Mark greeting as sent
        logger.info("Initial greeting sent")
        logger.info(f"on_enter total took {time.perf_counter() - start_time:.2f} seconds")

    async def on_transcript(self, segment) -> None:
        start_time = time.perf_counter()  # Timing start for on_transcript
        ud = self.session.userdata
        lang_code = (segment.language or "").lower()
        transcript_text = (segment.text or "").strip()

        lang_detect_start = time.perf_counter()  # Timing for language detection
        if lang_code.startswith("hi") and ud.language_preference != Language.HINDI:
            if any('\u0900' <= char <= '\u097F' for char in transcript_text):
                ud.language_preference = Language.HINDI
                await self._set_language_directive(Language.HINDI)
                lang_switch_start = time.perf_counter()
                await self.session.say("ठीक है, अब हम हिंदी में बात करेंगे।")
                logger.info(f"TTS say() for Hindi switch took {time.perf_counter() - lang_switch_start:.2f} seconds")
        elif lang_code.startswith("en") and ud.language_preference != Language.ENGLISH:
            ud.language_preference = Language.ENGLISH
            await self._set_language_directive(Language.ENGLISH)
            lang_switch_start = time.perf_counter()
            await self.session.say("Sure, I'll continue in English.")
            logger.info(f"TTS say() for English switch took {time.perf_counter() - lang_switch_start:.2f} seconds")
        logger.info(f"Language detection and switch took {time.perf_counter() - lang_detect_start:.2f} seconds")

        super_start = time.perf_counter()  # Timing for super().on_transcript()
        try:
            await super().on_transcript(segment)
        except asyncio.CancelledError:
            logger.warning("on_transcript cancelled, cleaning up")
            raise
        except Exception as e:
            logger.error(f"Error in on_transcript: {e}")
            raise
        logger.info(f"super().on_transcript() took {time.perf_counter() - super_start:.2f} seconds")
        logger.info(f"on_transcript total took {time.perf_counter() - start_time:.2f} seconds")

# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    start_time = time.perf_counter()  # Timing start for entrypoint
    try:
        await ctx.connect()

        session = AgentSession[UserData](userdata=UserData(ctx=ctx))
        session.userdata.started_at_dt = _utcnow()
        session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

        participant = await ctx.wait_for_participant()

        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            session.userdata.sip_attrs = dict(participant.attributes or {})
            logger.info(f"[SIP:init] {session.userdata.sip_attrs}")
            def g(k): return session.userdata.sip_attrs.get(k)
            logger.info(
                "[SIP:init] phoneNumber=%s | callID=%s | callStatus=%s | trunkID=%s | trunkPhoneNumber=%s | ruleID=%s",
                g("sip.phoneNumber"), g("sip.callID"), g("sip.callStatus"),
                g("sip.trunkID"), g("sip.trunkPhoneNumber"), g("sip.ruleID"),
            )
        else:
            logger.info(f"[SIP:init] First participant is not SIP (kind={participant.kind}); attributes={participant.attributes}")

        @ctx.room.on("participant_attributes_changed")
        def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs.update(changed_attributes or {})
                logger.info(f"[SIP:update] changed={changed_attributes} | callStatus={session.userdata.sip_attrs.get('sip.callStatus')}")

        @ctx.room.on("disconnected")
        def on_room_disconnected(reason: str):
            logger.info(f"🔌 Agent received 'disconnected' event, reason: {reason}")

        async def shutdown_hook(reason: str):
            logger.info(f"Shutdown hook triggered, reason: {reason}")
            try:
                inserted_id = save_session_to_mongo(session, ctx.room.name)
                if inserted_id:
                    logger.info(f"Saved session to MongoDB, _id: {inserted_id}")
            except Exception as e:
                logger.error(f"Failed to save session to MongoDB: {e}")

        ctx.add_shutdown_callback(shutdown_hook)

        session_start = time.perf_counter()  # Timing for session.start()
        await session.start(agent=AcmevoiceAgent(), room=ctx.room)
        logger.info(f"session.start() took {time.perf_counter() - session_start:.2f} seconds")
        # Removed session.generate_reply to avoid duplicate greeting
        logger.info("Session started, waiting for user interaction")
    except asyncio.CancelledError:
        logger.warning("Entrypoint cancelled")
        raise
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}")
        raise
    finally:
        await shutdown_hook("entrypoint finally block")
    logger.info(f"entrypoint total took {time.perf_counter() - start_time:.2f} seconds")

if __name__ == "__main__":
    import threading

    def run_api():
        import uvicorn
        port = int(os.getenv("API_PORT", os.getenv("FLASK_PORT", 8087)))
        uvicorn.run(app, host="0.0.0.0", port=port)

    threading.Thread(target=run_api, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "realestate-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"real-estate-collect-{uuid.uuid4().hex[:8]}")

    cli.run_app(
    WorkerOptions(
        entrypoint_fnc=entrypoint,
        agent_name="acmevoice-real-estate"
    )
)
