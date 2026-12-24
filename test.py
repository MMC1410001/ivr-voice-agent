import os
import json
import uuid
import yaml
import logging
import urllib.parse
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import MongoClient

import asyncio
import threading
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from livekit import api, rtc
from livekit.agents import JobContext, WorkerOptions, cli
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.plugins import google, silero, openai as openai_plugin
from livekit.plugins.deepgram import STT


# ----------------- Load YAML Prompt -----------------
with open("prompt_flipkart.yaml", encoding="utf-8") as fh:
    loaded_data = yaml.safe_load(fh) or {}
    SYSTEM_PROMPT: str = loaded_data.get("prompt", "")
    SYSTEM_GUARDRAILS: str = loaded_data.get("guardrails", "")

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("shipyourkart")

load_dotenv()

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "accounts_key.json")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_APPLICATION_CREDENTIALS

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY must be set as an environment variable.")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set as an environment variable.")

# ---------------- MongoDB (env-driven) ----------------
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "password")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_DB = os.getenv("MONGO_DB", "ecommerce_db")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "ACMEERP")

_u = urllib.parse.quote_plus(MONGO_USER)
_p = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: Optional[datetime] = None) -> str:
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def _hms(total_seconds: int) -> str:
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _build_transcript_from_history(session: AgentSession["UserData"]) -> List[Dict[str, Any]]:
    hist = session.history.to_dict()
    items = hist.get("items", [])
    transcript = []
    turn = 1
    for it in items:
        role = it.get("role")
        content = it.get("content")
        if role in ("user", "assistant") and content:
            transcript.append(
                {
                    "id": it.get("id"),
                    "role": role,
                    "text": content,
                    "turn": turn,
                }
            )
            turn += 1
    return transcript


def save_session_to_mongo(session: AgentSession["UserData"], room_name: str) -> Optional[str]:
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
                "sip": {"attributes": session.userdata.sip_attrs or {}},
                "transcript": _build_transcript_from_history(session),
                "started_at": _utc_iso(started_dt),
                "ended_at": _utc_iso(ended_dt),
                "duration": {"seconds": duration_seconds, "hms": _hms(duration_seconds)},
            }

            res = collection.insert_one(doc)
            logger.info("[Mongo] Insert OK, _id=%s", res.inserted_id)
            return str(res.inserted_id)
    except Exception as exc:
        logger.error("[Mongo] Failed to save session: %s", exc)
        return None


# ---------------- FastAPI app for token generation ----------------
api_app = FastAPI()
api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@api_app.get("/getToken")
def get_token(identity: Optional[str] = None, name: str = "User", room: Optional[str] = None):
    identity = identity or f"user-{uuid.uuid4()}"
    room_name = room or f"room-{uuid.uuid4().hex[:8]}"

    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_name(name)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
    )
    jwt = token.to_jwt()

    return {"room": room_name, "token": jwt}


# ----------------- Config -----------------
CONFIG_PATH = "assistant_config.json"
DEFAULT_CONFIG = {
    "voice": "hi-IN-Chirp3-HD-Despina",
    "language": "hi-IN",
    "speed": 1.0,
    "prompt": SYSTEM_PROMPT,
    "temperature": 0.7,
    "guardrails": SYSTEM_GUARDRAILS,
    "greeting": "Hello! Welcome to ShipYouKart. I am Acmevoice, your customer support assistant. Would you like to continue in Hindi or English?",
}


def load_config() -> Dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = f.read().strip()
            if not data:
                return DEFAULT_CONFIG
            parsed = json.loads(data)
            if not parsed:
                return DEFAULT_CONFIG
            return {**DEFAULT_CONFIG, **parsed}
    except Exception as exc:
        logger.error("Error loading config: %s", exc)
        return DEFAULT_CONFIG


def save_config(config: Dict[str, Any]) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


@api_app.get("/config")
def get_config():
    return load_config()


class ConfigUpdate(BaseModel):
    voice: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = None
    prompt: Optional[str] = None
    temperature: Optional[float] = None
    guardrails: Optional[str] = None
    greeting: Optional[str] = None


@api_app.post("/config")
def update_config(config_update: ConfigUpdate):
    config_update = config_update.model_dump(exclude_none=True)
    current_config = load_config()
    for key, value in config_update.items():
        current_config[key] = value
    save_config(current_config)
    return {"status": "updated", "new_config": current_config}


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
    greeted: bool = False


RunContext_T = RunContext[UserData]


# ----------------- STT: Deepgram -----------------
stt = STT(
    model="nova-3",
    language="multi",
    api_key=DEEPGRAM_API_KEY,
)


# ----------------- Real Estate Agent -----------------
class ShipYourKartAgent(Agent):
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            config = load_config()

        instructions = config.get("prompt", SYSTEM_PROMPT)
        guardrails = config.get("guardrails", SYSTEM_GUARDRAILS)
        if guardrails:
            instructions += f"\n\nGuardrails:\n{guardrails}"

        super().__init__(
            instructions=instructions,
            stt=stt,
            llm=openai_plugin.LLM(
                model="gpt-4o-mini",
                api_key=OPENAI_API_KEY,
                temperature=config.get("temperature", 0.7),
            ),
            tts=google.TTS(
                voice_name=config.get("voice", "hi-IN-Chirp3-HD-Despina"),
                language=config.get("language", "hi-IN"),
                speaking_rate=config.get("speed", 1.0),
            ),
            vad=silero.VAD.load(
                activation_threshold=0.4,
                min_silence_duration=0.2,
                min_speech_duration=0.03,
                prefix_padding_duration=0.3,
            ),
        )

    async def _set_language_directive(self, lang_pref: Language) -> None:
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.items = [
            i
            for i in chat_ctx.items
            if not (i.role == "system" and "respond in" in i.content)
        ]

        if lang_pref == Language.HINDI:
            chat_ctx.add_message(role="system", content="You should now respond in Hindi.")
            self.tts.voice_name = "hi-IN-Chirp3-HD-Sulafat"
            self.tts.language = "hi-IN"
        else:
            chat_ctx.add_message(role="system", content="You should now respond in English.")
            self.tts.voice_name = "en-US-Chirp3-HD-Despina"
            self.tts.language = "en-US"

        await self.update_chat_ctx(chat_ctx)

    async def on_enter(self) -> None:
        if self.session.userdata.greeted:
            return

        chat_ctx = self.chat_ctx.copy()
        if not any(i.role == "system" for i in chat_ctx.items):
            chat_ctx.add_message(role="system", content=SYSTEM_PROMPT)
            await self.update_chat_ctx(chat_ctx)

        greet = load_config().get("greeting")
        await self.session.say(greet)
        chat_ctx.add_message(role="assistant", content=greet)
        await self.update_chat_ctx(chat_ctx)
        self.session.userdata.greeted = True

    async def on_transcript(self, segment) -> None:
        ud = self.session.userdata
        lang_code = (segment.language or "").lower()
        transcript_text = (segment.text or "").strip()

        if lang_code.startswith("hi") and ud.language_preference != Language.HINDI:
            if any("\u0900" <= ch <= "\u097F" for ch in transcript_text):
                ud.language_preference = Language.HINDI
                await self._set_language_directive(Language.HINDI)
                await self.session.say("ठीक है, अब हम हिंदी में बात करेंगे।")
        elif lang_code.startswith("en") and ud.language_preference != Language.ENGLISH:
            ud.language_preference = Language.ENGLISH
            await self._set_language_directive(Language.ENGLISH)
            await self.session.say("Sure, I'll continue in English.")

        try:
            await super().on_transcript(segment)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Error in on_transcript: %s", exc)
            raise


# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    try:
        await ctx.connect()

        config = load_config()

        session = AgentSession[UserData](userdata=UserData(ctx=ctx))
        session.userdata.started_at_dt = _utcnow()
        session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

        participant = await ctx.wait_for_participant()

        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            session.userdata.sip_attrs = dict(participant.attributes or {})
            logger.info("[SIP:init] %s", session.userdata.sip_attrs)
        else:
            logger.info(
                "[SIP:init] First participant not SIP (kind=%s)", participant.kind
            )

        @ctx.room.on("participant_attributes_changed")
        def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs.update(changed_attributes or {})
                logger.info(
                    "[SIP:update] changed=%s callStatus=%s",
                    changed_attributes,
                    session.userdata.sip_attrs.get("sip.callStatus"),
                )

        async def shutdown_hook(reason: str):
            logger.info("Shutdown hook triggered, reason: %s", reason)
            inserted_id = save_session_to_mongo(session, ctx.room.name)
            if inserted_id:
                logger.info("Saved session to MongoDB, _id=%s", inserted_id)

        ctx.add_shutdown_callback(shutdown_hook)

        await session.start(agent=ShipYourKartAgent(config=config), room=ctx.room)
        logger.info("Session started, waiting for user interaction")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.error("Error in entrypoint: %s", exc)
        raise
    finally:
        await shutdown_hook("entrypoint finally block")


if __name__ == "__main__":
    def run_api():
        uvicorn.run(
            api_app,
            host="0.0.0.0",
            port=int(os.getenv("FASTAPI_PORT", 5062)),
            log_level="info",
        )

    threading.Thread(target=run_api, daemon=True).start()

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="shipyourkart",
        )
    )
