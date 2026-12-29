import os
from pathlib import Path
from typing import Dict, Any
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "label": "OpenAI",
        "base_url": None,
        "default_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "supports_embeddings": True,
        "requires_key": True,
        "placeholder": "sk-proj-...",
        "help": "Best accuracy with GPT-4o-mini & text-embedding-3-small.",
    },
    "gemini": {
        "label": "Google Gemini (Free Tier)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-flash-latest",
        "embedding_model": None,
        "supports_embeddings": False,  # OpenAI-compat embeddings endpoint returns 501; use fast local hybrid search
        "requires_key": True,
        "placeholder": "AIza...",
        "help": "Uses Gemini's OpenAI-compatible API + built-in local hybrid search.",
    },
    "groq": {
        "label": "Groq (Fast Free Tier)",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "embedding_model": None,
        "supports_embeddings": False,
        "requires_key": True,
        "placeholder": "gsk_...",
        "help": "Ultra-fast inference. Uses built-in local hybrid embeddings.",
    },
    "ollama": {
        "label": "Ollama (Local & Free)",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.2",
        "embedding_model": "nomic-embed-text",
        "supports_embeddings": False,  # Safe default: uses local hashing + BM25 unless user has embed model
        "requires_key": False,
        "placeholder": "ollama (no key needed)",
        "help": "Runs completely offline using local Ollama + hybrid search.",
    },
    "custom": {
        "label": "Custom (OpenAI-Compatible)",
        "base_url": "",
        "default_model": "gpt-4o-mini",
        "embedding_model": None,
        "supports_embeddings": False,
        "requires_key": False,
        "placeholder": "Optional API key",
        "help": "Point to any OpenAI-compatible server (LM Studio, vLLM, OpenRouter).",
    },
}

DEFAULT_CATEGORIES = [
    "General",
    "Syllabus",
    "Notes",
    "Exams",
    "Placements",
    "Events",
    "Handbook",
]


class Settings(BaseSettings):
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    DB_DIR: Path = BASE_DIR / "chroma_db"
    META_FILE: Path = DATA_DIR / "_index_meta.json"

    # API Keys (can be loaded from .env or system environment)
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY") or None
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY") or None
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY") or None
    TAVILY_API_KEY: str | None = os.getenv("TAVILY_API_KEY") or None

    # RAG Settings
    DEFAULT_PROVIDER: str = "openai"
    CHROMA_COLLECTION_NAME: str = "agentic_rag_collection"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4o-mini"

    class Config:
        env_file = ".env"


settings = Settings()


def init_directories():
    """Ensure upload data and database directories exist."""
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    settings.DB_DIR.mkdir(parents=True, exist_ok=True)


def resolve_provider_config(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Dict[str, Any]:
    """Normalize LLM provider configuration from headers and env vars."""
    prov = (provider or settings.DEFAULT_PROVIDER or "openai").lower().strip()
    if prov not in PROVIDER_PRESETS:
        prov = "openai"
    preset = PROVIDER_PRESETS[prov]

    # Resolve key from header -> env fallback
    resolved_key = (api_key or "").strip() or None
    if not resolved_key:
        if prov == "openai":
            resolved_key = settings.OPENAI_API_KEY
        elif prov == "gemini":
            resolved_key = settings.GEMINI_API_KEY
        elif prov == "groq":
            resolved_key = settings.GROQ_API_KEY
        elif prov == "ollama":
            resolved_key = "ollama"
        elif prov == "custom":
            resolved_key = "custom-key"

    resolved_base_url = (base_url or "").strip() or preset["base_url"]
    resolved_model = (model or "").strip() or preset["default_model"]
    if prov == "openai" and not model and settings.LLM_MODEL:
        resolved_model = settings.LLM_MODEL

    return {
        "provider": prov,
        "label": preset["label"],
        "api_key": resolved_key,
        "model": resolved_model,
        "base_url": resolved_base_url,
        "embedding_model": preset["embedding_model"],
        "supports_embeddings": preset["supports_embeddings"],
        "requires_key": preset["requires_key"],
    }
