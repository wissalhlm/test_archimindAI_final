"""Configuration centrale (variables d'environnement)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_DIR = BASE_DIR / "src" / "catalog"
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / ".cache" / "llm"

# --- LLM local : Qwen3-VL 4B ---------------------------------------------------
# LLM_PROVIDER = "ollama" (API native /api/chat, recommandé) ou "openai"
# (serveur compatible OpenAI : LM Studio http://localhost:1234/v1, llama.cpp :8080/v1)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:1.7b")  # Ollama : voir `ollama list` (alt. cahier des charges : qwen3-vl:4b)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))  # 0 = déterministe
LLM_SEED = int(os.getenv("LLM_SEED", "42"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1600"))  # borne la génération (~6 tok/s sur CPU)
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "900"))  # secondes (CPU = lent : ~5-6 min/appel)
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_USE_JSON_SCHEMA = _env_bool("LLM_USE_JSON_SCHEMA", True)  # sortie contrainte par le schéma
LLM_CACHE = _env_bool("LLM_CACHE", True)  # cache disque des réponses

# Ollama
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_THINK = _env_bool("LLM_THINK", False)  # False : coupe la réflexion (variante Thinking)
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))  # contexte (Ollama en prend un petit par défaut)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m")  # le modèle reste en RAM entre deux appels

# Serveur compatible OpenAI (LM Studio, llama.cpp) : LLM_PROVIDER=openai
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "local")  # ignorée par les serveurs locaux
LLM_DISABLE_THINKING = _env_bool("LLM_DISABLE_THINKING", False)
