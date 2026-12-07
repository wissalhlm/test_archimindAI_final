"""Service LLM : appels à Qwen3-VL 4B en local (Ollama, ou serveur compatible OpenAI).

Propriétaire : Membre 1.

Principes anti-hallucination appliqués ici :
- température 0 + seed fixe (réponses reproductibles) ;
- sortie CONTRAINTE par un schéma JSON (response_format=json_schema) : le
  modèle ne peut pas produire de JSON invalide ;
- validation Pydantic + nouvelle tentative avec retour d'erreur (limitée) ;
- cache disque : même entrée => même sortie, instantanée (tests, démo).

Usage :
    from src.services.llm_service import generate_model
    result = generate_model(prompt, MonModelePydantic, system=SYSTEM_PROMPT)

Vérifier le serveur :  python -m src.services.llm_service
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from config import settings
from src.core.exceptions import LLMError, LLMOutputError

log = logging.getLogger(__name__)
T = TypeVar("T")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


# --------------------------------------------------------------------------- #
# Utilitaires purs (testables sans serveur)
# --------------------------------------------------------------------------- #
def _inline_refs(schema: dict) -> dict:
    """Remplace les $ref/$defs de Pydantic par leur contenu (compatibilité serveurs)."""
    defs = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def _clean_text(raw: str) -> str:
    """Retire les blocs <think> (variante Thinking) et les clôtures markdown."""
    text = raw or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = _THINK_BLOCK.sub("", text).strip()
    return _CODE_FENCE.sub("", text).strip()


def _parse_json(raw: str) -> dict:
    """Extrait un objet JSON de la sortie du modèle (réparations légères)."""
    text = _clean_text(raw)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        for variant in (candidate, _TRAILING_COMMA.sub(r"\1", candidate)):
            try:
                data = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    raise LLMOutputError(f"Sortie non JSON : {text[:200]!r}")


def _short(exc: Exception | str, limit: int = 600) -> str:
    return " ".join(str(exc).split())[:limit]


# --------------------------------------------------------------------------- #
# Cache disque
# --------------------------------------------------------------------------- #
def _cache_key(prompt: str, schema: dict | None, system: str | None) -> str:
    payload = {
        "model": settings.LLM_MODEL,
        "temperature": settings.LLM_TEMPERATURE,
        "seed": settings.LLM_SEED,
        "provider": settings.LLM_PROVIDER,
        "think": settings.LLM_THINK,
        "system": system,
        "prompt": prompt,
        "schema": schema,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_read(key: str) -> dict | None:
    path = settings.CACHE_DIR / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cache_write(key: str, data: dict) -> None:
    try:
        settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (settings.CACHE_DIR / f"{key}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:  # le cache ne doit jamais casser l'application
        log.warning("Cache LLM non écrit : %s", exc)


# --------------------------------------------------------------------------- #
# Appel au serveur
# --------------------------------------------------------------------------- #
def _get_client():
    from openai import OpenAI

    return OpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        timeout=settings.LLM_TIMEOUT,
        max_retries=0,  # les retries sont gérés ici (avec retour d'erreur)
    )


def _complete(messages: list[dict], schema: dict | None) -> str:
    """Un appel au modèle. Remplaçable dans les tests (monkeypatch)."""
    if settings.LLM_PROVIDER == "openai":
        return _complete_openai(messages, schema)
    return _complete_ollama(messages, schema)


def _complete_ollama(messages: list[dict], schema: dict | None) -> str:
    """API native d'Ollama : `think: false` coupe la réflexion et `format` contraint le JSON.

    (Sur /v1, Ollama peut ignorer response_format quand la réflexion est active :
    on utilise donc /api/chat.)
    """
    import httpx

    host = settings.OLLAMA_HOST.rstrip("/")
    payload: dict[str, Any] = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "think": settings.LLM_THINK,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": settings.LLM_TEMPERATURE,
            "seed": settings.LLM_SEED,
            "num_ctx": settings.LLM_NUM_CTX,
            "num_predict": settings.LLM_MAX_TOKENS,
        },
    }
    if schema is not None and settings.LLM_USE_JSON_SCHEMA:
        payload["format"] = _inline_refs(schema)

    def post() -> "httpx.Response":
        return httpx.post(f"{host}/api/chat", json=payload, timeout=settings.LLM_TIMEOUT)

    try:
        response = post()
        if response.status_code == 400 and "format" in payload:
            log.warning("Sortie contrainte refusée par Ollama (%s) : mode libre.", _short(response.text, 150))
            payload.pop("format")
            response = post()
    except httpx.TransportError as exc:  # connexion refusée, timeout...
        raise LLMError(
            f"Ollama injoignable ({host}) ou trop lent (LLM_TIMEOUT={settings.LLM_TIMEOUT:.0f}s). "
            "Vérifiez qu'Ollama est lancé (voir docs/llm_setup.md)."
        ) from exc

    if response.status_code == 404:
        raise LLMError(
            f"Modèle « {settings.LLM_MODEL} » introuvable dans Ollama : vérifiez `ollama list` et LLM_MODEL."
        )
    if response.status_code >= 400:
        raise LLMError(f"Erreur Ollama ({response.status_code}) : {_short(response.text, 200)}")

    data = response.json()
    message = data.get("message") or {}
    text = message.get("content") or ""
    if not text.strip():  # repli si tout est parti dans le champ de réflexion
        text = message.get("thinking") or ""
    if data.get("done_reason") == "length":
        log.warning("Réponse tronquée (num_predict=%s) : augmentez LLM_MAX_TOKENS.", settings.LLM_MAX_TOKENS)
    return text


def _complete_openai(messages: list[dict], schema: dict | None) -> str:
    """Serveur compatible OpenAI (LM Studio, llama.cpp)."""
    import openai

    client = _get_client()
    kwargs: dict[str, Any] = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE,
        "max_tokens": settings.LLM_MAX_TOKENS,
        "seed": settings.LLM_SEED,
    }
    if settings.LLM_DISABLE_THINKING:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    try:
        if schema is not None and settings.LLM_USE_JSON_SCHEMA:
            constrained = dict(
                kwargs,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "output", "strict": True, "schema": _inline_refs(schema)},
                },
            )
            try:
                response = client.chat.completions.create(**constrained)
            except openai.BadRequestError as exc:
                log.warning("Sortie contrainte refusée par le serveur (%s) : mode libre.", _short(exc, 150))
                response = client.chat.completions.create(**kwargs)
        else:
            response = client.chat.completions.create(**kwargs)
    except openai.APIConnectionError as exc:  # inclut les timeouts
        raise LLMError(
            f"Serveur LLM injoignable ({settings.LLM_BASE_URL}). "
            "Démarrez LM Studio / llama.cpp (voir docs/llm_setup.md)."
        ) from exc
    except openai.APIStatusError as exc:
        raise LLMError(f"Erreur du serveur LLM ({exc.status_code}) : {_short(exc, 200)}") from exc

    choice = response.choices[0]
    message = choice.message
    text = message.content or ""
    if not text.strip():  # certains serveurs placent tout dans reasoning_content
        text = getattr(message, "reasoning_content", None) or ""
    if choice.finish_reason == "length":
        log.warning("Réponse tronquée (max_tokens=%s) : augmentez LLM_MAX_TOKENS.", settings.LLM_MAX_TOKENS)
    return text


# --------------------------------------------------------------------------- #
# API publique
# --------------------------------------------------------------------------- #
def generate_structured(
    prompt: str,
    schema: dict | None,
    parse: Callable[[dict], T],
    system: str | None = None,
    use_cache: bool = True,
) -> T:
    """Appelle le LLM, parse le JSON puis applique `parse` (validation métier).

    Si le JSON est invalide OU si `parse` lève une ValueError (dont
    pydantic.ValidationError), l'erreur est renvoyée au modèle pour correction,
    dans la limite de LLM_MAX_RETRIES. Les erreurs serveur (LLMError) ne sont
    pas rejouées.
    """
    key = _cache_key(prompt, schema, system)
    if use_cache and settings.LLM_CACHE:
        cached = _cache_read(key)
        if cached is not None:
            try:
                return parse(cached)
            except ValueError:
                log.info("Entrée de cache invalide, appel au modèle.")

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    last_error: Exception | None = None
    for attempt in range(settings.LLM_MAX_RETRIES + 1):
        raw = _complete(messages, schema)
        try:
            data = _parse_json(raw)
            result = parse(data)
        except (LLMOutputError, ValueError) as exc:  # ValidationError ⊂ ValueError
            last_error = exc
            log.warning("Tentative %d/%d invalide : %s", attempt + 1, settings.LLM_MAX_RETRIES + 1, _short(exc, 200))
            messages.append({"role": "assistant", "content": _clean_text(raw)[:3000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Ta réponse est invalide : {_short(exc)}\n"
                        "Corrige l'erreur et renvoie UNIQUEMENT le JSON complet, conforme au schéma."
                    ),
                }
            )
            continue
        if use_cache and settings.LLM_CACHE:
            _cache_write(key, data)
        return result

    raise LLMOutputError(
        f"Sortie du LLM invalide après {settings.LLM_MAX_RETRIES + 1} tentative(s) : {_short(last_error or '')}"
    )


def generate_json(prompt: str, schema: dict | None = None, system: str | None = None) -> dict:
    """Renvoie le JSON (dict) produit par le modèle."""
    return generate_structured(prompt, schema, lambda data: data, system=system)


def generate_model(prompt: str, model_cls: type[BaseModel], system: str | None = None) -> BaseModel:
    """Renvoie une instance du modèle Pydantic (sortie contrainte par son schéma)."""
    return generate_structured(prompt, model_cls.model_json_schema(), model_cls.model_validate, system=system)


def list_models() -> list[str]:
    """Modèles disponibles sur le serveur (sert à régler LLM_MODEL)."""
    if settings.LLM_PROVIDER != "openai":
        import httpx

        host = settings.OLLAMA_HOST.rstrip("/")
        try:
            return [m["name"] for m in httpx.get(f"{host}/api/tags", timeout=10).json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise LLMError(f"Ollama injoignable ({host}) : {_short(exc, 150)}") from exc
    import openai

    try:
        return [m.id for m in _get_client().models.list().data]
    except openai.OpenAIError as exc:
        raise LLMError(f"Serveur LLM injoignable ({settings.LLM_BASE_URL}) : {_short(exc, 150)}") from exc


def main() -> None:  # python -m src.services.llm_service
    server = settings.OLLAMA_HOST if settings.LLM_PROVIDER != "openai" else settings.LLM_BASE_URL
    print(f"Fournisseur : {settings.LLM_PROVIDER} ({server})\nModèle configuré : {settings.LLM_MODEL}")
    models = list_models()
    print("Modèles disponibles :", ", ".join(models) or "(aucun)")
    if settings.LLM_MODEL not in models:
        print("ATTENTION : LLM_MODEL ne correspond à aucun modèle chargé, corrigez .env")
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    result = generate_structured("Réponds avec ok=true.", schema, lambda d: d, use_cache=False)
    print("Test JSON :", result)


if __name__ == "__main__":
    main()
