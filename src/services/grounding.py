"""Garde-fous anti-hallucination : vérifier que ce que dit le LLM est dans le texte.

Propriétaire : Membre 1.

Idée : un petit modèle (4B) invente facilement. On ne lui fait donc jamais
confiance : chaque élément extrait doit citer (`evidence`) un passage de la
description, et Python VÉRIFIE cette citation, les chiffres et les technologies.
Tout ce qui n'est pas ancré dans le texte est rejeté.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)
_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))")  # "1 000" -> "1000"
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

# Technologies qui ne doivent JAMAIS apparaître dans les besoins si l'utilisateur
# ne les a pas citées (le choix technologique appartient aux étapes suivantes).
TECH_TERMS = frozenset(
    {
        "react", "angular", "svelte", "django", "flask", "fastapi", "laravel", "symfony",
        "spring", "nodejs", "kubernetes", "docker", "aws", "azure", "gcp", "firebase",
        "supabase", "redis", "kafka", "rabbitmq", "elasticsearch", "graphql", "grpc",
        "oauth", "jwt", "keycloak", "nginx", "terraform", "postgresql", "postgres",
        "mysql", "mariadb", "mongodb", "sqlite", "python", "java", "javascript",
        "typescript", "php", "golang", "flutter", "kotlin", "stripe", "paypal",
    }
)


def normalize(text: str) -> str:
    """Minuscules, sans accents ni ponctuation, espaces simples."""
    text = text.replace("€", " euros ").replace("$", " dollars ").replace("%", " pourcent ")
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _NON_ALNUM.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    return [t for t in normalize(text).split() if len(t) > 2 or t.isdigit()]


def evidence_is_grounded(evidence: str, source: str, min_coverage: float = 0.8) -> bool:
    """La citation figure-t-elle dans la description ? (tolère de petites variations)"""
    ev, src = normalize(evidence), normalize(source)
    if len(ev) < 4 or (len(ev.split()) < 2 and len(ev) < 8):  # une citation d'un mot court ne prouve rien
        return False
    if ev in src:
        return True
    ev_tokens = tokens(evidence)
    if len(ev_tokens) < 2:
        return False
    src_tokens = set(tokens(source))
    coverage = sum(t in src_tokens for t in ev_tokens) / len(ev_tokens)
    block = SequenceMatcher(None, ev, src, autojunk=False).find_longest_match(0, len(ev), 0, len(src)).size
    return coverage >= min_coverage and block >= 0.5 * len(ev)


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUMBER.findall(_THOUSANDS.sub("", text))}


def numbers_grounded(text: str, source: str) -> bool:
    """Tous les chiffres de `text` existent-ils dans `source` ? (anti chiffres inventés)"""
    return numbers_in(text) <= numbers_in(source)


def unmentioned_tech(text: str, source: str) -> set[str]:
    """Technologies présentes dans `text` mais absentes de `source`."""
    return (set(normalize(text).split()) & TECH_TERMS) - set(normalize(source).split())


def is_near_duplicate(text: str, others: list[str], threshold: float = 0.85) -> bool:
    a = normalize(text)
    return any(SequenceMatcher(None, a, normalize(o)).ratio() >= threshold for o in others)
