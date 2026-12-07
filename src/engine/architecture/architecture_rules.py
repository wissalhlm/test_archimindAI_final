"""Règles de choix du style architectural. Propriétaire : Membre 2.

1. extract_context() lit les ProjectRequirements (contraintes, besoins non
   fonctionnels, informations manquantes) et en déduit des signaux :
   taille d'équipe, volumétrie, budget, délai, domaine réglementé.
2. Chaque règle donne des points (+/-) à chaque style, avec une raison.
3. Le moteur additionne ces points au score de base du catalogue.

Ajouter une règle : écrire `def rule_x(ctx) -> RuleResult | None` et l'ajouter à RULES.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.core.enums import (
    ArchitectureStyleName as S,
    ConstraintType,
    NonFunctionalCategory as NFC,
    Priority,
)
from src.core.schemas import ProjectRequirements

REGULATED_KEYWORDS = ("bank", "banque", "bancaire", "finance", "sante", "health",
                      "medical", "medecin", "patient", "assurance")
HIGH_TRAFFIC_KEYWORDS = ("fort trafic", "forte volumetrie", "millions", "high traffic", "grand public")
SMALL_WORDS = ("petite", "petit", "reduite", "reduit", "seul", "solo", "small")
LARGE_WORDS = ("grande", "grand", "nombreuse", "large", "plusieurs equipes")
LOW_BUDGET_WORDS = ("limite", "faible", "reduit", "serre", "bas", "low", "minimal")
HIGH_BUDGET_WORDS = ("confortable", "eleve", "important", "high", "large")


def normalize(text: str) -> str:
    """Minuscules sans accents (« Équipe » -> « equipe »)."""
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def has_word(text: str, words) -> bool:
    """Vrai si l'un des mots apparaît comme mot entier (pluriels s/x/es tolérés)."""
    return any(re.search(rf"(?<![a-z0-9]){re.escape(w)}(s|x|es)?(?![a-z0-9])", text) for w in words)


def _first_number(text: str) -> Optional[int]:
    m = re.search(r"(\d[\d\s.,]*)", text)
    if not m:
        return None
    digits = re.sub(r"[^\d]", "", m.group(1))
    return int(digits) if digits else None


# --------------------------------------------------------------------------- #
# Contexte déduit des besoins
# --------------------------------------------------------------------------- #
@dataclass
class ProjectContext:
    team: Optional[str] = None          # "small" | "medium" | "large"
    scale: Optional[str] = None         # "small" | "medium" | "large"
    budget: Optional[str] = None        # "low" | "high"
    deadline_weeks: Optional[float] = None
    regulated: bool = False
    sources: dict[str, list[str]] = field(default_factory=dict)  # signal -> ids C-xx


def _team_level(text: str) -> Optional[str]:
    n = _first_number(text)
    if n is not None:
        return "small" if n <= 3 else "medium" if n <= 8 else "large"
    if has_word(text, SMALL_WORDS):
        return "small"
    if has_word(text, LARGE_WORDS):
        return "large"
    return None


def _scale_level(text: str) -> Optional[str]:
    if "million" in text:
        return "large"
    n = _first_number(text)
    if n is not None:
        if re.search(r"\d\s*k\b", text):
            n *= 1000
        return "small" if n < 1_000 else "medium" if n < 100_000 else "large"
    if has_word(text, HIGH_TRAFFIC_KEYWORDS):
        return "large"
    return None


def _deadline_weeks(text: str) -> Optional[float]:
    n = _first_number(text)
    if n is None:
        return None
    if has_word(text, ("jour", "day")):
        return n / 7
    if has_word(text, ("mois", "month")):
        return n * 4.3
    return float(n)  # semaines par défaut


def _budget_level(text: str) -> Optional[str]:
    if has_word(text, LOW_BUDGET_WORDS):
        return "low"
    if has_word(text, HIGH_BUDGET_WORDS):
        return "high"
    return None


def extract_context(req: ProjectRequirements) -> ProjectContext:
    ctx = ProjectContext()
    for c in req.constraints:
        text = normalize(c.description)
        if c.type == ConstraintType.TEAM and (lvl := _team_level(text)):
            ctx.team = lvl
            ctx.sources.setdefault("team", []).append(c.id)
        elif c.type == ConstraintType.VOLUME and (lvl := _scale_level(text)):
            ctx.scale = lvl
            ctx.sources.setdefault("scale", []).append(c.id)
        elif c.type == ConstraintType.DEADLINE and (w := _deadline_weeks(text)) is not None:
            ctx.deadline_weeks = w
            ctx.sources.setdefault("deadline", []).append(c.id)
        elif c.type == ConstraintType.BUDGET and (lvl := _budget_level(text)):
            ctx.budget = lvl
            ctx.sources.setdefault("budget", []).append(c.id)
        elif c.type == ConstraintType.REGULATORY:
            ctx.regulated = True
            ctx.sources.setdefault("regulated", []).append(c.id)

    summary = normalize(f"{req.project_name} {req.summary}")
    if ctx.scale is None and has_word(summary, HIGH_TRAFFIC_KEYWORDS):
        ctx.scale = "large"
    if has_word(summary, REGULATED_KEYWORDS):
        ctx.regulated = True
    return ctx


# --------------------------------------------------------------------------- #
# Règles
# --------------------------------------------------------------------------- #
@dataclass
class RuleResult:
    rule: str
    reason: str
    deltas: dict[S, float]
    requirement_ids: list[str] = field(default_factory=list)


@dataclass
class RuleInput:
    req: ProjectRequirements
    ctx: ProjectContext


Rule = Callable[[RuleInput], Optional[RuleResult]]


def _nfr_ids(req: ProjectRequirements, category: NFC, must_only: bool = True) -> list[str]:
    return [n.id for n in req.non_functional
            if n.category == category and (not must_only or n.priority == Priority.MUST)]


def rule_team(i: RuleInput) -> Optional[RuleResult]:
    ids = i.ctx.sources.get("team", [])
    if i.ctx.team == "small":
        return RuleResult("team", "Petite équipe : la complexité des microservices n'est pas soutenable.",
                          {S.MONOLITH: 10, S.MODULAR_MONOLITH: 8, S.MICROSERVICES: -20}, ids)
    if i.ctx.team == "medium":
        return RuleResult("team", "Équipe moyenne : des modules séparés facilitent le travail en parallèle.",
                          {S.MONOLITH: 0, S.MODULAR_MONOLITH: 10, S.MICROSERVICES: 0}, ids)
    if i.ctx.team == "large":
        return RuleResult("team", "Grande équipe : des services indépendants limitent les conflits.",
                          {S.MONOLITH: -10, S.MODULAR_MONOLITH: 5, S.MICROSERVICES: 15}, ids)
    return None


def rule_scale(i: RuleInput) -> Optional[RuleResult]:
    ids = i.ctx.sources.get("scale", [])
    if i.ctx.scale == "small":
        return RuleResult("scale", "Faible volumétrie : une seule instance suffit.",
                          {S.MONOLITH: 10, S.MODULAR_MONOLITH: 5, S.MICROSERVICES: -15}, ids)
    if i.ctx.scale == "medium":
        return RuleResult("scale", "Volumétrie moyenne : la mise à l'échelle horizontale d'un monolithe suffit.",
                          {S.MONOLITH: 0, S.MODULAR_MONOLITH: 8, S.MICROSERVICES: 3}, ids)
    if i.ctx.scale == "large":
        return RuleResult("scale", "Forte volumétrie : la scalabilité indépendante devient nécessaire.",
                          {S.MONOLITH: -15, S.MODULAR_MONOLITH: 0, S.MICROSERVICES: 20}, ids)
    return None


def rule_budget(i: RuleInput) -> Optional[RuleResult]:
    ids = i.ctx.sources.get("budget", [])
    if i.ctx.budget == "low":
        return RuleResult("budget", "Budget limité : privilégier une infrastructure simple et peu coûteuse.",
                          {S.MONOLITH: 10, S.MODULAR_MONOLITH: 6, S.MICROSERVICES: -15}, ids)
    if i.ctx.budget == "high":
        return RuleResult("budget", "Budget confortable : une infrastructure distribuée est envisageable.",
                          {S.MONOLITH: 0, S.MODULAR_MONOLITH: 0, S.MICROSERVICES: 8}, ids)
    return None


def rule_deadline(i: RuleInput) -> Optional[RuleResult]:
    w, ids = i.ctx.deadline_weeks, i.ctx.sources.get("deadline", [])
    if w is None:
        return None
    if w <= 8:
        return RuleResult("deadline", "Délai court : réduire le coût de mise en place.",
                          {S.MONOLITH: 10, S.MODULAR_MONOLITH: 5, S.MICROSERVICES: -12}, ids)
    if w >= 26:
        return RuleResult("deadline", "Délai confortable : une architecture plus élaborée est envisageable.",
                          {S.MONOLITH: 0, S.MODULAR_MONOLITH: 3, S.MICROSERVICES: 5}, ids)
    return None


def rule_scalability(i: RuleInput) -> Optional[RuleResult]:
    ids = _nfr_ids(i.req, NFC.SCALABILITY)
    if not ids:
        return None
    return RuleResult("scalability", "Exigence forte de scalabilité.",
                      {S.MONOLITH: -8, S.MODULAR_MONOLITH: 3, S.MICROSERVICES: 10}, ids)


def rule_availability(i: RuleInput) -> Optional[RuleResult]:
    ids = _nfr_ids(i.req, NFC.AVAILABILITY)
    if not ids:
        return None
    return RuleResult("availability", "Exigence forte de disponibilité : l'isolation des pannes est un atout.",
                      {S.MONOLITH: -5, S.MODULAR_MONOLITH: 2, S.MICROSERVICES: 6}, ids)


def rule_maintainability(i: RuleInput) -> Optional[RuleResult]:
    ids = _nfr_ids(i.req, NFC.MAINTAINABILITY, must_only=False)
    if not ids:
        return None
    return RuleResult("maintainability", "Maintenabilité demandée : des frontières de modules explicites sont préférables.",
                      {S.MONOLITH: -3, S.MODULAR_MONOLITH: 8, S.MICROSERVICES: 2}, ids)


def rule_functional_scope(i: RuleInput) -> Optional[RuleResult]:
    n = len(i.req.functional)
    if n == 0:
        return None
    ids = [r.id for r in i.req.functional]
    if n <= 3:
        return RuleResult("functional_scope", f"Périmètre réduit ({n} besoins) : un découpage poussé n'apporte rien.",
                          {S.MONOLITH: 8, S.MODULAR_MONOLITH: 2, S.MICROSERVICES: -10}, ids)
    if n >= 8:
        return RuleResult("functional_scope", f"Périmètre large ({n} besoins) : découper par domaine métier.",
                          {S.MONOLITH: -8, S.MODULAR_MONOLITH: 6, S.MICROSERVICES: 6}, ids)
    return RuleResult("functional_scope", f"Plusieurs domaines fonctionnels ({n} besoins) : organiser le code en modules.",
                      {S.MONOLITH: 0, S.MODULAR_MONOLITH: 6, S.MICROSERVICES: 0}, ids)


def rule_regulated(i: RuleInput) -> Optional[RuleResult]:
    if not i.ctx.regulated:
        return None
    ids = (i.ctx.sources.get("regulated", []) + _nfr_ids(i.req, NFC.SECURITY, False)
           + _nfr_ids(i.req, NFC.COMPLIANCE, False))
    return RuleResult("regulated", "Domaine réglementé : isoler les données sensibles dans des modules dédiés et limiter la surface d'attaque.",
                      {S.MONOLITH: -2, S.MODULAR_MONOLITH: 6, S.MICROSERVICES: -2}, ids)


def rule_missing_info(i: RuleInput) -> Optional[RuleResult]:
    n = len(i.req.missing_info)
    if n < 2:
        return None
    return RuleResult("missing_info", f"{n} informations manquantes : choisir une solution évolutive et réversible.",
                      {S.MONOLITH: 0, S.MODULAR_MONOLITH: 6, S.MICROSERVICES: -8})


RULES: list[Rule] = [
    rule_team, rule_scale, rule_budget, rule_deadline, rule_scalability,
    rule_availability, rule_maintainability, rule_functional_scope, rule_regulated,
    rule_missing_info,
]


def evaluate_rules(req: ProjectRequirements, ctx: Optional[ProjectContext] = None) -> list[RuleResult]:
    """Applique toutes les règles et renvoie celles qui se sont déclenchées."""
    data = RuleInput(req, ctx or extract_context(req))
    return [r for r in (rule(data) for rule in RULES) if r is not None]