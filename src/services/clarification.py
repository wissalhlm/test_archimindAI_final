"""Informations manquantes et questions de clarification (100 % déterministe).

Propriétaire : Membre 1.

Choix anti-hallucination : ce n'est PAS le LLM qui décide ce qui manque.
Une liste de contrôle fixe est testée sur la description par des motifs
(regex). Les questions sont écrites à l'avance : elles sont toujours
pertinentes, reproductibles et testables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.core.enums import ConstraintType
from src.core.schemas import ClarificationQuestion
from src.services.grounding import normalize

MAX_QUESTIONS = 5

# Domaines sensibles : la conformité (RGPD, santé, paiement...) devient prioritaire.
_SENSITIVE = re.compile(
    r"\b(?:medic\w*|sante|patients?|bancaires?|banque|paiements?|carte bancaire|"
    r"financ\w*|donnees personnelles|donnees sensibles|identite)\b"
)


@dataclass(frozen=True)
class InfoCheck:
    key: str
    label: str  # libellé court -> ProjectRequirements.missing_info
    question: str
    reason: str
    patterns: tuple[str, ...]  # si UN motif correspond (texte normalisé) => info présente
    priority: int  # plus petit = posé en premier
    constraint_types: tuple[ConstraintType, ...] = ()  # une contrainte extraite suffit aussi
    sensitive_only: bool = False  # ne s'applique qu'aux domaines sensibles


CHECKS: tuple[InfoCheck, ...] = (
    InfoCheck(
        key="compliance",
        label="Exigences de conformité (RGPD, santé, paiement)",
        question="Quelles règles de conformité doivent être respectées (RGPD, données de santé, paiement par carte...) ?",
        reason="Les données sensibles imposent des choix de sécurité et d'hébergement.",
        patterns=(r"\brgpd\b", r"\bgdpr\b", r"\bhipaa\b", r"\bpci\b", r"\bcnil\b", r"\bconformite\b",
                  r"\breglement\w*", r"\bnormes?\b", r"\bcertification\b", r"\biso\b"),
        priority=0,
        sensitive_only=True,
    ),
    InfoCheck(
        key="users",
        label="Nombre d'utilisateurs",
        question="Combien d'utilisateurs prévoyez-vous (au total et en simultané) ?",
        reason="Dimensionne la performance et la scalabilité.",
        patterns=(r"\d+\s*(?:utilisateurs?|users?|etudiants?|clients?|patients?|visiteurs?|abonnes?|comptes?|personnes)\b",
                  r"\butilisateurs? simultanes?\b", r"\b(?:milliers|centaines|millions|dizaines) d",
                  r"\bconcurrents?\b"),
        priority=1,
    ),
    InfoCheck(
        key="data_volume",
        label="Volume de données",
        question="Quel volume de données prévoyez-vous (nombre d'éléments, taille des fichiers ou vidéos, croissance) ?",
        reason="Détermine le stockage, la base de données et le coût.",
        patterns=(r"\d+\s*(?:go|gb|to|tb|mo|mb|giga\w*|tera\w*)\b",
                  r"\d+\s*(?:videos?|cours|produits?|articles?|documents?|fichiers?|transactions?|requetes?|commandes?)\b",
                  r"\bvolumetrie\b"),
        priority=2,
        constraint_types=(ConstraintType.VOLUME,),
    ),
    InfoCheck(
        key="platform",
        label="Plateforme cible (web, mobile...)",
        question="Sur quelles plateformes l'application doit-elle fonctionner (web, mobile, desktop) ?",
        reason="Influence le choix du frontend et de l'architecture.",
        patterns=(r"\b(?:web|mobile|android|ios|iphone|desktop|navigateur|site|pwa|telephone|smartphone)\b",),
        priority=3,
    ),
    InfoCheck(
        key="team",
        label="Taille et compétences de l'équipe",
        question="Quelle est la taille de l'équipe de développement et quelles sont ses compétences ?",
        reason="Un style complexe (microservices) est risqué pour une petite équipe.",
        patterns=(r"\bequipe\b", r"\d+\s*(?:developpeurs?|devs?|membres|ingenieurs?)\b", r"\bdeveloppeurs?\b"),
        priority=4,
        constraint_types=(ConstraintType.TEAM,),
    ),
    InfoCheck(
        key="deadline",
        label="Délai de réalisation",
        question="Quel est le délai de réalisation prévu ?",
        reason="Contraint la complexité acceptable de l'architecture.",
        patterns=(r"\bdelais?\b", r"\d+\s*(?:jours?|semaines?|mois|ans?)\b", r"\bdeadline\b",
                  r"\bavant (?:le|fin)\b", r"\bd ici\b"),
        priority=5,
        constraint_types=(ConstraintType.DEADLINE,),
    ),
    InfoCheck(
        key="budget",
        label="Budget",
        question="Quel budget est disponible (développement et infrastructure) ?",
        reason="Oriente le choix entre solutions gratuites, cloud géré ou auto-hébergé.",
        patterns=(r"\bbudget\b", r"\bcouts?\b", r"\d+\s*(?:euros?|eur|dollars?|usd|dh|mad|dinars?|fcfa)\b",
                  r"\bgratuit\w*\b", r"\bpas cher\b"),
        priority=6,
        constraint_types=(ConstraintType.BUDGET,),
    ),
    InfoCheck(
        key="hosting",
        label="Hébergement (cloud ou sur site)",
        question="Où l'application sera-t-elle hébergée (cloud, serveur interne, pas de préférence) ?",
        reason="Impacte les coûts, la sécurité et le déploiement.",
        patterns=(r"\bcloud\b", r"\baws\b", r"\bazure\b", r"\bgcp\b", r"\bon premise\b", r"\bsur site\b",
                  r"\bheberg\w*", r"\bserveurs?\b", r"\bdocker\b", r"\bvps\b"),
        priority=7,
    ),
)


def find_missing(
    text: str,
    extracted_constraint_types: set[ConstraintType] | None = None,
    answered_questions: set[str] | None = None,
) -> list[InfoCheck]:
    """Contrôles non satisfaits, triés par priorité.

    `text` = description (+ réponses de l'utilisateur). Une question déjà posée
    et répondue (même par « je ne sais pas ») n'est jamais reposée.
    """
    norm = normalize(text)
    sensitive = bool(_SENSITIVE.search(norm))
    known_types = extracted_constraint_types or set()
    answered = answered_questions or set()

    missing = []
    for check in CHECKS:
        if check.sensitive_only and not sensitive:
            continue
        if check.question in answered:
            continue
        if any(re.search(p, norm) for p in check.patterns):
            continue
        if known_types & set(check.constraint_types):
            continue
        missing.append(check)
    return sorted(missing, key=lambda c: c.priority)


def to_missing_info(missing: list[InfoCheck]) -> list[str]:
    return [c.label for c in missing]


def to_questions(missing: list[InfoCheck], limit: int = MAX_QUESTIONS) -> list[ClarificationQuestion]:
    return [ClarificationQuestion(question=c.question, reason=c.reason) for c in missing[:limit]]
