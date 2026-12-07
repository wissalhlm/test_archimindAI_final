"""Description en langage naturel -> ProjectRequirements (étape 2 du pipeline).

Propriétaire : Membre 1.

Chaîne anti-hallucination :
  1. le LLM remplit un schéma STRICT (sortie contrainte, température 0) ;
  2. chaque besoin / contrainte doit citer la description ("evidence") ;
  3. Python vérifie les citations, les chiffres et les technologies (grounding.py)
     et REJETTE tout ce qui n'est pas ancré dans le texte ;
  4. les besoins déduits (non écrits) sont marqués « [Déduit] » et plafonnés ;
  5. les informations manquantes et les questions viennent d'une liste de
     contrôle déterministe (clarification.py), pas du LLM ;
  6. les IDs (FR-xx, NFR-xx, C-xx) sont attribués par Python ;
  7. un classifieur ML (src/ml/classifier.py), entraîné sur des exigences annotées
     par des experts, donne un second avis sur chaque besoin et signale les désaccords.

Test rapide :  python -m src.services.requirements_analyzer tests/fixtures/projects/e_learning.txt
"""
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from src.core.enums import ConstraintType, NonFunctionalCategory, Priority
from src.core.schemas import (
    ArchitectureModel,
    Constraint,
    FunctionalRequirement,
    NonFunctionalRequirement,
    ProjectRequirements,
)
from src.ml.classifier import classify_requirements
from src.services import grounding as g
from src.services.clarification import find_missing, to_missing_info, to_questions
from src.services.llm_service import generate_structured
from src.services.prompts import SYSTEM_PROMPT, build_extraction_prompt

log = logging.getLogger(__name__)

MIN_DESCRIPTION_CHARS = 20
MAX_DESCRIPTION_CHARS = 4000
MAX_FUNCTIONAL = 15
MAX_NON_FUNCTIONAL = 8
MAX_INFERRED_NFR = 4
MAX_CONSTRAINTS = 8
INFERRED_PREFIX = "[Déduit] "


# --------------------------------------------------------------------------- #
# Schéma que le LLM doit remplir (interne : plus simple que ProjectRequirements)
# Tous les champs sont obligatoires pour que la sortie contrainte les force.
# --------------------------------------------------------------------------- #
class LLMFunctional(BaseModel):
    description: str
    evidence: str
    priority: Priority


class LLMNonFunctional(BaseModel):
    category: NonFunctionalCategory
    description: str
    evidence: str  # "" = déduit
    priority: Priority


class LLMConstraint(BaseModel):
    type: ConstraintType
    description: str
    evidence: str


class LLMExtraction(BaseModel):
    project_name: str
    summary: str
    functional: list[LLMFunctional]
    non_functional: list[LLMNonFunctional]
    constraints: list[LLMConstraint]


@dataclass
class _Grounded:
    functional: list[LLMFunctional] = field(default_factory=list)
    non_functional: list[tuple[LLMNonFunctional, bool]] = field(default_factory=list)  # (item, déduit)
    constraints: list[LLMConstraint] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Vérification (ancrage dans la description)
# --------------------------------------------------------------------------- #
def _problem(description: str, evidence: str | None, source: str) -> str | None:
    """Raison du rejet, ou None si l'élément est ancré dans le texte."""
    if len(description.strip()) < 5:
        return "description trop courte"
    if evidence is not None and not g.evidence_is_grounded(evidence, source):
        return "citation absente de la description"
    if not g.numbers_grounded(description, source):
        return "chiffre inventé"
    tech = g.unmentioned_tech(description, source)
    if tech:
        return "technologie non mentionnée : " + ", ".join(sorted(tech))
    return None


def _ground(ext: LLMExtraction, source: str) -> _Grounded:
    out = _Grounded()

    seen: list[str] = []
    for item in ext.functional:
        reason = _problem(item.description, item.evidence, source)
        if not reason and g.is_near_duplicate(item.description, seen):
            reason = "doublon"
        if reason:
            out.dropped.append(f"Besoin fonctionnel « {item.description} » rejeté : {reason}")
        elif len(out.functional) < MAX_FUNCTIONAL:
            out.functional.append(item)
            seen.append(item.description)

    seen, inferred_count = [], 0
    for item in ext.non_functional:
        inferred = not item.evidence.strip()
        reason = _problem(item.description, None if inferred else item.evidence, source)
        if not reason and g.is_near_duplicate(item.description, seen):
            reason = "doublon"
        if not reason and inferred and inferred_count >= MAX_INFERRED_NFR:
            reason = "trop de besoins déduits"
        if not reason and len(out.non_functional) >= MAX_NON_FUNCTIONAL:
            reason = "limite atteinte"
        if reason:
            out.dropped.append(f"Besoin non fonctionnel « {item.description} » rejeté : {reason}")
            continue
        out.non_functional.append((item, inferred))
        seen.append(item.description)
        inferred_count += inferred

    seen = []
    for item in ext.constraints:
        reason = _problem(item.description, item.evidence, source)
        if not reason and g.is_near_duplicate(item.description, seen):
            reason = "doublon"
        if reason:
            out.dropped.append(f"Contrainte « {item.description} » rejetée : {reason}")
        elif len(out.constraints) < MAX_CONSTRAINTS:
            out.constraints.append(item)
            seen.append(item.description)
    return out


def _safe_text(text: str, source: str, fallback: str, max_len: int) -> str:
    text = " ".join((text or "").split())
    if not text or g.unmentioned_tech(text, source) or not g.numbers_grounded(text, source):
        return fallback
    return text[:max_len]


# --------------------------------------------------------------------------- #
# Entrée utilisateur
# --------------------------------------------------------------------------- #
def _clean_description(description: str) -> str:
    text = " ".join((description or "").split())
    if len(text) < MIN_DESCRIPTION_CHARS:
        raise ValueError(
            f"Description trop courte ({len(text)} caractères) : décrivez le projet en une ou deux phrases au moins."
        )
    if len(text) > MAX_DESCRIPTION_CHARS:
        log.warning("Description tronquée à %d caractères.", MAX_DESCRIPTION_CHARS)
        text = text[:MAX_DESCRIPTION_CHARS]
    return text


def _build_source(description: str, answers: dict[str, str]) -> str:
    if not answers:
        return description
    lines = "\n".join(f"- {q} -> {a}" for q, a in answers.items())
    return f"{description}\n\nPrécisions fournies par l'utilisateur :\n{lines}"


# --------------------------------------------------------------------------- #
# API publique
# --------------------------------------------------------------------------- #
def analyze_with_report(
    description: str, answers: dict[str, str] | None = None
) -> tuple[ProjectRequirements, list[str]]:
    """Analyse complète. Renvoie (exigences, éléments rejetés par les garde-fous)."""
    description = _clean_description(description)
    answers = {q.strip(): a.strip() for q, a in (answers or {}).items() if a and a.strip()}
    source = _build_source(description, answers)

    def parse(data: dict) -> tuple[LLMExtraction, _Grounded]:
        extraction = LLMExtraction.model_validate(data)
        grounded = _ground(extraction, source)
        if not grounded.functional:
            raise ValueError(
                "Aucun besoin fonctionnel valide. Chaque besoin doit avoir un champ evidence "
                "copié mot pour mot depuis la description. Problèmes : " + " ; ".join(grounded.dropped[:5])
            )
        return extraction, grounded

    extraction, grounded = generate_structured(
        build_extraction_prompt(source),
        LLMExtraction.model_json_schema(),
        parse,
        system=SYSTEM_PROMPT,
    )

    functional = [
        FunctionalRequirement(id=f"FR-{i:02d}", description=" ".join(f.description.split()), priority=f.priority)
        for i, f in enumerate(grounded.functional, 1)
    ]
    non_functional = []
    for i, (n, inferred) in enumerate(grounded.non_functional, 1):
        text = " ".join(n.description.split())
        non_functional.append(
            NonFunctionalRequirement(
                id=f"NFR-{i:02d}",
                category=n.category,
                description=INFERRED_PREFIX + text if inferred else text,
                priority=Priority.SHOULD if inferred else n.priority,  # un besoin déduit n'est jamais "must"
            )
        )
    constraints = [
        Constraint(id=f"C-{i:02d}", type=c.type, description=" ".join(c.description.split()))
        for i, c in enumerate(grounded.constraints, 1)
    ]

    # Second avis du modèle ML (ne bloque jamais l'analyse si le modèle est absent)
    ml_classification = classify_requirements(functional, non_functional)
    for item in ml_classification:
        if item.alert:
            log.info("Alerte ML %s : %s", item.requirement_id, item.alert)

    context = description + " " + " ".join(answers.values())
    missing = find_missing(context, {c.type for c in constraints}, set(answers))

    first_words = " ".join(description.split()[:6])
    first_sentence = description.split(". ")[0][:200]
    requirements = ProjectRequirements(
        project_name=_safe_text(extraction.project_name, source, first_words, 80),
        summary=_safe_text(extraction.summary, source, first_sentence, 300),
        functional=functional,
        non_functional=non_functional,
        constraints=constraints,
        missing_info=to_missing_info(missing),
        questions=to_questions(missing),
        ml_classification=ml_classification,
    )
    return requirements, grounded.dropped


def analyze_requirements(description: str, answers: dict[str, str] | None = None) -> ProjectRequirements:
    """Point d'entrée du pipeline (src/pipeline.py).

    `answers` : réponses aux questions de clarification, {texte de la question: réponse}.
    Pour intégrer les réponses, rappeler cette fonction avec la même description.
    """
    requirements, dropped = analyze_with_report(description, answers)
    for message in dropped:
        log.info("Garde-fou : %s", message)
    return requirements


def check_coverage(model: ArchitectureModel) -> list[str]:
    """Les propositions finales couvrent-elles les besoins extraits ?

    Renvoie une liste de problèmes (vide = tout est couvert) :
    - besoin prioritaire (must) couvert par aucun composant ;
    - composant qui ne satisfait aucun besoin ;
    - `satisfies` qui référence un besoin inexistant.
    """
    req = model.requirements
    known = {r.id for r in req.functional} | {r.id for r in req.non_functional}
    covered = {rid for comp in model.components for rid in comp.satisfies}

    issues = []
    for r in [*req.functional, *req.non_functional]:
        if r.priority == Priority.MUST and r.id not in covered:
            issues.append(f"Besoin {r.id} non couvert par un composant : {r.description}")
    for comp in model.components:
        if not comp.satisfies:
            issues.append(f"Composant « {comp.name} » ne satisfait aucun besoin")
        for rid in comp.satisfies:
            if rid not in known:
                issues.append(f"Composant « {comp.name} » référence un besoin inconnu : {rid}")
    return issues


def main() -> None:  # python -m src.services.requirements_analyzer fichier.txt
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.services.requirements_analyzer description.txt")
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    requirements, dropped = analyze_with_report(text)
    print(json.dumps(requirements.model_dump(mode="json"), indent=2, ensure_ascii=False))
    if dropped:
        print("\nRejetés par les garde-fous :")
        for message in dropped:
            print(" -", message)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()