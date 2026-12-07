"""Moteur d'architecture : ProjectRequirements -> ArchitectureModel. Propriétaire : Membre 2.

Étapes 3 et 4 du pipeline :
    1. rank_styles()        : score de chaque style = score de base (catalogue) + règles ;
    2. ComponentSelector    : composants, relations, technologies du style retenu ;
    3. build_decisions()    : décisions justifiées, reliées aux besoins (FR/NFR/C) ;
    4. check_consistency()  : références internes du modèle (ids des relations, technologies…).

Point d'entrée utilisé par src/pipeline.py : build_architecture(requirements).
Les champs `comparisons`, `validation` et `diagrams` sont laissés vides :
ils sont remplis ensuite par le pipeline (membre 3 et component_generator).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.enums import ArchitectureStyleName as S
from src.core.exceptions import ValidationFailed
from src.core.schemas import (
    ArchitectureDecision,
    ArchitectureModel,
    ArchitectureStyle,
    ProjectRequirements,
)
from src.engine.architecture.architecture_rules import RuleResult, evaluate_rules
from src.engine.architecture.component_selector import (
    Catalog,
    ComponentSelector,
    SelectionResult,
    get_default_catalog,
)

CATEGORY_TITLES = {
    "frontend": "Technologie frontend", "backend": "Technologie backend", "database": "Base de données",
    "auth": "Gestion de l'identité", "storage": "Stockage des fichiers", "cache": "Cache",
    "broker": "Communication asynchrone", "gateway": "Point d'entrée API", "payment": "Paiement",
}


@dataclass
class StyleScore:
    style: S
    name: str
    score: float
    reasons: list[str]


class ArchitectureEngine:
    def __init__(self, catalog: Optional[Catalog] = None) -> None:
        self.catalog = catalog or get_default_catalog()
        self.selector = ComponentSelector(self.catalog)

    # ===== 1. Styles ===========================================================
    def rank_styles(self, req: ProjectRequirements) -> tuple[list[StyleScore], list[RuleResult]]:
        results = evaluate_rules(req)
        ranking = []
        for entry in self.catalog.architectures:
            score, reasons = entry.base_score, []
            for r in results:
                delta = r.deltas.get(entry.style, 0)
                if delta:
                    score += delta
                    reasons.append(f"({delta:+g}) {r.reason}")
            ranking.append(StyleScore(entry.style, entry.name, max(0.0, min(100.0, score)), reasons))
        order = [S.MONOLITH, S.MODULAR_MONOLITH, S.MICROSERVICES]  # à égalité : le plus simple
        ranking.sort(key=lambda s: (-s.score, order.index(s.style)))
        return ranking, results

    # ===== 2-4. Modèle complet =================================================
    def build(self, req: ProjectRequirements) -> ArchitectureModel:
        ranking, results = self.rank_styles(req)
        best, others = ranking[0], ranking[1:]
        entry = self.catalog.architecture(best.style)

        style = ArchitectureStyle(
            name=best.style,
            justification=(f"{entry.name} (score {best.score:g}/100). "
                           + " ".join(r for r in best.reasons if r.startswith("(+"))
                           + f" Compromis : {entry.cons[0]}."),
            alternatives_considered=[o.style for o in others],
        )
        selection = self.selector.select(req, best.style)
        model = ArchitectureModel(
            requirements=req,
            style=style,
            components=selection.components,
            technologies=selection.technologies,
            relationships=selection.relationships,
            decisions=self.build_decisions(req, best, others, results, selection),
        )
        self.check_consistency(model)
        return model

    # ===== 3. Décisions ========================================================
    def build_decisions(self, req: ProjectRequirements, best: StyleScore, others: list[StyleScore],
                        results: list[RuleResult], selection: SelectionResult) -> list[ArchitectureDecision]:
        decisions: list[ArchitectureDecision] = []

        def next_id() -> str:
            return f"AD-{len(decisions) + 1:02d}"

        favorable = [r for r in results if r.deltas.get(best.style, 0) > 0]
        decisions.append(ArchitectureDecision(
            id=next_id(), title="Style architectural", choice=best.name,
            justification=(f"Score {best.score:g}/100. "
                           + (" ".join(r.reason for r in favorable) or "Choix par défaut du catalogue.")),
            alternatives=[f"{o.name} ({o.score:g}/100)" for o in others],
            related_requirements=sorted({rid for r in favorable for rid in r.requirement_ids}),
        ))

        components = {c.id: c for c in selection.components}
        seen: set[str] = set()
        for tech in selection.technologies:
            category = self.catalog.component(tech.component_id).category
            if category == "domain":
                category = "backend"
            if category in seen:
                continue
            seen.add(category)
            decisions.append(ArchitectureDecision(
                id=next_id(), title=CATEGORY_TITLES.get(category, category.capitalize()),
                choice=tech.technology, justification=tech.justification,
                alternatives=tech.alternatives,
                related_requirements=list(components[tech.component_id].satisfies),
            ))

        if any(r.type.value in ("publishes", "subscribes") for r in selection.relationships):
            decisions.append(ArchitectureDecision(
                id=next_id(), title="Communication asynchrone",
                choice="Événements pour les traitements secondaires (notifications, résultats…)",
                justification="Découple l'émetteur des traitements longs et améliore la résilience.",
                alternatives=["Appels synchrones directs"],
            ))
        return decisions

    # ===== 4. Cohérence structurelle ===========================================
    @staticmethod
    def check_consistency(model: ArchitectureModel) -> None:
        """Erreurs bloquantes uniquement ; les contrôles transversaux sont dans validator.py (membre 3)."""
        ids = [c.id for c in model.components]
        errors = []
        if len(ids) != len(set(ids)):
            errors.append("identifiants de composants dupliqués")
        known = set(ids)
        req_ids = ({f.id for f in model.requirements.functional}
                   | {n.id for n in model.requirements.non_functional})
        for c in model.components:
            if set(c.satisfies) - req_ids:
                errors.append(f"besoins inconnus dans '{c.id}' : {sorted(set(c.satisfies) - req_ids)}")
        for r in model.relationships:
            if r.source not in known or r.target not in known:
                errors.append(f"relation {r.source} -> {r.target} vers un composant inconnu")
        for t in model.technologies:
            if t.component_id not in known:
                errors.append(f"technologie '{t.technology}' liée à un composant inconnu")
        if errors:
            raise ValidationFailed("Modèle d'architecture incohérent : " + " ; ".join(errors))


_engine: Optional[ArchitectureEngine] = None


def build_architecture(requirements: ProjectRequirements) -> ArchitectureModel:
    """Étapes 3-4 du pipeline : appelée par src/pipeline.py (design)."""
    global _engine
    if _engine is None:
        _engine = ArchitectureEngine()
    return _engine.build(requirements)