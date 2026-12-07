"""Vérifications transversales de cohérence du modèle. Propriétaire : Membre 3 (avec Membre 2).

ERROR   : le modèle est incohérent (référence vers un composant ou un besoin inexistant).
WARNING : point à revoir (besoin prioritaire non couvert, composant isolé, alerte du modèle ML…).
INFO    : information utile (hypothèses dues aux informations manquantes).
Le modèle est valide s'il n'y a aucune ERROR.
"""
from __future__ import annotations

from src.core.enums import ComponentType, Priority, Severity
from src.core.schemas import ArchitectureModel, ValidationIssue, ValidationReport


def validate_model(model: ArchitectureModel) -> ValidationReport:
    issues: list[ValidationIssue] = []

    def add(severity: Severity, message: str, component_id: str | None = None) -> None:
        issues.append(ValidationIssue(severity=severity, message=message, component_id=component_id))

    req = model.requirements
    components = {c.id: c for c in model.components}
    requirement_ids = {r.id for r in req.functional} | {r.id for r in req.non_functional}

    # --- Cohérence structurelle (ERROR) -------------------------------------
    if model.style is None:
        add(Severity.ERROR, "Aucun style architectural n'a été proposé.")
    if len(components) != len(model.components):
        add(Severity.ERROR, "Des identifiants de composants sont dupliqués.")
    for rel in model.relationships:
        for end in (rel.source, rel.target):
            if end not in components:
                add(Severity.ERROR, f"La relation {rel.source} -> {rel.target} référence un composant inconnu : {end}.")
    for comp in model.components:
        for rid in comp.satisfies:
            if rid not in requirement_ids:
                add(Severity.ERROR, f"« {comp.name} » couvre un besoin inexistant : {rid}.", comp.id)
    for tech in model.technologies:
        if tech.component_id not in components:
            add(Severity.ERROR, f"La technologie {tech.technology} est liée à un composant inconnu : {tech.component_id}.")

    # --- Qualité de la conception (WARNING) ---------------------------------
    covered = {rid for c in model.components for rid in c.satisfies}
    for r in [*req.functional, *req.non_functional]:
        if r.priority == Priority.MUST and r.id not in covered:
            add(Severity.WARNING, f"Le besoin prioritaire {r.id} n'est couvert par aucun composant : {r.description}")
    linked = {rel.source for rel in model.relationships} | {rel.target for rel in model.relationships}
    for comp in model.components:
        if len(model.components) > 1 and comp.id not in linked:
            add(Severity.WARNING, f"« {comp.name} » n'est relié à aucun autre composant.", comp.id)
    databases = {c.id for c in model.components if c.type == ComponentType.DATABASE}
    for rel in model.relationships:
        source = components.get(rel.source)
        if source and source.type == ComponentType.FRONTEND and rel.target in databases:
            add(Severity.WARNING, "Le frontend accède directement à la base de données : passer par le backend.",
                rel.source)

    # --- Second avis du modèle ML (WARNING) ---------------------------------
    for item in req.ml_classification:
        if item.alert:
            add(Severity.WARNING, f"{item.requirement_id} (modèle ML) : {item.alert}")

    # --- Hypothèses (INFO) ---------------------------------------------------
    if req.missing_info:
        add(Severity.INFO, f"{len(req.missing_info)} information(s) manquante(s) : la proposition repose sur "
                           "des hypothèses (" + ", ".join(req.missing_info[:3]) + ").")

    return ValidationReport(is_valid=not any(i.severity == Severity.ERROR for i in issues), issues=issues)
