"""Rapport Markdown complet à partir de l'ArchitectureModel. Propriétaire : Membre 3."""
from src.core.schemas import ArchitectureModel


def _title(value: str) -> str:
    return value.replace("_", " ").title()


def generate_markdown_report(model: ArchitectureModel) -> str:
    """Génère un rapport complet en Markdown à partir de l'ArchitectureModel."""
    req = model.requirements
    report = f"# Rapport d'Architecture : {req.project_name}\n\n"
    report += f"**Résumé :** {req.summary}\n\n"

    # 1. Besoins
    report += "## 1. Besoins extraits\n"
    for r in req.functional:
        report += f"- **{r.id}** {r.description} *(priorité : {r.priority.value})*\n"
    for r in req.non_functional:
        report += f"- **{r.id}** [{r.category.value}] {r.description} *(priorité : {r.priority.value})*\n"
    for c in req.constraints:
        report += f"- **{c.id}** contrainte {c.type.value} : {c.description}\n"
    if req.missing_info:
        report += "\n**Informations manquantes :** " + " ; ".join(req.missing_info) + "\n"
    report += "\n"

    # 2. Classification ML
    if req.ml_classification:
        agree = sum(c.agrees_with_llm for c in req.ml_classification)
        report += "## 2. Second avis du modèle de Machine Learning\n"
        report += (f"Le classifieur (TF-IDF + SVM, entraîné sur des exigences annotées) confirme "
                   f"{agree} besoin(s) sur {len(req.ml_classification)}.\n\n")
        report += "| Besoin | Classe ML | Confiance | Statut |\n|---|---|---|---|\n"
        for c in req.ml_classification:
            status = "Accord" if c.agrees_with_llm else ("Alerte : " + c.alert if c.alert else "ML incertain")
            report += f"| {c.requirement_id} | {c.ml_label_name} | {c.confidence:.0%} | {status} |\n"
        report += "\n"

    # 3. Style architectural
    if model.style:
        report += "## 3. Style Architectural Recommandé\n"
        report += f"**Choix :** {_title(model.style.name.value)}\n\n"
        report += f"**Justification :** {model.style.justification}\n\n"
        if model.style.alternatives_considered:
            report += "**Alternatives étudiées :** " + ", ".join(_title(a.value) for a in model.style.alternatives_considered) + "\n\n"

    # 4. Composants
    report += "## 4. Composants du Système\n"
    report += "| Nom du Composant | Type | Technologies | Responsabilité | Besoins couverts |\n"
    report += "|---|---|---|---|---|\n"
    for comp in model.components:
        report += (f"| {comp.name} | {_title(comp.type.value)} | {', '.join(comp.technologies) or '-'} | "
                   f"{comp.responsibility} | {', '.join(comp.satisfies) or '-'} |\n")
    report += "\n"

    # 5. Relations
    if model.relationships:
        report += "## 5. Interactions entre Composants\n"
        for rel in model.relationships:
            protocol = f", {rel.protocol}" if rel.protocol else ""
            report += f"- **{rel.source}** -> **{rel.target}** ({rel.type.value.upper()}{protocol})\n"
        report += "\n"

    # 6. Comparaison
    if model.comparisons:
        report += "## 6. Comparaison des solutions\n"
        for comp in model.comparisons:
            report += f"### Sujet : {comp.subject}\n"
            criteria = [s.criterion for s in comp.options[0].scores]
            report += "| Option | " + " | ".join(criteria) + " | Total pondéré |\n"
            report += "|---|" + "---|" * (len(criteria) + 1) + "\n"
            for option in comp.options:
                report += (f"| {_title(option.option)} | " + " | ".join(f"{s.score}/5" for s in option.scores)
                           + f" | **{option.total}** |\n")
            report += f"\n**Recommandation :** {_title(comp.recommended)}\n\n*Raison :* {comp.rationale}\n\n"

    # 7. Décisions
    if model.decisions:
        report += "## 7. Décisions architecturales\n"
        for d in model.decisions:
            report += f"- **{d.id} {d.title}** : {d.choice}. {d.justification}"
            if d.alternatives:
                report += f" *(alternatives : {', '.join(d.alternatives)})*"
            report += "\n"
        report += "\n"

    # 8. Validation
    if model.validation:
        report += "## 8. Validation de cohérence\n"
        report += f"**Modèle valide :** {'oui' if model.validation.is_valid else 'non'}\n\n"
        for issue in model.validation.issues:
            report += f"- [{issue.severity.value.upper()}] {issue.message}\n"
        if not model.validation.issues:
            report += "Aucun problème détecté.\n"
        report += "\n"

    # 9. Diagrammes
    report += "## 9. Diagrammes Techniques\n"
    for title, code in (("C4 Container", model.diagrams.c4_container), ("UML Component", model.diagrams.component),
                        ("UML Sequence", model.diagrams.sequence)):
        if code:
            report += f"### {title}\n```mermaid\n{code.strip()}\n```\n\n"
    if not any((model.diagrams.c4_container, model.diagrams.component, model.diagrams.sequence)):
        report += "*(Les diagrammes Mermaid sont générés dans l'interface de l'application).*\n\n"
    return report
