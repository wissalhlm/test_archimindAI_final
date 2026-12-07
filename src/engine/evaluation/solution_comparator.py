"""Comparaison des styles architecturaux selon des critères pondérés. Propriétaire : Membre 3.

Principe :
  1. chaque style reçoit une note de 1 à 5 par critère (5 = meilleur ; pour le coût et
     la complexité, 5 = le moins cher / le plus simple) ;
  2. le poids de chaque critère dépend du projet : contraintes (équipe, budget, délai,
     volumétrie), besoins non fonctionnels, et exigences repérées par le modèle ML ;
  3. le total est la moyenne pondérée ; le style au meilleur total est recommandé.
"""
from __future__ import annotations

from src.core.enums import ArchitectureStyleName as S, NonFunctionalCategory as NFC, Priority
from src.core.schemas import ArchitectureModel, CriterionScore, OptionEvaluation, SolutionComparison
from src.engine.architecture.architecture_rules import extract_context

CRITERIA = ("Coût", "Complexité", "Scalabilité", "Maintenabilité", "Disponibilité")

# Note de chaque style par critère, avec la justification affichée
GRID: dict[S, dict[str, tuple[int, str]]] = {
    S.MONOLITH: {
        "Coût": (5, "Un seul déploiement, infrastructure minimale"),
        "Complexité": (5, "Le plus simple à développer et déboguer"),
        "Scalabilité": (2, "Mise à l'échelle de toute l'application d'un bloc"),
        "Maintenabilité": (2, "Couplage croissant avec la taille du code"),
        "Disponibilité": (2, "Une panne peut arrêter tout le système"),
    },
    S.MODULAR_MONOLITH: {
        "Coût": (4, "Un seul déploiement, coût modéré"),
        "Complexité": (4, "Simple, avec des frontières de modules à respecter"),
        "Scalabilité": (3, "Mise à l'échelle horizontale de l'ensemble"),
        "Maintenabilité": (4, "Modules métier isolés et interfaces explicites"),
        "Disponibilité": (3, "Isolation logique des modules, déploiement unique"),
    },
    S.MICROSERVICES: {
        "Coût": (2, "Plusieurs services, réseau et supervision à financer"),
        "Complexité": (1, "Systèmes distribués, CI/CD et observabilité exigeants"),
        "Scalabilité": (5, "Chaque service évolue indépendamment"),
        "Maintenabilité": (4, "Services autonomes, mais cohérence des données difficile"),
        "Disponibilité": (5, "Isolation des pannes entre services"),
    },
}

STYLE_NAMES = {S.MONOLITH: "Monolithe", S.MODULAR_MONOLITH: "Modular monolith", S.MICROSERVICES: "Microservices"}
ML_BONUS, ML_BONUS_MAX = 0.5, 1.0


def criterion_weights(model: ArchitectureModel) -> tuple[dict[str, float], list[str]]:
    """Poids des critères selon le projet, avec les raisons (traçabilité)."""
    req = model.requirements
    ctx = extract_context(req)
    w = {c: 1.0 for c in CRITERIA}
    reasons: list[str] = []

    def bump(criterion: str, value: float, reason: str) -> None:
        w[criterion] += value
        reasons.append(f"{criterion} +{value:g} : {reason}")

    if ctx.budget == "low":
        bump("Coût", 2, "budget limité")
    if ctx.team == "small":
        bump("Complexité", 2, "petite équipe")
    elif ctx.team == "medium":
        bump("Complexité", 1, "équipe de taille moyenne")
    if ctx.deadline_weeks is not None and ctx.deadline_weeks <= 8:
        bump("Complexité", 1, "délai court")
    if ctx.scale == "large":
        bump("Scalabilité", 2, "forte volumétrie")
    if ctx.regulated:
        bump("Maintenabilité", 1, "domaine réglementé : données sensibles à isoler")

    must = {n.category for n in req.non_functional if n.priority == Priority.MUST}
    present = {n.category for n in req.non_functional}
    if NFC.SCALABILITY in must:
        bump("Scalabilité", 1.5, "exigence de scalabilité prioritaire")
    if NFC.AVAILABILITY in present:
        bump("Disponibilité", 1.5 if NFC.AVAILABILITY in must else 1, "exigence de disponibilité")
    if NFC.MAINTAINABILITY in present:
        bump("Maintenabilité", 1, "exigence de maintenabilité")
    if NFC.COST in present:
        bump("Coût", 1, "exigence de coût")

    # Exigences repérées par le modèle ML que le LLM n'avait pas catégorisées ainsi
    # (pas de double comptage avec les besoins non fonctionnels déjà pris en compte)
    llm_cat = {n.id: n.category for n in req.non_functional}
    ml = req.ml_classification
    ml_scale = sum(c.ml_label in ("SC", "PE") and llm_cat.get(c.requirement_id) not in (NFC.SCALABILITY, NFC.PERFORMANCE)
                   for c in ml)
    ml_avail = sum(c.ml_label in ("A", "FT") and llm_cat.get(c.requirement_id) != NFC.AVAILABILITY for c in ml)
    if ml_scale:
        bump("Scalabilité", min(ML_BONUS_MAX, ML_BONUS * ml_scale),
             f"{ml_scale} exigence(s) de performance / scalabilité détectée(s) par le modèle ML")
    if ml_avail:
        bump("Disponibilité", min(ML_BONUS_MAX, ML_BONUS * ml_avail),
             f"{ml_avail} exigence(s) de disponibilité détectée(s) par le modèle ML")
    return w, reasons


def compare_architectures(model: ArchitectureModel) -> SolutionComparison:
    """Compare le style retenu par le moteur et ses alternatives."""
    styles = [model.style.name, *model.style.alternatives_considered] if model.style else list(GRID)
    styles = list(dict.fromkeys(s for s in styles if s in GRID)) or list(GRID)
    weights, reasons = criterion_weights(model)
    total_weight = sum(weights.values())

    options = []
    for style in styles:
        scores = [CriterionScore(criterion=c, score=GRID[style][c][0], comment=GRID[style][c][1]) for c in CRITERIA]
        total = sum(weights[s.criterion] * s.score for s in scores) / total_weight
        options.append(OptionEvaluation(option=style.value, scores=scores, total=round(total, 2)))
    engine_rank = {style.value: i for i, style in enumerate(styles)}  # à égalité : ordre du moteur
    options.sort(key=lambda o: (-o.total, engine_rank[o.option]))

    best = options[0]
    engine_choice = model.style.name.value if model.style else best.option
    tied = [o for o in options[1:] if o.total == best.total]
    rationale = (f"{STYLE_NAMES[S(best.option)]} obtient la meilleure moyenne pondérée ({best.total}/5)"
                 + (f", à égalité avec {', '.join(STYLE_NAMES[S(o.option)] for o in tied)} ; départage en faveur "
                    "du choix du moteur de règles. " if tied else ". ")
                 + ("Critères renforcés pour ce projet : " + " ; ".join(reasons) + "."
                    if reasons else "Aucun critère n'est renforcé : poids égaux."))
    if best.option != engine_choice:
        rationale += (f" Le moteur de règles recommandait {STYLE_NAMES[S(engine_choice)]} : "
                      "les deux analyses divergent, le choix final revient à l'équipe.")
    else:
        rationale += " Ce résultat confirme le choix du moteur de règles."
    return SolutionComparison(subject="Style architectural", options=options,
                              recommended=best.option, rationale=rationale)


def compare_solutions(model: ArchitectureModel) -> list[SolutionComparison]:
    """Point d'entrée de src/pipeline.py (liste, pour pouvoir comparer d'autres sujets plus tard)."""
    return [compare_architectures(model)]
