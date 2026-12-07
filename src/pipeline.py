"""Orchestrateur du pipeline : point d'intégration des 3 membres.

app.py ne doit contenir AUCUNE logique métier : il appelle ces fonctions.

    analyze  : description -> ProjectRequirements (LLM + garde-fous + second avis ML)   Membre 1
    design   : architecture, composants, comparaison, validation                          Membres 2 et 3
    render   : diagrammes C4, UML Component, UML Sequence                                 Membres 2 et 3
"""
from src.core.schemas import ArchitectureModel, ProjectRequirements


def analyze(description: str, answers: dict[str, str] | None = None) -> ProjectRequirements:
    """Étape 2 (Membre 1) : extraction des besoins, classification ML incluse."""
    from src.services.requirements_analyzer import analyze_requirements

    return analyze_requirements(description, answers)


def design(requirements: ProjectRequirements) -> ArchitectureModel:
    """Étapes 3-6 (Membres 2 et 3) : architecture, composants, comparaison, validation."""
    from src.engine.architecture.architecture_engine import build_architecture
    from src.engine.evaluation.solution_comparator import compare_solutions
    from src.engine.evaluation.validator import validate_model

    model = build_architecture(requirements)
    model.comparisons = compare_solutions(model)
    model.validation = validate_model(model)
    return model


def render(model: ArchitectureModel) -> ArchitectureModel:
    """Étapes 7-8 (Membres 2 et 3) : diagrammes Mermaid."""
    from src.generators.c4_generator import generate_c4_diagram
    from src.generators.component_generator import generate_component
    from src.generators.sequence_generator import generate_sequence_diagram

    model.diagrams.c4_container = generate_c4_diagram(model)
    model.diagrams.component = generate_component(model)
    model.diagrams.sequence = generate_sequence_diagram(model)
    return model


def run_pipeline(description: str, answers: dict[str, str] | None = None) -> ArchitectureModel:
    """Pipeline complet."""
    return render(design(analyze(description, answers)))
