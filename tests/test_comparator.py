"""Tests de la comparaison, de la validation et du rapport. Membre 3."""
import json
from pathlib import Path

import pytest

from src.core.enums import ArchitectureStyleName as S, Severity
from src.core.schemas import ArchitectureModel, ComponentRelationship, ProjectRequirements
from src.engine.architecture.architecture_engine import build_architecture
from src.engine.evaluation.solution_comparator import CRITERIA, compare_architectures, compare_solutions
from src.engine.evaluation.validator import validate_model
from src.generators.report_generator import generate_markdown_report

FIXTURES = Path(__file__).parent / "fixtures"
PROJECTS = ["task_manager", "elearning", "ecommerce", "medical_appointments", "banking_incomplete"]


def build(name: str) -> ArchitectureModel:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return build_architecture(ProjectRequirements.model_validate(data.get("requirements", data)))


# ----- Comparaison -------------------------------------------------------------
@pytest.mark.parametrize("name", PROJECTS)
def test_comparison_structure(name):
    comparison = compare_architectures(build(name))
    assert comparison.subject == "Style architectural"
    assert len(comparison.options) == 3
    for option in comparison.options:
        assert [s.criterion for s in option.scores] == list(CRITERIA)
        assert all(1 <= s.score <= 5 and s.comment for s in option.scores)
        assert 1 <= option.total <= 5
    totals = [o.total for o in comparison.options]
    assert totals == sorted(totals, reverse=True)
    assert comparison.recommended == comparison.options[0].option


@pytest.mark.parametrize("name", PROJECTS)
def test_comparison_agrees_with_rule_engine(name):
    model = build(name)
    assert compare_architectures(model).recommended == model.style.name.value


def test_context_changes_the_weights():
    small = compare_architectures(build("task_manager"))
    large = compare_architectures(build("ecommerce"))
    assert small.recommended == S.MONOLITH.value and "budget limité" in small.rationale
    assert large.recommended == S.MICROSERVICES.value and "forte volumétrie" in large.rationale


def test_compare_solutions_returns_list():
    result = compare_solutions(build("elearning"))
    assert isinstance(result, list) and len(result) == 1


# ----- Validation --------------------------------------------------------------
@pytest.mark.parametrize("name", PROJECTS)
def test_generated_models_are_valid(name):
    report = validate_model(build(name))
    assert report.is_valid
    assert not [i for i in report.issues if i.severity == Severity.ERROR]


def test_broken_relation_is_an_error():
    model = build("task_manager")
    model.relationships.append(ComponentRelationship(source="frontend", target="fantome"))
    report = validate_model(model)
    assert not report.is_valid
    assert any("fantome" in i.message for i in report.issues if i.severity == Severity.ERROR)


def test_frontend_to_database_is_a_warning():
    model = build("task_manager")
    model.relationships.append(ComponentRelationship(source="frontend", target="db"))
    assert any("frontend accède directement" in i.message for i in validate_model(model).issues)


def test_missing_information_is_reported():
    issues = validate_model(build("banking_incomplete")).issues
    assert any(i.severity == Severity.INFO and "manquante" in i.message for i in issues)


# ----- Rapport -----------------------------------------------------------------
def test_report_contains_all_sections():
    model = build("elearning")
    model.comparisons = compare_solutions(model)
    model.validation = validate_model(model)
    report = generate_markdown_report(model)
    for title in ("Besoins extraits", "Style Architectural", "Composants", "Comparaison des solutions",
                  "Décisions architecturales", "Validation de cohérence"):
        assert title in report, title
