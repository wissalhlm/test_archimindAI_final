"""Tests du catalogue, des règles et du moteur d'architecture — Membre 2."""
import json
from pathlib import Path

import pytest

from src.core.enums import ArchitectureStyleName as S, ConstraintType
from src.core.exceptions import CatalogError, ValidationFailed
from src.core.schemas import ArchitectureModel, Constraint, ProjectRequirements
from src.engine.architecture import ArchitectureEngine, evaluate_rules, extract_context, load_catalog
from src.engine.architecture.architecture_engine import build_architecture
from src.engine.architecture.component_selector import CATALOG_DIR

FIXTURES = Path(__file__).parent / "fixtures"
PROJECTS = ["task_manager", "elearning", "ecommerce", "medical_appointments", "banking_incomplete"]


def load(name: str) -> ProjectRequirements:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return ProjectRequirements.model_validate(data.get("requirements", data))


def req_with(*constraints: tuple[str, str]) -> ProjectRequirements:
    return ProjectRequirements(
        project_name="Test", summary="Test",
        constraints=[Constraint(id=f"C-{i:02d}", type=t, description=d) for i, (t, d) in enumerate(constraints, 1)],
    )


@pytest.fixture(scope="module")
def engine():
    return ArchitectureEngine()


# ----- Catalogue ----------------------------------------------------------------
class TestCatalog:
    def test_loads(self):
        cat = load_catalog()
        assert {a.style for a in cat.architectures} == set(S)
        assert cat.component("db").type.value == "database"

    def test_each_category_has_technology(self):
        cat = load_catalog()
        for category in {c.category for c in cat.components} - {"domain"}:
            assert cat.technologies_for(category), category

    def test_missing_file(self, tmp_path):
        with pytest.raises(CatalogError, match="introuvable"):
            load_catalog(tmp_path)

    def test_broken_reference(self, tmp_path):
        for f in ("architectures", "technologies"):
            (tmp_path / f"{f}.json").write_text((CATALOG_DIR / f"{f}.json").read_text("utf-8"), "utf-8")
        comps = json.loads((CATALOG_DIR / "components.json").read_text("utf-8"))
        comps[0]["relations"].append({"target": "ghost", "type": "calls"})
        (tmp_path / "components.json").write_text(json.dumps(comps), "utf-8")
        with pytest.raises(CatalogError, match="cible inconnue"):
            load_catalog(tmp_path)


# ----- Lecture des contraintes ----------------------------------------------------
@pytest.mark.parametrize("ctype,text,attr,expected", [
    (ConstraintType.TEAM, "Petite équipe", "team", "small"),
    (ConstraintType.TEAM, "Équipe de 5 développeurs", "team", "medium"),
    (ConstraintType.TEAM, "Équipe de 15 personnes", "team", "large"),
    (ConstraintType.VOLUME, "Environ 50 utilisateurs", "scale", "small"),
    (ConstraintType.VOLUME, "500 000 clients", "scale", "large"),
    (ConstraintType.VOLUME, "Plusieurs millions de visites", "scale", "large"),
    (ConstraintType.BUDGET, "Budget très limité", "budget", "low"),
    (ConstraintType.BUDGET, "Budget confortable", "budget", "high"),
    (ConstraintType.DEADLINE, "MVP en 7 jours", "deadline_weeks", 1.0),
    (ConstraintType.DEADLINE, "Livraison en 6 semaines", "deadline_weeks", 6.0),
])
def test_extract_context(ctype, text, attr, expected):
    ctx = extract_context(req_with((ctype, text)))
    assert getattr(ctx, attr) == pytest.approx(expected) if isinstance(expected, float) else getattr(ctx, attr) == expected


def test_regulated_domain_detected():
    assert extract_context(load("medical_appointments")).regulated
    assert extract_context(load("banking_incomplete")).regulated
    assert not extract_context(load("task_manager")).regulated


def test_no_signal_no_rule():
    assert evaluate_rules(ProjectRequirements(project_name="Vide", summary="")) == []


# ----- Choix du style (5 scénarios de la fiche + exemple de l'équipe) -------------
@pytest.mark.parametrize("name,expected", [
    ("task_manager", S.MONOLITH),
    ("elearning", S.MODULAR_MONOLITH),
    ("ecommerce", S.MICROSERVICES),
    ("medical_appointments", S.MODULAR_MONOLITH),
    ("banking_incomplete", S.MODULAR_MONOLITH),
    ("sample_model", S.MODULAR_MONOLITH),
])
def test_expected_style(engine, name, expected):
    assert engine.build(load(name)).style.name == expected


@pytest.mark.parametrize("name", PROJECTS)
class TestEngine:
    def test_ranking(self, engine, name):
        ranking, _ = engine.rank_styles(load(name))
        scores = [s.score for s in ranking]
        assert scores == sorted(scores, reverse=True) and all(0 <= s <= 100 for s in scores)

    def test_model_valid_and_serialisable(self, engine, name):
        model = engine.build(load(name))
        assert ArchitectureModel.model_validate_json(model.model_dump_json()) == model
        assert len(model.style.alternatives_considered) == 2

    def test_style_decision_first(self, engine, name):
        model = engine.build(load(name))
        ad = model.decisions[0]
        assert ad.id == "AD-01" and ad.title == "Style architectural"
        assert ad.justification and len(ad.alternatives) == 2

    def test_decision_ids_unique(self, engine, name):
        ids = [d.id for d in engine.build(load(name)).decisions]
        assert len(ids) == len(set(ids))

    def test_member3_fields_left_empty(self, engine, name):
        model = engine.build(load(name))
        assert model.comparisons == [] and model.validation is None
        assert model.diagrams.c4_container is None and model.diagrams.sequence is None

    def test_deterministic(self, engine, name):
        a, b = engine.build(load(name)), engine.build(load(name))
        assert a.model_dump() == b.model_dump()


def test_pipeline_entry_point():
    # src/pipeline.py : model = build_architecture(requirements)
    model = build_architecture(load("sample_model"))
    assert isinstance(model, ArchitectureModel) and model.components


def test_catalog_dir_comes_from_settings():
    from config import settings
    assert CATALOG_DIR == settings.CATALOG_DIR


def test_consistency_check_rejects_bad_relation(engine):
    model = engine.build(load("task_manager"))
    model.relationships[0].target = "ghost"
    with pytest.raises(ValidationFailed, match="inconnu"):
        engine.check_consistency(model)