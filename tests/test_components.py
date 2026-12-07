"""Tests de la sélection des composants et de la cohérence besoins/composants/relations — Membre 2."""
import json
from pathlib import Path

import pytest

from src.core.enums import ArchitectureStyleName as S, ComponentType, RelationType as R
from src.core.schemas import ProjectRequirements
from src.engine.architecture import ArchitectureEngine, ComponentSelector
from src.engine.architecture.component_selector import keyword_match

FIXTURES = Path(__file__).parent / "fixtures"
PROJECTS = ["task_manager", "elearning", "ecommerce", "medical_appointments", "banking_incomplete"]


def load(name: str) -> ProjectRequirements:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return ProjectRequirements.model_validate(data.get("requirements", data))


@pytest.fixture(scope="module")
def engine():
    return ArchitectureEngine()


@pytest.fixture(scope="module")
def selector():
    return ComponentSelector()


@pytest.mark.parametrize("kw,text,expected", [
    ("vidéo", "Cours VIDEO en streaming", True),
    ("examen", "passer des examens", True),
    ("cours", "parcours utilisateur", False),
    ("rendez-vous", "prendre un rendez-vous", True),
])
def test_keyword_match(kw, text, expected):
    assert keyword_match(kw, text) is expected


# ----- Cohérence sur les 5 projets ---------------------------------------------------
@pytest.mark.parametrize("name", PROJECTS)
class TestCoherence:
    def test_core_components(self, engine, name):
        ids = {c.id for c in engine.build(load(name)).components}
        assert {"frontend", "backend", "db", "auth"} <= ids

    def test_every_functional_requirement_covered(self, engine, name):
        model = engine.build(load(name))
        covered = {rid for c in model.components for rid in c.satisfies}
        assert {f.id for f in model.requirements.functional} <= covered

    def test_every_component_connected(self, engine, name):
        model = engine.build(load(name))
        linked = {r.source for r in model.relationships} | {r.target for r in model.relationships}
        assert {c.id for c in model.components} <= linked

    def test_no_duplicate_relationship(self, engine, name):
        keys = [(r.source, r.target, r.type) for r in engine.build(load(name)).relationships]
        assert len(keys) == len(set(keys))

    def test_frontend_never_touches_database(self, engine, name):
        rels = engine.build(load(name)).relationships
        assert not any(r.source == "frontend" and r.target == "db" for r in rels)

    def test_technology_recommendations_reference_components(self, engine, name):
        model = engine.build(load(name))
        ids = {c.id for c in model.components}
        for t in model.technologies:
            assert t.component_id in ids and t.justification
            assert t.technology in model.components[[c.id for c in model.components].index(t.component_id)].technologies


@pytest.mark.parametrize("name,expected,forbidden", [
    ("task_manager", {"task_management", "notification"}, {"order_management", "course_management"}),
    ("elearning", {"course_management", "quiz_management", "progress_tracking", "video"}, {"payment"}),
    ("ecommerce", {"product_catalog", "order_management", "payment", "payment_provider", "notification"}, {"course_management"}),
    ("medical_appointments", {"appointment_management", "patient_records", "notification"}, {"product_catalog"}),
    ("banking_incomplete", {"account_management", "transaction_processing"}, {"course_management"}),
])
def test_expected_components(engine, name, expected, forbidden):
    ids = {c.id for c in engine.build(load(name)).components}
    assert expected <= ids and not (forbidden & ids)


def test_traceability_elearning(engine):
    model = engine.build(load("elearning"))
    by_id = {c.id: c for c in model.components}
    assert "FR-04" in by_id["quiz_management"].satisfies
    assert "FR-03" in by_id["video"].satisfies
    assert "NFR-01" in by_id["auth"].satisfies


# ----- Structure selon le style ---------------------------------------------------------
def test_monolith_structure(selector):
    res = selector.select(load("elearning"), S.MONOLITH)
    modules = [c for c in res.components if c.type == ComponentType.MODULE]
    assert {"course_management", "quiz_management"} <= {m.id for m in modules}
    assert {r.source for r in res.relationships if r.target == "db"} <= {"backend", "auth"}
    assert not any(r.type in (R.PUBLISHES, R.SUBSCRIBES) for r in res.relationships)


def test_modular_monolith_structure(selector):
    res = selector.select(load("elearning"), S.MODULAR_MONOLITH)
    writers = {r.source for r in res.relationships if r.target == "db"}
    assert {"course_management", "quiz_management"} <= writers


def test_microservices_structure(selector):
    res = selector.select(load("ecommerce"), S.MICROSERVICES)
    by_id = {c.id: c for c in res.components}
    assert "api_gateway" in by_id and "message_broker" in by_id
    assert by_id["order_management"].type == ComponentType.SERVICE
    assert not any(c.type == ComponentType.MODULE for c in res.components)
    assert any(r.source == "frontend" and r.target == "api_gateway" for r in res.relationships)
    assert any(r.type == R.PUBLISHES and r.target == "message_broker" for r in res.relationships)


def test_small_team_low_budget_simple_technologies(selector):
    techs = {t.component_id: t.technology for t in selector.select(load("task_manager"), S.MONOLITH).technologies}
    assert techs["auth"].startswith("JWT")