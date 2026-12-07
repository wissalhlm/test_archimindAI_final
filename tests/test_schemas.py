"""Tests du contrat de données (src/core/schemas.py, enums.py) — Membre 2."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.enums import ArchitectureStyleName, ComponentType, Priority, RelationType
from src.core.schemas import (
    ArchitectureComponent,
    ArchitectureModel,
    ComponentRelationship,
    ProjectRequirements,
)

FIXTURES = Path(__file__).parent / "fixtures"
PROJECTS = ["task_manager", "elearning", "ecommerce", "medical_appointments", "banking_incomplete"]


def test_sample_model_matches_contract():
    data = json.loads((FIXTURES / "sample_model.json").read_text(encoding="utf-8"))
    model = ArchitectureModel.model_validate(data)
    assert model.style.name == ArchitectureStyleName.MODULAR_MONOLITH
    assert {c.id for c in model.components} == {"frontend", "backend", "auth", "db", "video"}


@pytest.mark.parametrize("name", PROJECTS)
def test_project_fixtures_match_contract(name):
    req = ProjectRequirements.model_validate_json((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    assert req.functional and req.project_name


def test_json_roundtrip_sample_model():
    data = json.loads((FIXTURES / "sample_model.json").read_text(encoding="utf-8"))
    model = ArchitectureModel.model_validate(data)
    assert ArchitectureModel.model_validate_json(model.model_dump_json()) == model


def test_module_component_type():
    mod = ArchitectureComponent(id="quiz", name="Quiz", type=ComponentType.MODULE, responsibility="Examens")
    assert mod.type == ComponentType.MODULE


@pytest.mark.parametrize("value", ["monolith", "modular_monolith", "microservices"])
def test_style_values(value):
    assert ArchitectureStyleName(value).value == value


def test_priority_values():
    assert [p.value for p in Priority][:2] == ["must", "should"]


def test_relation_default_is_calls():
    assert ComponentRelationship(source="a", target="b").type == RelationType.CALLS


def test_invalid_enum_rejected():
    with pytest.raises(ValidationError):
        ArchitectureComponent(id="x", name="X", type="spaceship", responsibility="?")