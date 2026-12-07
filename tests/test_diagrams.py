"""Tests des générateurs de diagrammes.

Section UML Component : Membre 2. Les sections C4 et Sequence appartiennent au Membre 3.
"""
import json
from pathlib import Path

import pytest

from src.core.schemas import ArchitectureModel, ProjectRequirements
from src.engine.architecture import ArchitectureEngine
from src.generators.component_generator import (
    ComponentDiagramGenerator,
    escape_label,
    generate_component,
    safe_id,
)

FIXTURES = Path(__file__).parent / "fixtures"
PROJECTS = ["task_manager", "elearning", "ecommerce", "medical_appointments", "banking_incomplete"]


def load(name: str) -> ProjectRequirements:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return ProjectRequirements.model_validate(data.get("requirements", data))


def sample_model() -> ArchitectureModel:
    return ArchitectureModel.model_validate_json((FIXTURES / "sample_model.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine():
    return ArchitectureEngine()


# =========================== UML Component (Membre 2) =========================== #
class TestComponentDiagram:
    def test_works_on_team_sample_model(self):
        code = generate_component(sample_model())
        assert "flowchart LR" in code
        for cid in ("frontend", "backend", "auth", "db", "video"):
            assert safe_id(cid) in code

    @pytest.mark.parametrize("name", PROJECTS)
    def test_all_components_and_relations_rendered(self, engine, name):
        model = engine.build(load(name))
        code = generate_component(model)
        for c in model.components:
            assert safe_id(c.id) in code
        edges = [line for line in code.splitlines() if "-->" in line or "-.->" in line]
        assert len(edges) == len(model.relationships)

    def test_async_edges_dashed(self, engine):
        model = engine.build(load("ecommerce"))
        n_async = sum(r.type.value in ("publishes", "subscribes") for r in model.relationships)
        assert n_async > 0 and generate_component(model).count("-.->") == n_async

    def test_modules_grouped_in_backend(self, engine):
        code = generate_component(engine.build(load("elearning")))
        assert "subgraph c_backend_box" in code
        assert code.count("subgraph") == code.count("\n    end")

    def test_database_is_cylinder(self, engine):
        assert 'c_db[("' in generate_component(engine.build(load("task_manager")))

    def test_technologies_can_be_hidden(self, engine):
        model = engine.build(load("task_manager"))
        assert "<i>[" in generate_component(model)
        assert "<i>[" not in generate_component(model, show_technologies=False)

    def test_returns_string_for_pipeline(self):
        # src/pipeline.py : model.diagrams.component = generate_component(model)
        model = sample_model()
        code = generate_component(model)
        assert isinstance(code, str) and code.startswith("---")
        assert model.diagrams.component is None  # le générateur ne modifie pas le modèle

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            ComponentDiagramGenerator(direction="XX")

    @pytest.mark.parametrize("raw,expected", [('a "b"', "a &quot;b&quot;"), ("a|b", "a&#124;b"), ("<x>", "&lt;x&gt;")])
    def test_escape_label(self, raw, expected):
        assert escape_label(raw) == expected

    def test_safe_id_avoids_reserved_words(self):
        assert safe_id("end") == "c_end"