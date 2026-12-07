"""Moteur d'architecture (Membre 2)."""
from src.engine.architecture.architecture_engine import ArchitectureEngine, build_architecture  # noqa: F401
from src.engine.architecture.architecture_rules import evaluate_rules, extract_context  # noqa: F401
from src.engine.architecture.component_selector import (  # noqa: F401
    ComponentSelector,
    get_default_catalog,
    load_catalog,
)