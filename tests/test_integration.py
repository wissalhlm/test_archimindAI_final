"""Test de bout en bout du pipeline (LLM simulé, tout le reste réel). Partagé."""
import json

import pytest

from config import settings
from src import pipeline
from src.ml import classifier
from src.services import llm_service

DESCRIPTION = (
    "Nous voulons une plateforme e-learning où les étudiants peuvent consulter des cours vidéo, "
    "passer des examens et suivre leur progression. Les enseignants peuvent publier des cours et "
    "consulter les résultats. Le système doit répondre en moins de 2 secondes. Nous sommes une petite équipe."
)

FAKE_LLM = {
    "project_name": "Plateforme e-learning",
    "summary": "Plateforme de cours vidéo, examens et suivi de progression.",
    "functional": [
        {"description": "Consulter des cours vidéo", "evidence": "consulter des cours vidéo", "priority": "must"},
        {"description": "Passer des examens", "evidence": "passer des examens", "priority": "must"},
        {"description": "Suivre sa progression", "evidence": "suivre leur progression", "priority": "should"},
        {"description": "Publier des cours", "evidence": "Les enseignants peuvent publier des cours", "priority": "must"},
        # erreur volontaire : un besoin de performance rangé parmi les besoins fonctionnels
        {"description": "Le système doit répondre en moins de 2 secondes",
         "evidence": "Le système doit répondre en moins de 2 secondes", "priority": "must"},
    ],
    "non_functional": [],
    "constraints": [{"type": "team", "description": "Petite équipe", "evidence": "une petite équipe"}],
}


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setattr(settings, "LLM_CACHE", False)
    monkeypatch.setattr(llm_service, "_complete", lambda messages, schema: json.dumps(FAKE_LLM, ensure_ascii=False))


def test_full_pipeline(fake_llm):
    model = pipeline.run_pipeline(DESCRIPTION)
    assert model.style is not None and model.components
    assert model.comparisons and model.comparisons[0].recommended
    assert model.validation is not None and model.validation.is_valid
    assert model.diagrams.c4_container and model.diagrams.component and model.diagrams.sequence


@pytest.mark.skipif(not classifier.is_available(), reason="modèle non entraîné")
def test_ml_second_opinion_reaches_the_validation(fake_llm):
    model = pipeline.design(pipeline.analyze(DESCRIPTION))
    ml = {c.requirement_id: c for c in model.requirements.ml_classification}
    assert len(ml) == len(model.requirements.functional)
    hidden_nfr = next(r.id for r in model.requirements.functional if "2 secondes" in r.description)
    assert ml[hidden_nfr].ml_label == "PE" and ml[hidden_nfr].alert
    assert any("modèle ML" in i.message for i in model.validation.issues)
