"""Tests de l'analyse des besoins (sans serveur : réponses du LLM simulées). Membre 1."""
import json
from pathlib import Path

import pytest

from config import settings
from src.core.enums import Priority
from src.core.schemas import ArchitectureModel, ProjectRequirements
from src.services import llm_service
from src.services import grounding as g
from src.services.clarification import find_missing, to_questions
from src.services.requirements_analyzer import (
    INFERRED_PREFIX,
    analyze_requirements,
    analyze_with_report,
    check_coverage,
)

FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "analysis_cases.json").read_text(encoding="utf-8"))
SAMPLE = FIXTURES / "sample_model.json"


def read(case):
    return (FIXTURES / case["file"]).read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_cache(monkeypatch):
    monkeypatch.setattr(settings, "LLM_CACHE", False)


def fake_llm(monkeypatch, payload):
    monkeypatch.setattr(llm_service, "_complete", lambda messages, schema: json.dumps(payload, ensure_ascii=False))


# Réponse "réaliste" d'un petit modèle sur le cas e-learning, avec des hallucinations
E_LEARNING_LLM = {
    "project_name": "Plateforme e-learning",
    "summary": "Plateforme de cours vidéo, examens et suivi pour étudiants et enseignants.",
    "functional": [
        {"description": "Consulter des cours vidéo", "evidence": "consulter des cours vidéo", "priority": "must"},
        {"description": "Passer des examens", "evidence": "passer des examens", "priority": "must"},
        {"description": "Suivre sa progression", "evidence": "suivre leur progression", "priority": "should"},
        {"description": "Publier des cours", "evidence": "Les enseignants peuvent publier des cours", "priority": "must"},
        {"description": "Consulter les résultats", "evidence": "consulter les résultats", "priority": "should"},
        # --- hallucinations à rejeter ---
        {"description": "Payer les cours en ligne", "evidence": "paiement par carte bancaire", "priority": "must"},
        {"description": "Passer des examens", "evidence": "passer des examens", "priority": "must"},  # doublon
    ],
    "non_functional": [
        {"category": "security", "description": "Accès protégé selon le rôle", "evidence": "", "priority": "must"},
        {"category": "performance", "description": "Supporter 10000 utilisateurs", "evidence": "", "priority": "should"},
        {"category": "maintainability", "description": "Utiliser PostgreSQL", "evidence": "", "priority": "should"},
    ],
    "constraints": [
        {"type": "budget", "description": "Budget de 5000 euros", "evidence": "budget de 5000 euros"},
        {"type": "team", "description": "Petite équipe", "evidence": "une petite équipe"},
    ],
}


def test_e_learning_hallucinations_are_rejected(monkeypatch):
    fake_llm(monkeypatch, E_LEARNING_LLM)
    req, dropped = analyze_with_report(read(CASES[1]))

    descs = [f.description for f in req.functional]
    assert descs == ["Consulter des cours vidéo", "Passer des examens", "Suivre sa progression",
                     "Publier des cours", "Consulter les résultats"]
    assert [f.id for f in req.functional] == ["FR-01", "FR-02", "FR-03", "FR-04", "FR-05"]

    # NFR déduit gardé mais marqué et jamais "must" ; chiffre inventé et techno rejetés
    assert len(req.non_functional) == 1
    nfr = req.non_functional[0]
    assert nfr.description.startswith(INFERRED_PREFIX) and nfr.priority == Priority.SHOULD
    assert req.constraints == []  # budget et équipe inventés

    reasons = " | ".join(dropped)
    assert "citation absente" in reasons and "doublon" in reasons
    assert "chiffre inventé" in reasons and "technologie non mentionnée" in reasons


def test_output_matches_contract(monkeypatch):
    fake_llm(monkeypatch, E_LEARNING_LLM)
    req = analyze_requirements(read(CASES[1]))
    assert ProjectRequirements.model_validate(req.model_dump(mode="json"))


def test_numbers_in_output_exist_in_source(monkeypatch):
    fake_llm(monkeypatch, E_LEARNING_LLM)
    source = read(CASES[1])
    req = analyze_requirements(source)
    text = " ".join([req.summary] + [r.description for r in req.functional + req.non_functional + req.constraints])
    assert g.numbers_grounded(text, source)


def test_hallucinated_project_name_falls_back(monkeypatch):
    payload = dict(E_LEARNING_LLM, project_name="Moodle sur AWS", summary="Un système de 1 million d'étudiants.")
    fake_llm(monkeypatch, payload)
    req = analyze_requirements(read(CASES[1]))
    assert "AWS" not in req.project_name and "million" not in req.summary


def test_retry_when_everything_is_hallucinated(monkeypatch):
    bad = dict(E_LEARNING_LLM, functional=[
        {"description": "Gérer la blockchain", "evidence": "blockchain décentralisée", "priority": "must"}])
    outputs = iter([json.dumps(bad), json.dumps(E_LEARNING_LLM)])
    monkeypatch.setattr(llm_service, "_complete", lambda m, s: next(outputs))
    req = analyze_requirements(read(CASES[1]))
    assert len(req.functional) == 5


def test_description_too_short():
    with pytest.raises(ValueError):
        analyze_requirements("app")


def test_answers_are_integrated_and_not_asked_again(monkeypatch):
    fake_llm(monkeypatch, E_LEARNING_LLM)
    source = read(CASES[1])
    first = analyze_requirements(source)
    q_users = next(q.question for q in first.questions if "utilisateurs" in q.question)
    second = analyze_requirements(source, answers={q_users: "environ 500 étudiants"})
    assert all(q.question != q_users for q in second.questions)
    assert "Nombre d'utilisateurs" not in second.missing_info


# ------------------------- informations manquantes -------------------------- #
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_missing_info_per_project(case):
    keys = {m.key for m in find_missing(read(case))}
    assert keys == set(case["expected_missing"])


def test_questions_are_limited_and_sensitive_domain_first():
    missing = find_missing(read(CASES[4]))  # bancaire incomplet
    questions = to_questions(missing)
    assert len(questions) == 5
    assert "conformité" in questions[0].question.lower()


# ----------------------------- garde-fous purs ------------------------------ #
def test_evidence_grounding():
    src = "Les enseignants peuvent publier des cours et consulter les résultats."
    assert g.evidence_is_grounded("publier des cours", src)
    assert g.evidence_is_grounded("Les enseignants peuvent publier des cours", src)
    assert not g.evidence_is_grounded("gérer la facturation des abonnements", src)
    assert not g.evidence_is_grounded("cours", src)  # trop court pour prouver quoi que ce soit


def test_numbers_and_tech_guards():
    assert g.numbers_grounded("Budget de 1000 euros", "budget de 1 000 euros")
    assert not g.numbers_grounded("99.9% de disponibilité", "forte disponibilité")
    assert g.unmentioned_tech("Utiliser React", "une interface web") == {"react"}
    assert g.unmentioned_tech("Utiliser React", "front en React") == set()


# ------------------------- couverture des besoins --------------------------- #
def test_coverage_ok_and_ko():
    model = ArchitectureModel.model_validate(json.loads(SAMPLE.read_text(encoding="utf-8")))
    assert check_coverage(model) == []

    model.components[0].satisfies = []  # frontend ne satisfait plus rien
    model.components[1].satisfies = ["FR-99"]  # besoin inexistant
    issues = " | ".join(check_coverage(model))
    assert "ne satisfait aucun besoin" in issues and "FR-99" in issues
