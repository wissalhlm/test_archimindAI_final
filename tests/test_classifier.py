"""Tests du classifieur utilisé par l'analyse des besoins. Membre 1."""
import pytest

from src.core.enums import NonFunctionalCategory as NFC
from src.core.schemas import FunctionalRequirement as FR
from src.core.schemas import NonFunctionalRequirement as NFR
from src.ml import classifier as C

pytestmark = pytest.mark.skipif(not C.is_available(), reason="modèle non entraîné (python -m src.ml.train)")


@pytest.mark.parametrize("text,expected", [
    ("Le système doit répondre en moins de 2 secondes", "PE"),
    ("Le site doit être disponible 99,9 % du temps", "A"),
    ("Les mots de passe doivent être stockés chiffrés", "SE"),
    ("The system shall encrypt all passwords", "SE"),
    ("L'utilisateur peut créer un compte avec son adresse e-mail", "F"),
])
def test_predictions_on_clear_requirements(text, expected):
    pred = C.get_classifier().predict([text])[0]
    assert pred.label == expected
    assert 0 <= pred.confidence <= 1 and len(pred.top3) == 3


def test_empty_input():
    assert C.get_classifier().predict([]) == []
    assert C.classify_requirements([], []) == []


def test_detects_nfr_hidden_among_functional():
    result = C.classify_requirements([FR(id="FR-01", description="Le système doit répondre en moins de 2 secondes")], [])
    assert result[0].ml_label == "PE" and not result[0].agrees_with_llm and "non fonctionnel" in result[0].alert


def test_detects_wrong_nfr_category():
    nfr = NFR(id="NFR-01", category=NFC.SECURITY, description="Le site doit être disponible 99,9 % du temps")
    result = C.classify_requirements([], [nfr])[0]
    assert not result.agrees_with_llm and "Catégorie différente" in result.alert


def test_agreement_gives_no_alert():
    result = C.classify_requirements(
        [FR(id="FR-01", description="L'utilisateur peut créer un compte avec son adresse e-mail")],
        [NFR(id="NFR-01", category=NFC.PERFORMANCE, description="Le système doit répondre en moins de 2 secondes")],
    )
    assert all(r.agrees_with_llm and not r.alert for r in result)


def test_inferred_prefix_is_ignored():
    nfr = NFR(id="NFR-01", category=NFC.PERFORMANCE, description="[Déduit] Le système doit répondre en moins de 2 secondes")
    result = C.classify_requirements([], [nfr])[0]
    assert not result.text.startswith("[Déduit]") and result.ml_label == "PE"


def test_never_raises_without_model(monkeypatch):
    def broken():
        raise FileNotFoundError("modèle absent")
    monkeypatch.setattr(C, "get_classifier", broken)
    assert C.classify_requirements([FR(id="FR-01", description="Créer un compte")], []) == []
