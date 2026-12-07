"""Tests du modèle entraîné et de ses performances minimales (module ML). Membre 3."""
import json

import pytest

from src.ml.paths import CLASSIFIER_PATH, METRICS_PATH, PROBA_MODEL_PATH, REPORTS_DIR

pytestmark = pytest.mark.skipif(not CLASSIFIER_PATH.exists(), reason="modèle non entraîné (python -m src.ml.train)")


@pytest.fixture(scope="module")
def metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_model_files_exist():
    assert CLASSIFIER_PATH.exists() and PROBA_MODEL_PATH.exists() and METRICS_PATH.exists()


def test_english_baseline_reproduces_published_results(metrics):
    svm = metrics["baseline_anglais"]["modeles"]["svm_lineaire"]
    assert svm["accuracy"] >= 0.80            # référence publiée : 0.817 (validation croisée 10 folds)
    assert svm["accuracy_fonctionnel_vs_nf"] >= 0.85


def test_svm_is_the_best_baseline(metrics):
    assert metrics["baseline_anglais"]["meilleur"] == "svm_lineaire"


def test_french_performance_thresholds(metrics):
    deployed = metrics["modele_deploye"]
    strict, cv = deployed["test_francais_strict"], deployed["validation_croisee_francais"]
    assert strict["accuracy_fonctionnel_vs_nf"] >= 0.85
    assert cv["accuracy_fonctionnel_vs_nf"] >= 0.85
    assert cv["accuracy_5_categories"] >= 0.65


def test_reports_generated():
    for name in ("rapport_entrainement.md", "baseline_en_confusion_matrix.png", "francais_confusion_matrix.png"):
        assert (REPORTS_DIR / name).exists(), name
