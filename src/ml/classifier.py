"""Classifieur d'exigences utilisé par l'agent (outil « classify_requirements »).

Rôle dans le pipeline : le LLM extrait et catégorise les besoins ; le modèle ML,
entraîné sur des exigences annotées par des experts, donne un second avis chiffré.
En cas de désaccord, une alerte est remontée à l'utilisateur (« ML = perception,
LLM = raisonnement, l'humain arbitre »).

Usage en ligne de commande :
    python -m src.ml.classifier "Le système doit répondre en moins de 2 secondes"
    python -m src.ml.classifier --csv data/examples/exemple_cahier_des_charges.csv --text-col exigence
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib

from src.core.schemas import (
    FunctionalRequirement,
    NonFunctionalRequirement,
    RequirementClassification,
)
from src.ml.paths import CLASSIFIER_PATH, PROBA_MODEL_PATH
from src.ml.taxonomy import LABEL_FR, is_functional, nfr_category

log = logging.getLogger(__name__)

# Seuils mesurés sur les 122 exigences françaises de test : à 60 % de confiance (et avec les deux
# modèles d'accord), le type fonctionnel / non fonctionnel annoncé est juste dans 93 % des cas.
ALERT_CONFIDENCE = 0.60       # confiance minimale pour contredire la catégorie du LLM
ALERT_TYPE_CONFIDENCE = 0.60  # confiance minimale pour contredire le type (fonctionnel / non fonctionnel)
INFERRED_PREFIX = "[Déduit] "


@dataclass
class Prediction:
    text: str
    label: str
    confidence: float
    top3: list[tuple[str, float]]
    models_agree: bool  # SVM et régression logistique donnent-ils la même classe ?

    @property
    def functional(self) -> bool:
        return is_functional(self.label)

    @property
    def label_name(self) -> str:
        return LABEL_FR.get(self.label, self.label)


class RequirementClassifier:
    """Charge les deux modèles (SVM : classe ; régression logistique : confiance)."""

    def __init__(self, model_path: Path = CLASSIFIER_PATH, proba_path: Path = PROBA_MODEL_PATH) -> None:
        if not model_path.exists() or not proba_path.exists():
            raise FileNotFoundError(
                f"Modèle ML introuvable ({model_path.name}). Lancez : python -m src.ml.train"
            )
        self.model = joblib.load(model_path)
        self.proba_model = joblib.load(proba_path)
        self.classes = list(self.proba_model.named_steps["clf"].classes_)

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        labels = self.model.predict(texts)
        probas = self.proba_model.predict_proba(texts)
        out = []
        for text, label, probs in zip(texts, labels, probas):
            ranked = sorted(zip(self.classes, probs), key=lambda x: -x[1])
            confidence = float(dict(ranked)[label])
            out.append(Prediction(text, str(label), round(confidence, 3),
                                  [(c, round(float(p), 3)) for c, p in ranked[:3]], ranked[0][0] == label))
        return out


@lru_cache(maxsize=1)
def get_classifier() -> RequirementClassifier:
    return RequirementClassifier()


def is_available() -> bool:
    return CLASSIFIER_PATH.exists() and PROBA_MODEL_PATH.exists()


# --------------------------------------------------------------------------- #
# Confrontation ML / LLM
# --------------------------------------------------------------------------- #
def _compare(pred: Prediction, llm_functional: bool, llm_category) -> tuple[bool, str]:
    """Renvoie (accord, alerte éventuelle)."""
    if pred.functional != llm_functional:
        # Asymétrie volontaire : 61 % des exigences d'entraînement sont fonctionnelles, le modèle
        # a donc tendance à voir du « fonctionnel » dans les phrases courtes. On ne s'en sert que
        # pour repérer un besoin non fonctionnel caché parmi les besoins fonctionnels.
        if pred.functional or not (pred.models_agree and pred.confidence >= ALERT_TYPE_CONFIDENCE):
            return False, ""  # désaccord, mais le ML n'est pas assez sûr pour alerter
        seen = "fonctionnel" if pred.functional else f"non fonctionnel ({pred.label_name})"
        return False, f"Le modèle ML voit plutôt un besoin {seen} (confiance {pred.confidence:.0%}) : à vérifier."
    if llm_functional:
        return True, ""
    ml_category = nfr_category(pred.label)
    if ml_category is None or llm_category is None or ml_category == llm_category:
        return True, ""
    if not (pred.models_agree and pred.confidence >= ALERT_CONFIDENCE):
        return False, ""
    return False, (f"Catégorie différente : LLM « {llm_category.value} », ML « {pred.label_name} » "
                   f"(confiance {pred.confidence:.0%}).")


def classify_requirements(
    functional: list[FunctionalRequirement], non_functional: list[NonFunctionalRequirement]
) -> list[RequirementClassification]:
    """Classe chaque besoin extrait par le LLM et signale les désaccords.

    Ne lève jamais d'erreur : sans modèle entraîné, renvoie une liste vide (l'application continue).
    """
    items = [(r.id, r.description, True, None) for r in functional]
    items += [(r.id, r.description.removeprefix(INFERRED_PREFIX), False, r.category) for r in non_functional]
    if not items:
        return []
    try:
        predictions = get_classifier().predict([text for _, text, _, _ in items])
    except Exception as exc:  # modèle absent ou incompatible : on n'empêche pas l'analyse
        log.warning("Classification ML indisponible : %s", exc)
        return []

    results = []
    for (rid, text, llm_functional, llm_category), pred in zip(items, predictions):
        agrees, alert = _compare(pred, llm_functional, llm_category)
        results.append(RequirementClassification(
            requirement_id=rid, text=text, ml_label=pred.label, ml_label_name=pred.label_name,
            ml_functional=pred.functional, confidence=pred.confidence,
            top3=[f"{LABEL_FR.get(c, c)} ({p:.0%})" for c, p in pred.top3],
            agrees_with_llm=agrees, alert=alert,
        ))
    return results


# --------------------------------------------------------------------------- #
# Ligne de commande
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Classe des exigences (FR / NFR et 12 classes).")
    ap.add_argument("texts", nargs="*", help="exigences à classer")
    ap.add_argument("--csv", help="fichier CSV d'exigences")
    ap.add_argument("--text-col", default="exigence")
    args = ap.parse_args()

    texts = list(args.texts)
    if args.csv:
        import pandas as pd
        texts += pd.read_csv(args.csv)[args.text_col].astype(str).tolist()
    for p in get_classifier().predict(texts):
        doute = "" if p.models_agree else "  (modèles en désaccord : incertain)"
        print(f"- {p.text}\n    -> {p.label} {p.label_name} | {'fonctionnelle' if p.functional else 'non fonctionnelle'}"
              f" | confiance {p.confidence:.0%} | top 3 : "
              + ", ".join(f"{LABEL_FR.get(c, c)} {v:.0%}" for c, v in p.top3) + doute)


if __name__ == "__main__":
    main()
