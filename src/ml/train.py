"""Entraînement et évaluation du classifieur d'exigences.

Usage :
    python -m src.ml.train                  # complet (baseline anglaise + modèle bilingue)
    python -m src.ml.train --skip-baseline  # seulement le modèle déployé (plus rapide)

1. Baseline anglaise (comparaison des modèles) : Promise+, TF-IDF mots,
   régression logistique / SVM linéaire / Random Forest, validation croisée stratifiée 10 folds.
2. Modèle déployé, bilingue : Promise+ (anglais) + exigences françaises traduites et rédigées,
   TF-IDF mots + caractères, SVM linéaire (classe) et régression logistique non pondérée (confiance).
   Évaluation en français :
     a) test « strict » : entraîné SANS les 122 exigences françaises rédigées, testé dessus ;
     b) validation croisée 5 folds sur ces 122 exigences.

Sorties : models/classifier_svm.joblib, models/classifier_logreg.joblib, models/metrics.json,
          reports/ml/rapport_entrainement.md, reports/ml/*_confusion_matrix.png
"""
import argparse
import json
import time
from datetime import date

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from src.ml.paths import (  # noqa: E402
    CLASSIFIER_PATH,
    METRICS_PATH,
    MODELS_DIR,
    PROBA_MODEL_PATH,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from src.ml.taxonomy import ALL_CODES, project_category  # noqa: E402

SEED = 42
FR_TRANSLATED_WEIGHT = 3  # le français traduit est répété pour équilibrer face aux 3 677 exigences anglaises


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    return df.dropna(subset=["text", "label"])[["text", "label"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Modèles
# --------------------------------------------------------------------------- #
def word_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode", lowercase=True)


def bilingual_features() -> FeatureUnion:
    """Mots + n-grammes de caractères : robuste aux variations FR/EN (« sécurité » / « security »)."""
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=60000,
                            sublinear_tf=True, strip_accents="unicode", lowercase=True)
    return FeatureUnion([("mots", word_tfidf()), ("caracteres", chars)])


def svm() -> LinearSVC:
    return LinearSVC(class_weight="balanced", random_state=SEED)


def logreg() -> LogisticRegression:
    return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)


def confidence_model() -> LogisticRegression:
    """Régression logistique NON pondérée : probabilités plus naturelles pour afficher la confiance."""
    return LogisticRegression(max_iter=3000, C=4, random_state=SEED)


def deployed_pipeline(clf) -> Pipeline:
    return Pipeline([("features", bilingual_features()), ("clf", clf)])


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def scores(y_true, y_pred) -> dict:
    yt, yp = pd.Series(list(y_true)), pd.Series(list(y_pred))
    return {
        "accuracy": round(accuracy_score(yt, yp), 3),
        "f1_pondere": round(f1_score(yt, yp, average="weighted", zero_division=0), 3),
        "f1_macro": round(f1_score(yt, yp, average="macro", zero_division=0), 3),
        "accuracy_5_categories": round(accuracy_score(yt.map(project_category), yp.map(project_category)), 3),
        "accuracy_fonctionnel_vs_nf": round(accuracy_score(yt == "F", yp == "F"), 3),
        "n": int(len(yt)),
    }


def save_confusion(y_true, y_pred, title: str, filename: str) -> str:
    labels = [c for c in ALL_CODES if c in set(y_true) | set(y_pred)]
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    path = REPORTS_DIR / filename
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return f"reports/ml/{filename}"


# --------------------------------------------------------------------------- #
# 1. Baseline anglaise
# --------------------------------------------------------------------------- #
def run_baseline() -> dict:
    df = load("promise_plus")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    zoo = {
        "regression_logistique": logreg(),
        "svm_lineaire": svm(),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1),
    }
    results, best = {}, None
    for name, clf in zoo.items():
        t0 = time.time()
        pred = cross_val_predict(Pipeline([("tfidf", word_tfidf()), ("clf", clf)]), df.text, df.label, cv=cv)
        results[name] = scores(df.label, pred)
        print(f"[baseline EN] {name:22s} acc {results[name]['accuracy']:.3f}  F1w {results[name]['f1_pondere']:.3f}"
              f"  F/NF {results[name]['accuracy_fonctionnel_vs_nf']:.3f}  ({time.time() - t0:.0f}s)")
        if best is None or results[name]["f1_pondere"] > results[best[0]]["f1_pondere"]:
            best = (name, pred)
    image = save_confusion(df.label, best[1], f"Promise+ (anglais) - {best[0]} - CV 10 folds",
                           "baseline_en_confusion_matrix.png")
    return {"dataset": "promise_plus", "validation": "StratifiedKFold 10 folds", "modeles": results,
            "meilleur": best[0], "matrice_confusion": image,
            "rapport_par_classe": classification_report(df.label, best[1], zero_division=0)}


# --------------------------------------------------------------------------- #
# 2. Modèle déployé (bilingue)
# --------------------------------------------------------------------------- #
def run_deployed() -> dict:
    en, fr_trad, fr_test = load("promise_plus"), load("exigences_fr_traduites"), load("exigences_fr_sample")
    base_train = pd.concat([en] + [fr_trad] * FR_TRANSLATED_WEIGHT, ignore_index=True)

    # a) test strict : les 122 exigences françaises rédigées ne sont jamais vues
    model = deployed_pipeline(svm()).fit(base_train.text, base_train.label)
    pred_strict = model.predict(fr_test.text)
    strict = scores(fr_test.label, pred_strict)
    image = save_confusion(fr_test.label, pred_strict, "Exigences françaises (test strict, 122)",
                           "francais_confusion_matrix.png")
    print(f"[FR test strict]   acc {strict['accuracy']:.3f}  5 cat. {strict['accuracy_5_categories']:.3f}"
          f"  F/NF {strict['accuracy_fonctionnel_vs_nf']:.3f}")

    # b) validation croisée 5 folds sur les exigences françaises rédigées
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y_true, y_pred = [], []
    for train_idx, test_idx in cv.split(fr_test.text, fr_test.label):
        train = pd.concat([base_train, fr_test.iloc[train_idx]], ignore_index=True)
        fold = deployed_pipeline(svm()).fit(train.text, train.label)
        y_pred += list(fold.predict(fr_test.text.iloc[test_idx]))
        y_true += list(fr_test.label.iloc[test_idx])
    cross = scores(y_true, y_pred)
    print(f"[FR CV 5 folds]    acc {cross['accuracy']:.3f}  5 cat. {cross['accuracy_5_categories']:.3f}"
          f"  F/NF {cross['accuracy_fonctionnel_vs_nf']:.3f}")

    # Modèle final : toutes les données
    full = pd.concat([base_train, fr_test], ignore_index=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed_pipeline(svm()).fit(full.text, full.label), CLASSIFIER_PATH)
    joblib.dump(deployed_pipeline(confidence_model()).fit(full.text, full.label), PROBA_MODEL_PATH)
    print(f"[modèle déployé]   {len(full)} exigences -> {CLASSIFIER_PATH.name}, {PROBA_MODEL_PATH.name}")
    return {
        "donnees": {"anglais_promise_plus": len(en), "francais_traduit": len(fr_trad),
                    "francais_redige": len(fr_test), "poids_francais_traduit": FR_TRANSLATED_WEIGHT,
                    "total_entrainement_final": len(full)},
        "test_francais_strict": strict,
        "validation_croisee_francais": cross,
        "matrice_confusion": image,
    }


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def write_report(metrics: dict) -> None:
    lines = [f"# Rapport d'entraînement du classifieur d'exigences ({metrics['date']})", ""]
    if "baseline_anglais" in metrics:
        b = metrics["baseline_anglais"]
        lines += ["## 1. Baseline anglaise : Promise+ (3 677 exigences), validation croisée 10 folds", "",
                  "| Modèle | Accuracy | F1 pondéré | F1 macro | Fonctionnel / NF |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {r['accuracy']} | {r['f1_pondere']} | {r['f1_macro']} | {r['accuracy_fonctionnel_vs_nf']} |"
                  for n, r in b["modeles"].items()]
        lines += ["", f"Meilleur modèle : **{b['meilleur']}**", "", "```", b["rapport_par_classe"], "```",
                  f"![Matrice de confusion]({b['matrice_confusion'].replace('reports/ml/', '')})", ""]
    d = metrics["modele_deploye"]
    lines += ["## 2. Modèle déployé (bilingue) : TF-IDF mots + caractères, SVM linéaire", "",
              f"Données : {d['donnees']}", "",
              "| Évaluation en français | Accuracy (12 classes) | F1 pondéré | 5 catégories | Fonctionnel / NF |",
              "|---|---|---|---|---|"]
    for label, key in (("Test strict (122 exigences jamais vues)", "test_francais_strict"),
                       ("Validation croisée 5 folds", "validation_croisee_francais")):
        r = d[key]
        lines.append(f"| {label} | {r['accuracy']} | {r['f1_pondere']} | {r['accuracy_5_categories']} | "
                     f"{r['accuracy_fonctionnel_vs_nf']} |")
    lines += ["", f"![Matrice de confusion]({d['matrice_confusion'].replace('reports/ml/', '')})", ""]
    (REPORTS_DIR / "rapport_entrainement.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-baseline", action="store_true", help="ne pas relancer la comparaison des modèles")
    args = ap.parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {"date": date.today().isoformat()}
    if METRICS_PATH.exists() and args.skip_baseline:  # garder la baseline déjà calculée
        previous = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if "baseline_anglais" in previous:
            metrics["baseline_anglais"] = previous["baseline_anglais"]
    if not args.skip_baseline:
        metrics["baseline_anglais"] = run_baseline()
    metrics["modele_deploye"] = run_deployed()

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(metrics)
    print(f"Métriques -> {METRICS_PATH}  |  rapport -> {REPORTS_DIR / 'rapport_entrainement.md'}")


if __name__ == "__main__":
    main()
