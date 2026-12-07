# ArchMind AI

Agent intelligent d'aide à la conception d'architecture logicielle.

À partir d'une description de projet en langage naturel, ArchMind AI :
1. extrait les besoins fonctionnels, non fonctionnels et les contraintes (LLM local Qwen via Ollama, avec garde-fous anti-hallucination) ;
2. fait vérifier chaque besoin par un **classifieur de Machine Learning** entraîné sur des exigences réelles annotées (PROMISE, Promise+) ;
3. propose un style architectural (monolithe, modular monolith, microservices) par règles pondérées, choisit les composants et les technologies dans un catalogue contrôlé ;
4. compare les solutions selon des critères pondérés (coût, complexité, scalabilité, maintenabilité, disponibilité) et vérifie la cohérence du modèle ;
5. génère les diagrammes C4 Container, UML Component et UML Sequence (Mermaid) et un rapport Markdown.

## Installation
```bash
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux / Mac : source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                  # Linux / Mac : cp .env.example .env
ollama pull qwen3-vl:4b                  # LLM local (voir docs/llm_setup.md)
streamlit run app.py
pytest
```

Les modèles ML entraînés sont fournis dans `models/`. Si le chargement affiche un avertissement de version
de scikit-learn, ou si l'onglet « Modèle ML » indique que le modèle est indisponible, réentraînez-le (environ 1 minute) :
```bash
python -m src.ml.train --skip-baseline
```

## Module de Machine Learning
| Commande | Rôle |
|---|---|
| `python -m src.ml.prepare_data` | `data/raw` → `data/processed` (parsing, harmonisation des classes, dédoublonnage) |
| `python -m src.ml.train` | comparaison des modèles (CV 10 folds) + entraînement du modèle déployé → `models/`, `reports/ml/` |
| `python -m src.ml.classifier "Le système doit répondre en moins de 2 secondes"` | classer une ou plusieurs exigences |

Résultats (détails : `reports/ml/rapport_entrainement.md`, dataset : `docs/ml_dataset.md`) :

| Évaluation | Fonctionnel / non fonctionnel | 5 catégories projet | 12 classes |
|---|---|---|---|
| Anglais, Promise+, SVM linéaire, CV 10 folds | 0,888 | – | 0,817 |
| Français, validation croisée 5 folds | 0,902 | 0,721 | 0,418 |
| Français, test strict (122 exigences jamais vues) | 0,893 | 0,664 | 0,352 |

## Structure
```
app.py                      interface Streamlit
src/pipeline.py             orchestration : analyze -> design -> render
src/services/               analyse des besoins par LLM (Membre 1)
src/ml/                     classification ML des exigences
src/core/                   contrat de données (schemas.py, enums.py)
src/engine/architecture/    choix du style, composants, technologies (Membre 2)
src/engine/evaluation/      comparaison et validation (Membre 3)
src/generators/             diagrammes Mermaid et rapport
src/catalog/                catalogue contrôlé (styles, composants, technologies)
data/                       jeux de données (bruts, prétraités, français)
models/                     modèles entraînés + métriques
reports/ml/                 rapport d'entraînement, matrices de confusion
tests/                      tests automatisés (pytest)
```

## Propriété des fichiers (ne modifier que les siens, sinon pull request)

| Zone | Propriétaire |
|------|--------------|
| `src/services/`, `src/ml/classifier.py` | Membre 1 |
| `src/core/`, `src/engine/architecture/`, `src/catalog/`, `src/generators/component_generator.py`, `data/`, `src/ml/` (données, taxonomie) | Membre 2 |
| `src/engine/evaluation/`, `src/generators/` (c4, sequence, report, templates), `app.py`, `src/ml/train.py`, `models/`, `reports/` | Membre 3 |
| `src/pipeline.py`, `docs/contracts.md`, `tests/fixtures/`, `tests/test_integration.py`, `requirements.txt`, `README.md` | Partagé (PR + 1 relecture) |

## Règles Git
- Branches : `m1/...`, `m2/...`, `m3/...` ; merge sur `main` chaque jour.
- `schemas.py` est le contrat : toute modification est annoncée à l'équipe.
- Développer avec `tests/fixtures/sample_model.json` en attendant les autres modules.
