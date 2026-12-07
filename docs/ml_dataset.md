# Jeux de données du module ML

## Sources (data/raw)

| Dataset | Exigences | Classes | Licence | Source |
|---|---|---|---|---|
| PROMISE NFR (Cleland-Huang et al., 2007) | 625 | 12 | CC-BY-SA 3.0 | https://zenodo.org/records/268542 |
| Promise+ (2024), **jeu principal** | 3 677 | 12 | CC-BY 4.0 | https://zenodo.org/records/12805484 |
| NICE, multi-label (ICSE 2025) | 609 retenues | 12 | ouverte | https://zenodo.org/records/14590935 |
| DCAI24 (fusion PROMISE, PURE, SecReq…) | 3 361 retenues | 12 | CC-BY 4.0 | https://zenodo.org/records/15082900 |

Toutes les exigences sont en anglais. Aucune donnée personnelle.

## Données prétraitées (data/processed)

| Fichier | Contenu | Produit par |
|---|---|---|
| `promise_nfr.csv`, `promise_plus.csv`, `nice_single.csv`, `dcai24.csv` | sources normalisées (`text`, `label`, `fr_nfr`, `source`) | `python -m src.ml.prepare_data` |
| `requirements_all.csv` | fusion dédoublonnée (5 162 exigences) | `python -m src.ml.prepare_data` |
| `exigences_fr_sample.csv` | 122 exigences rédigées en français (10 à 11 par classe), **jeu de test français** | écrit à la main |
| `exigences_fr_traduites.csv` | 359 exigences de Promise+ traduites en français (30 par classe ; 29 pour FT), avec le texte anglais d'origine (`text_en`) | traduction (assistée par IA, relue) |

## Classes (variable cible `label`)

F fonctionnelle ; A disponibilité ; FT tolérance aux pannes ; L légale ; LF apparence ; MN maintenabilité ;
O opérationnelle ; PE performance ; PO portabilité ; SC scalabilité ; SE sécurité ; US utilisabilité.

Correspondance avec le contrat (`src/ml/taxonomy.py`) : PE → performance, SE → security, SC → scalability,
A et FT → availability, L → compliance, LF et US → usability, MN et PO → maintainability.

## Prétraitement

Lecture des formats ARFF, XLSX et CSV ; harmonisation des étiquettes vers les 12 classes ; suppression des
lignes vides ; dédoublonnage sur le texte normalisé (minuscules, sans accents ni ponctuation).
Vectorisation au moment de l'entraînement : TF-IDF mots (1-2 grammes) + caractères (2-5 grammes) ;
classes déséquilibrées compensées par `class_weight="balanced"`.

## Pourquoi des données françaises ?

L'application analyse des descriptions en français. Le modèle entraîné uniquement en anglais ne classait
correctement que 15 % des 122 exigences françaises (25 % en fonctionnel / non fonctionnel).
Avec le français traduit et les n-grammes de caractères, on atteint 89 % en fonctionnel / non fonctionnel
sur ces mêmes exigences, jamais vues à l'entraînement.

## Limites

- Classes déséquilibrées : 61 % de besoins fonctionnels dans Promise+, 35 exemples seulement pour FT.
- Corpus en anglais, souvent anciens ; données françaises limitées (481 exigences).
- Une seule étiquette par exigence (alors qu'une exigence peut être à la fois performance et sécurité).
- Les 12 classes fines restent difficiles en français (42 %) ; l'application s'appuie surtout sur la vue
  fonctionnel / non fonctionnel et sur les 5 catégories qui orientent l'architecture.
