# Rapport d'entraînement du classifieur d'exigences (2026-12-05)

## 1. Baseline anglaise : Promise+ (3 677 exigences), validation croisée 10 folds

| Modèle | Accuracy | F1 pondéré | F1 macro | Fonctionnel / NF |
|---|---|---|---|---|
| regression_logistique | 0.752 | 0.763 | 0.626 | 0.837 |
| svm_lineaire | 0.817 | 0.816 | 0.665 | 0.888 |
| random_forest | 0.766 | 0.762 | 0.613 | 0.826 |

Meilleur modèle : **svm_lineaire**

```
              precision    recall  f1-score   support

           A       0.77      0.79      0.78        71
           F       0.91      0.91      0.91      2258
          FT       0.48      0.40      0.44        35
           L       0.77      0.77      0.77       209
          LF       0.69      0.66      0.68        89
          MN       0.46      0.40      0.43        75
           O       0.58      0.61      0.59       157
          PE       0.72      0.65      0.68       163
          PO       0.73      0.71      0.72        76
          SC       0.73      0.58      0.65        95
          SE       0.70      0.73      0.71       237
          US       0.60      0.65      0.62       212

    accuracy                           0.82      3677
   macro avg       0.68      0.65      0.67      3677
weighted avg       0.82      0.82      0.82      3677

```
![Matrice de confusion](baseline_en_confusion_matrix.png)

## 2. Modèle déployé (bilingue) : TF-IDF mots + caractères, SVM linéaire

Données : {'anglais_promise_plus': 3677, 'francais_traduit': 359, 'francais_redige': 122, 'poids_francais_traduit': 3, 'total_entrainement_final': 4876}

| Évaluation en français | Accuracy (12 classes) | F1 pondéré | 5 catégories | Fonctionnel / NF |
|---|---|---|---|---|
| Test strict (122 exigences jamais vues) | 0.352 | 0.34 | 0.664 | 0.893 |
| Validation croisée 5 folds | 0.418 | 0.398 | 0.721 | 0.902 |

![Matrice de confusion](francais_confusion_matrix.png)
