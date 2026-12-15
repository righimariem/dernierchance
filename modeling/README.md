# modeling/ — tout le code des modèles

Ce dossier contient **uniquement** le code des modèles. Les données sont préparées
par `src/` (nettoyage, EDA, découpage, preprocessing), puis les scripts de ce
dossier entraînent et évaluent les modèles.

## Ordre de lecture

| Ordre | Fichier | Rôle |
|---|---|---|
| 1 | `common.py` | Étapes communes à tous les scripts : chemins, chargement des données, métriques, rapport JSON, log. |
| 2 | `models.py` | **Toutes les définitions des modèles** et leurs réglages. Aucun modèle n'est défini dans un script. |
| 3 | `compare_models.py` | Entraîne les 8 modèles avec leurs réglages de départ, les évalue et compare leurs résultats. |
| 4 | `tune_model.py` | Recherche les meilleurs hyperparamètres (grid search) et choisit la meilleure famille. |
| 5 | `improve_model.py` | Deuxième passe : affine le modèle et choisit le seuil de décision. |
| 6 | `train_model_suite.py` | Entraîne les 4 modèles utilisés par l'API (Random Forest, Régression logistique, SVM binaire, SVM One-Class). |
| 7 | `export_model.py` | Optionnel : exporte un modèle non optimisé pour une démo. |

## Où sont les modèles

Tout est dans `models.py` :

| Section | Contenu | Utilisé par |
|---|---|---|
| `build_models()` | Les 8 modèles de départ | `compare_models.py` |
| `TUNING_SEARCHES`, `SVM_GRID` | Grilles de recherche (passe 1) | `tune_model.py` |
| `IMPROVEMENT_FAMILIES` | Grilles de recherche (passe 2) | `improve_model.py` |
| `SUITE_*`, `RF_THRESHOLD`, `LR_THRESHOLD` | Réglages des 4 modèles de l'API | `train_model_suite.py` |
| `EXPORT_BUILDERS` | Modèles non optimisés pour la démo | `export_model.py` |

## Ce que chaque script écrit

| Script | Fichiers écrits |
|---|---|
| `compare_models.py` | `reports/model_comparison.csv` |
| `tune_model.py` | `models/best_model.joblib`, `models/best_model_metadata.json`, `reports/model_comparison.csv`, `backend/evaluation/model_evaluation.json` |
| `improve_model.py` | Les mêmes fichiers que `tune_model.py`, mis à jour (avec `decision_threshold`) |
| `train_model_suite.py` | `models/logistic_regression.joblib`, `models/svm_binary.joblib`, `models/svm_oneclass.joblib`, `reports/model_comparison.csv`, `backend/evaluation/model_evaluation.json` |
| `export_model.py` | Le fichier donné par `--output` (par défaut `models/best_model.joblib`) et son `*_metadata.json` |

## Comment lancer

Lancer depuis la racine du projet (`bank_marketing_ml/`) :

```bash
python modeling/compare_models.py               # compare les 8 modèles de départ
python modeling/tune_model.py --force           # passe 1 (refuse d'écraser sans --force)
python modeling/improve_model.py --force        # passe 2 (refuse d'écraser sans --force)
python modeling/train_model_suite.py --force    # les 4 modèles de l'API
python modeling/export_model.py --model svm --with-probability --force   # démo
```

Les chemins sont calculés depuis l'emplacement de `common.py`. Les scripts
fonctionnent donc depuis n'importe quel dossier.

## Règle à respecter

- Une étape utilisée par plusieurs scripts va dans `common.py`.
- Un modèle ou un réglage va dans `models.py`.
- Un script ne contient que ses propres étapes (entraîner, évaluer, sauvegarder).
