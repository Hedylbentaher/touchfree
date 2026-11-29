# Orchestration avec Prefect

Trois flows, publies par `pipelines/serve.py` :

| Flow (deploiement) | Planification | Role |
|---|---|---|
| `touchfree-monitoring/surveillance-derive` | toutes les 10 min | sante de l'API, derive Evidently, alerte, declenche le reentrainement |
| `touchfree-deploy/deploiement-modele` | a la demande | DVC pull, validation du modele, redemarrage, test /predict, rollback |
| `touchfree-training/reentrainement` | dimanche 3 h + sur derive | donnees -> entrainement -> ONNX -> benchmark -> porte qualite -> deploiement |

## Gestion des erreurs

| Mecanisme | Ou | Exemple |
|---|---|---|
| Reprises automatiques (`retries`, `retry_delay_seconds`) | taches reseau | `check_api` : 3 reprises toutes les 5 s ; `pull_model` : 3 reprises / 10 s |
| Delai maximal (`timeout_seconds`) | toutes les taches longues | `train_model` : 6 h |
| Fin propre sans erreur (`Completed(message=...)`) | cas normaux | pas assez de predictions ; machine sans GPU |
| Rollback | `deploy_flow` | test /predict en echec -> ancien modele restaure |
| Repli (fallback) | `request_retraining` | deploiement Prefect absent -> demande ecrite dans un journal |
| Hook `on_failure` | les 3 flows | trace dans `logs/pipeline_failures.jsonl` |
| Porte qualite | `quality_gate` | `promote.py` sort avec le code 1 -> le flow s'arrete, la production n'est pas touchee |

## Lancement

```bash
source .venv-mlops/Scripts/activate        # Windows (Git Bash)
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
prefect server start                       # terminal 1 -> http://127.0.0.1:4200
python -m pipelines.serve                  # terminal 2 : publie et execute les flows
```

Tests : `pytest monitoring/tests pipelines/tests`
