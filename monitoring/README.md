# Monitoring de TouchFree

## 1. Niveau systeme : Prometheus + Grafana

L'API expose ses metriques au format Prometheus sur `GET /metrics`.
Prometheus les lit toutes les 5 s ; Grafana les affiche.

| Metrique | Sens |
|---|---|
| `up{job="touchfree-api"}` | l'API repond-elle ? |
| `touchfree_predict_requests_total{status}` | requetes /predict par code de reponse |
| `touchfree_inference_seconds` | histogramme du temps d'inference |
| `process_resident_memory_bytes`, `process_cpu_seconds_total` | memoire et CPU du conteneur |

## 2. Niveau modele : qualite des predictions et derive

| Metrique | Sens |
|---|---|
| `touchfree_prediction_confidence` | confiance de la main principale |
| `touchfree_detections_per_image` | nombre de mains par image |
| `touchfree_no_detection_total` | images sans aucune main |
| `touchfree_image_brightness` | luminosite des images (derive des donnees) |
| `touchfree_gestures_total{label}` | repartition des gestes predits |
| `touchfree_drift_detected`, `touchfree_drift_share` | dernier rapport Evidently |
| `touchfree_model_info{version,variant}` | modele servi (Model Registry) |

Chaque prediction est aussi ecrite dans `logs/predictions.jsonl` (une ligne JSON
par image). `monitoring/drift.py` compare ce journal a une periode de reference
avec **Evidently** et produit `reports/drift/drift_report.html` + `latest.json`.

```bash
python -m monitoring.build_reference   # reference = 200 dernieres predictions
python -m monitoring.drift             # rapport de derive
```

## 3. Alertes (monitoring/prometheus/alerts.yml)

| Alerte | Condition |
|---|---|
| APIIndisponible | l'API ne repond plus depuis 30 s |
| LatenceElevee | latence p95 > 250 ms pendant 1 min |
| TauxErreurEleve | plus de 10 % d'erreurs sur 5 min |
| DeriveDetectee | Evidently detecte une derive |
| ConfianceFaible | confiance mediane < 0,6 pendant 2 min |
| TropDImagesSansMain | plus de 50 % d'images sans main pendant 2 min |

## Adresses

- Prometheus : http://localhost:9090 (onglets *Status > Targets* et *Alerts*)
- Grafana : http://localhost:3000 (tableau « TouchFree – Monitoring »)
