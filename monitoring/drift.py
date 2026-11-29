"""Detection de la derive (drift) avec Evidently.

On compare deux periodes du journal des predictions (logs/predictions.jsonl) :
  - la REFERENCE : des predictions faites dans de bonnes conditions
    (monitoring/reference.jsonl, cree par monitoring/build_reference.py) ;
  - la periode ACTUELLE : les dernieres predictions recues par l'API.

Variables suivies :
  - brightness      : luminosite des images  -> derive des DONNEES (data drift)
  - top_confidence  : confiance du modele    -> derive des PREDICTIONS
  - n_detections    : nombre de mains par image
  - top_label       : repartition des gestes -> derive des predictions / concepts

Sorties (dossier reports/drift) :
  - drift_report.html : rapport Evidently a ouvrir dans le navigateur ;
  - latest.json       : resume lu par l'API (/metrics) puis par Prometheus ;
  - history.jsonl     : un resume par execution, pour suivre la derive dans le temps.

Usage :
    python -m monitoring.drift
    python -m monitoring.drift --window 200 --drift-share 0.5
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL = ["brightness", "top_confidence", "n_detections"]
CATEGORICAL = ["top_label"]
COLUMNS = NUMERICAL + CATEGORICAL


class NotEnoughData(Exception):
    """Pas assez de predictions pour une comparaison fiable."""


def load_log(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # une ligne abimee ne doit pas bloquer l'analyse
    frame = pd.DataFrame(rows)
    missing = [c for c in COLUMNS if c not in frame.columns]
    if rows and missing:
        raise ValueError(f"Colonnes absentes du journal : {missing}")
    return frame.reindex(columns=COLUMNS) if rows else pd.DataFrame(columns=COLUMNS)


def split_periods(log, reference, window, min_rows):
    """Choisit la periode de reference et la periode actuelle."""
    if reference is not None and len(reference) > 0:
        ref, cur = reference, log.tail(window)
    else:
        # Sans fichier de reference : debut du journal contre fin du journal.
        half = min(window, len(log) // 2)
        ref, cur = log.head(half), log.iloc[half:].tail(window)
    if len(ref) < min_rows or len(cur) < min_rows:
        raise NotEnoughData(
            f"reference={len(ref)} lignes, actuel={len(cur)} lignes "
            f"(minimum {min_rows} de chaque cote)"
        )
    return ref.reset_index(drop=True), cur.reset_index(drop=True)


def column_drift(method, value, threshold):
    """p-value : derive si p < seuil. Distance : derive si distance >= seuil."""
    if "p_value" in method:
        return value < threshold
    return value >= threshold


def evidently_report(ref, cur, drift_share):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
    )
    ref_ds = Dataset.from_pandas(ref[COLUMNS], data_definition=definition)
    cur_ds = Dataset.from_pandas(cur[COLUMNS], data_definition=definition)
    report = Report([DataDriftPreset(drift_share=drift_share)])
    return report.run(current_data=cur_ds, reference_data=ref_ds)


def summarize_result(result, drift_share):
    columns, share, count = {}, 0.0, 0
    for metric in result.dict()["metrics"]:
        config = metric.get("config", {})
        kind = config.get("type", "")
        if kind.endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
            count = int(metric["value"]["count"])
        elif kind.endswith("ValueDrift"):
            value = float(metric["value"])
            threshold = float(config["threshold"])
            columns[config["column"]] = {
                "method": config["method"],
                "score": value,
                "threshold": threshold,
                "drift": bool(column_drift(config["method"], value, threshold)),
            }
    return {
        "drift_detected": share >= drift_share,
        "drift_share": round(share, 4),
        "drifted_columns": sorted(c for c, v in columns.items() if v["drift"]),
        "n_drifted": count,
        "columns": columns,
    }


def write_json_atomic(path, data):
    """Ecrit dans un fichier temporaire puis remplace : l'API ne lit jamais un
    fichier a moitie ecrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_drift(
    log_path=ROOT / "logs" / "predictions.jsonl",
    reference_path=ROOT / "monitoring" / "reference.jsonl",
    out_dir=ROOT / "reports" / "drift",
    window=200,
    min_rows=50,
    drift_share=0.5,
):
    """Calcule la derive et ecrit les sorties. Renvoie le resume (dict)."""
    log = load_log(log_path)
    reference = load_log(reference_path) if Path(reference_path).exists() else None
    ref, cur = split_periods(log, reference, window, min_rows)

    result = evidently_report(ref, cur, drift_share)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html = out_dir / "drift_report.html"
    result.save_html(str(html))

    summary = summarize_result(result, drift_share)
    summary.update(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_reference": len(ref),
            "n_current": len(cur),
            "reference": "fichier" if reference is not None else "debut du journal",
            "threshold_share": drift_share,
            "means_reference": ref[NUMERICAL].astype(float).mean().round(3).to_dict(),
            "means_current": cur[NUMERICAL].astype(float).mean().round(3).to_dict(),
            "report_html": str(html),
        }
    )
    write_json_atomic(out_dir / "latest.json", summary)
    with open(out_dir / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Detection de derive (Evidently)")
    parser.add_argument("--log", default=str(ROOT / "logs" / "predictions.jsonl"))
    parser.add_argument(
        "--reference", default=str(ROOT / "monitoring" / "reference.jsonl")
    )
    parser.add_argument("--out", default=str(ROOT / "reports" / "drift"))
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--min-rows", type=int, default=50)
    parser.add_argument("--drift-share", type=float, default=0.5)
    args = parser.parse_args()
    try:
        summary = run_drift(
            args.log,
            args.reference,
            args.out,
            args.window,
            args.min_rows,
            args.drift_share,
        )
    except NotEnoughData as exc:
        print(f"Pas assez de donnees : {exc}")
        return
    status = "DERIVE DETECTEE" if summary["drift_detected"] else "pas de derive"
    print(f"{status} : {summary['drift_share']:.0%} des variables en derive")
    print(f"Variables en derive : {', '.join(summary['drifted_columns']) or 'aucune'}")
    print(f"Rapport : {summary['report_html']}")


if __name__ == "__main__":
    main()
