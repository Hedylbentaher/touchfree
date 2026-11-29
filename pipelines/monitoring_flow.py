"""Flow Prefect « touchfree-monitoring » : surveillance du modele en production.

Etapes :
  1. verifier que l'API repond (3 essais, 5 s d'attente entre deux essais) ;
  2. verifier qu'il y a assez de predictions dans le journal ;
  3. calculer la derive avec Evidently (rapport HTML + latest.json) ;
  4. si derive : enregistrer une alerte et demander un reentrainement (CT).

Lancement direct (sans planification) :
    python -m pipelines.monitoring_flow
"""

from prefect import flow, get_run_logger, task
from prefect.states import Completed

from monitoring.drift import NotEnoughData, load_log, run_drift, split_periods
from pipelines.common import (
    ALERTS_LOG,
    DRIFT_DIR,
    PREDICTION_LOG,
    REFERENCE,
    RETRAINING_LOG,
    api_url,
    append_jsonl,
    load_params,
    now,
    record_flow_failure,
)

TRAINING_DEPLOYMENT = "touchfree-training/reentrainement"


@task(retries=3, retry_delay_seconds=5, timeout_seconds=30)
def check_api(url):
    """Erreur reseau ou modele absent -> exception -> Prefect relance la tache."""
    import requests

    response = requests.get(f"{url}/health", timeout=5)
    response.raise_for_status()
    body = response.json()
    if not body.get("model_loaded"):
        raise RuntimeError("API en ligne mais modele non charge (dvc pull models.dvc)")
    get_run_logger().info("API en ligne, modele charge")
    return body


@task
def check_enough_data(window, min_rows):
    """Renvoie None si l'analyse est possible, sinon la raison (pas une erreur)."""
    log = load_log(PREDICTION_LOG)
    reference = load_log(REFERENCE) if REFERENCE.exists() else None
    try:
        split_periods(log, reference, window, min_rows)
    except NotEnoughData as exc:
        return str(exc)
    get_run_logger().info("%d predictions dans le journal", len(log))
    return None


@task(retries=1, retry_delay_seconds=10)
def detect_drift(window, min_rows, drift_share):
    summary = run_drift(
        PREDICTION_LOG, REFERENCE, DRIFT_DIR, window, min_rows, drift_share
    )
    get_run_logger().info(
        "Derive : %s (%.0f %% des variables : %s)",
        "OUI" if summary["drift_detected"] else "non",
        100 * summary["drift_share"],
        ", ".join(summary["drifted_columns"]) or "aucune",
    )
    return summary


@task
def raise_alert(summary):
    logger = get_run_logger()
    logger.warning(
        "ALERTE DERIVE : variables %s. Moyennes reference %s -> actuelles %s",
        summary["drifted_columns"],
        summary["means_reference"],
        summary["means_current"],
    )
    append_jsonl(
        ALERTS_LOG,
        {
            "ts": now(),
            "type": "derive",
            "drift_share": summary["drift_share"],
            "columns": summary["drifted_columns"],
        },
    )


@task
def request_retraining(summary):
    """Continuous Training : on declenche le flow de reentrainement.

    Si le deploiement Prefect n'existe pas (flow lance a la main, serveur
    arrete...), on ne plante pas : la demande est gardee dans un journal.
    """
    logger = get_run_logger()
    reason = f"derive sur {', '.join(summary['drifted_columns'])}"
    try:
        from prefect.deployments import run_deployment

        run = run_deployment(
            TRAINING_DEPLOYMENT, parameters={"reason": reason}, timeout=0
        )
        logger.info("Reentrainement declenche : run %s", run.name)
        return "declenche"
    except Exception as exc:
        logger.warning("Declenchement impossible (%s) : demande enregistree", exc)
        append_jsonl(RETRAINING_LOG, {"ts": now(), "reason": reason, "via": "journal"})
        return "enregistre"


@flow(name="touchfree-monitoring", on_failure=[record_flow_failure], log_prints=True)
def monitoring_flow(
    url: str = "",
    window: int = 0,
    min_rows: int = 0,
    drift_share: float = 0.0,
    auto_retrain: bool = True,
):
    cfg = load_params("monitoring")
    url = url or api_url()
    window = window or cfg.get("window", 200)
    min_rows = min_rows or cfg.get("min_rows", 50)
    drift_share = drift_share or cfg.get("drift_share", 0.5)

    check_api(url)  # apres 3 echecs : le flow echoue et le hook garde une trace
    reason = check_enough_data(window, min_rows)
    if reason:
        # Pas une panne : on termine proprement avec un message clair.
        return Completed(
            message=f"Analyse reportee, pas assez de predictions : {reason}"
        )

    summary = detect_drift(window, min_rows, drift_share)
    if summary["drift_detected"]:
        raise_alert(summary)
        if auto_retrain:
            summary["retraining"] = request_retraining(summary)
    return summary


if __name__ == "__main__":
    monitoring_flow()
