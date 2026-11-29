"""Outils partages par les flows Prefect : chemins, reglages, commandes, echecs."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = ROOT / "logs"
PREDICTION_LOG = LOGS_DIR / "predictions.jsonl"
FAILURES_LOG = LOGS_DIR / "pipeline_failures.jsonl"
ALERTS_LOG = LOGS_DIR / "alerts.jsonl"
RETRAINING_LOG = LOGS_DIR / "retraining_requests.jsonl"
REFERENCE = ROOT / "monitoring" / "reference.jsonl"
DRIFT_DIR = ROOT / "reports" / "drift"
MODELS_DIR = ROOT / "models"
BACKUP_DIR = ROOT / ".mlops_backup"
PYTHON = sys.executable


class CommandError(RuntimeError):
    """Une commande externe (dvc, docker, script Python) a echoue."""


def api_url():
    return os.getenv("TOUCHFREE_API", "http://localhost:8000")


def load_params(section=None):
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params.get(section, {}) if section else params


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_command(args, timeout=None, logger=None):
    """Lance une commande depuis la racine du projet.

    Code de sortie different de 0 -> CommandError avec la fin de la sortie :
    Prefect marque la tache en echec (et la relance si elle a des retries).
    """
    if logger:
        logger.info("Commande : %s", " ".join(str(a) for a in args))
    try:
        result = subprocess.run(
            [str(a) for a in args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Programme introuvable : {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(f"Delai depasse ({timeout} s) : {args[0]}") from exc
    output = (result.stdout or "") + (result.stderr or "")
    if logger and output.strip():
        logger.info(output.strip()[-2000:])
    if result.returncode != 0:
        raise CommandError(
            f"{' '.join(str(a) for a in args)} -> code {result.returncode}\n"
            f"{output.strip()[-1500:]}"
        )
    return output


def record_flow_failure(flow, flow_run, state):
    """Hook Prefect appele quand un flow echoue : on garde une trace durable."""
    append_jsonl(
        FAILURES_LOG,
        {
            "ts": now(),
            "flow": flow.name,
            "run": flow_run.name,
            "state": state.name,
            "message": str(state.message)[:500],
        },
    )
