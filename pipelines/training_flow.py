"""Flow Prefect « touchfree-training » : reentrainement (Continuous Training).

Declenche par :
  - la planification (chaque dimanche a 3 h, voir pipelines/serve.py) ;
  - le flow de monitoring quand une derive est detectee ;
  - un clic « Run » dans l'interface Prefect.

Etapes (les memes scripts que pendant le projet) :
  donnees (DVC) -> preparation -> entrainement -> export ONNX -> benchmark
  -> porte qualite (promote.py) -> versionnement DVC -> deploiement.

L'entrainement de YOLO11 a besoin d'un GPU et des 640 Mo de donnees : sur une
machine qui n'a pas les deux (le PC de demonstration), le flow ne plante pas,
il enregistre la demande de reentrainement, a lancer sur Colab avec :
    python -m pipelines.training_flow --force
"""

import argparse
import importlib.util

from prefect import flow, get_run_logger, task
from prefect.states import Completed

from pipelines.common import (
    PYTHON,
    RETRAINING_LOG,
    ROOT,
    append_jsonl,
    now,
    record_flow_failure,
    run_command,
)
from pipelines.deploy_flow import deploy_flow


@task
def check_environment():
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    has_gpu = False
    if importlib.util.find_spec("torch") is not None:
        import torch

        has_gpu = torch.cuda.is_available()
    has_data = (ROOT / "data" / "subset" / "images" / "train").exists()
    env = {"gpu": has_gpu, "ultralytics": has_ultralytics, "data": has_data}
    env["ready"] = all(env.values())
    get_run_logger().info("Environnement d'entrainement : %s", env)
    return env


@task
def record_request(reason, env):
    append_jsonl(RETRAINING_LOG, {"ts": now(), "reason": reason, "environment": env})


@task(retries=2, retry_delay_seconds=30, timeout_seconds=3600)
def pull_data():
    run_command(
        ["dvc", "pull", "data/subset.dvc"], timeout=3500, logger=get_run_logger()
    )


@task(timeout_seconds=1800)
def prepare_data():
    """Conversion YOLO + controle anti-fuite (le script s'arrete si fuite)."""
    run_command([PYTHON, "src/data/dataset.py"], timeout=1700, logger=get_run_logger())


@task(timeout_seconds=6 * 3600)
def train_model():
    run_command([PYTHON, "src/models/train_yolo.py"], logger=get_run_logger())


@task(timeout_seconds=3600)
def export_onnx():
    run_command([PYTHON, "src/models/export_onnx.py"], logger=get_run_logger())


@task(timeout_seconds=3600)
def benchmark():
    run_command([PYTHON, "src/models/benchmark.py"], logger=get_run_logger())


@task
def quality_gate():
    """promote.py sort avec le code 1 si le modele est refuse -> la tache echoue,
    le flow s'arrete, et le modele en production n'est pas touche."""
    run_command([PYTHON, "scripts/promote.py"], logger=get_run_logger())


@task(retries=3, retry_delay_seconds=15, timeout_seconds=1800)
def version_model():
    logger = get_run_logger()
    run_command(["dvc", "add", "models"], timeout=600, logger=logger)
    run_command(["dvc", "push", "models.dvc"], timeout=1500, logger=logger)
    logger.info("A faire ensuite : git add models.dvc && git commit && git push")


@flow(name="touchfree-training", on_failure=[record_flow_failure], log_prints=True)
def training_flow(reason: str = "planifie", force: bool = False, deploy: bool = True):
    logger = get_run_logger()
    env = check_environment()
    if not env["ready"] and not force:
        record_request(reason, env)
        missing = [k for k in ("gpu", "ultralytics", "data") if not env[k]]
        return Completed(
            message=(
                f"Reentrainement demande ({reason}) mais machine sans "
                f"{', '.join(missing)} : demande enregistree, a lancer sur Colab."
            )
        )

    logger.info("Reentrainement : %s", reason)
    if not env["data"]:
        pull_data()
    prepare_data()
    train_model()
    export_onnx()
    benchmark()
    quality_gate()  # si refus : exception -> le flow s'arrete ici
    version_model()
    if deploy:
        deploy_flow(pull=False)  # sous-flow : validation, redemarrage, rollback
    return "nouveau modele en production"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reentrainement TouchFree")
    parser.add_argument("--force", action="store_true", help="forcer sans GPU")
    parser.add_argument("--no-deploy", action="store_true")
    args = parser.parse_args()
    training_flow(reason="manuel", force=args.force, deploy=not args.no_deploy)
