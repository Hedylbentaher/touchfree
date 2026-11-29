"""Flow Prefect « touchfree-deploy » : mettre un modele en production sans risque.

Etapes :
  1. sauvegarder le modele actuel (pour pouvoir revenir en arriere) ;
  2. recuperer le modele de production avec DVC (3 essais : reseau instable) ;
  3. valider le modele : il se charge, sa sortie a la bonne forme, sa mAP passe
     le seuil de la porte qualite ;
  4. redemarrer l'API, attendre qu'elle soit en bonne sante, tester /predict ;
  5. en cas d'echec a n'importe quelle etape : ROLLBACK vers le modele sauvegarde.

Lancement direct :
    python -m pipelines.deploy_flow
"""

import io
import json
import shutil

from prefect import flow, get_run_logger, task

from pipelines.common import (
    BACKUP_DIR,
    MODELS_DIR,
    api_url,
    load_params,
    record_flow_failure,
    run_command,
)

MODEL_FILES = ("touchfree.onnx", "metadata.json")


@task
def backup_current_model():
    if not (MODELS_DIR / "touchfree.onnx").exists():
        get_run_logger().info("Aucun modele actuel : pas de sauvegarde")
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        if (MODELS_DIR / name).exists():
            shutil.copy2(MODELS_DIR / name, BACKUP_DIR / name)
    get_run_logger().info("Modele actuel sauvegarde dans %s", BACKUP_DIR)
    return str(BACKUP_DIR)


@task(retries=3, retry_delay_seconds=10, timeout_seconds=1800)
def pull_model():
    """Reseau coupe, DagsHub lent... -> echec -> Prefect relance (3 fois)."""
    run_command(["dvc", "pull", "models.dvc"], timeout=1500, logger=get_run_logger())


@task
def validate_model(min_map):
    """Porte de validation avant deploiement : un modele casse ne part jamais."""
    import numpy as np
    import onnxruntime as ort

    meta_path = MODELS_DIR / "metadata.json"
    if not meta_path.exists():
        raise ValueError("metadata.json absent : modele non promu par la porte qualite")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    session = ort.InferenceSession(
        str(MODELS_DIR / "touchfree.onnx"), providers=["CPUExecutionProvider"]
    )
    size = int(meta.get("imgsz", 512))
    inp = session.get_inputs()[0]
    output = session.run(None, {inp.name: np.zeros((1, 3, size, size), np.float32)})[0]
    expected = 4 + len(meta["names"])
    if output.ndim != 3 or output.shape[1] != expected:
        raise ValueError(f"Sortie {output.shape} : attendu (1, {expected}, N)")

    map_value = float(meta.get("metrics", {}).get("map50_95", 0.0))
    if map_value < min_map:
        raise ValueError(f"mAP50-95 {map_value:.3f} < seuil {min_map}")
    get_run_logger().info(
        "Modele valide : version %s, %s, mAP50-95 %.3f",
        meta.get("version"),
        meta.get("variant"),
        map_value,
    )
    return meta


@task(retries=2, retry_delay_seconds=5, timeout_seconds=180)
def restart_api():
    """Le modele est monte dans le conteneur : un redemarrage suffit (pas de build)."""
    run_command(
        ["docker", "compose", "restart", "backend"],
        timeout=150,
        logger=get_run_logger(),
    )


@task(retries=12, retry_delay_seconds=5, timeout_seconds=15)
def wait_until_healthy(url):
    import requests

    body = requests.get(f"{url}/health", timeout=5).json()
    if not body.get("model_loaded"):
        raise RuntimeError("API pas encore prete")
    return body


@task(retries=2, retry_delay_seconds=3, timeout_seconds=30)
def smoke_test(url, expected_version):
    """Une vraie requete /predict : le service repond et sert la bonne version."""
    import requests
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(buffer, format="JPEG")
    files = {"file": ("test.jpg", buffer.getvalue(), "image/jpeg")}
    response = requests.post(f"{url}/predict", files=files, timeout=20)
    response.raise_for_status()
    version = response.json()["model_version"]
    if str(version) != str(expected_version):
        raise RuntimeError(
            f"L'API sert la version {version}, attendu {expected_version}"
        )
    get_run_logger().info("Test /predict OK : version %s en production", version)


@task
def restore_backup(backup):
    for name in MODEL_FILES:
        if (BACKUP_DIR / name).exists():
            shutil.copy2(BACKUP_DIR / name, MODELS_DIR / name)
    get_run_logger().warning("ROLLBACK : modele precedent restaure depuis %s", backup)


@flow(name="touchfree-deploy", on_failure=[record_flow_failure], log_prints=True)
def deploy_flow(pull: bool = True, url: str = "", min_map: float = 0.0):
    logger = get_run_logger()
    url = url or api_url()
    min_map = min_map or load_params("gate").get("min_map50_95", 0.40)

    backup = backup_current_model()
    restarted = False
    try:
        if pull:
            pull_model()
        meta = validate_model(min_map)
        restart_api()
        restarted = True
        wait_until_healthy(url)
        smoke_test(url, meta.get("version", "local"))
    except Exception as exc:
        logger.error("Deploiement echoue : %s", exc)
        if backup:
            restore_backup(backup)  # les fichiers redeviennent ceux d'avant
            if restarted:  # l'API a deja charge le nouveau modele : on la relance
                restart_api()
                wait_until_healthy(url)
            logger.warning("Service retabli avec l'ancien modele")
        raise  # le flow reste en echec : visible dans l'interface Prefect
    return {"version": meta.get("version"), "variant": meta.get("variant")}


if __name__ == "__main__":
    deploy_flow()
