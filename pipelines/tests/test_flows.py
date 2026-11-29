"""Tests des flows Prefect : chemins normaux, reprises et gestion des echecs."""

import json

import numpy as np
import pytest

import pipelines.common as common
import pipelines.deploy_flow as deploy
import pipelines.monitoring_flow as mon
import pipelines.training_flow as training


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def write_log(path, n, brightness, confidence, seed):
    rng = np.random.default_rng(seed)
    with open(path, "a", encoding="utf-8") as f:
        for _ in range(n):
            f.write(
                json.dumps(
                    {
                        "n_detections": 1,
                        "top_label": str(rng.choice(["like", "stop", "palm"])),
                        "top_confidence": float(rng.normal(confidence, 0.03)),
                        "brightness": float(rng.normal(brightness, 8)),
                    }
                )
                + "\n"
            )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Redirige tous les fichiers des flows vers un dossier temporaire."""
    paths = {
        "PREDICTION_LOG": tmp_path / "logs" / "predictions.jsonl",
        "REFERENCE": tmp_path / "reference.jsonl",
        "DRIFT_DIR": tmp_path / "drift",
        "ALERTS_LOG": tmp_path / "logs" / "alerts.jsonl",
        "RETRAINING_LOG": tmp_path / "logs" / "retraining.jsonl",
    }
    paths["PREDICTION_LOG"].parent.mkdir(parents=True)
    for name, value in paths.items():
        monkeypatch.setattr(mon, name, value)
    monkeypatch.setattr(common, "FAILURES_LOG", tmp_path / "logs" / "failures.jsonl")
    monkeypatch.setattr(training, "RETRAINING_LOG", paths["RETRAINING_LOG"])
    return tmp_path, paths


def healthy(*args, **kwargs):
    return FakeResponse({"status": "ok", "model_loaded": True})


def test_monitoring_detecte_la_derive_et_demande_un_reentrainement(
    workspace, monkeypatch
):
    tmp, paths = workspace
    monkeypatch.setattr("requests.get", healthy)
    write_log(paths["REFERENCE"], 200, 130, 0.88, seed=1)
    write_log(paths["PREDICTION_LOG"], 200, 40, 0.5, seed=2)
    summary = mon.monitoring_flow(url="http://api")
    assert summary["drift_detected"] is True
    assert (paths["DRIFT_DIR"] / "drift_report.html").exists()
    assert paths["ALERTS_LOG"].exists()
    # Pas de deploiement Prefect dans les tests : la demande est journalisee.
    assert summary["retraining"] == "enregistre"
    assert paths["RETRAINING_LOG"].exists()


def test_monitoring_sans_assez_de_donnees_se_termine_proprement(workspace, monkeypatch):
    monkeypatch.setattr("requests.get", healthy)
    state = mon.monitoring_flow(url="http://api", return_state=True)
    assert state.is_completed()
    assert "pas assez de predictions" in state.message


def test_api_hors_ligne_reprises_puis_echec_trace(workspace, monkeypatch):
    tmp, _ = workspace
    calls = []

    def down(*args, **kwargs):
        calls.append(1)
        raise ConnectionError("API arretee")

    monkeypatch.setattr("requests.get", down)
    monkeypatch.setattr(
        mon, "check_api", mon.check_api.with_options(retry_delay_seconds=0)
    )
    state = mon.monitoring_flow(url="http://api", return_state=True)
    assert state.is_failed()
    assert len(calls) == 4  # 1 essai + 3 reprises
    failure = json.loads((tmp / "logs" / "failures.jsonl").read_text())
    assert failure["flow"] == "touchfree-monitoring"


def make_model(models_dir, version, map_value):
    from onnx import TensorProto, helper, numpy_helper

    out = numpy_helper.from_array(np.zeros((1, 23, 10), np.float32), name="c")
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["k"], value=out),
            helper.make_node("Identity", ["k"], ["output0"]),
        ],
        "faux",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 512, 512])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 23, 10])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "touchfree.onnx").write_bytes(model.SerializeToString())
    meta = {
        "names": [str(i) for i in range(19)],
        "imgsz": 512,
        "variant": "fp32",
        "version": version,
        "metrics": {"map50_95": map_value},
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta))


@pytest.fixture
def deploy_env(tmp_path, monkeypatch):
    models, backup = tmp_path / "models", tmp_path / "backup"
    monkeypatch.setattr(deploy, "MODELS_DIR", models)
    monkeypatch.setattr(deploy, "BACKUP_DIR", backup)
    monkeypatch.setattr(common, "FAILURES_LOG", tmp_path / "failures.jsonl")
    commands = []
    monkeypatch.setattr(deploy, "run_command", lambda args, **kw: commands.append(args))
    monkeypatch.setattr("requests.get", healthy)
    for name in ("wait_until_healthy", "smoke_test", "restart_api", "pull_model"):
        fast = getattr(deploy, name).with_options(retries=0)
        monkeypatch.setattr(deploy, name, fast)
    return models, backup, commands


def test_deploiement_reussi(deploy_env, monkeypatch):
    models, _, commands = deploy_env
    make_model(models, "3", 0.85)
    monkeypatch.setattr(
        "requests.post", lambda *a, **k: FakeResponse({"model_version": "3"})
    )
    result = deploy.deploy_flow(url="http://api", min_map=0.4)
    assert result == {"version": "3", "variant": "fp32"}
    assert ["dvc", "pull", "models.dvc"] in commands
    assert ["docker", "compose", "restart", "backend"] in commands


def test_echec_du_test_predict_declenche_le_rollback(deploy_env, monkeypatch):
    models, backup, commands = deploy_env
    make_model(models, "2", 0.84)  # modele en production
    original = (models / "metadata.json").read_text()

    def new_model_pulled(args, **kw):
        commands.append(args)
        if args[:2] == ["dvc", "pull"]:
            make_model(models, "3", 0.85)  # DVC apporte une nouvelle version

    monkeypatch.setattr(deploy, "run_command", new_model_pulled)
    monkeypatch.setattr(  # l'API repond avec une autre version : echec
        "requests.post", lambda *a, **k: FakeResponse({"model_version": "2"})
    )
    state = deploy.deploy_flow(url="http://api", min_map=0.4, return_state=True)
    assert state.is_failed()
    assert (models / "metadata.json").read_text() == original  # rollback fait
    restarts = [c for c in commands if c[:2] == ["docker", "compose"]]
    assert len(restarts) == 2  # deploiement + retour en arriere


def test_un_modele_sous_le_seuil_n_est_jamais_deploye(deploy_env, monkeypatch):
    models, _, commands = deploy_env
    make_model(models, "2", 0.84)  # modele en production
    original = (models / "metadata.json").read_text()

    def bad_model_pulled(args, **kw):
        commands.append(args)
        if args[:2] == ["dvc", "pull"]:
            make_model(models, "4", 0.30)  # nouvelle version trop faible

    monkeypatch.setattr(deploy, "run_command", bad_model_pulled)
    state = deploy.deploy_flow(url="http://api", min_map=0.4, return_state=True)
    assert state.is_failed()
    assert "seuil" in state.message
    assert not [c for c in commands if c[:2] == ["docker", "compose"]]  # API intacte
    assert (models / "metadata.json").read_text() == original


def test_reentrainement_sans_gpu_enregistre_la_demande(workspace, monkeypatch):
    _, paths = workspace
    state = training.training_flow(reason="derive", return_state=True)
    assert state.is_completed()
    assert "demande enregistree" in state.message
    request = json.loads(paths["RETRAINING_LOG"].read_text())
    assert request["reason"] == "derive"
