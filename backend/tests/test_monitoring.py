"""Tests du monitoring : journal des predictions, metriques du modele, derive."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.monitoring import image_brightness, summarize


class FakeDetector:
    def predict(self, image):
        small = {
            "class_id": 9,
            "label": "peace",
            "confidence": 0.99,
            "box": [0, 0, 5, 5],
        }
        big = {
            "class_id": 4,
            "label": "like",
            "confidence": 0.81,
            "box": [0, 0, 40, 40],
        }
        return [small, big], 20.0


class EmptyDetector:
    def predict(self, image):
        return [], 15.0


def png_bytes(color="white"):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="PNG")
    return buffer.getvalue()


def post_image(client, color="white"):
    files = {"file": ("main.png", png_bytes(color), "image/png")}
    return client.post("/predict", files=files)


def test_image_brightness_noir_et_blanc():
    assert image_brightness(np.zeros((4, 4, 3), dtype=np.uint8)) == 0.0
    assert image_brightness(np.full((4, 4, 3), 255, dtype=np.uint8)) == 255.0


def test_summarize_garde_la_plus_grande_boite():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    record = summarize(FakeDetector().predict(image)[0], image, 20.0, "2")
    assert record["top_label"] == "like"  # la plus grande boite, pas la plus sure
    assert record["top_confidence"] == 0.81
    assert record["n_detections"] == 2


def test_chaque_prediction_est_ecrite_dans_le_journal(monkeypatch, tmp_path):
    log = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    with TestClient(create_app(detector=FakeDetector())) as client:
        assert post_image(client, "white").status_code == 200
        assert post_image(client, "black").status_code == 200
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["top_label"] == "like"
    assert lines[0]["brightness"] == 255.0 and lines[1]["brightness"] == 0.0


def test_image_sans_main_est_comptee(monkeypatch, tmp_path):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    with TestClient(create_app(detector=EmptyDetector())) as client:
        assert post_image(client).status_code == 200
        metrics = client.get("/metrics").text
    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["top_label"] == "aucune" and record["top_confidence"] == 0.0
    assert "touchfree_no_detection_total" in metrics


def test_les_metriques_du_modele_sont_exposees(monkeypatch, tmp_path):
    monkeypatch.setenv("PREDICTION_LOG", "")
    with TestClient(create_app(detector=FakeDetector())) as client:
        post_image(client)
        metrics = client.get("/metrics").text
    for name in (
        "touchfree_prediction_confidence_bucket",
        "touchfree_detections_per_image_bucket",
        "touchfree_image_brightness_bucket",
        "touchfree_model_info",
    ):
        assert name in metrics


@pytest.mark.parametrize("detected, expected", [(True, "1.0"), (False, "0.0")])
def test_la_derive_est_exposee_a_prometheus(monkeypatch, tmp_path, detected, expected):
    summary = tmp_path / "latest.json"
    summary.write_text(json.dumps({"drift_detected": detected, "drift_share": 0.75}))
    monkeypatch.setenv("DRIFT_SUMMARY", str(summary))
    with TestClient(create_app(detector=FakeDetector())) as client:
        metrics = client.get("/metrics").text
    assert f"touchfree_drift_detected {expected}" in metrics
    assert "touchfree_drift_share 0.75" in metrics


def test_une_erreur_du_journal_ne_casse_pas_la_prediction(monkeypatch, tmp_path):
    # Le journal pointe vers un dossier : l'ecriture est impossible.
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path))
    with TestClient(create_app(detector=FakeDetector())) as client:
        response = post_image(client)
        metrics = client.get("/metrics").text
    assert response.status_code == 200
    assert "touchfree_monitoring_errors_total" in metrics
