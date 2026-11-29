"""Tests de la detection de derive sur des journaux synthetiques."""

import json

import numpy as np
import pytest

from monitoring.build_reference import build_reference
from monitoring.drift import NotEnoughData, load_log, run_drift


def write_log(path, n, brightness, confidence, seed):
    rng = np.random.default_rng(seed)
    labels = rng.choice(["like", "dislike", "stop", "palm"], n)
    with open(path, "a", encoding="utf-8") as f:
        for i in range(n):
            record = {
                "ts": "2026-11-26T10:00:00+00:00",
                "n_detections": 1,
                "top_label": str(labels[i]),
                "top_confidence": float(np.clip(rng.normal(confidence, 0.04), 0, 1)),
                "brightness": float(rng.normal(brightness, 8)),
            }
            f.write(json.dumps(record) + "\n")


def test_une_image_sombre_et_peu_sure_declenche_la_derive(tmp_path):
    log, ref, out = tmp_path / "p.jsonl", tmp_path / "ref.jsonl", tmp_path / "out"
    write_log(ref, 200, brightness=130, confidence=0.88, seed=1)
    write_log(log, 200, brightness=45, confidence=0.55, seed=2)  # lumiere eteinte
    summary = run_drift(log, ref, out, window=200, min_rows=50)
    assert summary["drift_detected"] is True
    assert {"brightness", "top_confidence"} <= set(summary["drifted_columns"])
    assert (out / "drift_report.html").exists()
    assert json.loads((out / "latest.json").read_text())["drift_detected"] is True
    assert len((out / "history.jsonl").read_text().splitlines()) == 1


def test_memes_conditions_pas_de_derive(tmp_path):
    log, ref, out = tmp_path / "p.jsonl", tmp_path / "ref.jsonl", tmp_path / "out"
    write_log(ref, 200, brightness=130, confidence=0.88, seed=3)
    write_log(log, 200, brightness=130, confidence=0.88, seed=4)
    summary = run_drift(log, ref, out, window=200, min_rows=50)
    assert summary["drift_detected"] is False


def test_sans_fichier_de_reference_on_compare_debut_et_fin(tmp_path):
    log, out = tmp_path / "p.jsonl", tmp_path / "out"
    write_log(log, 150, brightness=130, confidence=0.88, seed=5)
    write_log(log, 150, brightness=40, confidence=0.5, seed=6)
    summary = run_drift(log, tmp_path / "absent.jsonl", out, window=150, min_rows=50)
    assert summary["reference"] == "debut du journal"
    assert summary["drift_detected"] is True


def test_pas_assez_de_predictions(tmp_path):
    log = tmp_path / "p.jsonl"
    write_log(log, 30, brightness=130, confidence=0.9, seed=7)
    with pytest.raises(NotEnoughData):
        run_drift(log, tmp_path / "absent.jsonl", tmp_path / "out", min_rows=50)


def test_une_ligne_abimee_est_ignoree(tmp_path):
    log = tmp_path / "p.jsonl"
    write_log(log, 3, brightness=130, confidence=0.9, seed=8)
    with open(log, "a", encoding="utf-8") as f:
        f.write("{ligne coupee par une panne\n")
    assert len(load_log(log)) == 3


def test_build_reference_garde_les_dernieres_lignes(tmp_path):
    log, ref = tmp_path / "p.jsonl", tmp_path / "ref.jsonl"
    write_log(log, 250, brightness=130, confidence=0.9, seed=9)
    assert build_reference(log, ref, rows=200) == 200
    assert len(ref.read_text().splitlines()) == 200
    with pytest.raises(ValueError):
        build_reference(log, ref, rows=1000)
