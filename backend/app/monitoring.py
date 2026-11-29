"""Monitoring du modele en production.

Trois roles :
  1. resumer chaque prediction (main principale, confiance, luminosite) ;
  2. ecrire ce resume dans un journal JSONL (une ligne par image), lu ensuite par
     monitoring/drift.py pour detecter la derive des donnees ;
  3. relire le dernier rapport de derive pour l'exposer a Prometheus.
"""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("touchfree.monitoring")


def image_brightness(image):
    """Luminosite moyenne de l'image (0 = noir, 255 = blanc)."""
    return float(image.mean())


def box_area(det):
    x1, y1, x2, y2 = det["box"]
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def summarize(detections, image, inference_ms, model_version):
    """Resume d'une prediction : la main principale est la plus grande boite."""
    main = max(detections, key=box_area) if detections else None
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": model_version,
        "n_detections": len(detections),
        "top_label": main["label"] if main else "aucune",
        "top_confidence": round(float(main["confidence"]), 4) if main else 0.0,
        "brightness": round(image_brightness(image), 2),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "inference_ms": round(float(inference_ms), 2),
    }


class PredictionLogger:
    """Ajoute une ligne JSON par prediction. Sur plusieurs threads : un verrou."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record, ensure_ascii=False)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class DriftSummaryReader:
    """Relit reports/drift/latest.json seulement quand le fichier change."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.mtime = None
        self.summary = None

    def read(self):
        if self.path is None or not self.path.exists():
            return None
        mtime = self.path.stat().st_mtime
        if mtime != self.mtime:
            try:
                self.summary = json.loads(self.path.read_text(encoding="utf-8"))
                self.mtime = mtime
            except (OSError, ValueError) as exc:
                logger.warning("Rapport de derive illisible : %s", exc)
                return self.summary
        return self.summary
