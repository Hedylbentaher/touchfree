"""API TouchFree : detection de gestes de la main a partir d'une image.

Lancement local :
    uvicorn app.main:app --reload            (depuis le dossier backend)
Documentation interactive (Swagger) : http://localhost:8000/docs
"""

import io
import logging
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.responses import Response

from app.config import get_settings, load_metadata
from app.monitoring import DriftSummaryReader, PredictionLogger, summarize
from app.schemas import (
    Detection,
    HealthResponse,
    MetadataResponse,
    PredictResponse,
)

logger = logging.getLogger("touchfree")

REQUESTS = Counter("touchfree_predict_requests_total", "Requetes /predict", ["status"])
LATENCY = Histogram(
    "touchfree_inference_seconds",
    "Temps d'inference (pre-traitement + modele + NMS)",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
)
GESTURES = Counter("touchfree_gestures_total", "Gestes detectes", ["label"])

# --- Monitoring du modele (qualite des predictions et derive des donnees) ---
CONFIDENCE = Histogram(
    "touchfree_prediction_confidence",
    "Confiance de la main principale",
    buckets=(0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
DETECTIONS = Histogram(
    "touchfree_detections_per_image",
    "Nombre de mains detectees par image",
    buckets=(0, 1, 2, 3, 5),
)
NO_DETECTION = Counter("touchfree_no_detection_total", "Images sans aucune main")
BRIGHTNESS = Histogram(
    "touchfree_image_brightness",
    "Luminosite moyenne des images recues (0-255)",
    buckets=(25, 50, 75, 100, 125, 150, 175, 200, 255),
)
MONITORING_ERRORS = Counter(
    "touchfree_monitoring_errors_total", "Erreurs du journal des predictions"
)
DRIFT_SHARE = Gauge("touchfree_drift_share", "Part des variables en derive")
DRIFT_DETECTED = Gauge("touchfree_drift_detected", "1 si une derive est detectee")
MODEL_INFO = Gauge("touchfree_model_info", "Modele servi", ["version", "variant"])


def load_detector(settings, metadata):
    """Charge le modele ONNX s'il existe, sinon l'API demarre sans modele."""
    if not settings.model_path.exists():
        logger.warning("Modele introuvable : %s", settings.model_path)
        return None
    from app.inference import OnnxDetector

    return OnnxDetector(
        settings.model_path,
        metadata["names"],
        imgsz=int(metadata.get("imgsz", 512)),
        conf=settings.conf_threshold,
        iou=settings.iou_threshold,
    )


def create_app(detector=None):
    """Fabrique l'application. Les tests passent un faux detecteur."""
    settings = get_settings()
    metadata = load_metadata(settings.metadata_path)

    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = detector or load_detector(settings, metadata)
        yield

    app = FastAPI(
        title="TouchFree API",
        description="Detection de 18 gestes de la main + no_gesture (YOLO11, ONNX).",
        version="1.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.metadata = metadata
    prediction_logger = (
        PredictionLogger(settings.prediction_log) if settings.prediction_log else None
    )
    drift_reader = DriftSummaryReader(settings.drift_summary)
    MODEL_INFO.labels(
        version=str(metadata.get("version", "local")),
        variant=str(metadata.get("variant", "inconnu")),
    ).set(1)

    def require_detector(request: Request):
        det = request.app.state.detector
        if det is None:
            raise HTTPException(503, "Modele non charge : lancez `dvc pull models`.")
        return det

    @app.get("/health", response_model=HealthResponse, tags=["systeme"])
    async def health(request: Request):
        loaded = request.app.state.detector is not None
        return HealthResponse(status="ok", model_loaded=loaded)

    @app.get("/model/metadata", response_model=MetadataResponse, tags=["modele"])
    async def model_metadata(request: Request):
        require_detector(request)
        meta = request.app.state.metadata
        return MetadataResponse(
            names=meta["names"],
            imgsz=int(meta.get("imgsz", 512)),
            variant=str(meta.get("variant", "inconnu")),
            version=str(meta.get("version", "local")),
            metrics=meta.get("metrics", {}),
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
        )

    @app.post("/predict", response_model=PredictResponse, tags=["modele"])
    async def predict(request: Request, file: UploadFile = File(...)):
        det = require_detector(request)
        if file.content_type and not file.content_type.startswith("image/"):
            REQUESTS.labels(status="400").inc()
            raise HTTPException(400, "Le fichier doit etre une image (JPEG ou PNG).")
        raw = await file.read()
        if len(raw) > settings.max_upload_mb * 1024 * 1024:
            REQUESTS.labels(status="413").inc()
            raise HTTPException(413, "Image trop lourde.")
        try:
            image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        except (UnidentifiedImageError, OSError):
            REQUESTS.labels(status="400").inc()
            raise HTTPException(400, "Image illisible.")

        detections, elapsed_ms = await run_in_threadpool(det.predict, image)
        LATENCY.observe(elapsed_ms / 1000)
        REQUESTS.labels(status="200").inc()
        for d in detections:
            GESTURES.labels(label=d["label"]).inc()
        version = str(request.app.state.metadata.get("version", "local"))
        record_prediction(detections, image, elapsed_ms, version)
        return PredictResponse(
            detections=[Detection(**d) for d in detections],
            inference_ms=round(elapsed_ms, 2),
            image_width=image.shape[1],
            image_height=image.shape[0],
            model_version=str(request.app.state.metadata.get("version", "local")),
        )

    def record_prediction(detections, image, elapsed_ms, version):
        """Metriques du modele + journal. Une erreur ici ne casse jamais /predict."""
        try:
            record = summarize(detections, image, elapsed_ms, version)
            DETECTIONS.observe(record["n_detections"])
            BRIGHTNESS.observe(record["brightness"])
            if record["n_detections"] == 0:
                NO_DETECTION.inc()
            else:
                CONFIDENCE.observe(record["top_confidence"])
            if prediction_logger is not None:
                prediction_logger.write(record)
        except Exception as exc:  # le monitoring ne doit pas bloquer le service
            MONITORING_ERRORS.inc()
            logger.warning("Monitoring de la prediction impossible : %s", exc)

    @app.get("/metrics", tags=["systeme"], include_in_schema=False)
    async def metrics():
        summary = drift_reader.read()
        if summary is not None:
            DRIFT_SHARE.set(float(summary.get("drift_share", 0.0)))
            DRIFT_DETECTED.set(1.0 if summary.get("drift_detected") else 0.0)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
