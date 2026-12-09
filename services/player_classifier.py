"""Trained ML classifier + Gemini AI Vision analytics for cricket player identification."""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import BASE_DIR
from services.face_engine import (
    FaceEngineError,
    annotate_faces,
    crop_face_bytes,
    decode_image,
    detect_faces,
    extract_embedding,
)
from services.gemini import GeminiError, analyze_cricket_player_with_ai

logger = logging.getLogger(__name__)

CLASSIFIER_PATH = BASE_DIR / "models" / "player_classifier.joblib"


class ClassifierNotReadyError(RuntimeError):
    """Raised when the trained player classifier artifact is missing or invalid."""


@dataclass
class FacePrediction:
    bbox: tuple[float, float, float, float]
    player_name: str
    best_candidate: str
    confidence: float
    cosine_similarity: float
    is_known: bool
    role: str = ""
    style: str = ""
    analytics_summary: str = ""
    source: str = "ML"


@dataclass
class PlayerIdentificationResult:
    face_count: int
    predictions: list[FacePrediction]
    annotated_image: bytes | None
    model_name: str


_cached_bundle: dict[str, Any] | None = None
_cached_mtime: float | None = None


def load_classifier_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load and cache the trained scikit-learn player classifier artifact."""
    global _cached_bundle, _cached_mtime
    target = path or CLASSIFIER_PATH
    if not target.exists():
        raise ClassifierNotReadyError(
            "Player classifier model is not trained yet. "
            "Run `python scripts/train_cricket_classifier.py` first."
        )

    mtime = target.stat().st_mtime
    if path is None and _cached_bundle is not None and _cached_mtime == mtime:
        return _cached_bundle

    bundle = joblib.load(target)
    if path is None:
        _cached_bundle = bundle
        _cached_mtime = mtime
    return bundle


def list_supported_players(path: Path | None = None) -> list[str]:
    """Return the list of Indian cricket players in the trained classifier."""
    bundle = load_classifier_bundle(path)
    return list(bundle.get("class_names", []))


def classify_embedding(
    embedding: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[str, str, float, float, bool]:
    """Predict player identity and reject unknown faces using probability + cosine similarity.

    Returns (player_name, best_candidate, confidence_pct, cosine_similarity, is_known).
    """
    classifier = bundle["classifier"]
    class_names: list[str] = list(bundle["class_names"])
    class_embeddings: dict[str, np.ndarray] = bundle.get("class_embeddings", {})
    class_centroids: dict[str, np.ndarray] = bundle.get("class_centroids", {})
    cosine_threshold = float(bundle.get("cosine_threshold", 0.38))
    prob_threshold = float(bundle.get("prob_threshold", 0.40))

    vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    probs = classifier.predict_proba(vector)[0]
    best_idx = int(np.argmax(probs))
    best_candidate = class_names[best_idx]
    best_prob = float(probs[best_idx])

    # Check max cosine similarity against the predicted player's reference embeddings.
    flat_emb = vector.reshape(-1)
    ref_matrix = class_embeddings.get(best_candidate)
    if ref_matrix is not None and len(ref_matrix) > 0:
        similarities = ref_matrix @ flat_emb
        best_cosine = float(np.max(similarities))
    elif best_candidate in class_centroids:
        best_cosine = float(np.dot(flat_emb, class_centroids[best_candidate]))
    else:
        best_cosine = 0.0

    # Also check global max cosine similarity in case a different player has higher match.
    overall_best_cosine = best_cosine
    overall_cosine_player = best_candidate
    for name, matrix in class_embeddings.items():
        if len(matrix) > 0:
            sim = float(np.max(matrix @ flat_emb))
            if sim > overall_best_cosine:
                overall_best_cosine = sim
                overall_cosine_player = name

    # Calibrated confidence combines classifier probability with cosine match strength.
    cosine_score = max(0.0, min(1.0, (best_cosine - 0.15) / 0.55))
    combined_conf = 0.65 * best_prob + 0.35 * cosine_score

    is_known = best_prob >= prob_threshold and best_cosine >= cosine_threshold
    if not is_known:
        display_candidate = (
            overall_cosine_player
            if overall_best_cosine > best_cosine + 0.05
            else best_candidate
        )
        unknown_conf = round(max(0.0, min(100.0, combined_conf * 100.0)), 1)
        return (
            "Unknown Player",
            display_candidate,
            unknown_conf,
            max(best_cosine, overall_best_cosine),
            False,
        )

    confidence_pct = round(max(0.0, min(100.0, combined_conf * 100.0)), 1)
    return best_candidate, best_candidate, confidence_pct, best_cosine, True


def identify_players(
    image_bytes: bytes,
    classifier_path: Path | None = None,
) -> PlayerIdentificationResult:
    """Detect faces in image_bytes, extract SFace features, and classify players."""
    bundle = load_classifier_bundle(classifier_path)
    image_bgr = decode_image(image_bytes)
    working_img, faces = detect_faces(image_bgr)

    if not faces:
        return PlayerIdentificationResult(
            face_count=0,
            predictions=[],
            annotated_image=None,
            model_name=str(bundle.get("model_name", "ML Classifier")),
        )

    predictions: list[FacePrediction] = []
    annotation_items: list[dict[str, Any]] = []

    for face_row in faces[:5]:
        embedding = extract_embedding(working_img, face_row)
        player_name, best_candidate, confidence, cosine_sim, is_known = (
            classify_embedding(embedding, bundle)
        )
        bbox = (
            float(face_row[0]),
            float(face_row[1]),
            float(face_row[2]),
            float(face_row[3]),
        )
        predictions.append(
            FacePrediction(
                bbox=bbox,
                player_name=player_name,
                best_candidate=best_candidate,
                confidence=confidence,
                cosine_similarity=cosine_sim,
                is_known=is_known,
            )
        )
        annotation_items.append(
            {
                "bbox": bbox,
                "player_name": player_name,
                "confidence": confidence,
                "is_known": is_known,
            }
        )

    try:
        annotated = annotate_faces(working_img, annotation_items)
    except FaceEngineError:
        annotated = None

    return PlayerIdentificationResult(
        face_count=len(faces),
        predictions=predictions,
        annotated_image=annotated,
        model_name=str(bundle.get("model_name", "ML Classifier")),
    )


def merge_ml_and_ai_prediction(
    ml_pred: FacePrediction,
    ai_data: dict[str, Any] | None,
) -> FacePrediction:
    """Combine local ML classifier output with Gemini AI Vision analytics."""
    if ai_data is None:
        return ml_pred

    ai_is_cricketer = bool(ai_data.get("is_indian_cricketer", False))
    ai_name = str(ai_data.get("player_name", "")).strip() or "Unknown Player"
    ai_conf = float(ai_data.get("confidence", 0))
    role = str(ai_data.get("role", "")).strip()
    style = str(ai_data.get("style", "")).strip()
    summary = str(ai_data.get("analytics_summary", "")).strip()

    if ml_pred.is_known:
        if ai_is_cricketer and ai_name.lower() == ml_pred.player_name.lower():
            blended = round(min(99.9, 0.5 * ml_pred.confidence + 0.5 * ai_conf), 1)
            return FacePrediction(
                bbox=ml_pred.bbox,
                player_name=ml_pred.player_name,
                best_candidate=ml_pred.best_candidate,
                confidence=blended,
                cosine_similarity=ml_pred.cosine_similarity,
                is_known=True,
                role=role,
                style=style,
                analytics_summary=summary,
                source="ML + AI",
            )
        if ai_is_cricketer and ai_conf >= 80.0 and ml_pred.cosine_similarity < 0.55:
            return FacePrediction(
                bbox=ml_pred.bbox,
                player_name=ai_name,
                best_candidate=ai_name,
                confidence=round(ai_conf, 1),
                cosine_similarity=ml_pred.cosine_similarity,
                is_known=True,
                role=role,
                style=style,
                analytics_summary=summary,
                source="AI Vision",
            )
        if not ai_is_cricketer and ml_pred.cosine_similarity < 0.48 and ai_conf >= 75.0:
            return FacePrediction(
                bbox=ml_pred.bbox,
                player_name="Unknown Player",
                best_candidate=ml_pred.best_candidate,
                confidence=round(ml_pred.confidence, 1),
                cosine_similarity=ml_pred.cosine_similarity,
                is_known=False,
                analytics_summary=summary,
                source="ML + AI",
            )
        return FacePrediction(
            bbox=ml_pred.bbox,
            player_name=ml_pred.player_name,
            best_candidate=ml_pred.best_candidate,
            confidence=ml_pred.confidence,
            cosine_similarity=ml_pred.cosine_similarity,
            is_known=True,
            role=role if ai_is_cricketer else "",
            style=style if ai_is_cricketer else "",
            analytics_summary=summary if ai_is_cricketer else "",
            source="ML + AI",
        )

    # Local ML flagged Unknown (e.g., player outside local 10-player set or wearing cap/helmet).
    if ai_is_cricketer and ai_conf >= 65.0:
        return FacePrediction(
            bbox=ml_pred.bbox,
            player_name=ai_name,
            best_candidate=ai_name,
            confidence=round(ai_conf, 1),
            cosine_similarity=ml_pred.cosine_similarity,
            is_known=True,
            role=role,
            style=style,
            analytics_summary=summary,
            source="AI Vision",
        )

    return FacePrediction(
        bbox=ml_pred.bbox,
        player_name="Unknown Player",
        best_candidate=ml_pred.best_candidate,
        confidence=ml_pred.confidence,
        cosine_similarity=ml_pred.cosine_similarity,
        is_known=False,
        analytics_summary=summary,
        source="ML + AI",
    )


def _run_local_detection_and_ml(
    image_bytes: bytes,
    classifier_path: Path | None,
) -> tuple[np.ndarray, list[np.ndarray], list[FacePrediction], list[bytes], str]:
    bundle = load_classifier_bundle(classifier_path)
    image_bgr = decode_image(image_bytes)
    working_img, faces = detect_faces(image_bgr)
    model_name = str(bundle.get("model_name", "ML Classifier"))

    ml_predictions: list[FacePrediction] = []
    face_crops: list[bytes] = []

    for face_row in faces[:4]:
        embedding = extract_embedding(working_img, face_row)
        player_name, best_candidate, confidence, cosine_sim, is_known = (
            classify_embedding(embedding, bundle)
        )
        bbox = (
            float(face_row[0]),
            float(face_row[1]),
            float(face_row[2]),
            float(face_row[3]),
        )
        ml_predictions.append(
            FacePrediction(
                bbox=bbox,
                player_name=player_name,
                best_candidate=best_candidate,
                confidence=confidence,
                cosine_similarity=cosine_sim,
                is_known=is_known,
            )
        )
        if len(faces) == 1:
            face_crops.append(image_bytes)
        else:
            face_crops.append(crop_face_bytes(working_img, face_row, padding_ratio=0.55))

    return working_img, faces, ml_predictions, face_crops, model_name


async def identify_players_with_ai(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    classifier_path: Path | None = None,
    allow_ai_when_no_face: bool = True,
) -> PlayerIdentificationResult:
    """Run OpenCV + SFace + ML classifier and enrich/expand via Gemini AI analytics."""
    working_img, faces, ml_predictions, face_crops, model_name = (
        await asyncio.to_thread(_run_local_detection_and_ml, image_bytes, classifier_path)
    )

    if not faces:
        if not allow_ai_when_no_face:
            return PlayerIdentificationResult(
                face_count=0,
                predictions=[],
                annotated_image=None,
                model_name=model_name,
            )

        # Handle occluded/helmeted/side-profile cricket shots if AI sees an Indian cricketer.
        try:
            ai_data = await analyze_cricket_player_with_ai(image_bytes, mime_type=mime_type)
        except GeminiError:
            ai_data = None

        if ai_data and ai_data["is_indian_cricketer"] and ai_data["confidence"] >= 70:
            pred = FacePrediction(
                bbox=(0.0, 0.0, 0.0, 0.0),
                player_name=ai_data["player_name"],
                best_candidate=ai_data["player_name"],
                confidence=float(ai_data["confidence"]),
                cosine_similarity=0.0,
                is_known=True,
                role=ai_data["role"],
                style=ai_data["style"],
                analytics_summary=ai_data["analytics_summary"],
                source="AI Vision",
            )
            return PlayerIdentificationResult(
                face_count=1,
                predictions=[pred],
                annotated_image=image_bytes,
                model_name=f"{model_name} + Gemini AI",
            )

        return PlayerIdentificationResult(
            face_count=0,
            predictions=[],
            annotated_image=None,
            model_name=model_name,
        )

    async def _analyze_one(crop: bytes, ml_pred: FacePrediction) -> dict[str, Any] | None:
        hint = (
            ml_pred.player_name
            if ml_pred.is_known
            else f"Unknown (closest local match: {ml_pred.best_candidate})"
        )
        try:
            return await analyze_cricket_player_with_ai(
                crop,
                mime_type=mime_type if len(faces) == 1 else "image/jpeg",
                ml_hint=hint,
            )
        except GeminiError as error:
            logger.warning("AI analytics fallback to local ML: %s", error)
            return None

    ai_results = await asyncio.gather(
        *(_analyze_one(crop, ml_pred) for crop, ml_pred in zip(face_crops, ml_predictions))
    )
    final_predictions = [
        merge_ml_and_ai_prediction(ml_pred, ai_data)
        for ml_pred, ai_data in zip(ml_predictions, ai_results)
    ]

    annotation_items = [
        {
            "bbox": pred.bbox,
            "player_name": pred.player_name,
            "confidence": pred.confidence,
            "is_known": pred.is_known,
        }
        for pred in final_predictions
    ]
    try:
        annotated = await asyncio.to_thread(annotate_faces, working_img, annotation_items)
    except FaceEngineError:
        annotated = None

    return PlayerIdentificationResult(
        face_count=len(faces),
        predictions=final_predictions,
        annotated_image=annotated,
        model_name=f"{model_name} + Gemini AI",
    )
