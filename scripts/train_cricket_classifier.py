"""Download player portraits (optional) and train the Indian cricket player classifier."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.face_engine import (  # noqa: E402
    FaceEngineError,
    decode_image,
    detect_faces,
    extract_embedding,
)
from services.player_classifier import CLASSIFIER_PATH  # noqa: E402

PLAYERS_DIR = PROJECT_ROOT / "data" / "cricket_players"
UNKNOWN_DIR = PROJECT_ROOT / "data" / "unknown_controls"

DEFAULT_PLAYERS = [
    "Virat Kohli",
    "Rohit Sharma",
    "MS Dhoni",
    "Sachin Tendulkar",
    "Jasprit Bumrah",
    "KL Rahul",
    "Hardik Pandya",
    "Ravindra Jadeja",
    "Shubman Gill",
    "Rishabh Pant",
]

UNKNOWN_CONTROL_PEOPLE = [
    "Lionel Messi",
    "Roger Federer",
    "Taylor Swift",
    "Barack Obama",
    "Cristiano Ronaldo",
    "Sundar Pichai",
]

USER_AGENT = "PythonLearningCricketBot/1.0 (Educational Project)"


def _http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_bytes(url: str) -> bytes:
    for attempt in range(2):
        try:
            time.sleep(0.35)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt == 0:
                time.sleep(2.0)
                continue
            raise
    raise RuntimeError("Download retries exhausted")


def _search_wikimedia_images(
    query: str,
    limit: int = 20,
    required_token: str | None = None,
) -> list[str]:
    """Query Wikimedia Commons for JPEG/PNG portrait URLs matching a person's name."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f'"{query}"',
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "500",
            "format": "json",
        }
    )
    data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{params}")
    pages = data.get("query", {}).get("pages", {})
    urls: list[str] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
        title = str(page.get("title", "")).lower()
        if required_token and required_token.lower() not in title:
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        thumb_url = info.get("thumburl") or info.get("url")
        if thumb_url:
            urls.append(thumb_url)
    return urls


def _validate_single_face_portrait(image_bytes: bytes) -> np.ndarray | None:
    """Ensure image contains a clear primary face and return its embedding."""
    try:
        img = decode_image(image_bytes)
    except FaceEngineError:
        return None

    working, faces = detect_faces(img)
    if not faces:
        return None

    primary = faces[0]
    primary_area = float(primary[2]) * float(primary[3])
    if primary_area < 45 * 45:
        return None

    # Skip group shots where another person's face is comparable in size.
    if len(faces) > 1:
        second_area = float(faces[1][2]) * float(faces[1][3])
        if second_area > primary_area * 0.45:
            return None

    return extract_embedding(working, primary)


def download_dataset(
    players: list[str],
    target_per_player: int = 8,
    max_unknown: int = 10,
) -> None:
    """Download verified portrait images from Wikimedia Commons."""
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)

    for player in players:
        player_dir = PLAYERS_DIR / player
        player_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(player_dir.glob("*.jpg"))
        if len(existing) >= target_per_player:
            print(f"[skip] {player}: already has {len(existing)} images")
            continue

        saved_embeddings: list[np.ndarray] = []
        for img_path in existing:
            emb = _validate_single_face_portrait(img_path.read_bytes())
            if emb is not None:
                saved_embeddings.append(emb)

        last_name = player.split()[-1]
        urls = _search_wikimedia_images(player, limit=30, required_token=last_name)
        saved_count = len(existing)
        for url in urls:
            if saved_count >= target_per_player:
                break
            try:
                raw = _download_bytes(url)
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] download failed for {player}: {exc}")
                continue

            emb = _validate_single_face_portrait(raw)
            if emb is None:
                continue

            # Reject bystander/wrong-person photos that don't match existing player faces.
            if saved_embeddings and max(float(np.dot(emb, prev)) for prev in saved_embeddings) < 0.35:
                continue

            # Deduplicate identical/near-identical images.
            if any(float(np.dot(emb, prev)) > 0.96 for prev in saved_embeddings):
                continue

            saved_count += 1
            saved_embeddings.append(emb)
            out_path = player_dir / f"{saved_count:02d}.jpg"
            out_path.write_bytes(raw)
            print(f"  [saved] {player} -> {out_path.name}")

        print(f"[done] {player}: {saved_count} valid portrait(s)")

    existing_unknown = sorted(UNKNOWN_DIR.glob("*.jpg"))
    if len(existing_unknown) < max_unknown:
        unknown_embs: list[np.ndarray] = []
        count = len(existing_unknown)
        for person in UNKNOWN_CONTROL_PEOPLE:
            if count >= max_unknown:
                break
            for url in _search_wikimedia_images(person, limit=6):
                if count >= max_unknown:
                    break
                try:
                    raw = _download_bytes(url)
                except Exception:  # noqa: BLE001
                    continue
                emb = _validate_single_face_portrait(raw)
                if emb is None:
                    continue
                if any(float(np.dot(emb, prev)) > 0.96 for prev in unknown_embs):
                    continue
                count += 1
                unknown_embs.append(emb)
                out_path = UNKNOWN_DIR / f"unknown_{count:02d}.jpg"
                out_path.write_bytes(raw)
                print(f"  [unknown control] {person} -> {out_path.name}")


def load_embeddings_from_dir(root: Path) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Extract SFace embeddings for every player folder under root."""
    features: list[np.ndarray] = []
    labels: list[str] = []
    counts: dict[str, int] = defaultdict(int)

    for player_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        player_name = player_dir.name
        player_embs: list[np.ndarray] = []
        player_files: list[str] = []
        for img_path in sorted(player_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            emb = _validate_single_face_portrait(img_path.read_bytes())
            if emb is not None:
                player_embs.append(emb)
                player_files.append(img_path.name)

        # Prune clear mislabeled outlier photos when >= 3 samples exist.
        if len(player_embs) >= 3:
            mat = np.vstack(player_embs)
            sims = mat @ mat.T
            np.fill_diagonal(sims, -1.0)
            kept_embs: list[np.ndarray] = []
            for idx, emb in enumerate(player_embs):
                if float(np.max(sims[idx])) >= 0.35:
                    kept_embs.append(emb)
                else:
                    print(f"[clean] Pruned outlier {player_name}/{player_files[idx]} (max_sim={float(np.max(sims[idx])):.3f})")
            player_embs = kept_embs

        if len(player_embs) < 2:
            print(
                f"[warn] Skipping {player_name}: only {len(player_embs)} valid face(s) found (need >= 2)."
            )
            continue

        for emb in player_embs:
            features.append(emb)
            labels.append(player_name)
            counts[player_name] += 1

    if not features:
        raise RuntimeError(f"No valid player training faces found in {root}")

    return np.vstack(features), labels, dict(counts)


def train_and_save(
    players_dir: Path = PLAYERS_DIR,
    unknown_dir: Path = UNKNOWN_DIR,
    output_path: Path = CLASSIFIER_PATH,
) -> dict:
    """Train and cross-validate ML classifiers, calibrate unknown thresholds, and save."""
    X, y_names, sample_counts = load_embeddings_from_dir(players_dir)
    class_names = sorted(sample_counts.keys())
    if len(class_names) < 2:
        raise RuntimeError("Need at least 2 players with valid faces to train.")

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y = np.array([label_to_idx[name] for name in y_names], dtype=np.int64)

    min_samples = min(sample_counts.values())
    n_splits = max(2, min(5, min_samples))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    candidates = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
            ]
        ),
        "KNeighborsClassifier(cosine)": KNeighborsClassifier(
            n_neighbors=min(3, min_samples),
            metric="cosine",
            weights="distance",
        ),
    }
    if min_samples >= 4:
        candidates["SVC(linear)"] = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="linear", C=1.0, random_state=42),
                        cv=min(3, max(2, min_samples // 2)),
                    ),
                ),
            ]
        )

    best_name = ""
    best_score = -1.0
    best_estimator = None

    print(f"\nEvaluating classifiers with {n_splits}-fold Stratified CV across {len(class_names)} players:")
    for name, estimator in candidates.items():
        scores = cross_val_score(estimator, X, y, cv=cv, scoring="accuracy")
        mean_acc = float(np.mean(scores))
        print(f"  - {name}: CV accuracy = {mean_acc:.3f} (folds: {np.round(scores, 3)})")
        if mean_acc > best_score:
            best_score = mean_acc
            best_name = name
            best_estimator = estimator

    assert best_estimator is not None
    best_estimator.fit(X, y)

    class_embeddings: dict[str, np.ndarray] = {}
    class_centroids: dict[str, np.ndarray] = {}
    for name in class_names:
        idx = label_to_idx[name]
        mask = y == idx
        embs = X[mask]
        class_embeddings[name] = embs
        centroid = np.mean(embs, axis=0)
        norm = float(np.linalg.norm(centroid))
        class_centroids[name] = centroid / norm if norm > 0 else centroid

    # Calibrate unknown-face threshold using OpenCV SFace cosine similarity + controls.
    in_class_sims: list[float] = []
    for i, emb in enumerate(X):
        name = y_names[i]
        others = [
            float(np.dot(emb, other))
            for j, other in enumerate(X)
            if i != j and y_names[j] == name
        ]
        if others:
            in_class_sims.append(max(others))

    unknown_max_sims: list[float] = []
    unknown_max_probs: list[float] = []
    if unknown_dir.exists():
        for img_path in sorted(unknown_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            emb = _validate_single_face_portrait(img_path.read_bytes())
            if emb is None:
                continue
            probs = best_estimator.predict_proba(emb.reshape(1, -1))[0]
            unknown_max_probs.append(float(np.max(probs)))
            max_sim = max(
                float(np.max(mat @ emb)) for mat in class_embeddings.values()
            )
            unknown_max_sims.append(max_sim)

    # OpenCV SFace standard verification threshold is 0.363; calibrate slightly above unknown controls if available.
    cosine_threshold = 0.38
    if unknown_max_sims and in_class_sims:
        p95_unknown = float(np.percentile(unknown_max_sims, 95))
        p10_known = float(np.percentile(in_class_sims, 10))
        midpoint = (p95_unknown + p10_known) / 2.0
        cosine_threshold = max(0.36, min(0.50, midpoint))
        print(
            f"\nUnknown control max cosine sims: {np.round(unknown_max_sims, 3)} "
            f"| Known min-10% sim: {p10_known:.3f} -> calibrated cosine_threshold={cosine_threshold:.3f}"
        )

    prob_threshold = round(max(0.35, min(0.55, 1.5 / len(class_names) + 0.25)), 2)

    bundle = {
        "classifier": best_estimator,
        "model_name": best_name,
        "class_names": class_names,
        "class_embeddings": class_embeddings,
        "class_centroids": class_centroids,
        "cosine_threshold": cosine_threshold,
        "prob_threshold": prob_threshold,
        "cv_accuracy": round(best_score, 4),
        "sample_counts": sample_counts,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    print(
        f"\nSaved trained classifier ({best_name}, CV={best_score:.1%}, "
        f"{len(class_names)} players, cosine_threshold={cosine_threshold:.3f}, "
        f"prob_threshold={prob_threshold:.2f}) -> {output_path}"
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download portraits and train the Indian cricket player classifier."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download portraits from Wikimedia Commons before training.",
    )
    parser.add_argument(
        "--per-player",
        type=int,
        default=8,
        help="Target number of verified face portraits per player.",
    )
    args = parser.parse_args()

    if args.download:
        download_dataset(DEFAULT_PLAYERS, target_per_player=args.per_player)

    train_and_save()


if __name__ == "__main__":
    main()
