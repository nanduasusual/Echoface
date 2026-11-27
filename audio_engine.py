from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import Delaunay
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


AFFECT_LABELS: list[str] = [
    "Calm / Contemplative",
    "Anxious / Tense",
    "Fatigued / Low",
    "Startled / Sharp",
]

BLENDSHAPE_KEYS: list[str] = [
    "brow_furrow",
    "brow_raise",
    "eye_openness",
    "jaw_openness",
    "lip_corner_pull",
    "head_tilt",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "echoface_model.pkl"


def _load_audio_buffer(
    audio_bytes: bytes | None = None,
    filename: str | None = None,
    target_sr: int = 22050,
) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes from st.audio_input or uploaded files safely."""
    if not audio_bytes:
        return np.zeros(target_sr, dtype=np.float32), target_sr

    suffix = ".wav"
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}:
            suffix = ext

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        y, sr = librosa.load(tmp_path, sr=target_sr, mono=True)
        if y is None or y.size == 0:
            return np.zeros(target_sr, dtype=np.float32), target_sr

        y = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        max_abs = float(np.max(np.abs(y)))
        if max_abs > 1e-6 and max_abs < 0.015:
            # Gentle normalization for quiet microphones while preserving relative dynamics
            y = np.clip(y * (0.08 / max_abs), -1.0, 1.0)
        return y, sr
    except Exception:
        return np.zeros(target_sr, dtype=np.float32), target_sr
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def extract_acoustic_features(
    audio_bytes: bytes | None = None,
    filename: str | None = None,
    sr: int = 22050,
) -> dict[str, Any]:
    """Extract real acoustic, prosodic, and spectral features via librosa."""
    y, sr = _load_audio_buffer(audio_bytes=audio_bytes, filename=filename, target_sr=sr)
    duration = float(len(y) / sr) if sr > 0 else 0.0

    # Downsample display waveform to at most 900 points for responsive rendering
    if len(y) > 900:
        idx = np.linspace(0, len(y) - 1, 900).astype(int)
        waveform_preview = y[idx]
        time_preview = np.linspace(0.0, duration, 900)
    else:
        waveform_preview = y
        time_preview = np.linspace(0.0, max(duration, 1e-3), max(len(y), 1))

    rms_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    rms_mean = float(np.mean(rms_frames)) if rms_frames.size else 0.0
    rms_std = float(np.std(rms_frames)) if rms_frames.size else 0.0

    zcr_frames = librosa.feature.zero_crossing_rate(y=y, frame_length=1024, hop_length=256)[0]
    zcr_mean = float(np.mean(zcr_frames)) if zcr_frames.size else 0.0

    cent_frames = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    cent_mean = float(np.mean(cent_frames)) if cent_frames.size else 0.0

    flat_frames = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    flat_mean = float(np.mean(flat_frames)) if flat_frames.size else 0.0

    # Fundamental frequency F0 via YIN
    n_fft_yin = 1024 if len(y) >= 1024 else max(256, 2 ** int(np.floor(np.log2(max(len(y), 256)))))
    hop_yin = max(128, n_fft_yin // 4)
    try:
        f0 = librosa.yin(
            y,
            fmin=65.0,
            fmax=520.0,
            sr=sr,
            frame_length=n_fft_yin,
            hop_length=hop_yin,
        )
        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        f0 = np.zeros(max(1, len(y) // hop_yin), dtype=np.float32)

    voiced_mask = (rms_frames[: len(f0)] > max(0.008, rms_mean * 0.35)) & (f0 > 70.0) & (f0 < 500.0)
    voiced_f0 = f0[voiced_mask]

    if voiced_f0.size >= 2:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_range = float(np.ptp(voiced_f0))
    elif voiced_f0.size == 1:
        f0_mean = float(voiced_f0[0])
        f0_std = 0.0
        f0_range = 0.0
    else:
        f0_mean = 0.0
        f0_std = 0.0
        f0_range = 0.0

    f0_times = np.linspace(0.0, max(duration, 1e-3), len(f0))
    f0_plot = np.where(voiced_mask, f0, np.nan)

    # 13 MFCCs + 13 Delta MFCCs
    n_mfcc = 13
    n_fft_mfcc = 1024 if len(y) >= 1024 else max(256, len(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft_mfcc, hop_length=256)
    mfcc_mean = np.mean(mfcc, axis=1) if mfcc.size else np.zeros(n_mfcc, dtype=np.float32)
    mfcc_std = np.std(mfcc, axis=1) if mfcc.size else np.zeros(n_mfcc, dtype=np.float32)

    if mfcc.shape[1] >= 3:
        delta_mfcc = librosa.feature.delta(mfcc, width=min(3, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1))
        delta_mean = np.mean(delta_mfcc, axis=1)
    else:
        delta_mean = np.zeros(n_mfcc, dtype=np.float32)

    # Vocal tension index (0..1) combining pitch variability, high-frequency centroid, ZCR, and energy
    norm_pitch_var = float(np.clip(f0_std / 55.0, 0.0, 1.0))
    norm_centroid = float(np.clip((cent_mean - 600.0) / 2800.0, 0.0, 1.0))
    norm_zcr = float(np.clip(zcr_mean / 0.16, 0.0, 1.0))
    norm_rms = float(np.clip(rms_mean / 0.14, 0.0, 1.0))
    vocal_tension = float(
        np.clip(0.38 * norm_pitch_var + 0.28 * norm_centroid + 0.18 * norm_zcr + 0.16 * norm_rms, 0.0, 1.0)
    )

    is_silent = bool(rms_mean < 0.005 or voiced_f0.size == 0)

    feature_vector = np.concatenate(
        [
            np.array(
                [
                    rms_mean,
                    rms_std,
                    zcr_mean,
                    cent_mean,
                    flat_mean,
                    f0_mean,
                    f0_std,
                    f0_range,
                    vocal_tension,
                    duration,
                ],
                dtype=np.float32,
            ),
            mfcc_mean.astype(np.float32),
            delta_mean.astype(np.float32),
        ]
    )

    return {
        "is_silent": is_silent,
        "duration": duration,
        "sr": sr,
        "waveform_t": time_preview,
        "waveform_y": waveform_preview,
        "f0_t": f0_times,
        "f0_hz": f0_plot,
        "rms_mean": rms_mean,
        "rms_std": rms_std,
        "zcr_mean": zcr_mean,
        "spectral_centroid": cent_mean,
        "spectral_flatness": flat_mean,
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_range": f0_range,
        "vocal_tension": vocal_tension,
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "delta_mfcc_mean": delta_mean,
        "feature_vector": feature_vector,
    }


def _generate_synthetic_prosodic_dataset(n_per_class: int = 160, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate physically grounded synthetic acoustic feature vectors, affect classes, and blendshapes."""
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_cls_list: list[int] = []
    y_blend_list: list[np.ndarray] = []

    # Class 0: Calm / Contemplative
    for _ in range(n_per_class):
        rms_mean = float(np.clip(rng.normal(0.045, 0.012), 0.012, 0.085))
        rms_std = float(np.clip(rng.normal(0.014, 0.005), 0.004, 0.030))
        zcr_mean = float(np.clip(rng.normal(0.038, 0.010), 0.012, 0.070))
        cent_mean = float(np.clip(rng.normal(1150.0, 220.0), 650.0, 1750.0))
        flat_mean = float(np.clip(rng.normal(0.025, 0.010), 0.005, 0.060))
        f0_mean = float(np.clip(rng.normal(155.0, 28.0), 95.0, 235.0))
        f0_std = float(np.clip(rng.normal(12.0, 4.0), 4.0, 24.0))
        f0_range = float(np.clip(f0_std * rng.uniform(2.5, 4.2), 10.0, 90.0))
        duration = float(np.clip(rng.normal(3.5, 1.0), 1.0, 8.0))
        tension = float(np.clip(0.22 + 0.005 * f0_std + rng.normal(0.0, 0.04), 0.05, 0.42))

        mfcc_mean = rng.normal(0.0, 12.0, size=13).astype(np.float32)
        mfcc_mean[0] = float(np.clip(rng.normal(-180.0, 25.0), -260.0, -110.0))
        delta_mean = rng.normal(0.0, 1.2, size=13).astype(np.float32)

        feat = np.concatenate(
            [
                np.array([rms_mean, rms_std, zcr_mean, cent_mean, flat_mean, f0_mean, f0_std, f0_range, tension, duration], dtype=np.float32),
                mfcc_mean,
                delta_mean,
            ]
        )
        blend = np.array(
            [
                np.clip(0.12 + rng.normal(0.0, 0.05), 0.0, 0.35),
                np.clip(0.22 + rng.normal(0.0, 0.06), 0.05, 0.45),
                np.clip(0.58 + rng.normal(0.0, 0.06), 0.40, 0.75),
                np.clip(0.26 + 1.8 * rms_mean + rng.normal(0.0, 0.05), 0.10, 0.48),
                np.clip(0.45 + rng.normal(0.0, 0.08), 0.20, 0.70),
                np.clip(0.48 + rng.normal(0.0, 0.08), 0.25, 0.75),
            ],
            dtype=np.float32,
        )
        X_list.append(feat)
        y_cls_list.append(0)
        y_blend_list.append(blend)

    # Class 1: Anxious / Tense
    for _ in range(n_per_class):
        rms_mean = float(np.clip(rng.normal(0.082, 0.020), 0.035, 0.155))
        rms_std = float(np.clip(rng.normal(0.036, 0.010), 0.015, 0.070))
        zcr_mean = float(np.clip(rng.normal(0.105, 0.024), 0.055, 0.190))
        cent_mean = float(np.clip(rng.normal(2450.0, 420.0), 1650.0, 3600.0))
        flat_mean = float(np.clip(rng.normal(0.085, 0.025), 0.035, 0.180))
        f0_mean = float(np.clip(rng.normal(215.0, 42.0), 135.0, 340.0))
        f0_std = float(np.clip(rng.normal(42.0, 10.0), 22.0, 75.0))
        f0_range = float(np.clip(f0_std * rng.uniform(3.0, 5.0), 65.0, 240.0))
        duration = float(np.clip(rng.normal(3.0, 1.0), 1.0, 7.5))
        tension = float(np.clip(0.68 + 0.004 * f0_std + rng.normal(0.0, 0.06), 0.50, 0.96))

        mfcc_mean = rng.normal(0.0, 15.0, size=13).astype(np.float32)
        mfcc_mean[0] = float(np.clip(rng.normal(-125.0, 25.0), -200.0, -60.0))
        delta_mean = rng.normal(0.0, 2.8, size=13).astype(np.float32)

        feat = np.concatenate(
            [
                np.array([rms_mean, rms_std, zcr_mean, cent_mean, flat_mean, f0_mean, f0_std, f0_range, tension, duration], dtype=np.float32),
                mfcc_mean,
                delta_mean,
            ]
        )
        blend = np.array(
            [
                np.clip(0.76 + rng.normal(0.0, 0.08), 0.50, 1.0),
                np.clip(0.42 + rng.normal(0.0, 0.10), 0.15, 0.72),
                np.clip(0.76 + rng.normal(0.0, 0.08), 0.55, 0.98),
                np.clip(0.44 + 2.0 * rms_mean + rng.normal(0.0, 0.07), 0.20, 0.78),
                np.clip(0.24 + rng.normal(0.0, 0.08), 0.05, 0.48),
                np.clip(0.36 + rng.normal(0.0, 0.10), 0.15, 0.65),
            ],
            dtype=np.float32,
        )
        X_list.append(feat)
        y_cls_list.append(1)
        y_blend_list.append(blend)

    # Class 2: Fatigued / Low
    for _ in range(n_per_class):
        rms_mean = float(np.clip(rng.normal(0.018, 0.006), 0.006, 0.036))
        rms_std = float(np.clip(rng.normal(0.006, 0.003), 0.002, 0.015))
        zcr_mean = float(np.clip(rng.normal(0.026, 0.008), 0.008, 0.050))
        cent_mean = float(np.clip(rng.normal(820.0, 180.0), 450.0, 1300.0))
        flat_mean = float(np.clip(rng.normal(0.020, 0.008), 0.004, 0.045))
        f0_mean = float(np.clip(rng.normal(122.0, 22.0), 80.0, 180.0))
        f0_std = float(np.clip(rng.normal(7.5, 2.5), 2.0, 15.0))
        f0_range = float(np.clip(f0_std * rng.uniform(2.0, 3.5), 6.0, 50.0))
        duration = float(np.clip(rng.normal(4.2, 1.2), 1.2, 9.0))
        tension = float(np.clip(0.16 + 0.004 * f0_std + rng.normal(0.0, 0.04), 0.03, 0.34))

        mfcc_mean = rng.normal(0.0, 11.0, size=13).astype(np.float32)
        mfcc_mean[0] = float(np.clip(rng.normal(-225.0, 25.0), -300.0, -160.0))
        delta_mean = rng.normal(0.0, 0.8, size=13).astype(np.float32)

        feat = np.concatenate(
            [
                np.array([rms_mean, rms_std, zcr_mean, cent_mean, flat_mean, f0_mean, f0_std, f0_range, tension, duration], dtype=np.float32),
                mfcc_mean,
                delta_mean,
            ]
        )
        blend = np.array(
            [
                np.clip(0.18 + rng.normal(0.0, 0.06), 0.0, 0.38),
                np.clip(0.14 + rng.normal(0.0, 0.05), 0.02, 0.30),
                np.clip(0.32 + rng.normal(0.0, 0.07), 0.15, 0.50),
                np.clip(0.16 + 1.5 * rms_mean + rng.normal(0.0, 0.04), 0.05, 0.32),
                np.clip(0.28 + rng.normal(0.0, 0.07), 0.10, 0.48),
                np.clip(0.68 + rng.normal(0.0, 0.09), 0.45, 0.90),
            ],
            dtype=np.float32,
        )
        X_list.append(feat)
        y_cls_list.append(2)
        y_blend_list.append(blend)

    # Class 3: Startled / Sharp
    for _ in range(n_per_class):
        rms_mean = float(np.clip(rng.normal(0.115, 0.025), 0.065, 0.190))
        rms_std = float(np.clip(rng.normal(0.052, 0.012), 0.025, 0.090))
        zcr_mean = float(np.clip(rng.normal(0.125, 0.025), 0.070, 0.210))
        cent_mean = float(np.clip(rng.normal(2850.0, 450.0), 1950.0, 4100.0))
        flat_mean = float(np.clip(rng.normal(0.110, 0.030), 0.045, 0.210))
        f0_mean = float(np.clip(rng.normal(265.0, 48.0), 175.0, 410.0))
        f0_std = float(np.clip(rng.normal(54.0, 12.0), 28.0, 88.0))
        f0_range = float(np.clip(f0_std * rng.uniform(3.2, 5.2), 95.0, 290.0))
        duration = float(np.clip(rng.normal(2.0, 0.8), 0.6, 5.5))
        tension = float(np.clip(0.78 + 0.003 * f0_std + rng.normal(0.0, 0.05), 0.60, 0.99))

        mfcc_mean = rng.normal(0.0, 16.0, size=13).astype(np.float32)
        mfcc_mean[0] = float(np.clip(rng.normal(-95.0, 25.0), -170.0, -35.0))
        delta_mean = rng.normal(0.0, 3.5, size=13).astype(np.float32)

        feat = np.concatenate(
            [
                np.array([rms_mean, rms_std, zcr_mean, cent_mean, flat_mean, f0_mean, f0_std, f0_range, tension, duration], dtype=np.float32),
                mfcc_mean,
                delta_mean,
            ]
        )
        blend = np.array(
            [
                np.clip(0.45 + rng.normal(0.0, 0.10), 0.20, 0.72),
                np.clip(0.86 + rng.normal(0.0, 0.07), 0.65, 1.0),
                np.clip(0.92 + rng.normal(0.0, 0.06), 0.75, 1.0),
                np.clip(0.68 + 1.8 * rms_mean + rng.normal(0.0, 0.08), 0.42, 0.96),
                np.clip(0.32 + rng.normal(0.0, 0.09), 0.10, 0.58),
                np.clip(0.42 + rng.normal(0.0, 0.09), 0.20, 0.68),
            ],
            dtype=np.float32,
        )
        X_list.append(feat)
        y_cls_list.append(3)
        y_blend_list.append(blend)

    return np.vstack(X_list), np.array(y_cls_list, dtype=int), np.vstack(y_blend_list)


def load_or_train_models(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load persisted scikit-learn models from disk or train and save on first launch."""
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if isinstance(bundle, dict) and "classifier" in bundle and "regressor" in bundle:
                return bundle
        except Exception:
            pass

    X, y_cls, y_blend = _generate_synthetic_prosodic_dataset(n_per_class=180, seed=42)

    classifier = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
    )
    classifier.fit(X, y_cls)

    regressor = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            alpha=1e-2,
            max_iter=600,
            early_stopping=True,
            random_state=42,
        ),
    )
    regressor.fit(X, y_blend)

    bundle = {
        "classifier": classifier,
        "regressor": regressor,
        "n_samples": int(len(X)),
        "feature_dim": int(X.shape[1]),
    }
    try:
        joblib.dump(bundle, model_path)
    except Exception:
        pass

    return bundle


def _acoustic_rule_prior(features: dict[str, Any]) -> np.ndarray:
    """Compute physically grounded acoustic rule probabilities over AFFECT_LABELS."""
    if features.get("is_silent", False):
        return np.array([0.35, 0.05, 0.55, 0.05], dtype=float)

    rms = float(features.get("rms_mean", 0.03))
    f0_std = float(features.get("f0_std", 15.0))
    cent = float(features.get("spectral_centroid", 1200.0))
    tension = float(features.get("vocal_tension", 0.3))

    score_startled = max(0.0, (rms - 0.075) * 14.0) + max(0.0, (f0_std - 38.0) * 0.04) + max(0.0, (cent - 2400.0) / 1400.0)
    score_anxious = max(0.0, tension - 0.35) * 2.4 + max(0.0, (f0_std - 22.0) * 0.035) + max(0.0, (cent - 1750.0) / 1500.0)
    score_fatigued = max(0.0, (0.032 - rms) * 26.0) + max(0.0, (16.0 - f0_std) * 0.05) + max(0.0, (1250.0 - cent) / 1200.0)
    score_calm = max(0.25, 1.15 - abs(tension - 0.30) * 2.2 - score_startled * 0.6 - score_fatigued * 0.4)

    raw = np.array([score_calm, score_anxious, score_fatigued, score_startled], dtype=float)
    raw = np.clip(raw, 1e-4, None)
    return raw / np.sum(raw)


def predict_affect_and_blendshapes(
    features: dict[str, Any],
    models: dict[str, Any],
) -> dict[str, Any]:
    """Predict blended affect probabilities and continuous 3D facial blendshape weights (0.0..1.0)."""
    if features.get("is_silent", False):
        probs = {
            "Calm / Contemplative": 0.35,
            "Anxious / Tense": 0.05,
            "Fatigued / Low": 0.55,
            "Startled / Sharp": 0.05,
        }
        blendshapes = {
            "brow_furrow": 0.10,
            "brow_raise": 0.12,
            "eye_openness": 0.30,
            "jaw_openness": 0.08,
            "lip_corner_pull": 0.25,
            "head_tilt": 0.65,
        }
        return {
            "dominant_affect": "Fatigued / Low",
            "dominant_confidence": 0.55,
            "probabilities": probs,
            "blendshapes": blendshapes,
        }

    x = np.asarray(features["feature_vector"], dtype=np.float32).reshape(1, -1)
    clf_probs = np.asarray(models["classifier"].predict_proba(x)[0], dtype=float)
    if clf_probs.shape[0] != len(AFFECT_LABELS):
        aligned = np.zeros(len(AFFECT_LABELS), dtype=float)
        classes = getattr(models["classifier"], "classes_", np.arange(len(clf_probs)))
        for idx_c, c_val in enumerate(classes):
            if 0 <= int(c_val) < len(AFFECT_LABELS):
                aligned[int(c_val)] = clf_probs[idx_c]
        clf_probs = aligned / max(float(np.sum(aligned)), 1e-8)

    rule_probs = _acoustic_rule_prior(features)
    blended_probs = 0.75 * clf_probs + 0.25 * rule_probs
    blended_probs = blended_probs / max(float(np.sum(blended_probs)), 1e-8)

    reg_pred = np.asarray(models["regressor"].predict(x)[0], dtype=float)
    reg_pred = np.clip(reg_pred, 0.0, 1.0)

    # Modulate blendshapes smoothly with live vocal energy & tension for responsive studio feedback
    rms_norm = float(np.clip(features.get("rms_mean", 0.04) / 0.14, 0.0, 1.0))
    tension = float(np.clip(features.get("vocal_tension", 0.35), 0.0, 1.0))

    blendshapes = {
        "brow_furrow": float(np.clip(0.75 * reg_pred[0] + 0.25 * tension, 0.0, 1.0)),
        "brow_raise": float(np.clip(0.80 * reg_pred[1] + 0.20 * blended_probs[3], 0.0, 1.0)),
        "eye_openness": float(np.clip(0.75 * reg_pred[2] + 0.25 * (0.35 + 0.65 * max(rms_norm, blended_probs[3])), 0.0, 1.0)),
        "jaw_openness": float(np.clip(0.55 * reg_pred[3] + 0.45 * rms_norm, 0.0, 1.0)),
        "lip_corner_pull": float(np.clip(0.80 * reg_pred[4] + 0.20 * blended_probs[0], 0.0, 1.0)),
        "head_tilt": float(np.clip(0.80 * reg_pred[5] + 0.20 * blended_probs[2], 0.0, 1.0)),
    }

    probs_dict = {label: float(blended_probs[i]) for i, label in enumerate(AFFECT_LABELS)}
    dominant_idx = int(np.argmax(blended_probs))
    dominant_affect = AFFECT_LABELS[dominant_idx]
    dominant_confidence = float(blended_probs[dominant_idx])

    return {
        "dominant_affect": dominant_affect,
        "dominant_confidence": dominant_confidence,
        "probabilities": probs_dict,
        "blendshapes": blendshapes,
    }


def _build_head_and_neck_mesh(
    brow_furrow: float,
    brow_raise: float,
    jaw_openness: float,
    lip_corner_pull: float,
    head_tilt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a sculpted 3D human head, jawline, chin, cheek contours, and neck base.
    Coordinate convention:
      x: left (-) to right (+)
      y: forward toward camera (-) to back of skull (+)
      z: downward neck (-) to crown (+)
    """
    # Parameterize head & neck on a cylindrical/spherical grid
    n_theta = 52  # angular around head
    n_v = 46      # vertical from neck base (-0.95) to crown (+0.85)
    theta = np.linspace(-np.pi, np.pi, n_theta)
    v = np.linspace(0.0, 1.0, n_v)  # 0 = neck bottom, 1 = crown top
    TH, VV = np.meshgrid(theta, v)

    # Vertical coordinate z: -0.92 (neck) to +0.84 (top of cranium)
    z = -0.92 + 1.76 * VV

    # Horizontal & depth radii profile along z
    # Neck region: VV in [0.0, 0.24] -> cylinder tapering slightly into jaw base
    neck_mask = VV <= 0.24
    head_t = np.clip((VV - 0.20) / 0.80, 0.0, 1.0)  # 0 at lower jaw, 1 at crown

    # Cranium width (rx) and depth (ry)
    rx_head = 0.56 * np.sin(np.pi * np.clip(head_t, 0.06, 0.99)) ** 0.58 + 0.14
    ry_head = 0.64 * np.sin(np.pi * np.clip(head_t, 0.06, 0.99)) ** 0.56 + 0.16

    # Taper lower face toward a defined chin around head_t ~ 0.18..0.38
    chin_taper = np.where(head_t < 0.42, 0.62 + 0.38 * ((head_t - 0.12) / 0.30), 1.0)
    chin_taper = np.clip(chin_taper, 0.56, 1.06)

    rx_neck = 0.29 + 0.04 * (VV / 0.24)
    ry_neck = 0.31 + 0.04 * (VV / 0.24)

    rx = np.where(neck_mask, rx_neck, rx_head * chin_taper)
    ry = np.where(neck_mask, ry_neck, ry_head)

    # Front of face corresponds to cos(TH) > 0, mapped to negative y (toward viewer)
    front_weight = np.maximum(0.0, np.cos(TH)) ** 1.35

    x = rx * np.sin(TH)
    # Center of head at y = +0.16 so front face sits around y ~ -0.45..-0.15
    y_center = np.where(neck_mask, 0.06, 0.18)
    y = y_center - ry * np.cos(TH)

    # Sculpting features on the front face (around z ~ +0.18 brow, +0.05 mid-face, -0.18 mouth, -0.34 chin)
    # 1. Cheekbones (zygomatic arch): around z in [-0.08, +0.12], |x| in [0.18, 0.46]
    cheek_z = np.exp(-((z - 0.02) / 0.14) ** 2)
    cheek_x = np.exp(-((np.abs(x) - 0.28) / 0.15) ** 2)
    y = y - 0.055 * cheek_z * cheek_x * front_weight

    # 2. Brow ridge & glabella: around z ~ +0.21
    brow_z = np.exp(-((z - (0.21 + 0.04 * brow_raise)) / 0.065) ** 2)
    brow_x = np.exp(-((np.abs(x) - (0.16 - 0.03 * brow_furrow)) / 0.14) ** 2)
    y = y - 0.05 * brow_z * brow_x * front_weight

    # 3. Chin projection: around z ~ -0.34, |x| < 0.16
    chin_z = np.exp(-((z - (-0.34)) / 0.085) ** 2)
    chin_x = np.exp(-(x / 0.13) ** 2)
    y = y - 0.065 * chin_z * chin_x * front_weight

    # 4. Jaw drop & subtle smile/tension pull on lower face (z < -0.10)
    lower_face_mask = np.clip((-0.08 - z) / 0.32, 0.0, 1.0) * front_weight
    z = z - 0.045 * jaw_openness * lower_face_mask
    # Subtle corner pull lift on outer lower cheeks
    smile_lift = np.clip((np.abs(x) - 0.06) / 0.16, 0.0, 1.0) * np.exp(-((z - (-0.17)) / 0.09) ** 2)
    z = z + 0.028 * (lip_corner_pull - 0.35) * smile_lift * front_weight

    # Apply natural head tilt in x-z plane around pivot (0, 0.05, 0.0)
    tilt_rad = np.deg2rad((head_tilt - 0.5) * 24.0)
    cos_t = np.cos(tilt_rad)
    sin_t = np.sin(tilt_rad)
    z_pivot = 0.0
    x_rot = x * cos_t - (z - z_pivot) * sin_t
    z_rot = z_pivot + x * sin_t + (z - z_pivot) * cos_t

    vx = x_rot.ravel()
    vy = y.ravel()
    vz = z_rot.ravel()

    # Build quad-split triangles on (n_v, n_theta) grid
    i_idx: list[int] = []
    j_idx: list[int] = []
    k_idx: list[int] = []
    for r in range(n_v - 1):
        row_a = r * n_theta
        row_b = (r + 1) * n_theta
        for c in range(n_theta - 1):
            p00 = row_a + c
            p01 = row_a + c + 1
            p10 = row_b + c
            p11 = row_b + c + 1
            i_idx.extend([p00, p00])
            j_idx.extend([p01, p11])
            k_idx.extend([p11, p10])

    # Warm bisque/terracotta skin tone shaded smoothly by depth & height
    norm_depth = np.clip((-vy + 0.1) / 0.7, 0.0, 1.0)
    # Interpolate between warm bronze-bisque (#D49A84) and soft terracotta-ivory (#E8B9A6)
    r_col = (212.0 + 20.0 * norm_depth).astype(int)
    g_col = (154.0 + 31.0 * norm_depth).astype(int)
    b_col = (132.0 + 34.0 * norm_depth).astype(int)
    vertex_colors = [f"rgb({r},{g},{b})" for r, g, b in zip(r_col, g_col, b_col)]

    return (
        vx,
        vy,
        vz,
        np.array(i_idx, dtype=int),
        np.array(j_idx, dtype=int),
        np.array(k_idx, dtype=int),
    ), vertex_colors, tilt_rad


def _build_nose_mesh(tilt_rad: float, jaw_openness: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a distinct protruding 3D nose with bridge, rounded tip, and nostril contours."""
    u = np.linspace(0.0, 1.0, 18)  # 0 = bridge root between eyes, 1 = nose tip
    v = np.linspace(-1.0, 1.0, 18)  # -1 = left alar/nostril, 0 = ridge/tip, +1 = right alar/nostril
    U, V = np.meshgrid(u, v)

    # Bridge descends slightly from z=+0.17 to z=+0.01 and projects toward negative y (viewer)
    z_base = 0.17 - 0.175 * U
    # Width flares gently toward the nostrils/tip (U near 0.75..1.0)
    half_width = 0.042 + 0.068 * (U ** 1.45)
    x = V * half_width

    # Ridge profile in y (more negative y = closer to viewer)
    ridge_protrusion = 0.045 + 0.115 * (U ** 1.15) * (1.0 - 0.25 * (U ** 4))
    # Round off the tip and tuck sides back toward cheek plane (y ~ -0.34)
    side_curve = (1.0 - np.abs(V) ** 1.65)
    tip_round = np.sqrt(np.maximum(0.0, 1.0 - ((U - 0.85) / 0.22) ** 2)) * np.where(U > 0.72, 1.0, 0.85)
    y = -0.33 - ridge_protrusion * side_curve * np.clip(tip_round, 0.35, 1.0)

    # Slight nostril dimple indentation at base (U > 0.80, |V| around 0.55)
    nostril_dent = np.exp(-((U - 0.88) / 0.09) ** 2) * np.exp(-((np.abs(V) - 0.52) / 0.18) ** 2)
    z_base = z_base - 0.012 * nostril_dent + 0.008 * (1.0 - np.abs(V)) * (U ** 2)
    y = y + 0.018 * nostril_dent - 0.012 * jaw_openness * (U ** 2) * 0.25

    cos_t = np.cos(tilt_rad)
    sin_t = np.sin(tilt_rad)
    x_rot = x * cos_t - z_base * sin_t
    z_rot = x * sin_t + z_base * cos_t

    n_v, n_u = U.shape
    ii, jj, kk = [], [], []
    for r in range(n_v - 1):
        ra = r * n_u
        rb = (r + 1) * n_u
        for c in range(n_u - 1):
            p00, p01 = ra + c, ra + c + 1
            p10, p11 = rb + c, rb + c + 1
            ii.extend([p00, p00])
            jj.extend([p01, p11])
            kk.extend([p11, p10])

    return (
        x_rot.ravel(),
        y.ravel(),
        z_rot.ravel(),
        np.array(ii, dtype=int),
        np.array(jj, dtype=int),
        np.array(kk, dtype=int),
    )


def _build_lips_mesh(
    jaw_openness: float,
    lip_corner_pull: float,
    tilt_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build sculpted upper and lower lips that separate with jaw_openness and curve with lip_corner_pull."""
    n_x = 24
    n_t = 10
    xs = np.linspace(-0.135, 0.135, n_x)
    # Corner factor: 0 at center of mouth, 1 at left/right corners
    corner_f = np.abs(xs) / 0.135
    corner_lift = (lip_corner_pull - 0.40) * 0.036 * (corner_f ** 1.5)
    mouth_z_center = -0.175 - 0.025 * jaw_openness + corner_lift

    # Mouth opening height scales with jaw_openness
    gap_half = 0.004 + 0.052 * jaw_openness
    lip_thickness = 0.028

    # Upper lip grid (from top of upper lip down to upper mouth opening)
    u_frac = np.linspace(0.0, 1.0, n_t)
    UX, UT = np.meshgrid(xs, u_frac)
    cupid_bow = 0.008 * np.exp(-(UX / 0.025) ** 2) * (1.0 - UT)
    UZ = mouth_z_center[None, :] + gap_half + lip_thickness * (1.0 - UT) + cupid_bow
    UY = -0.355 - 0.038 * (1.0 - np.abs(UX / 0.145) ** 1.4) * np.sin(np.pi * UT)

    # Lower lip grid (from lower mouth opening down to bottom of lower lip)
    l_frac = np.linspace(0.0, 1.0, n_t)
    LX, LT = np.meshgrid(xs, l_frac)
    LZ = mouth_z_center[None, :] - gap_half - lip_thickness * LT - 0.028 * jaw_openness * LT
    LY = -0.352 - 0.042 * (1.0 - np.abs(LX / 0.145) ** 1.4) * np.sin(np.pi * LT)

    all_x = np.concatenate([UX.ravel(), LX.ravel()])
    all_y = np.concatenate([UY.ravel(), LY.ravel()])
    all_z = np.concatenate([UZ.ravel(), LZ.ravel()])

    cos_t = np.cos(tilt_rad)
    sin_t = np.sin(tilt_rad)
    rx = all_x * cos_t - all_z * sin_t
    rz = all_x * sin_t + all_z * cos_t

    ii, jj, kk = [], [], []
    # Upper lip triangles
    for r in range(n_t - 1):
        ra = r * n_x
        rb = (r + 1) * n_x
        for c in range(n_x - 1):
            p00, p01 = ra + c, ra + c + 1
            p10, p11 = rb + c, rb + c + 1
            ii.extend([p00, p00])
            jj.extend([p01, p11])
            kk.extend([p11, p10])

    # Lower lip triangles (offset by n_x * n_t)
    offset = n_x * n_t
    for r in range(n_t - 1):
        ra = offset + r * n_x
        rb = offset + (r + 1) * n_x
        for c in range(n_x - 1):
            p00, p01 = ra + c, ra + c + 1
            p10, p11 = rb + c, rb + c + 1
            ii.extend([p00, p00])
            jj.extend([p01, p11])
            kk.extend([p11, p10])

    # Warm terracotta-rose lip shading
    lip_colors = ["rgb(176,94,86)"] * len(rx)
    return rx, all_y, rz, np.array(ii, dtype=int), np.array(jj, dtype=int), np.array(kk, dtype=int), lip_colors


def build_face_3d_figure(blendshapes: dict[str, float]) -> go.Figure:
    """Build sculpted 3D Plotly facial mesh avatar with eyes, irises, pupils, eyebrows, nose, and lips."""
    brow_furrow = float(np.clip(blendshapes.get("brow_furrow", 0.2), 0.0, 1.0))
    brow_raise = float(np.clip(blendshapes.get("brow_raise", 0.3), 0.0, 1.0))
    eye_openness = float(np.clip(blendshapes.get("eye_openness", 0.6), 0.0, 1.0))
    jaw_openness = float(np.clip(blendshapes.get("jaw_openness", 0.25), 0.0, 1.0))
    lip_corner_pull = float(np.clip(blendshapes.get("lip_corner_pull", 0.45), 0.0, 1.0))
    head_tilt = float(np.clip(blendshapes.get("head_tilt", 0.5), 0.0, 1.0))

    (hx, hy, hz, hi, hj, hk), head_colors, tilt_rad = _build_head_and_neck_mesh(
        brow_furrow=brow_furrow,
        brow_raise=brow_raise,
        jaw_openness=jaw_openness,
        lip_corner_pull=lip_corner_pull,
        head_tilt=head_tilt,
    )

    nx, ny, nz, ni, nj, nk = _build_nose_mesh(tilt_rad=tilt_rad, jaw_openness=jaw_openness)
    lx, ly, lz, li, lj, lk, lip_colors = _build_lips_mesh(
        jaw_openness=jaw_openness,
        lip_corner_pull=lip_corner_pull,
        tilt_rad=tilt_rad,
    )

    # Combine head, nose, and lips into a unified sculpted skin/lip mesh
    comb_x = np.concatenate([hx, nx, lx])
    comb_y = np.concatenate([hy, ny, ly])
    comb_z = np.concatenate([hz, nz, lz])

    n_h = len(hx)
    n_n = len(nx)
    comb_i = np.concatenate([hi, ni + n_h, li + n_h + n_n])
    comb_j = np.concatenate([hj, nj + n_h, lj + n_h + n_n])
    comb_k = np.concatenate([hk, nk + n_h, lk + n_h + n_n])

    nose_colors = ["rgb(218,164,145)"] * n_n
    comb_colors = head_colors + nose_colors + lip_colors

    lighting = dict(
        ambient=0.65,
        diffuse=0.80,
        specular=0.25,
        roughness=0.65,
        fresnel=0.12,
    )

    face_mesh = go.Mesh3d(
        x=comb_x,
        y=comb_y,
        z=comb_z,
        i=comb_i,
        j=comb_j,
        k=comb_k,
        facecolor=comb_colors,
        lighting=lighting,
        lightposition=dict(x=-1.2, y=-2.4, z=1.6),
        flatshading=False,
        name="Sculpted Face",
        hoverinfo="skip",
    )

    # Eyes: left (x < 0) and right (x > 0) positioned cleanly beside the nose bridge
    cos_t = np.cos(tilt_rad)
    sin_t = np.sin(tilt_rad)

    def _rot_pt(px: float, py: float, pz: float) -> tuple[float, float, float]:
        return (px * cos_t - pz * sin_t, py, px * sin_t + pz * cos_t)

    eye_centers_raw = [(-0.155, -0.355, 0.095), (0.155, -0.355, 0.095)]
    eye_centers = [_rot_pt(*pt) for pt in eye_centers_raw]

    # Sclera / eyeball spheres
    sclera_x, sclera_y, sclera_z = [], [], []
    phi = np.linspace(0, 2 * np.pi, 18)
    psi = np.linspace(-np.pi / 2, np.pi / 2, 12)
    PHI, PSI = np.meshgrid(phi, psi)
    vert_scale = 0.45 + 0.65 * eye_openness
    for ecx, ecy, ecz in eye_centers:
        sx = ecx + 0.058 * np.cos(PSI) * np.sin(PHI)
        sy = ecy + 0.042 * np.cos(PSI) * np.cos(PHI)
        sz = ecz + 0.052 * vert_scale * np.sin(PSI)
        sclera_x.extend(sx.ravel().tolist())
        sclera_y.extend(sy.ravel().tolist())
        sclera_z.extend(sz.ravel().tolist())

    sclera_trace = go.Scatter3d(
        x=sclera_x,
        y=sclera_y,
        z=sclera_z,
        mode="markers",
        marker=dict(size=3.2, color="#FBF5F1", opacity=0.96),
        name="Eyes",
        hoverinfo="skip",
    )

    # Irises (warm antique bronze/hazel) & Pupils (deep espresso) looking forward (-y)
    iris_x, iris_y, iris_z = [], [], []
    pupil_x, pupil_y, pupil_z = [], [], []
    for ecx, ecy, ecz in eye_centers:
        ix, iy, iz = _rot_pt(ecx, ecy - 0.038, ecz)
        iris_x.append(ix)
        iris_y.append(iy)
        iris_z.append(iz)

        px, py, pz = _rot_pt(ecx, ecy - 0.042, ecz)
        pupil_x.append(px)
        pupil_y.append(py)
        pupil_z.append(pz)

    iris_size = 7.0 + 4.0 * eye_openness
    pupil_size = 4.2 + 2.2 * (1.0 - eye_openness * 0.4)

    iris_trace = go.Scatter3d(
        x=iris_x,
        y=iris_y,
        z=iris_z,
        mode="markers",
        marker=dict(size=iris_size, color="#7D6B5D"),
        name="Irises",
        hoverinfo="skip",
    )
    pupil_trace = go.Scatter3d(
        x=pupil_x,
        y=pupil_y,
        z=pupil_z,
        mode="markers",
        marker=dict(size=pupil_size, color="#2E2220"),
        name="Pupils",
        hoverinfo="skip",
    )

    # Upper & lower eyelid contours that track eye_openness
    lid_x, lid_y, lid_z = [], [], []
    t_lid = np.linspace(-1.0, 1.0, 15)
    lid_arch = 1.0 - t_lid ** 2
    for ecx, ecy, ecz in eye_centers:
        lx_curve = ecx + 0.064 * t_lid
        ly_curve = np.full_like(t_lid, ecy - 0.034) - 0.012 * lid_arch
        upper_z = ecz + (0.008 + 0.042 * eye_openness) * lid_arch
        lower_z = ecz - (0.006 + 0.024 * eye_openness) * lid_arch

        for cx_val, cy_val, uz_val, lz_val in zip(lx_curve, ly_curve, upper_z, lower_z):
            rux, ruy, ruz = _rot_pt(float(cx_val), float(cy_val), float(uz_val))
            rlx, rly, rlz = _rot_pt(float(cx_val), float(cy_val), float(lz_val))
            lid_x.extend([rux, None, rlx, None])
            lid_y.extend([ruy, None, rly, None])
            lid_z.extend([ruz, None, rlz, None])

    eyelid_trace = go.Scatter3d(
        x=lid_x,
        y=lid_y,
        z=lid_z,
        mode="lines",
        line=dict(color="#6E473E", width=4.5),
        name="Eyelids",
        hoverinfo="skip",
    )

    # Expressive Eyebrows (left & right): raise with brow_raise, angle inward/furrow with brow_furrow
    brow_x, brow_y, brow_z = [], [], []
    s_brow = np.linspace(0.0, 1.0, 13)  # 0 = inner (near nose), 1 = outer (temple)
    base_z = 0.195 + 0.055 * brow_raise
    furrow_drop_inner = -0.032 * brow_furrow
    outer_lift = 0.014 * brow_raise - 0.012 * brow_furrow

    for side in (-1.0, 1.0):
        inner_x = side * (0.065 - 0.015 * brow_furrow)
        outer_x = side * (0.245 - 0.010 * brow_furrow)
        bx_vals = inner_x + (outer_x - inner_x) * s_brow
        by_vals = np.full_like(s_brow, -0.355) + 0.022 * (s_brow ** 1.4)
        bz_vals = (
            base_z
            + furrow_drop_inner * ((1.0 - s_brow) ** 1.5)
            + 0.018 * np.sin(np.pi * s_brow)
            + outer_lift * s_brow
        )
        for bx_v, by_v, bz_v in zip(bx_vals, by_vals, bz_vals):
            rbx, rby, rbz = _rot_pt(float(bx_v), float(by_v), float(bz_v))
            brow_x.append(rbx)
            brow_y.append(rby)
            brow_z.append(rbz)
        brow_x.append(None)
        brow_y.append(None)
        brow_z.append(None)

    eyebrow_trace = go.Scatter3d(
        x=brow_x,
        y=brow_y,
        z=brow_z,
        mode="lines",
        line=dict(color="#4A322C", width=8.0),
        name="Eyebrows",
        hoverinfo="skip",
    )

    fig = go.Figure(
        data=[face_mesh, sclera_trace, iris_trace, pupil_trace, eyelid_trace, eyebrow_trace]
    )

    axis_hidden = dict(
        visible=False,
        showbackground=False,
        showgrid=False,
        zeroline=False,
        showticklabels=False,
    )

    fig.update_layout(
        paper_bgcolor="#FDF8F6",
        plot_bgcolor="#FDF8F6",
        font=dict(family="DM Sans, sans-serif", color="#2E2220"),
        margin=dict(l=4, r=4, t=8, b=8),
        height=410,
        showlegend=False,
        scene=dict(
            aspectmode="data",
            xaxis=axis_hidden,
            yaxis=axis_hidden,
            zaxis=axis_hidden,
            bgcolor="#FDF8F6",
            camera=dict(
                eye=dict(x=0.35, y=-1.85, z=0.35),
                center=dict(x=0.0, y=-0.12, z=-0.04),
                up=dict(x=0.0, y=0.0, z=1.0),
            ),
        ),
    )
    return fig


def build_waveform_pitch_figure(features: dict[str, Any]) -> go.Figure:
    """Build synchronized Waveform + Pitch (F0) contour Plotly figure styled in terracotta."""
    t_wave = np.asarray(features.get("waveform_t", [0.0, 1.0]), dtype=float)
    y_wave = np.asarray(features.get("waveform_y", [0.0, 0.0]), dtype=float)
    t_f0 = np.asarray(features.get("f0_t", [0.0, 1.0]), dtype=float)
    f0_hz = np.asarray(features.get("f0_hz", [np.nan, np.nan]), dtype=float)

    # Normalize amplitude cleanly to [-1, 1] for visual readability while keeping true F0 on secondary y-axis
    peak = float(np.max(np.abs(y_wave))) if y_wave.size else 0.0
    y_norm = y_wave / peak if peak > 1e-6 else y_wave

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=t_wave,
            y=y_norm,
            mode="lines",
            name="Waveform (Norm.)",
            line=dict(color="#A85D54", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(168, 93, 84, 0.14)",
            hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=t_f0,
            y=f0_hz,
            mode="lines+markers",
            name="Pitch F0 (Hz)",
            yaxis="y2",
            line=dict(color="#7D6B5D", width=2.2),
            marker=dict(size=3.5, color="#8A9A86"),
            connectgaps=False,
            hovertemplate="Time: %{x:.2f}s<br>F0: %{y:.1f} Hz<extra></extra>",
        )
    )

    fig.update_layout(
        paper_bgcolor="#FDF8F6",
        plot_bgcolor="#FDF8F6",
        font=dict(family="DM Sans, sans-serif", color="#2E2220", size=12),
        margin=dict(l=44, r=48, t=28, b=36),
        height=255,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#2E2220"),
            bgcolor="rgba(253, 248, 246, 0.8)",
        ),
        xaxis=dict(
            title=dict(text="Time (s)", font=dict(size=11, color="#2E2220")),
            gridcolor="#EADAD4",
            zerolinecolor="#D8C3BC",
            tickfont=dict(color="#2E2220", size=10),
        ),
        yaxis=dict(
            title=dict(text="Amp.", font=dict(size=11, color="#A85D54")),
            range=[-1.15, 1.15],
            gridcolor="#EADAD4",
            zerolinecolor="#D8C3BC",
            tickfont=dict(color="#2E2220", size=10),
        ),
        yaxis2=dict(
            title=dict(text="F0 (Hz)", font=dict(size=11, color="#7D6B5D")),
            overlaying="y",
            side="right",
            range=[60, 420],
            showgrid=False,
            tickfont=dict(color="#7D6B5D", size=10),
        ),
    )
    return fig


def build_affect_probabilities_figure(probabilities: dict[str, float]) -> go.Figure:
    """Build horizontal probability chart for affect states in warm rosewood, bronze, and sage."""
    labels = list(reversed(AFFECT_LABELS))
    values = [float(probabilities.get(lbl, 0.0)) * 100.0 for lbl in labels]
    palette = ["#8A9A86", "#7D6B5D", "#C48379", "#A85D54"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=palette,
                line=dict(color="#2E2220", width=0.6),
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color="#2E2220"),
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        paper_bgcolor="#FDF8F6",
        plot_bgcolor="#FDF8F6",
        font=dict(family="DM Sans, sans-serif", color="#2E2220", size=12),
        margin=dict(l=8, r=46, t=12, b=28),
        height=230,
        xaxis=dict(
            title=dict(text="Probability (%)", font=dict(size=11, color="#2E2220")),
            range=[0, 112],
            gridcolor="#EADAD4",
            zerolinecolor="#D8C3BC",
            tickfont=dict(color="#2E2220", size=10),
        ),
        yaxis=dict(
            gridcolor="#EADAD4",
            tickfont=dict(color="#2E2220", size=11),
        ),
    )
    return fig
