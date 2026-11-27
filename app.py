from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from audio_engine import (
    AFFECT_LABELS,
    build_affect_probabilities_figure,
    build_face_3d_figure,
    build_waveform_pitch_figure,
    extract_acoustic_features,
    load_or_train_models,
    predict_affect_and_blendshapes,
)


st.set_page_config(
    page_title="EchoFace — Acoustic-to-Facial Affect & Blendshape Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600&family=DM+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

.stApp {
    background-color: #F6ECE8;
    color: #2E2220;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

.studio-header {
    background-color: #FDF8F6;
    border: 1px solid #D8C3BC;
    border-radius: 10px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 4px 16px rgba(46, 34, 32, 0.05);
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
}

.studio-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: #2E2220;
    margin: 0;
    line-height: 1.05;
}

.studio-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.98rem;
    font-weight: 500;
    color: #7D6B5D;
    margin: 0.25rem 0 0 0;
}

.studio-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    color: #A85D54;
    background-color: #F6ECE8;
    border: 1px solid #D8C3BC;
    border-radius: 999px;
    padding: 0.3rem 0.75rem;
}

.panel-card {
    background-color: #FDF8F6;
    border: 1px solid #D8C3BC;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 14px rgba(46, 34, 32, 0.04);
}

.panel-heading {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #2E2220;
    margin: 0 0 0.65rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #EADAD4;
}

.meter-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.5rem;
}

.meter-box {
    background-color: #F6ECE8;
    border: 1px solid #D8C3BC;
    border-radius: 8px;
    padding: 0.6rem 0.75rem;
}

.meter-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #7D6B5D;
    margin-bottom: 0.15rem;
}

.meter-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.12rem;
    font-weight: 600;
    color: #2E2220;
}

.affect-pill {
    display: inline-block;
    background-color: #A85D54;
    color: #FDF8F6;
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 700;
    padding: 0.35rem 0.95rem;
    border-radius: 8px;
    margin-bottom: 0.35rem;
}

.affect-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    color: #7D6B5D;
    margin-bottom: 0.65rem;
}

.blend-row {
    margin-bottom: 0.6rem;
}

.blend-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    margin-bottom: 0.2rem;
}

.blend-name {
    color: #2E2220;
    font-weight: 500;
}

.blend-num {
    font-family: 'IBM Plex Mono', monospace;
    color: #7D6B5D;
    font-size: 0.8rem;
}

.blend-track {
    width: 100%;
    height: 7px;
    background-color: #EADAD4;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid #D8C3BC;
}

.blend-fill {
    height: 100%;
    background-color: #A85D54;
    border-radius: 999px;
}

.blend-fill-sage {
    height: 100%;
    background-color: #8A9A86;
    border-radius: 999px;
}

.idle-note {
    background-color: #F6ECE8;
    border-left: 3px solid #8A9A86;
    padding: 0.55rem 0.85rem;
    border-radius: 4px;
    font-size: 0.86rem;
    color: #2E2220;
    margin-top: 0.4rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_trained_models() -> dict:
    """Load or train the ML affect & blendshape models once per server process."""
    return load_or_train_models()


def _render_blend_bar(label: str, value: float, use_sage: bool = False) -> str:
    pct = float(np.clip(value, 0.0, 1.0)) * 100.0
    fill_cls = "blend-fill-sage" if use_sage else "blend-fill"
    return (
        f'<div class="blend-row">'
        f'<div class="blend-top"><span class="blend-name">{label}</span>'
        f'<span class="blend-num">{value:.2f}</span></div>'
        f'<div class="blend-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>'
        f'</div>'
    )


def main() -> None:
    models = get_trained_models()

    st.markdown(
        """
        <div class="studio-header">
            <div>
                <h1 class="studio-title">EchoFace</h1>
                <p class="studio-subtitle">Acoustic-to-Facial Affect &amp; Blendshape Reconstruction Engine</p>
            </div>
            <div class="studio-badge">LIBROSA PROSODY &bull; SKLEARN REGRESSOR &bull; 3D MESH</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Input Bar
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    in_col1, in_col2, in_col3 = st.columns([1.25, 1.25, 1.0], gap="medium")

    with in_col1:
        recorded_audio = st.audio_input("Record Your Voice")

    with in_col2:
        uploaded_audio = st.file_uploader(
            "Or Upload Vocal Clip (WAV, MP3, OGG)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
        )

    audio_bytes: bytes | None = None
    audio_name: str | None = None

    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_name = getattr(recorded_audio, "name", "recorded_voice.wav")
    elif uploaded_audio is not None:
        audio_bytes = uploaded_audio.getvalue()
        audio_name = uploaded_audio.name

    with in_col3:
        st.markdown('<div class="meter-label">Signal Playback</div>', unsafe_allow_html=True)
        if audio_bytes:
            st.audio(audio_bytes)
        else:
            st.markdown(
                '<div class="idle-note">Idle baseline active. Record with your microphone or upload a clip to drive live vocal reconstruction.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)

    # Extract features & run inference (clean idle baseline when no clip is provided)
    has_input = bool(audio_bytes)
    if has_input:
        features = extract_acoustic_features(audio_bytes=audio_bytes, filename=audio_name)
    else:
        features = {
            "is_silent": True,
            "duration": 0.0,
            "sr": 22050,
            "waveform_t": np.linspace(0.0, 2.0, 200),
            "waveform_y": np.zeros(200, dtype=np.float32),
            "f0_t": np.linspace(0.0, 2.0, 40),
            "f0_hz": np.full(40, np.nan),
            "rms_mean": 0.0,
            "rms_std": 0.0,
            "zcr_mean": 0.0,
            "spectral_centroid": 0.0,
            "spectral_flatness": 0.0,
            "f0_mean": 0.0,
            "f0_std": 0.0,
            "f0_range": 0.0,
            "vocal_tension": 0.0,
            "mfcc_mean": np.zeros(13, dtype=np.float32),
            "mfcc_std": np.zeros(13, dtype=np.float32),
            "delta_mfcc_mean": np.zeros(13, dtype=np.float32),
            "feature_vector": np.zeros(36, dtype=np.float32),
        }

    prediction = predict_affect_and_blendshapes(features=features, models=models)
    blendshapes = prediction["blendshapes"]

    if has_input and features.get("is_silent", False):
        st.warning(
            "Low vocal energy or unvoiced clip detected. Try speaking slightly closer to the microphone for stronger pitch and formant tracking."
        )

    # 3-Column Studio Layout
    col1, col2, col3 = st.columns([1.05, 1.2, 1.05], gap="medium")

    # Column 1: Acoustic Telemetry
    with col1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<h2 class="panel-heading">Acoustic Telemetry</h2>', unsafe_allow_html=True)
        wave_fig = build_waveform_pitch_figure(features)
        st.plotly_chart(wave_fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown(
            f"""
            <div class="meter-grid">
                <div class="meter-box">
                    <div class="meter-label">Pitch Variance (F0 &sigma;)</div>
                    <div class="meter-value">{features['f0_std']:.1f} Hz</div>
                </div>
                <div class="meter-box">
                    <div class="meter-label">Vocal Energy (RMS)</div>
                    <div class="meter-value">{features['rms_mean']:.4f}</div>
                </div>
                <div class="meter-box">
                    <div class="meter-label">Spectral Centroid</div>
                    <div class="meter-value">{features['spectral_centroid']:.0f} Hz</div>
                </div>
                <div class="meter-box">
                    <div class="meter-label">Vocal Tension Index</div>
                    <div class="meter-value">{features['vocal_tension']:.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Column 2: 3D Expressive Avatar
    with col2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<h2 class="panel-heading">3D Expressive Avatar</h2>', unsafe_allow_html=True)
        face_fig = build_face_3d_figure(blendshapes)
        st.plotly_chart(
            face_fig,
            use_container_width=True,
            config={"displayModeBar": True, "scrollZoom": False},
        )

        brow_tension_display = max(blendshapes["brow_furrow"], 0.65 * blendshapes["brow_raise"])
        bars_html = (
            _render_blend_bar("Brow Tension", brow_tension_display, use_sage=False)
            + _render_blend_bar("Eye Openness", blendshapes["eye_openness"], use_sage=True)
            + _render_blend_bar("Jaw Openness", blendshapes["jaw_openness"], use_sage=False)
            + _render_blend_bar("Lip Curvature", blendshapes["lip_corner_pull"], use_sage=True)
        )
        st.markdown(bars_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Column 3: Affect & ML Breakdown
    with col3:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<h2 class="panel-heading">Affect &amp; ML Breakdown</h2>', unsafe_allow_html=True)

        status_tag = "Idle Baseline" if not has_input else f"Confidence: {prediction['dominant_confidence'] * 100:.1f}%"
        st.markdown(
            f"""
            <div class="affect-pill">{prediction['dominant_affect']}</div>
            <div class="affect-meta">{status_tag} &bull; Duration: {features['duration']:.2f}s</div>
            """,
            unsafe_allow_html=True,
        )

        probs_fig = build_affect_probabilities_figure(prediction["probabilities"])
        st.plotly_chart(probs_fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown(
            """
            <div class="idle-note">
                <strong>Blended Inference:</strong> 75% RandomForest prosodic classifier + 25% acoustic-rule prior; continuous blendshapes predicted via MLPRegressor.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("ML Architecture & Acoustic Feature Vector"):
            st.markdown(
                f"""
                - **Pipeline:** `StandardScaler` + `RandomForestClassifier` (180 trees) for discrete affect classes; `StandardScaler` + `MLPRegressor` `(96, 48)` for 6 continuous blendshape weights (`brow_furrow`, `brow_raise`, `eye_openness`, `jaw_openness`, `lip_corner_pull`, `head_tilt`).
                - **Feature Vector ({len(features['feature_vector'])} dims):** 10 prosodic/spectral scalars + 13 mean MFCCs + 13 mean &Delta;-MFCCs (`librosa.yin`, RMS, ZCR, spectral centroid, spectral flatness).
                - **Mean F0:** `{features['f0_mean']:.1f} Hz` &nbsp;|&nbsp; **F0 Range:** `{features['f0_range']:.1f} Hz` &nbsp;|&nbsp; **ZCR:** `{features['zcr_mean']:.4f}`
                """
            )
            mfcc_table = {
                f"MFCC_{i + 1:02d}": [
                    round(float(features["mfcc_mean"][i]), 2),
                    round(float(features["delta_mfcc_mean"][i]), 3),
                ]
                for i in range(13)
            }
            st.dataframe(
                {"Mean MFCC": [v[0] for v in mfcc_table.values()], "Mean Delta": [v[1] for v in mfcc_table.values()]},
                use_container_width=True,
                height=240,
            )


if __name__ == "__main__":
    main()
