"""Streamlit UI for the Tennis Serve Biomechanics Analyzer."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from biomechanics import (
    ServePhases,
    ServeTimeSeries,
    build_phases_from_indices,
    compute_serve_time_series,
    detect_serve_phases,
    summarize_metrics,
)
from feedback_engine import build_vlm_prompt, evaluate_serve
from pose_detector import LM, ServePoseDetector, draw_pose_overlay
from signal_processing import clean_and_smooth_poses
from video_io import evaluate_video_quality, export_video_h264, load_video_frames


st.set_page_config(
    page_title="Analizador Biomecánico de Saque de Tenis",
    page_icon="🎾",
    layout="wide",
)

CAMERA_LABELS = {
    "lateral_dominant": "Lateral (lado brazo ejecutor)",
    "rear": "Trasero (detrás de línea de fondo)",
    "oblique": "Oblicuo trasero (35°–45°)",
}

STATUS_BADGE = {
    "optimal": ("🟢 Óptimo", "#16a34a"),
    "improvable": ("🟡 Mejorable", "#ca8a04"),
    "priority": ("🔴 Prioritario", "#dc2626"),
    "unavailable": ("⚪ Sin datos", "#64748b"),
}


def build_kinetic_chain_chart(ts: ServeTimeSeries, phases: ServePhases) -> go.Figure:
    """Create synchronized Plotly figure showing knee flexion, elbow extension, and wrist reach."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Ángulos articulares (grados internos: 180° = estirado)",
            "Altura relativa de muñeca y empuje de cadera (normalizado a estatura)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.min_knee_deg,
            name="Rodilla (mín.)",
            line=dict(color="#2563eb", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.elbow_2d_deg,
            name="Codo ejecutor (2D)",
            line=dict(color="#ea580c", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.shoulder_tilt_deg,
            name="Inclinación hombros",
            line=dict(color="#16a34a", width=2, dash="dot"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.wrist_height_norm,
            name="Altura muñeca (× estatura)",
            line=dict(color="#9333ea", width=2.5),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.hip_elevation_norm * 5.0,
            name="Elevación cadera (×5 para escala)",
            line=dict(color="#0891b2", width=2, dash="dash"),
        ),
        row=2,
        col=1,
    )

    phase_markers = [
        (phases.trophy_idx, "Trofeo", "#2563eb"),
        (phases.racket_drop_idx, "Racket Drop", "#ca8a04"),
        (phases.impact_idx, "Impacto", "#dc2626"),
    ]
    for idx, label, color in phase_markers:
        t = float(ts.time_s[idx])
        fig.add_vline(
            x=t,
            line_width=2,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="top",
        )

    fig.update_yaxes(title_text="Grados (°)", row=1, col=1)
    fig.update_yaxes(title_text="Unidades relativas", row=2, col=1)
    fig.update_xaxes(title_text="Tiempo (s)", row=2, col=1)
    fig.update_layout(
        height=540,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


def render_annotated_video(
    frames_rgb: List[np.ndarray],
    landmarks_px: np.ndarray,
    visibility: np.ndarray,
    ts: ServeTimeSeries,
    phases: ServePhases,
    fps: float,
    handedness: str,
    progress_cb=None,
) -> Path:
    """Render annotated frames with skeleton, wrist trail, and live HUD into an H.264 MP4."""
    dom_wrist_idx = LM["right_wrist"] if handedness == "right" else LM["left_wrist"]
    annotated: List[np.ndarray] = []
    trail: List[Tuple[int, int]] = []
    max_trail = max(12, int(round(fps * 0.25)))
    total = len(frames_rgb)

    for i, frame in enumerate(frames_rgb):
        if visibility[i, dom_wrist_idx] >= 0.45 and not np.isnan(
            landmarks_px[i, dom_wrist_idx]
        ).any():
            pt = (
                int(round(landmarks_px[i, dom_wrist_idx, 0])),
                int(round(landmarks_px[i, dom_wrist_idx, 1])),
            )
            trail.append(pt)
            if len(trail) > max_trail:
                trail.pop(0)

        phase_label: Optional[str] = None
        if abs(i - phases.trophy_idx) <= 2:
            phase_label = "TROFEO"
        elif abs(i - phases.racket_drop_idx) <= 2:
            phase_label = "RACKET DROP"
        elif abs(i - phases.impact_idx) <= 2:
            phase_label = "IMPACTO"

        hud: Dict[str, Optional[float]] = {
            "knee_angle": None
            if np.isnan(ts.min_knee_deg[i])
            else float(ts.min_knee_deg[i]),
            "elbow_angle": None
            if np.isnan(ts.elbow_2d_deg[i])
            else float(ts.elbow_2d_deg[i]),
            "shoulder_tilt": None
            if np.isnan(ts.shoulder_tilt_deg[i])
            else float(ts.shoulder_tilt_deg[i]),
            "arm_trunk_angle": None
            if np.isnan(ts.arm_trunk_2d_deg[i])
            else float(ts.arm_trunk_2d_deg[i]),
        }

        out_frame = draw_pose_overlay(
            frame_rgb=frame,
            landmarks_px=landmarks_px[i],
            visibility=visibility[i],
            metrics_hud=hud,
            wrist_trail=trail,
            phase_label=phase_label,
            dominant_side=handedness,
        )
        annotated.append(out_frame)
        if progress_cb and (i % 10 == 0 or i == total - 1):
            progress_cb((i + 1) / float(max(total, 1)))

    tmp_dir = Path(tempfile.gettempdir()) / "tennis_serve_analyzer"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / "annotated_serve.mp4"
    return export_video_h264(annotated, out_path, fps=fps)


def main() -> None:
    st.title("🎾 Analizador Biomecánico de Saque de Tenis")
    st.caption(
        "Análisis local con MediaPipe Pose Landmarker (heavy), suavizado Savitzky-Golay "
        "y diagnóstico adaptado al ángulo de grabación."
    )

    with st.sidebar:
        st.header("Configuración del análisis")
        handedness_ui = st.radio(
            "Mano dominante",
            options=["Diestro", "Zurdo"],
            horizontal=True,
        )
        handedness = "right" if handedness_ui == "Diestro" else "left"

        camera_angle = st.selectbox(
            "Ángulo de cámara",
            options=list(CAMERA_LABELS.keys()),
            format_func=lambda k: CAMERA_LABELS[k],
            help=(
                "Las métricas fiables cambian según el ángulo. "
                "Lateral lado dominante mide mejor rodillas/salto; Trasero mide mejor codo y tronco."
            ),
        )

        model_variant = st.selectbox(
            "Precisión del modelo MediaPipe",
            options=["heavy", "full"],
            index=0,
            help="'heavy' ofrece máxima precisión para análisis deportivo offline (~30 MB en primer uso).",
        )

        max_dim_label = st.selectbox(
            "Resolución máxima de procesamiento",
            options=["1080p (recomendado)", "720p (más rápido)", "Original"],
            index=0,
        )
        max_dim = 1080 if "1080" in max_dim_label else (720 if "720" in max_dim_label else None)

        rotation_deg = st.selectbox(
            "Corrección manual de rotación",
            options=[0, 90, 180, 270],
            format_func=lambda d: "Automática (0°)" if d == 0 else f"Rotar {d}°",
        )

        st.divider()
        st.markdown(
            "**Consejos rápidos de grabación:**\n"
            "- 60–120 fps, luz exterior\n"
            "- Trípode o móvil fijo\n"
            "- Clip corto (2–5 s) de 1 saque"
        )

    uploaded = st.file_uploader(
        "Sube tu vídeo de saque (.mp4, .mov, .avi, .mkv)",
        type=["mp4", "mov", "avi", "mkv"],
    )

    if uploaded is None:
        st.info(
            "Sube un vídeo corto de tu saque para iniciar el análisis. "
            "Todo se procesa en local en tu ordenador."
        )
        return

    file_sig = (
        uploaded.name,
        uploaded.size,
        handedness,
        model_variant,
        max_dim,
        rotation_deg,
    )

    if st.session_state.get("analysis_sig") != file_sig:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded.name).suffix
        ) as tmp_in:
            tmp_in.write(uploaded.getbuffer())
            tmp_video_path = Path(tmp_in.name)

        progress = st.progress(0.0, text="Cargando vídeo...")
        try:
            frames_rgb, metadata = load_video_frames(
                tmp_video_path,
                rotation_deg=rotation_deg,
                max_dim=max_dim,
                progress_cb=lambda p: progress.progress(p * 0.25, text="Cargando fotogramas..."),
            )
            quality = evaluate_video_quality(frames_rgb, metadata)

            progress.progress(
                0.28,
                text=f"Ejecutando MediaPipe Pose ({model_variant}) sobre {metadata.frame_count} fotogramas...",
            )
            detector = ServePoseDetector(model_variant=model_variant)
            pose_frames = detector.process_frames(
                frames_rgb,
                fps=metadata.fps,
                progress_cb=lambda p: progress.progress(
                    0.28 + p * 0.62,
                    text=f"Detectando postura... {int(p * 100)}%",
                ),
            )

            progress.progress(0.92, text="Suavizando señal y calculando biomecánica...")
            landmarks_px, landmarks_world, visibility = clean_and_smooth_poses(
                pose_frames, fps=metadata.fps
            )
            ts = compute_serve_time_series(
                landmarks_px, landmarks_world, fps=metadata.fps, handedness=handedness
            )
            auto_phases = detect_serve_phases(ts, fps=metadata.fps)
            progress.progress(1.0, text="Análisis completado.")
        finally:
            progress.empty()
            tmp_video_path.unlink(missing_ok=True)

        st.session_state["analysis_sig"] = file_sig
        st.session_state["frames_rgb"] = frames_rgb
        st.session_state["metadata"] = metadata
        st.session_state["quality"] = quality
        st.session_state["landmarks_px"] = landmarks_px
        st.session_state["visibility"] = visibility
        st.session_state["ts"] = ts
        st.session_state["auto_phases"] = auto_phases
        st.session_state["rendered_video_key"] = None
        st.session_state["rendered_video_bytes"] = None

    frames_rgb = st.session_state["frames_rgb"]
    metadata = st.session_state["metadata"]
    quality = st.session_state["quality"]
    landmarks_px = st.session_state["landmarks_px"]
    visibility = st.session_state["visibility"]
    ts = st.session_state["ts"]
    auto_phases: ServePhases = st.session_state["auto_phases"]

    # 1. Recording Quality Panel
    st.subheader("1. Calidad y fiabilidad de la grabación")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("FPS", f"{metadata.fps:.0f}", quality.fps_status.upper())
    q2.metric("Resolución", f"{metadata.width}×{metadata.height}", quality.resolution_status.upper())
    q3.metric(
        "Estabilidad cámara",
        f"{quality.camera_stability_score * 100:.0f}%",
        quality.camera_stability_status.upper(),
    )
    q4.metric("Duración", f"{metadata.duration_s:.2f} s", f"{metadata.frame_count} frames")

    for warn in quality.warnings:
        st.warning(warn)

    # 2. Keyframe confirmation & fine-tuning
    st.subheader("2. Fases clave detectadas (ajuste fino opcional)")
    st.caption(
        "MediaPipe no detecta la pelota ni la raqueta: puedes afinar ±frames con los controles "
        "si el contacto exacto cayó 1–3 fotogramas antes o después."
    )

    max_f = metadata.frame_count - 1
    c_t, c_d, c_i = st.columns(3)
    with c_t:
        trophy_idx = st.slider(
            "Fotograma de Trofeo",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.trophy_idx, max_f),
            key=f"trophy_{file_sig}",
        )
    with c_d:
        racket_drop_idx = st.slider(
            "Fotograma de Racket Drop",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.racket_drop_idx, max_f),
            key=f"drop_{file_sig}",
        )
    with c_i:
        impact_idx = st.slider(
            "Fotograma de Impacto",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.impact_idx, max_f),
            key=f"impact_{file_sig}",
        )

    phases = build_phases_from_indices(trophy_idx, racket_drop_idx, impact_idx, metadata.fps)
    summary = summarize_metrics(ts, phases, visibility, handedness=handedness)
    report = evaluate_serve(summary, camera_angle=camera_angle)

    # Show 3 annotated keyframe previews
    p_cols = st.columns(3)
    keyframe_specs = [
        (phases.trophy_idx, "TROFEO", f"Trofeo (frame {phases.trophy_idx}, {ts.time_s[phases.trophy_idx]:.2f}s)"),
        (
            phases.racket_drop_idx,
            "RACKET DROP",
            f"Racket Drop (frame {phases.racket_drop_idx}, {ts.time_s[phases.racket_drop_idx]:.2f}s)",
        ),
        (phases.impact_idx, "IMPACTO", f"Impacto (frame {phases.impact_idx}, {ts.time_s[phases.impact_idx]:.2f}s)"),
    ]
    for col, (f_idx, badge, caption) in zip(p_cols, keyframe_specs):
        hud = {
            "knee_angle": None if np.isnan(ts.min_knee_deg[f_idx]) else float(ts.min_knee_deg[f_idx]),
            "elbow_angle": None if np.isnan(ts.elbow_2d_deg[f_idx]) else float(ts.elbow_2d_deg[f_idx]),
            "shoulder_tilt": None
            if np.isnan(ts.shoulder_tilt_deg[f_idx])
            else float(ts.shoulder_tilt_deg[f_idx]),
        }
        img = draw_pose_overlay(
            frames_rgb[f_idx],
            landmarks_px[f_idx],
            visibility[f_idx],
            hud,
            phase_label=badge,
            dominant_side=handedness,
        )
        col.image(img, caption=caption, use_container_width=True)

    # 3. Diagnostic Scorecard & Drills
    st.subheader(f"3. Diagnóstico biomecánico — {CAMERA_LABELS[camera_angle]}")
    for note in report.general_notes:
        st.info(note)

    cols = st.columns(len(report.metrics))
    for col, item in zip(cols, report.metrics):
        badge_text, _ = STATUS_BADGE[item.status]
        col.metric(item.label, item.value_str, f"{badge_text} | Obj: {item.target_str}")
        col.caption(f"Fiabilidad en esta vista: **{item.view_reliability.upper()}**")
        col.write(item.explanation)

    st.markdown(
        f"**Tiempos de cadena cinética:** Trofeo → Racket Drop: `{phases.trophy_to_drop_ms:.0f} ms` · "
        f"Racket Drop → Impacto: `{phases.drop_to_impact_ms:.0f} ms`"
    )

    if report.drills:
        st.subheader("4. Ejercicios correctivos recomendados")
        for idx, drill in enumerate(report.drills, start=1):
            with st.expander(f"{idx}. {drill.title} — ({drill.target_issue})", expanded=True):
                st.write(drill.how_to)
                st.caption(f"**Dosis sugerida:** {drill.dosage}")

    # 4. Kinetic Chain Chart
    st.subheader("5. Gráfica temporal de la cadena cinética")
    fig = build_kinetic_chain_chart(ts, phases)
    st.plotly_chart(fig, use_container_width=True)

    # 5. Annotated Video Export
    st.subheader("6. Vídeo anotado (H.264)")
    render_key = (file_sig, trophy_idx, racket_drop_idx, impact_idx)
    if st.button("Generar / actualizar vídeo anotado", type="primary"):
        pbar = st.progress(0.0, text="Renderizando vídeo anotado...")
        out_path = render_annotated_video(
            frames_rgb=frames_rgb,
            landmarks_px=landmarks_px,
            visibility=visibility,
            ts=ts,
            phases=phases,
            fps=metadata.fps,
            handedness=handedness,
            progress_cb=lambda p: pbar.progress(p, text=f"Renderizando... {int(p * 100)}%"),
        )
        pbar.empty()
        st.session_state["rendered_video_key"] = render_key
        st.session_state["rendered_video_bytes"] = out_path.read_bytes()

    if st.session_state.get("rendered_video_bytes"):
        if st.session_state.get("rendered_video_key") != render_key:
            st.warning("Has modificado los fotogramas clave; pulsa el botón para regenerar el vídeo.")
        st.video(st.session_state["rendered_video_bytes"])
        st.download_button(
            "Descargar vídeo anotado (.mp4)",
            data=st.session_state["rendered_video_bytes"],
            file_name=f"analyzed_{Path(uploaded.name).stem}.mp4",
            mime="video/mp4",
        )

    # 6. Export JSON & Phase-2 VLM prompt
    with st.expander("Exportar datos de sesión (JSON) y prompt para revisión visual IA (Fase 2)"):
        export_payload = {
            "video": uploaded.name,
            "handedness": handedness,
            "camera_angle": camera_angle,
            "metadata": asdict(metadata),
            "phases": asdict(phases),
            "summary_metrics": asdict(summary),
        }
        export_json = json.dumps(export_payload, indent=2, ensure_ascii=False)
        st.download_button(
            "Descargar informe JSON",
            data=export_json.encode("utf-8"),
            file_name=f"serve_report_{Path(uploaded.name).stem}.json",
            mime="application/json",
        )
        st.markdown("**Prompt listo para Gemini (adjuntando las 3 capturas clave):**")
        st.code(build_vlm_prompt(summary, camera_angle), language="markdown")


if __name__ == "__main__":
    main()
