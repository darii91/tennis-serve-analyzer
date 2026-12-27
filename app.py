"""Mobile-friendly Streamlit UI for the Tennis Serve Biomechanics Analyzer."""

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
from video_io import (
    VideoMetadata,
    estimate_camera_stability_from_thumbnails,
    evaluate_video_quality,
    export_annotated_video_streaming,
    iter_video_frames,
    make_stability_thumbnail,
    probe_video_info,
    read_frame_at,
)


st.set_page_config(
    page_title="Analizador de Saque de Tenis",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="collapsed",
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
        vertical_spacing=0.12,
        subplot_titles=(
            "Ángulos articulares (180° = extremidad estirada)",
            "Altura relativa de muñeca y empuje de cadera",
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
            name="Codo ejecutor",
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
            name="Elevación cadera (×5)",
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
    fig.update_yaxes(title_text="Unidades rel.", row=2, col=1)
    fig.update_xaxes(title_text="Tiempo (s)", row=2, col=1)
    fig.update_layout(
        height=500,
        margin=dict(l=16, r=16, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


def render_annotated_video(
    video_path: Path,
    landmarks_px: np.ndarray,
    visibility: np.ndarray,
    ts: ServeTimeSeries,
    phases: ServePhases,
    metadata: VideoMetadata,
    handedness: str,
    rotation_deg: int,
    max_dim: Optional[int],
    progress_cb=None,
) -> Path:
    """Stream frames from disk and render skeleton, wrist trail, and live HUD into H.264 MP4."""
    dom_wrist_idx = LM["right_wrist"] if handedness == "right" else LM["left_wrist"]
    trail: List[Tuple[int, int]] = []
    max_trail = max(12, int(round(metadata.fps * 0.25)))

    def _render_one(i: int, frame: np.ndarray) -> np.ndarray:
        if i < len(visibility) and visibility[i, dom_wrist_idx] >= 0.45 and not np.isnan(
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
            if i >= len(ts.min_knee_deg) or np.isnan(ts.min_knee_deg[i])
            else float(ts.min_knee_deg[i]),
            "elbow_angle": None
            if i >= len(ts.elbow_2d_deg) or np.isnan(ts.elbow_2d_deg[i])
            else float(ts.elbow_2d_deg[i]),
            "shoulder_tilt": None
            if i >= len(ts.shoulder_tilt_deg) or np.isnan(ts.shoulder_tilt_deg[i])
            else float(ts.shoulder_tilt_deg[i]),
            "arm_trunk_angle": None
            if i >= len(ts.arm_trunk_2d_deg) or np.isnan(ts.arm_trunk_2d_deg[i])
            else float(ts.arm_trunk_2d_deg[i]),
        }

        return draw_pose_overlay(
            frame_rgb=frame,
            landmarks_px=landmarks_px[i],
            visibility=visibility[i],
            metrics_hud=hud,
            wrist_trail=trail,
            phase_label=phase_label,
            dominant_side=handedness,
        )

    tmp_dir = Path(tempfile.gettempdir()) / "tennis_serve_analyzer"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / f"annotated_{video_path.stem}.mp4"
    return export_annotated_video_streaming(
        video_path=video_path,
        output_path=out_path,
        fps=metadata.fps,
        total_frames=metadata.frame_count,
        rotation_deg=rotation_deg,
        max_dim=max_dim,
        render_frame_fn=_render_one,
        progress_cb=progress_cb,
    )


def main() -> None:
    st.title("🎾 Analizador de Saque de Tenis")
    st.caption(
        "MediaPipe Pose Landmarker + suavizado Savitzky-Golay + diagnóstico por ángulo de cámara."
    )

    # Essential controls right on the main screen for easy smartphone access
    cfg_c1, cfg_c2 = st.columns(2)
    with cfg_c1:
        handedness_ui = st.radio(
            "Mano dominante",
            options=["Diestro", "Zurdo"],
            horizontal=True,
        )
        handedness = "right" if handedness_ui == "Diestro" else "left"
    with cfg_c2:
        camera_angle = st.selectbox(
            "Ángulo de cámara",
            options=list(CAMERA_LABELS.keys()),
            format_func=lambda k: CAMERA_LABELS[k],
            help=(
                "Lateral lado dominante mide mejor rodillas/salto; "
                "Trasero mide mejor codo y alineación brazo-tronco."
            ),
        )

    with st.expander("⚙️ Opciones avanzadas (modelo, resolución y rotación)", expanded=False):
        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            model_variant = st.selectbox(
                "Modelo MediaPipe",
                options=["full", "heavy"],
                index=0,
                help="'full' es rápido y ideal para móvil/nube; 'heavy' da máxima precisión offline.",
            )
        with adv2:
            max_dim_label = st.selectbox(
                "Resolución de análisis",
                options=["720p (rápido / móvil)", "1080p (alta)", "Original"],
                index=0,
            )
            max_dim = (
                720 if "720" in max_dim_label else (1080 if "1080" in max_dim_label else None)
            )
        with adv3:
            rotation_deg = st.selectbox(
                "Rotación manual",
                options=[0, 90, 180, 270],
                format_func=lambda d: "Automática (0°)" if d == 0 else f"Rotar {d}°",
            )

    uploaded = st.file_uploader(
        "Sube o graba tu vídeo de saque (.mp4, .mov, .avi, .mkv)",
        type=["mp4", "mov", "avi", "mkv"],
    )

    if uploaded is None:
        st.info(
            "Graba un clip corto (2–5 s) de un saque a 60–120 fps con el móvil fijo "
            "y súbelo desde tu galería para empezar."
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
        # Remove previous temp file if present
        old_path = st.session_state.get("video_path")
        if old_path and Path(old_path).exists():
            Path(old_path).unlink(missing_ok=True)

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded.name).suffix
        ) as tmp_in:
            tmp_in.write(uploaded.getbuffer())
            tmp_video_path = Path(tmp_in.name)

        progress = st.progress(0.0, text="Inspeccionando vídeo...")
        try:
            fps, reported_frames, orig_w, orig_h = probe_video_info(tmp_video_path)
            max_frames = 900
            est_total = (
                min(reported_frames, max_frames) if reported_frames > 0 else 240
            )
            sample_step = max(1, est_total // 25)
            stability_thumbs: List[np.ndarray] = []

            def _collect_thumb(idx: int, frame: np.ndarray) -> None:
                if idx % sample_step == 0 and len(stability_thumbs) < 28:
                    stability_thumbs.append(make_stability_thumbnail(frame))

            progress.progress(
                0.08,
                text=f"Analizando postura con MediaPipe ({model_variant})...",
            )
            detector = ServePoseDetector(model_variant=model_variant)
            frame_stream = iter_video_frames(
                tmp_video_path,
                rotation_deg=rotation_deg,
                max_dim=max_dim,
                max_frames=max_frames,
            )
            pose_frames, proc_w, proc_h = detector.process_frame_stream(
                frame_stream,
                fps=fps,
                estimated_total=est_total,
                on_frame=_collect_thumb,
                progress_cb=lambda p: progress.progress(
                    0.08 + p * 0.80,
                    text=f"Detectando postura... {int(p * 100)}%",
                ),
            )

            if not pose_frames:
                raise ValueError("El vídeo no contiene fotogramas legibles.")

            frame_count = len(pose_frames)
            metadata = VideoMetadata(
                width=proc_w,
                height=proc_h,
                fps=fps,
                frame_count=frame_count,
                duration_s=frame_count / fps,
                original_width=orig_w or proc_w,
                original_height=orig_h or proc_h,
            )

            progress.progress(0.90, text="Suavizando señal y calculando biomecánica...")
            stability_score = estimate_camera_stability_from_thumbnails(stability_thumbs)
            quality = evaluate_video_quality(metadata, stability_score)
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

        st.session_state["analysis_sig"] = file_sig
        st.session_state["video_path"] = str(tmp_video_path)
        st.session_state["metadata"] = metadata
        st.session_state["quality"] = quality
        st.session_state["landmarks_px"] = landmarks_px
        st.session_state["visibility"] = visibility
        st.session_state["ts"] = ts
        st.session_state["auto_phases"] = auto_phases
        st.session_state["frame_cache"] = {}
        st.session_state["rendered_video_key"] = None
        st.session_state["rendered_video_bytes"] = None

    video_path = Path(st.session_state["video_path"])
    metadata: VideoMetadata = st.session_state["metadata"]
    quality = st.session_state["quality"]
    landmarks_px = st.session_state["landmarks_px"]
    visibility = st.session_state["visibility"]
    ts = st.session_state["ts"]
    auto_phases: ServePhases = st.session_state["auto_phases"]
    frame_cache: Dict[int, np.ndarray] = st.session_state["frame_cache"]

    def _get_cached_frame(idx: int) -> Optional[np.ndarray]:
        if idx not in frame_cache:
            if len(frame_cache) > 18:
                frame_cache.clear()
            frame = read_frame_at(
                video_path, idx, rotation_deg=rotation_deg, max_dim=max_dim
            )
            if frame is not None:
                frame_cache[idx] = frame
        return frame_cache.get(idx)

    # 1. Recording Quality Panel
    st.subheader("1. Calidad de la grabación")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("FPS", f"{metadata.fps:.0f}", quality.fps_status.upper())
    q2.metric("Resolución", f"{metadata.width}×{metadata.height}", quality.resolution_status.upper())
    q3.metric(
        "Estabilidad",
        f"{quality.camera_stability_score * 100:.0f}%",
        quality.camera_stability_status.upper(),
    )
    q4.metric("Duración", f"{metadata.duration_s:.2f} s", f"{metadata.frame_count} frames")

    for warn in quality.warnings:
        st.warning(warn)

    # 2. Keyframe confirmation & fine-tuning
    st.subheader("2. Fases clave (ajuste fino opcional)")
    st.caption(
        "Si el impacto exacto cayó 1–3 fotogramas antes o después, ajusta el deslizador."
    )

    max_f = metadata.frame_count - 1
    c_t, c_d, c_i = st.columns(3)
    with c_t:
        trophy_idx = st.slider(
            "Trofeo",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.trophy_idx, max_f),
            key=f"trophy_{file_sig}",
        )
    with c_d:
        racket_drop_idx = st.slider(
            "Racket Drop",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.racket_drop_idx, max_f),
            key=f"drop_{file_sig}",
        )
    with c_i:
        impact_idx = st.slider(
            "Impacto",
            min_value=0,
            max_value=max_f,
            value=min(auto_phases.impact_idx, max_f),
            key=f"impact_{file_sig}",
        )

    phases = build_phases_from_indices(trophy_idx, racket_drop_idx, impact_idx, metadata.fps)
    summary = summarize_metrics(ts, phases, visibility, handedness=handedness)
    report = evaluate_serve(summary, camera_angle=camera_angle)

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
        raw_img = _get_cached_frame(f_idx)
        if raw_img is None:
            continue
        hud = {
            "knee_angle": None if np.isnan(ts.min_knee_deg[f_idx]) else float(ts.min_knee_deg[f_idx]),
            "elbow_angle": None if np.isnan(ts.elbow_2d_deg[f_idx]) else float(ts.elbow_2d_deg[f_idx]),
            "shoulder_tilt": None
            if np.isnan(ts.shoulder_tilt_deg[f_idx])
            else float(ts.shoulder_tilt_deg[f_idx]),
        }
        img = draw_pose_overlay(
            raw_img,
            landmarks_px[f_idx],
            visibility[f_idx],
            hud,
            phase_label=badge,
            dominant_side=handedness,
        )
        col.image(img, caption=caption, use_container_width=True)

    # 3. Diagnostic Scorecard & Drills
    st.subheader(f"3. Diagnóstico — {CAMERA_LABELS[camera_angle]}")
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
    st.subheader("5. Gráfica de cadena cinética")
    fig = build_kinetic_chain_chart(ts, phases)
    st.plotly_chart(fig, use_container_width=True)

    # 5. Annotated Video Export
    st.subheader("6. Vídeo anotado (H.264)")
    render_key = (file_sig, trophy_idx, racket_drop_idx, impact_idx)
    if st.button("Generar / actualizar vídeo anotado", type="primary"):
        pbar = st.progress(0.0, text="Renderizando vídeo anotado...")
        out_path = render_annotated_video(
            video_path=video_path,
            landmarks_px=landmarks_px,
            visibility=visibility,
            ts=ts,
            phases=phases,
            metadata=metadata,
            handedness=handedness,
            rotation_deg=rotation_deg,
            max_dim=max_dim,
            progress_cb=lambda p: pbar.progress(p, text=f"Renderizando... {int(p * 100)}%"),
        )
        pbar.empty()
        st.session_state["rendered_video_key"] = render_key
        st.session_state["rendered_video_bytes"] = out_path.read_bytes()
        out_path.unlink(missing_ok=True)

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
    with st.expander("Exportar informe JSON y prompt IA (Fase 2)"):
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
