"""Camera-angle-aware biomechanical evaluation, corrective drills, and Phase-2 VLM prompt builder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from biomechanics import ServeSummaryMetrics


@dataclass
class MetricFeedback:
    key: str
    label: str
    value_str: str
    target_str: str
    status: str  # "optimal" | "improvable" | "priority" | "unavailable"
    view_reliability: str  # "alta" | "media" | "baja"
    explanation: str


@dataclass
class CorrectiveDrill:
    title: str
    target_issue: str
    how_to: str
    dosage: str


@dataclass
class DiagnosticReport:
    camera_angle: str
    metrics: List[MetricFeedback]
    drills: List[CorrectiveDrill]
    general_notes: List[str]


# Reliability of each metric per camera angle
VIEW_RELIABILITY: Dict[str, Dict[str, str]] = {
    "lateral_dominant": {
        "knee_flexion": "alta",
        "shoulder_tilt": "alta",
        "elbow_impact": "media",
        "arm_trunk_impact": "baja",
        "leg_drive": "alta",
    },
    "rear": {
        "knee_flexion": "baja",
        "shoulder_tilt": "media",
        "elbow_impact": "alta",
        "arm_trunk_impact": "alta",
        "leg_drive": "media",
    },
    "oblique": {
        "knee_flexion": "media",
        "shoulder_tilt": "media",
        "elbow_impact": "media",
        "arm_trunk_impact": "media",
        "leg_drive": "alta",
    },
}


DRILL_LIBRARY: Dict[str, CorrectiveDrill] = {
    "knee_flexion": CorrectiveDrill(
        title="Saque con pausa en posición de Trofeo (Trophy Pause)",
        target_issue="Flexión de rodillas insuficiente",
        how_to=(
            "Lanza la bola y congela 1 segundo la postura de trofeo cargando el peso sobre "
            "las piernas (rodillas entre 105° y 125°) antes de empujar explosivamente hacia arriba."
        ),
        dosage="3 series de 8 repeticiones (primero sin golpear, luego con golpeo suave).",
    ),
    "shoulder_tilt": CorrectiveDrill(
        title="Brazo de lanzamiento alto + inclinación de hombros",
        target_issue="Poca inclinación de la línea de hombros",
        how_to=(
            "Mantén el brazo del lanzamiento totalmente estirado apuntando a la bola un instante "
            "más mientras dejas caer el hombro ejecutor por debajo del delantero (efecto trampolín)."
        ),
        dosage="3 series de 10 saques al 60% de potencia enfocándote solo en la foto de trofeo.",
    ),
    "elbow_impact": CorrectiveDrill(
        title="Impacto alto desde posición de trofeo (Half-Serve)",
        target_issue="Extensión incompleta del brazo al impacto",
        how_to=(
            "Empieza directamente con la raqueta arriba en posición de trofeo, lanza la bola "
            "ligeramente más alta y busca alcanzarla en el punto más alto sin encoger el codo."
        ),
        dosage="3 series de 10 saques intentando escuchar un sonido limpio y alto en el cordaje.",
    ),
    "arm_trunk_impact": CorrectiveDrill(
        title="Lanzamiento ligeramente hacia tu lado dominante + alineación lateral",
        target_issue="Alineación brazo-tronco cerrada en el impacto",
        how_to=(
            "Evita lanzar la bola demasiado por detrás de tu cabeza; permite una ligera inclinación "
            "lateral del tronco para que el brazo y el torso formen una línea continua hacia arriba."
        ),
        dosage="2 series de 12 lanzamientos controlados + 10 saques suaves grabados desde atrás.",
    ),
    "leg_drive": CorrectiveDrill(
        title="Aterrizaje dentro de la pista (Jump & Land Inside)",
        target_issue="Bajo empuje vertical de piernas",
        how_to=(
            "Coloca un cono o una cinta 30 cm por delante de la línea de fondo. Tras cargar piernas "
            "en el trofeo, empuja hacia arriba y delante aterrizando claramente sobre la pierna delantera."
        ),
        dosage="3 series de 8 saques buscando equilibrio en el aterrizaje.",
    ),
}


def evaluate_serve(
    summary: ServeSummaryMetrics,
    camera_angle: str = "lateral_dominant",
) -> DiagnosticReport:
    """Evaluate metrics with camera-angle-aware confidence and generate 2-3 targeted drills."""
    rel = VIEW_RELIABILITY.get(camera_angle, VIEW_RELIABILITY["lateral_dominant"])
    items: List[MetricFeedback] = []
    drill_priority: List[str] = []
    notes: List[str] = []

    if summary.impact_wrist_visibility < 0.55:
        notes.append(
            f"La visibilidad de la muñeca en el impacto es baja ({summary.impact_wrist_visibility * 100:.0f}%): "
            "puede haber desenfoque por movimiento (motion blur). Verifica el fotograma con el slider."
        )
    if summary.trophy_knee_visibility < 0.55:
        notes.append(
            f"La visibilidad de las rodillas en el trofeo es moderada/baja ({summary.trophy_knee_visibility * 100:.0f}%)."
        )

    # 1. Knee flexion at Trophy
    knee = summary.trophy_min_knee_deg
    if knee is None:
        items.append(
            MetricFeedback(
                "knee_flexion",
                "Flexión de rodillas (Trofeo)",
                "N/D",
                "105° – 130°",
                "unavailable",
                rel["knee_flexion"],
                "No se pudieron detectar con confianza las piernas en el fotograma de trofeo.",
            )
        )
    else:
        if 95 <= knee <= 132:
            st = "optimal"
            exp = "Buena carga de piernas para generar empuje vertical hacia la bola."
        elif 132 < knee <= 145:
            st = "improvable"
            exp = "Flexión algo justa: bajar un poco más el centro de gravedad te dará más altura y potencia."
            if rel["knee_flexion"] != "baja":
                drill_priority.append("knee_flexion")
        elif knee > 145:
            st = "priority"
            exp = "Piernas casi rígidas en el trofeo; estás generando casi toda la velocidad solo con el brazo."
            if rel["knee_flexion"] != "baja":
                drill_priority.append("knee_flexion")
        else:
            st = "improvable"
            exp = "Flexión muy profunda (<95°): vigila que no te haga perder ritmo o estabilidad."

        if rel["knee_flexion"] == "baja":
            exp += " (Precaución: desde vista trasera el ángulo de rodilla sufre escorzo; confírmalo en vista lateral.)"
        items.append(
            MetricFeedback(
                "knee_flexion",
                "Flexión de rodillas (Trofeo)",
                f"{knee:.0f}°",
                "105° – 130°",
                st,
                rel["knee_flexion"],
                exp,
            )
        )

    # 2. Shoulder tilt at Trophy
    tilt = summary.trophy_shoulder_tilt_deg
    if tilt is None:
        items.append(
            MetricFeedback(
                "shoulder_tilt",
                "Inclinación de hombros (Trofeo)",
                "N/D",
                "≥ 20°",
                "unavailable",
                rel["shoulder_tilt"],
                "No se pudieron medir los hombros en la posición de trofeo.",
            )
        )
    else:
        if tilt >= 20:
            st = "optimal"
            exp = "Buena inclinación hombro-sobre-hombro: favorece golpear hacia arriba."
        elif tilt >= 12:
            st = "improvable"
            exp = "Inclinación moderada; mantener el brazo del lanzamiento arriba un instante más ayudará."
            if rel["shoulder_tilt"] != "baja":
                drill_priority.append("shoulder_tilt")
        else:
            st = "priority"
            exp = "Hombros demasiado planos en el trofeo, lo que suele limitar la altura y el margen sobre la red."
            if rel["shoulder_tilt"] != "baja":
                drill_priority.append("shoulder_tilt")
        items.append(
            MetricFeedback(
                "shoulder_tilt",
                "Inclinación de hombros (Trofeo)",
                f"{tilt:+.0f}°",
                "≥ +20°",
                st,
                rel["shoulder_tilt"],
                exp,
            )
        )

    # 3. Dominant elbow extension at Impact (use 3D in oblique/lateral if available, 2D in rear)
    elbow_val = (
        summary.impact_elbow_2d_deg
        if camera_angle == "rear"
        else (summary.impact_elbow_3d_deg or summary.impact_elbow_2d_deg)
    )
    if elbow_val is None:
        items.append(
            MetricFeedback(
                "elbow_impact",
                "Extensión del codo (Impacto)",
                "N/D",
                "155° – 178°",
                "unavailable",
                rel["elbow_impact"],
                "Brazo ejecutor no visible con suficiente confianza en el impacto.",
            )
        )
    else:
        if 155 <= elbow_val <= 180:
            st = "optimal"
            exp = "Buena extensión del brazo en el contacto, aprovechando bien la palanca."
        elif 140 <= elbow_val < 155:
            st = "improvable"
            exp = "El brazo llega algo flexionado al contacto; revisa si el lanzamiento se queda un poco bajo."
            drill_priority.append("elbow_impact")
        else:
            st = "priority"
            exp = "Codo claramente encogido en el impacto (posible lanzamiento bajo o contacto tardío)."
            drill_priority.append("elbow_impact")
        if camera_angle != "rear":
            exp += " (Estimado con pose 3D; para máxima exactitud de codo, graba también desde vista trasera.)"
        items.append(
            MetricFeedback(
                "elbow_impact",
                "Extensión del codo (Impacto)",
                f"{elbow_val:.0f}°",
                "155° – 178°",
                st,
                rel["elbow_impact"],
                exp,
            )
        )

    # 4. Arm-trunk alignment at Impact
    at_val = (
        summary.impact_arm_trunk_2d_deg
        if camera_angle == "rear"
        else summary.impact_arm_trunk_3d_deg
    )
    if at_val is None:
        items.append(
            MetricFeedback(
                "arm_trunk_impact",
                "Alineación brazo-tronco (Impacto)",
                "N/D",
                "160° – 180°",
                "unavailable",
                rel["arm_trunk_impact"],
                "No disponible con confianza suficiente.",
            )
        )
    else:
        if at_val >= 158:
            st = "optimal"
            exp = "Buena línea entre tronco y brazo al golpear, protegiendo el hombro."
        elif at_val >= 142:
            st = "improvable"
            exp = "Línea brazo-tronco ligeramente cerrada; busca mayor extensión lateral al golpear."
            if rel["arm_trunk_impact"] != "baja":
                drill_priority.append("arm_trunk_impact")
        else:
            st = "priority"
            exp = "Ángulo hombro-tronco cerrado en el contacto, suele reducir potencia y sobrecargar el hombro."
            if rel["arm_trunk_impact"] != "baja":
                drill_priority.append("arm_trunk_impact")
        if rel["arm_trunk_impact"] == "baja":
            exp += " (Esta métrica es mucho más fiable desde vista trasera.)"
        items.append(
            MetricFeedback(
                "arm_trunk_impact",
                "Alineación brazo-tronco (Impacto)",
                f"{at_val:.0f}°",
                "160° – 180°",
                st,
                rel["arm_trunk_impact"],
                exp,
            )
        )

    # 5. Vertical leg drive (normalized to standing player height)
    jump = summary.leg_drive_jump_norm
    if jump is None:
        items.append(
            MetricFeedback(
                "leg_drive",
                "Empuje vertical (Leg Drive)",
                "N/D",
                "≥ 8% estatura",
                "unavailable",
                rel["leg_drive"],
                "No se pudo estimar la elevación de cadera.",
            )
        )
    else:
        jump_pct = jump * 100.0
        if jump_pct >= 8.0:
            st = "optimal"
            exp = "Buen empuje vertical de piernas desde el trofeo hacia el impacto."
        elif jump_pct >= 4.0:
            st = "improvable"
            exp = "Empuje vertical moderado: explota más con las piernas hacia arriba y delante."
            drill_priority.append("leg_drive")
        else:
            st = "priority"
            exp = "Muy poca elevación vertical; apenas transfieres energía desde el suelo al golpe."
            drill_priority.append("leg_drive")
        items.append(
            MetricFeedback(
                "leg_drive",
                "Empuje vertical (Leg Drive)",
                f"{jump_pct:.1f}% estatura",
                "≥ 8% estatura",
                st,
                rel["leg_drive"],
                exp,
            )
        )

    # Pick up to 3 unique corrective drills prioritized by severity
    priority_order = {"priority": 0, "improvable": 1, "optimal": 2, "unavailable": 3}
    status_by_key = {m.key: m.status for m in items}
    unique_keys = sorted(
        dict.fromkeys(drill_priority),
        key=lambda k: priority_order.get(status_by_key.get(k, "optimal"), 3),
    )
    drills = [DRILL_LIBRARY[k] for k in unique_keys[:3] if k in DRILL_LIBRARY]

    if not drills:
        notes.append(
            "Todas las métricas principales fiables para esta vista están en rango óptimo. "
            "Como siguiente paso, prueba grabar desde el ángulo complementario para auditar el resto de la mecánica."
        )

    return DiagnosticReport(
        camera_angle=camera_angle,
        metrics=items,
        drills=drills,
        general_notes=notes,
    )


def build_vlm_prompt(summary: ServeSummaryMetrics, camera_angle: str) -> str:
    """Build a structured Phase-2 prompt to send alongside the 3 keyframe images to a VLM."""
    payload = {
        "camera_angle": camera_angle,
        "metrics": asdict(summary),
    }
    return (
        "Eres un entrenador profesional de biomecánica de tenis. Adjunto 3 fotogramas clave de un saque "
        "(1: Posición de Trofeo, 2: Racket Drop, 3: Impacto) junto con sus métricas calculadas por pose:\n\n"
        f"```json\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n```\n\n"
        "Evalúa lo que la pose corporal no puede ver directamente: empuñadura (continental vs eastern), "
        "caída real de la cabeza de la raqueta, posición de la pelota respecto al cuerpo en el impacto, "
        "y propón 2 correcciones prioritarias en orden de impacto."
    )
