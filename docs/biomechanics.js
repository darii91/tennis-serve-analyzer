/**
 * Biomechanical calculations, temporal smoothing, anchored phase detection,
 * and camera-angle-aware diagnostics (browser ES module port).
 */

export const LM = {
  nose: 0,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
  left_knee: 25,
  right_knee: 26,
  left_ankle: 27,
  right_ankle: 28,
  left_heel: 29,
  right_heel: 30,
  left_foot_index: 31,
  right_foot_index: 32,
};

export const SKELETON_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [27, 31],
  [24, 26], [26, 28], [28, 30], [28, 32],
];

export const CAMERA_LABELS = {
  lateral_dominant: "Lateral (lado brazo ejecutor)",
  rear: "Trasero (detrás de línea de fondo)",
  oblique: "Oblicuo trasero (35°–45°)",
};

const VIEW_RELIABILITY = {
  lateral_dominant: {
    knee_flexion: "alta",
    shoulder_tilt: "alta",
    elbow_impact: "media",
    arm_trunk_impact: "baja",
    leg_drive: "alta",
  },
  rear: {
    knee_flexion: "baja",
    shoulder_tilt: "media",
    elbow_impact: "alta",
    arm_trunk_impact: "alta",
    leg_drive: "media",
  },
  oblique: {
    knee_flexion: "media",
    shoulder_tilt: "media",
    elbow_impact: "media",
    arm_trunk_impact: "media",
    leg_drive: "alta",
  },
};

const DRILL_LIBRARY = {
  knee_flexion: {
    title: "Saque con pausa en posición de Trofeo (Trophy Pause)",
    targetIssue: "Flexión de rodillas insuficiente",
    howTo:
      "Lanza la bola y congela 1 segundo la postura de trofeo cargando peso sobre las piernas (rodillas entre 105° y 125°) antes de empujar explosivamente hacia arriba.",
    dosage: "3 series de 8 repeticiones (primero sin golpear, luego con golpeo suave).",
  },
  shoulder_tilt: {
    title: "Brazo de lanzamiento alto + inclinación de hombros",
    targetIssue: "Poca inclinación de la línea de hombros",
    howTo:
      "Mantén el brazo del lanzamiento totalmente estirado apuntando a la bola un instante más mientras dejas caer el hombro ejecutor por debajo del delantero.",
    dosage: "3 series de 10 saques al 60% de potencia enfocándote solo en el trofeo.",
  },
  elbow_impact: {
    title: "Impacto alto desde posición de trofeo (Half-Serve)",
    targetIssue: "Extensión incompleta del brazo al impacto",
    howTo:
      "Empieza directamente con la raqueta arriba en posición de trofeo, lanza la bola ligeramente más alta y busca alcanzarla en el punto más alto sin encoger el codo.",
    dosage: "3 series de 10 saques buscando un impacto limpio y alto.",
  },
  arm_trunk_impact: {
    title: "Lanzamiento hacia tu lado dominante + alineación lateral",
    targetIssue: "Alineación brazo-tronco cerrada en el impacto",
    howTo:
      "Evita lanzar la bola demasiado detrás de tu cabeza; permite una ligera inclinación lateral del tronco para que brazo y torso formen una línea continua hacia arriba.",
    dosage: "2 series de 12 lanzamientos controlados + 10 saques grabados desde atrás.",
  },
  leg_drive: {
    title: "Aterrizaje dentro de la pista (Jump & Land Inside)",
    targetIssue: "Bajo empuje vertical de piernas",
    howTo:
      "Coloca un cono o marca 30 cm delante de la línea de fondo. Tras cargar piernas en el trofeo, empuja hacia arriba y delante aterrizando sobre la pierna delantera.",
    dosage: "3 series de 8 saques priorizando equilibrio en el aterrizaje.",
  },
};

function interpolate1D(arr, maxGap) {
  const n = arr.length;
  const out = arr.slice();
  const validIdx = [];
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(out[i])) validIdx.push(i);
  }
  if (validIdx.length < 2) return out;

  for (let k = 0; k < validIdx.length - 1; k++) {
    const a = validIdx[k];
    const b = validIdx[k + 1];
    const gap = b - a - 1;
    if (gap > 0 && gap <= maxGap) {
      const va = out[a];
      const vb = out[b];
      for (let i = a + 1; i < b; i++) {
        const t = (i - a) / (b - a);
        out[i] = va + t * (vb - va);
      }
    }
  }
  return out;
}

/**
 * Symmetric Gaussian-weighted moving average (handles NaNs cleanly, adapts to sample FPS).
 */
function smooth1D(arr, radius) {
  const n = arr.length;
  const out = new Float64Array(n);
  const sigma = Math.max(0.8, radius * 0.55);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(arr[i])) {
      out[i] = NaN;
      continue;
    }
    let num = 0;
    let den = 0;
    for (let d = -radius; d <= radius; d++) {
      const j = i + d;
      if (j >= 0 && j < n && Number.isFinite(arr[j])) {
        const w = Math.exp(-(d * d) / (2 * sigma * sigma));
        num += arr[j] * w;
        den += w;
      }
    }
    out[i] = den > 0 ? num / den : NaN;
  }
  return out;
}

export function cleanAndSmoothPoses(rawFrames, sampleFps, minVis = 0.45) {
  const n = rawFrames.length;
  const px = Array.from({ length: n }, () =>
    Array.from({ length: 33 }, () => [NaN, NaN])
  );
  const world = Array.from({ length: n }, () =>
    Array.from({ length: 33 }, () => [NaN, NaN, NaN])
  );
  const vis = Array.from({ length: n }, () => new Float64Array(33));

  for (let i = 0; i < n; i++) {
    const f = rawFrames[i];
    if (!f || !f.detected) continue;
    for (let j = 0; j < 33; j++) {
      const v = f.visibility[j] ?? 0;
      vis[i][j] = v;
      if (v >= minVis) {
        px[i][j][0] = f.px[j][0];
        px[i][j][1] = f.px[j][1];
        if (f.world && f.world[j]) {
          world[i][j][0] = f.world[j][0];
          world[i][j][1] = f.world[j][1];
          world[i][j][2] = f.world[j][2];
        }
      }
    }
  }

  const maxGap = Math.max(2, Math.round((sampleFps * 120) / 1000));
  const radius = Math.max(1, Math.min(5, Math.round((sampleFps * 45) / 1000)));

  for (let j = 0; j < 33; j++) {
    for (let c = 0; c < 2; c++) {
      const col = new Float64Array(n);
      for (let i = 0; i < n; i++) col[i] = px[i][j][c];
      const sm = smooth1D(interpolate1D(col, maxGap), radius);
      for (let i = 0; i < n; i++) px[i][j][c] = sm[i];
    }
    for (let c = 0; c < 3; c++) {
      const col = new Float64Array(n);
      for (let i = 0; i < n; i++) col[i] = world[i][j][c];
      const sm = smooth1D(interpolate1D(col, maxGap), radius);
      for (let i = 0; i < n; i++) world[i][j][c] = sm[i];
    }
  }

  return { px, world, vis };
}

function angleABC(a, b, c) {
  if (!a || !b || !c) return NaN;
  const dims = a.length;
  let dot = 0;
  let n1 = 0;
  let n2 = 0;
  for (let d = 0; d < dims; d++) {
    const ba = a[d] - b[d];
    const bc = c[d] - b[d];
    if (!Number.isFinite(ba) || !Number.isFinite(bc)) return NaN;
    dot += ba * bc;
    n1 += ba * ba;
    n2 += bc * bc;
  }
  const denom = Math.sqrt(n1) * Math.sqrt(n2);
  if (denom < 1e-6) return NaN;
  const cos = Math.max(-1, Math.min(1, dot / denom));
  return (Math.acos(cos) * 180) / Math.PI;
}

function median(values) {
  const clean = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!clean.length) return NaN;
  const m = Math.floor(clean.length / 2);
  return clean.length % 2 ? clean[m] : 0.5 * (clean[m - 1] + clean[m]);
}

function percentile(values, p) {
  const clean = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!clean.length) return NaN;
  const idx = Math.min(clean.length - 1, Math.max(0, Math.floor((clean.length - 1) * p)));
  return clean[idx];
}

export function computeServeTimeSeries(px, world, timesS, handedness = "right") {
  const n = px.length;
  const dom = handedness === "left" ? "left" : "right";
  const non = handedness === "left" ? "right" : "left";

  const frontKnee = new Float64Array(n);
  const backKnee = new Float64Array(n);
  const minKnee = new Float64Array(n);
  const elbow2d = new Float64Array(n);
  const elbow3d = new Float64Array(n);
  const shoulderTilt = new Float64Array(n);
  const armTrunk2d = new Float64Array(n);
  const armTrunk3d = new Float64Array(n);

  const spans = [];
  const anklesY = new Float64Array(n);
  const hipMidY = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const fk = angleABC(px[i][LM[`${non}_hip`]], px[i][LM[`${non}_knee`]], px[i][LM[`${non}_ankle`]]);
    const bk = angleABC(px[i][LM[`${dom}_hip`]], px[i][LM[`${dom}_knee`]], px[i][LM[`${dom}_ankle`]]);
    frontKnee[i] = fk;
    backKnee[i] = bk;
    if (Number.isFinite(fk) && Number.isFinite(bk)) minKnee[i] = Math.min(fk, bk);
    else if (Number.isFinite(fk)) minKnee[i] = fk;
    else if (Number.isFinite(bk)) minKnee[i] = bk;
    else minKnee[i] = NaN;

    elbow2d[i] = angleABC(px[i][LM[`${dom}_shoulder`]], px[i][LM[`${dom}_elbow`]], px[i][LM[`${dom}_wrist`]]);
    elbow3d[i] = angleABC(world[i][LM[`${dom}_shoulder`]], world[i][LM[`${dom}_elbow`]], world[i][LM[`${dom}_wrist`]]);

    armTrunk2d[i] = angleABC(px[i][LM[`${dom}_hip`]], px[i][LM[`${dom}_shoulder`]], px[i][LM[`${dom}_elbow`]]);
    armTrunk3d[i] = angleABC(world[i][LM[`${dom}_hip`]], world[i][LM[`${dom}_shoulder`]], world[i][LM[`${dom}_elbow`]]);

    const shDom = px[i][LM[`${dom}_shoulder`]];
    const shNon = px[i][LM[`${non}_shoulder`]];
    if (Number.isFinite(shDom[0]) && Number.isFinite(shNon[0])) {
      const dx = Math.abs(shNon[0] - shDom[0]);
      const dyUp = shDom[1] - shNon[1];
      shoulderTilt[i] = (Math.atan2(dyUp, Math.max(dx, 1e-3)) * 180) / Math.PI;
    } else {
      shoulderTilt[i] = NaN;
    }

    const laY = px[i][LM.left_ankle][1];
    const raY = px[i][LM.right_ankle][1];
    let ay = NaN;
    if (Number.isFinite(laY) && Number.isFinite(raY)) ay = Math.max(laY, raY);
    else if (Number.isFinite(laY)) ay = laY;
    else if (Number.isFinite(raY)) ay = raY;
    anklesY[i] = ay;

    const noseY = px[i][LM.nose][1];
    if (Number.isFinite(ay) && Number.isFinite(noseY) && ay - noseY > 40) {
      spans.push(ay - noseY);
    }

    const lhY = px[i][LM.left_hip][1];
    const rhY = px[i][LM.right_hip][1];
    hipMidY[i] = Number.isFinite(lhY) && Number.isFinite(rhY) ? 0.5 * (lhY + rhY) : NaN;
  }

  const p75Span = percentile(spans, 0.75);
  const playerHeightPx = Number.isFinite(p75Span) ? p75Span / 0.87 : 360;

  const earlyEnd = Math.max(3, Math.floor(n * 0.2));
  let groundY = median(Array.from(anklesY.slice(0, earlyEnd)));
  if (!Number.isFinite(groundY)) groundY = median(Array.from(anklesY));
  if (!Number.isFinite(groundY)) groundY = playerHeightPx;

  let baseHipY = median(Array.from(hipMidY.slice(0, earlyEnd)));
  if (!Number.isFinite(baseHipY)) baseHipY = median(Array.from(hipMidY));

  const wristHeightNorm = new Float64Array(n);
  const hipElevationNorm = new Float64Array(n);
  const wristRelShoulderNorm = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const wy = px[i][LM[`${dom}_wrist`]][1];
    const sy = px[i][LM[`${dom}_shoulder`]][1];
    wristHeightNorm[i] = Number.isFinite(wy) ? (groundY - wy) / playerHeightPx : NaN;
    hipElevationNorm[i] =
      Number.isFinite(hipMidY[i]) && Number.isFinite(baseHipY)
        ? (baseHipY - hipMidY[i]) / playerHeightPx
        : NaN;
    wristRelShoulderNorm[i] =
      Number.isFinite(wy) && Number.isFinite(sy) ? (sy - wy) / playerHeightPx : NaN;
  }

  return {
    timeS: timesS,
    frontKneeDeg: frontKnee,
    backKneeDeg: backKnee,
    minKneeDeg: minKnee,
    elbow2dDeg: elbow2d,
    elbow3dDeg: elbow3d,
    shoulderTiltDeg: shoulderTilt,
    armTrunk2dDeg: armTrunk2d,
    armTrunk3dDeg: armTrunk3d,
    wristHeightNorm,
    hipElevationNorm,
    wristRelShoulderNorm,
    playerHeightPx,
  };
}

export function detectServePhases(ts) {
  const n = ts.timeS.length;
  if (n < 5) {
    return buildPhasesFromIndices(0, Math.floor(n / 2), Math.max(0, n - 1), ts.timeS);
  }

  // 1. Impact: peak vertical reach of dominant wrist + slight elbow extension bonus
  let impactIdx = Math.floor(n * 0.65);
  let bestScore = -Infinity;
  for (let i = 0; i < n; i++) {
    const wh = ts.wristHeightNorm[i];
    if (!Number.isFinite(wh)) continue;
    const e = ts.elbow2dDeg[i];
    const bonus = Number.isFinite(e)
      ? Math.max(0, Math.min(1, (e - 110) / 70)) * 0.12
      : 0;
    const score = wh + bonus;
    if (score > bestScore) {
      bestScore = score;
      impactIdx = i;
    }
  }

  const impactT = ts.timeS[impactIdx];

  // 2. Trophy: search backwards in [impactT - 1.4s, impactT - 0.14s] for min knee angle
  let trophyIdx = Math.max(0, impactIdx - Math.max(2, Math.floor(n * 0.15)));
  let bestKnee = Infinity;
  for (let i = 0; i < impactIdx; i++) {
    const dt = impactT - ts.timeS[i];
    if (dt >= 0.14 && dt <= 1.45 && Number.isFinite(ts.minKneeDeg[i])) {
      if (ts.minKneeDeg[i] < bestKnee) {
        bestKnee = ts.minKneeDeg[i];
        trophyIdx = i;
      }
    }
  }

  // 3. Racket drop proxy: lowest wrist relative to shoulder between trophy and impact
  let dropIdx = Math.floor((trophyIdx + impactIdx) / 2);
  let lowestWrist = Infinity;
  for (let i = trophyIdx + 1; i < impactIdx; i++) {
    const wr = ts.wristRelShoulderNorm[i];
    if (Number.isFinite(wr) && wr < lowestWrist) {
      lowestWrist = wr;
      dropIdx = i;
    }
  }

  return buildPhasesFromIndices(trophyIdx, dropIdx, impactIdx, ts.timeS);
}

export function buildPhasesFromIndices(trophyIdx, racketDropIdx, impactIdx, timeS) {
  const clamp = (v) => Math.max(0, Math.min(timeS.length - 1, Math.round(v)));
  const t = clamp(trophyIdx);
  const d = clamp(racketDropIdx);
  const c = clamp(impactIdx);
  return {
    trophyIdx: t,
    racketDropIdx: d,
    impactIdx: c,
    trophyToDropMs: (timeS[d] - timeS[t]) * 1000,
    dropToImpactMs: (timeS[c] - timeS[d]) * 1000,
    totalDriveMs: (timeS[c] - timeS[t]) * 1000,
  };
}

function safeVal(arr, idx) {
  if (idx < 0 || idx >= arr.length) return null;
  const v = arr[idx];
  return Number.isFinite(v) ? v : null;
}

export function summarizeMetrics(ts, phases, vis, handedness = "right") {
  const dom = handedness === "left" ? "left" : "right";
  const non = handedness === "left" ? "right" : "left";
  const tI = phases.trophyIdx;
  const dI = phases.racketDropIdx;
  const cI = phases.impactIdx;

  let legDrive = null;
  for (let i = Math.max(0, cI - 3); i <= Math.min(ts.hipElevationNorm.length - 1, cI + 3); i++) {
    const v = ts.hipElevationNorm[i];
    if (Number.isFinite(v) && (legDrive === null || v > legDrive)) legDrive = v;
  }

  return {
    trophyMinKneeDeg: safeVal(ts.minKneeDeg, tI),
    trophyFrontKneeDeg: safeVal(ts.frontKneeDeg, tI),
    trophyBackKneeDeg: safeVal(ts.backKneeDeg, tI),
    trophyShoulderTiltDeg: safeVal(ts.shoulderTiltDeg, tI),
    racketDropWristDepthNorm: safeVal(ts.wristRelShoulderNorm, dI),
    racketDropElbowDeg: safeVal(ts.elbow2dDeg, dI),
    impactElbow2dDeg: safeVal(ts.elbow2dDeg, cI),
    impactElbow3dDeg: safeVal(ts.elbow3dDeg, cI),
    impactArmTrunk2dDeg: safeVal(ts.armTrunk2dDeg, cI),
    impactArmTrunk3dDeg: safeVal(ts.armTrunk3dDeg, cI),
    impactWristHeightNorm: safeVal(ts.wristHeightNorm, cI),
    legDriveJumpNorm: legDrive,
    trophyToDropMs: phases.trophyToDropMs,
    dropToImpactMs: phases.dropToImpactMs,
    impactWristVisibility: vis[cI]?.[LM[`${dom}_wrist`]] ?? 0,
    trophyKneeVisibility: Math.max(
      vis[tI]?.[LM[`${non}_knee`]] ?? 0,
      vis[tI]?.[LM[`${dom}_knee`]] ?? 0
    ),
  };
}

export function evaluateServe(summary, cameraAngle = "lateral_dominant") {
  const rel = VIEW_RELIABILITY[cameraAngle] || VIEW_RELIABILITY.lateral_dominant;
  const items = [];
  const drillKeys = [];
  const notes = [];

  if (summary.impactWristVisibility < 0.55) {
    notes.push(
      `Visibilidad baja de la muñeca en el impacto (${Math.round(summary.impactWristVisibility * 100)}%): posible desenfoque por movimiento. Verifica el fotograma con el deslizador.`
    );
  }
  if (summary.trophyKneeVisibility < 0.55) {
    notes.push(
      `Visibilidad moderada/baja de las rodillas en el trofeo (${Math.round(summary.trophyKneeVisibility * 100)}%).`
    );
  }

  // 1. Knee flexion
  const knee = summary.trophyMinKneeDeg;
  if (knee === null) {
    items.push({
      key: "knee_flexion",
      label: "Flexión de rodillas (Trofeo)",
      valueStr: "N/D",
      targetStr: "105° – 130°",
      status: "unavailable",
      reliability: rel.knee_flexion,
      explanation: "No se detectaron las piernas con suficiente confianza en el trofeo.",
    });
  } else {
    let status = "optimal";
    let exp = "Buena carga de piernas para generar empuje vertical hacia la bola.";
    if (knee > 145) {
      status = "priority";
      exp = "Piernas casi rígidas en el trofeo; estás generando la velocidad casi solo con el brazo.";
      if (rel.knee_flexion !== "baja") drillKeys.push("knee_flexion");
    } else if (knee > 132) {
      status = "improvable";
      exp = "Flexión algo justa: bajar un poco más el centro de gravedad te dará más altura y potencia.";
      if (rel.knee_flexion !== "baja") drillKeys.push("knee_flexion");
    } else if (knee < 95) {
      status = "improvable";
      exp = "Flexión muy profunda (<95°): vigila que no te haga perder ritmo o estabilidad.";
    }
    if (rel.knee_flexion === "baja") {
      exp += " (Precaución: desde vista trasera la rodilla sufre escorzo; confírmalo en vista lateral.)";
    }
    items.push({
      key: "knee_flexion",
      label: "Flexión de rodillas (Trofeo)",
      valueStr: `${Math.round(knee)}°`,
      targetStr: "105° – 130°",
      status,
      reliability: rel.knee_flexion,
      explanation: exp,
    });
  }

  // 2. Shoulder tilt
  const tilt = summary.trophyShoulderTiltDeg;
  if (tilt === null) {
    items.push({
      key: "shoulder_tilt",
      label: "Inclinación de hombros (Trofeo)",
      valueStr: "N/D",
      targetStr: "≥ +20°",
      status: "unavailable",
      reliability: rel.shoulder_tilt,
      explanation: "No se pudieron medir los hombros en la posición de trofeo.",
    });
  } else {
    let status = "optimal";
    let exp = "Buena inclinación hombro-sobre-hombro: favorece golpear hacia arriba.";
    if (tilt < 12) {
      status = "priority";
      exp = "Hombros demasiado planos en el trofeo, lo que limita la altura y el margen sobre la red.";
      if (rel.shoulder_tilt !== "baja") drillKeys.push("shoulder_tilt");
    } else if (tilt < 20) {
      status = "improvable";
      exp = "Inclinación moderada; mantener el brazo del lanzamiento arriba un instante más ayudará.";
      if (rel.shoulder_tilt !== "baja") drillKeys.push("shoulder_tilt");
    }
    items.push({
      key: "shoulder_tilt",
      label: "Inclinación de hombros (Trofeo)",
      valueStr: `${tilt >= 0 ? "+" : ""}${Math.round(tilt)}°`,
      targetStr: "≥ +20°",
      status,
      reliability: rel.shoulder_tilt,
      explanation: exp,
    });
  }

  // 3. Elbow extension at impact
  const elbowVal =
    cameraAngle === "rear"
      ? summary.impactElbow2dDeg
      : (summary.impactElbow3dDeg ?? summary.impactElbow2dDeg);
  if (elbowVal === null) {
    items.push({
      key: "elbow_impact",
      label: "Extensión del codo (Impacto)",
      valueStr: "N/D",
      targetStr: "155° – 178°",
      status: "unavailable",
      reliability: rel.elbow_impact,
      explanation: "Brazo ejecutor no visible con suficiente confianza en el impacto.",
    });
  } else {
    let status = "optimal";
    let exp = "Buena extensión del brazo en el contacto, aprovechando bien la palanca.";
    if (elbowVal < 140) {
      status = "priority";
      exp = "Codo claramente encogido en el impacto (posible lanzamiento bajo o contacto tardío).";
      drillKeys.push("elbow_impact");
    } else if (elbowVal < 155) {
      status = "improvable";
      exp = "El brazo llega algo flexionado al contacto; revisa si el lanzamiento se queda un poco bajo.";
      drillKeys.push("elbow_impact");
    }
    if (cameraAngle !== "rear") {
      exp += " (Estimado con pose 3D; para máxima exactitud de codo, graba también desde vista trasera.)";
    }
    items.push({
      key: "elbow_impact",
      label: "Extensión del codo (Impacto)",
      valueStr: `${Math.round(elbowVal)}°`,
      targetStr: "155° – 178°",
      status,
      reliability: rel.elbow_impact,
      explanation: exp,
    });
  }

  // 4. Arm-trunk alignment
  const atVal =
    cameraAngle === "rear" ? summary.impactArmTrunk2dDeg : summary.impactArmTrunk3dDeg;
  if (atVal === null) {
    items.push({
      key: "arm_trunk_impact",
      label: "Alineación brazo-tronco (Impacto)",
      valueStr: "N/D",
      targetStr: "160° – 180°",
      status: "unavailable",
      reliability: rel.arm_trunk_impact,
      explanation: "No disponible con confianza suficiente.",
    });
  } else {
    let status = "optimal";
    let exp = "Buena línea entre tronco y brazo al golpear, protegiendo el hombro.";
    if (atVal < 142) {
      status = "priority";
      exp = "Ángulo hombro-tronco cerrado en el contacto, suele reducir potencia y sobrecargar el hombro.";
      if (rel.arm_trunk_impact !== "baja") drillKeys.push("arm_trunk_impact");
    } else if (atVal < 158) {
      status = "improvable";
      exp = "Línea brazo-tronco ligeramente cerrada; busca mayor extensión lateral al golpear.";
      if (rel.arm_trunk_impact !== "baja") drillKeys.push("arm_trunk_impact");
    }
    if (rel.arm_trunk_impact === "baja") {
      exp += " (Métrica mucho más fiable desde vista trasera.)";
    }
    items.push({
      key: "arm_trunk_impact",
      label: "Alineación brazo-tronco (Impacto)",
      valueStr: `${Math.round(atVal)}°`,
      targetStr: "160° – 180°",
      status,
      reliability: rel.arm_trunk_impact,
      explanation: exp,
    });
  }

  // 5. Vertical leg drive
  const jump = summary.legDriveJumpNorm;
  if (jump === null) {
    items.push({
      key: "leg_drive",
      label: "Empuje vertical (Leg Drive)",
      valueStr: "N/D",
      targetStr: "≥ 8% estatura",
      status: "unavailable",
      reliability: rel.leg_drive,
      explanation: "No se pudo estimar la elevación de cadera.",
    });
  } else {
    const pct = jump * 100;
    let status = "optimal";
    let exp = "Buen empuje vertical de piernas desde el trofeo hacia el impacto.";
    if (pct < 4) {
      status = "priority";
      exp = "Muy poca elevación vertical; apenas transfieres energía desde el suelo al golpe.";
      drillKeys.push("leg_drive");
    } else if (pct < 8) {
      status = "improvable";
      exp = "Empuje vertical moderado: explota más con las piernas hacia arriba y delante.";
      drillKeys.push("leg_drive");
    }
    items.push({
      key: "leg_drive",
      label: "Empuje vertical (Leg Drive)",
      valueStr: `${pct.toFixed(1)}% est.`,
      targetStr: "≥ 8% estatura",
      status,
      reliability: rel.leg_drive,
      explanation: exp,
    });
  }

  const order = { priority: 0, improvable: 1, optimal: 2, unavailable: 3 };
  const statusMap = Object.fromEntries(items.map((m) => [m.key, m.status]));
  const uniqueDrills = [...new Set(drillKeys)]
    .sort((a, b) => (order[statusMap[a]] ?? 3) - (order[statusMap[b]] ?? 3))
    .slice(0, 3)
    .map((k) => DRILL_LIBRARY[k]);

  if (!uniqueDrills.length) {
    notes.push(
      "Todas las métricas principales fiables para esta vista están en rango óptimo. Prueba grabar desde el ángulo complementario para auditar el resto de la mecánica."
    );
  }

  return { cameraAngle, metrics: items, drills: uniqueDrills, notes };
}

export function buildVlmPrompt(summary, cameraAngle) {
  const payload = { cameraAngle, metrics: summary };
  return (
    "Eres un entrenador profesional de biomecánica de tenis. Adjunto 3 fotogramas clave de un saque " +
    "(1: Posición de Trofeo, 2: Racket Drop, 3: Impacto) junto con sus métricas calculadas por pose:\n\n" +
    "```json\n" + JSON.stringify(payload, null, 2) + "\n```\n\n" +
    "Evalúa lo que la pose corporal no puede ver directamente: empuñadura (continental vs eastern), " +
    "caída real de la cabeza de la raqueta, posición de la pelota respecto al cuerpo en el impacto, " +
    "y propón 2 correcciones prioritarias."
  );
}
