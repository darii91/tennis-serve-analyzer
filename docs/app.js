import {
  FilesetResolver,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

import {
  CAMERA_LABELS,
  LM,
  SKELETON_CONNECTIONS,
  buildPhasesFromIndices,
  buildVlmPrompt,
  cleanAndSmoothPoses,
  computeServeTimeSeries,
  detectServePhases,
  evaluateServe,
  summarizeMetrics,
} from "./biomechanics.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URLS = {
  lite: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
  heavy: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
};

const state = {
  handedness: "right",
  cameraAngle: "lateral_dominant",
  modelVariant: "full",
  sampleFps: 30,
  landmarker: null,
  loadedModel: null,
  videoUrl: null,
  videoName: "",
  duration: 0,
  procWidth: 0,
  procHeight: 0,
  rawFrames: [],
  timesS: [],
  px: [],
  world: [],
  vis: [],
  ts: null,
  phases: null,
  rafId: null,
};

// DOM references
const el = {
  btnRight: document.getElementById("btn-right"),
  btnLeft: document.getElementById("btn-left"),
  cameraAngle: document.getElementById("camera-angle"),
  modelVariant: document.getElementById("model-variant"),
  sampleFps: document.getElementById("sample-fps"),
  uploadZone: document.getElementById("upload-zone"),
  fileInput: document.getElementById("file-input"),
  progressWrap: document.getElementById("progress-wrap"),
  progressFill: document.getElementById("progress-fill"),
  progressText: document.getElementById("progress-text"),
  errorBox: document.getElementById("error-box"),
  resultsWrap: document.getElementById("results-wrap"),
  qualityGrid: document.getElementById("quality-grid"),
  qualityWarnings: document.getElementById("quality-warnings"),
  playerVideo: document.getElementById("player-video"),
  playerCanvas: document.getElementById("player-canvas"),
  speedButtons: document.querySelectorAll("[data-speed]"),
  jumpTrophy: document.getElementById("jump-trophy"),
  jumpDrop: document.getElementById("jump-drop"),
  jumpImpact: document.getElementById("jump-impact"),
  sliderTrophy: document.getElementById("slider-trophy"),
  sliderDrop: document.getElementById("slider-drop"),
  sliderImpact: document.getElementById("slider-impact"),
  labelTrophy: document.getElementById("label-trophy"),
  labelDrop: document.getElementById("label-drop"),
  labelImpact: document.getElementById("label-impact"),
  canvasTrophy: document.getElementById("canvas-trophy"),
  canvasDrop: document.getElementById("canvas-drop"),
  canvasImpact: document.getElementById("canvas-impact"),
  dlTrophy: document.getElementById("dl-trophy"),
  dlDrop: document.getElementById("dl-drop"),
  dlImpact: document.getElementById("dl-impact"),
  diagTitle: document.getElementById("diag-title"),
  diagNotes: document.getElementById("diag-notes"),
  metricsGrid: document.getElementById("metrics-grid"),
  timingSummary: document.getElementById("timing-summary"),
  drillsSection: document.getElementById("drills-section"),
  drillsList: document.getElementById("drills-list"),
  chartCanvas: document.getElementById("chart-canvas"),
  btnDownloadJson: document.getElementById("btn-download-json"),
  btnCopyPrompt: document.getElementById("btn-copy-prompt"),
  promptBox: document.getElementById("prompt-box"),
};

function setProgress(pct, text) {
  el.progressWrap.classList.remove("hidden");
  el.progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  el.progressText.textContent = text;
}

function hideProgress() {
  el.progressWrap.classList.add("hidden");
}

function showError(msg) {
  el.errorBox.textContent = msg;
  el.errorBox.classList.remove("hidden");
}

function clearError() {
  el.errorBox.classList.add("hidden");
  el.errorBox.textContent = "";
}

async function getLandmarker(variant) {
  if (state.landmarker && state.loadedModel === variant) {
    return state.landmarker;
  }
  if (state.landmarker) {
    state.landmarker.close();
    state.landmarker = null;
  }
  setProgress(5, `Cargando MediaPipe Pose (${variant})...`);
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  const modelUrl = MODEL_URLS[variant] || MODEL_URLS.full;

  try {
    state.landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  } catch {
    // Graceful CPU fallback when WebGL2 delegate is unavailable
    state.landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  }
  state.loadedModel = variant;
  return state.landmarker;
}

function waitForEvent(target, eventName, timeoutMs = 4000) {
  return new Promise((resolve, reject) => {
    let done = false;
    const timer = setTimeout(() => {
      if (!done) {
        done = true;
        target.removeEventListener(eventName, onOk);
        resolve();
      }
    }, timeoutMs);
    function onOk() {
      if (!done) {
        done = true;
        clearTimeout(timer);
        resolve();
      }
    }
    target.addEventListener(eventName, onOk, { once: true });
    target.addEventListener(
      "error",
      () => {
        if (!done) {
          done = true;
          clearTimeout(timer);
          reject(new Error("No se pudo decodificar este archivo de vídeo en el navegador."));
        }
      },
      { once: true }
    );
  });
}

async function seekVideo(video, timeSec) {
  const target = Math.max(0, Math.min(video.duration - 0.002, timeSec));
  if (Math.abs(video.currentTime - target) < 0.001) return;
  const p = waitForEvent(video, "seeked", 2500);
  video.currentTime = target;
  await p;
}

async function analyzeVideoFile(file) {
  clearError();
  stopOverlayLoop();

  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = URL.createObjectURL(file);
  state.videoName = file.name || "saque.mp4";

  try {
    const landmarker = await getLandmarker(state.modelVariant);

    // Offscreen decoder video element
    const decVideo = document.createElement("video");
    decVideo.muted = true;
    decVideo.playsInline = true;
    decVideo.preload = "auto";
    decVideo.src = state.videoUrl;
    decVideo.load();

    setProgress(12, "Leyendo metadatos del vídeo...");
    await waitForEvent(decVideo, "loadeddata", 8000);

    const vw = decVideo.videoWidth;
    const vh = decVideo.videoHeight;
    const duration = decVideo.duration;
    if (!vw || !vh || !Number.isFinite(duration) || duration <= 0.1) {
      throw new Error("El archivo de vídeo no es compatible o está vacío. Prueba con .mp4 o .mov (H.264).");
    }

    // Cap working canvas to max 720px on longest side for fast mobile inference
    const maxDim = 720;
    const scale = Math.min(1, maxDim / Math.max(vw, vh));
    const pw = Math.max(2, Math.round((vw * scale) / 2) * 2);
    const ph = Math.max(2, Math.round((vh * scale) / 2) * 2);

    const workCanvas = document.createElement("canvas");
    workCanvas.width = pw;
    workCanvas.height = ph;
    const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });

    const maxClipSeconds = Math.min(duration, 15);
    const step = 1 / state.sampleFps;
    const totalSteps = Math.max(5, Math.min(450, Math.floor(maxClipSeconds / step)));

    const rawFrames = [];
    const timesS = [];
    let lastTsMs = -1;

    for (let i = 0; i < totalSteps; i++) {
      const t = Math.min(maxClipSeconds - 0.005, i * step);
      await seekVideo(decVideo, t);
      workCtx.drawImage(decVideo, 0, 0, pw, ph);

      let tsMs = Math.round(t * 1000);
      if (tsMs <= lastTsMs) tsMs = lastTsMs + 1;
      lastTsMs = tsMs;

      const det = landmarker.detectForVideo(workCanvas, tsMs);
      if (det.landmarks && det.landmarks.length > 0) {
        const lms2d = det.landmarks[0];
        const lms3d = det.worldLandmarks?.[0] || null;
        rawFrames.push({
          detected: true,
          px: lms2d.map((lm) => [lm.x * pw, lm.y * ph]),
          world: lms3d ? lms3d.map((lm) => [lm.x, lm.y, lm.z]) : null,
          visibility: lms2d.map((lm) => (lm.visibility ?? 1.0)),
        });
      } else {
        rawFrames.push({ detected: false, px: null, world: null, visibility: [] });
      }
      timesS.push(t);

      if (i % 4 === 0 || i === totalSteps - 1) {
        const pct = 15 + ((i + 1) / totalSteps) * 78;
        setProgress(pct, `Analizando postura... ${i + 1}/${totalSteps} fotogramas`);
      }
    }

    setProgress(95, "Calculando ángulos biomecánicos y fases clave...");
    state.duration = duration;
    state.procWidth = pw;
    state.procHeight = ph;
    state.rawFrames = rawFrames;
    state.timesS = timesS;

    // Set up main visible player
    el.playerVideo.src = state.videoUrl;
    el.playerVideo.load();
    await waitForEvent(el.playerVideo, "loadeddata", 5000);

    recomputeAll(true);
    el.resultsWrap.classList.remove("hidden");
    startOverlayLoop();
    hideProgress();
  } catch (err) {
    hideProgress();
    showError(err?.message || "Ocurrió un error al analizar el vídeo.");
    console.error(err);
  }
}

function recomputeAll(resetPhases = false) {
  if (!state.rawFrames.length) return;
  const { px, world, vis } = cleanAndSmoothPoses(state.rawFrames, state.sampleFps, 0.45);
  state.px = px;
  state.world = world;
  state.vis = vis;
  state.ts = computeServeTimeSeries(px, world, state.timesS, state.handedness);

  if (resetPhases || !state.phases) {
    state.phases = detectServePhases(state.ts);
    const maxIdx = Math.max(0, state.timesS.length - 1);
    for (const s of [el.sliderTrophy, el.sliderDrop, el.sliderImpact]) {
      s.min = 0;
      s.max = maxIdx;
    }
    el.sliderTrophy.value = state.phases.trophyIdx;
    el.sliderDrop.value = state.phases.racketDropIdx;
    el.sliderImpact.value = state.phases.impactIdx;
  } else {
    state.phases = buildPhasesFromIndices(
      Number(el.sliderTrophy.value),
      Number(el.sliderDrop.value),
      Number(el.sliderImpact.value),
      state.timesS
    );
  }

  renderQualitySection();
  renderDiagnostics();
  renderKineticChart();
  renderAllKeyframes();
}

function renderQualitySection() {
  const detectedCount = state.rawFrames.filter((f) => f.detected).length;
  const detPct = Math.round((detectedCount / Math.max(1, state.rawFrames.length)) * 100);
  const warnings = [];
  if (detPct < 75) {
    warnings.push(
      `Solo se detectó la postura en el ${detPct}% de los fotogramas. Intenta grabar con mejor iluminación y cuerpo completo en el encuadre.`
    );
  }
  if (state.duration > 12) {
    warnings.push(
      `El clip dura ${state.duration.toFixed(1)} s (se analizaron los primeros 15 s). Recortar a 2–5 s alrededor de un solo saque da mejores resultados.`
    );
  }

  el.qualityGrid.innerHTML = `
    <div class="stat-box">
      <div class="stat-label">Muestreo</div>
      <div class="stat-val">${state.sampleFps} fps</div>
      <div class="stat-tag tag-optimal">${state.timesS.length} muestras</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Duración</div>
      <div class="stat-val">${state.duration.toFixed(2)} s</div>
      <div class="stat-tag ${state.duration <= 8 ? "tag-optimal" : "tag-improvable"}">${state.duration <= 8 ? "ÓPTIMA" : "CLIP LARGO"}</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Resolución</div>
      <div class="stat-val">${state.procWidth}×${state.procHeight}</div>
      <div class="stat-tag tag-optimal">LOCAL GPU/WASM</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Detección Pose</div>
      <div class="stat-val">${detPct}%</div>
      <div class="stat-tag ${detPct >= 85 ? "tag-optimal" : detPct >= 65 ? "tag-improvable" : "tag-priority"}">${detPct >= 85 ? "ALTA" : detPct >= 65 ? "MEDIA" : "BAJA"}</div>
    </div>
  `;

  el.qualityWarnings.innerHTML = warnings
    .map((w) => `<div class="alert alert-warn">⚠️ ${w}</div>`)
    .join("");
}

function drawSkeletonOnContext(ctx, width, height, idx, phaseLabel = null, includeTrail = false) {
  const lms = state.px[idx];
  const vis = state.vis[idx];
  if (!lms || !vis) return;

  const sx = width / state.procWidth;
  const sy = height / state.procHeight;
  const scale = Math.max(0.6, Math.min(width, height) / 640);

  // Dominant wrist trail
  if (includeTrail) {
    const domWrist = state.handedness === "right" ? LM.right_wrist : LM.left_wrist;
    const trailLen = Math.max(8, Math.round(state.sampleFps * 0.28));
    const start = Math.max(0, idx - trailLen);
    ctx.lineCap = "round";
    for (let k = start + 1; k <= idx; k++) {
      const p1 = state.px[k - 1]?.[domWrist];
      const p2 = state.px[k]?.[domWrist];
      if (p1 && p2 && Number.isFinite(p1[0]) && Number.isFinite(p2[0])) {
        const alpha = (k - start) / Math.max(1, idx - start);
        ctx.strokeStyle = `rgba(250, 204, 21, ${alpha.toFixed(2)})`;
        ctx.lineWidth = Math.max(2, 4 * scale * alpha);
        ctx.beginPath();
        ctx.moveTo(p1[0] * sx, p1[1] * sy);
        ctx.lineTo(p2[0] * sx, p2[1] * sy);
        ctx.stroke();
      }
    }
  }

  // Skeleton connections
  const domPairs = state.handedness === "right" ? new Set(["12-14", "14-16"]) : new Set(["11-13", "13-15"]);
  ctx.lineWidth = Math.max(2, 3 * scale);
  ctx.lineCap = "round";
  for (const [i, j] of SKELETON_CONNECTIONS) {
    if (
      vis[i] >= 0.45 && vis[j] >= 0.45 &&
      Number.isFinite(lms[i][0]) && Number.isFinite(lms[j][0])
    ) {
      ctx.strokeStyle = domPairs.has(`${i}-${j}`) ? "#fb923c" : "#22c55e";
      ctx.beginPath();
      ctx.moveTo(lms[i][0] * sx, lms[i][1] * sy);
      ctx.lineTo(lms[j][0] * sx, lms[j][1] * sy);
      ctx.stroke();
    }
  }

  // Key joints
  const joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
  const r = Math.max(3, 4.5 * scale);
  for (const j of joints) {
    if (vis[j] >= 0.45 && Number.isFinite(lms[j][0])) {
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(lms[j][0] * sx, lms[j][1] * sy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // HUD box (top-left)
  const ts = state.ts;
  const lines = [];
  if (Number.isFinite(ts.minKneeDeg[idx])) lines.push(`Rodilla: ${Math.round(ts.minKneeDeg[idx])}°`);
  if (Number.isFinite(ts.elbow2dDeg[idx])) lines.push(`Codo: ${Math.round(ts.elbow2dDeg[idx])}°`);
  if (Number.isFinite(ts.shoulderTiltDeg[idx])) {
    const v = Math.round(ts.shoulderTiltDeg[idx]);
    lines.push(`Hombros: ${v >= 0 ? "+" : ""}${v}°`);
  }

  if (lines.length) {
    const fontSize = Math.round(14 * scale);
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
    const pad = Math.round(10 * scale);
    const lh = Math.round(20 * scale);
    const bw = Math.round(155 * scale);
    const bh = pad * 2 + lh * lines.length - 4;
    ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
    ctx.beginPath();
    ctx.roundRect(pad, pad, bw, bh, 8);
    ctx.fill();
    ctx.fillStyle = "#f8fafc";
    lines.forEach((line, k) => {
      ctx.fillText(line, pad + 10, pad + fontSize + k * lh);
    });
  }

  // Phase badge (top-right)
  if (phaseLabel) {
    const fontSize = Math.round(14 * scale);
    ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
    const tw = ctx.measureText(phaseLabel).width;
    const pad = Math.round(10 * scale);
    const bw = tw + pad * 2;
    const bh = fontSize + pad * 1.4;
    ctx.fillStyle = "#ea580c";
    ctx.beginPath();
    ctx.roundRect(width - bw - pad, pad, bw, bh, 8);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(phaseLabel, width - bw, pad + fontSize + 1);
  }
}

function findNearestIndex(timeSec) {
  const times = state.timesS;
  if (!times.length) return 0;
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < timeSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(times[lo - 1] - timeSec) < Math.abs(times[lo] - timeSec)) {
    return lo - 1;
  }
  return lo;
}

function startOverlayLoop() {
  stopOverlayLoop();
  const v = el.playerVideo;
  const c = el.playerCanvas;
  const ctx = c.getContext("2d");

  function tick() {
    if (v.videoWidth > 0 && v.videoHeight > 0 && state.ts) {
      if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
        c.width = v.videoWidth;
        c.height = v.videoHeight;
      }
      ctx.clearRect(0, 0, c.width, c.height);
      const idx = findNearestIndex(v.currentTime);
      let badge = null;
      if (state.phases) {
        if (Math.abs(idx - state.phases.trophyIdx) <= 1) badge = "TROFEO";
        else if (Math.abs(idx - state.phases.racketDropIdx) <= 1) badge = "RACKET DROP";
        else if (Math.abs(idx - state.phases.impactIdx) <= 1) badge = "IMPACTO";
      }
      drawSkeletonOnContext(ctx, c.width, c.height, idx, badge, true);
    }
    state.rafId = requestAnimationFrame(tick);
  }
  state.rafId = requestAnimationFrame(tick);
}

function stopOverlayLoop() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

// Offscreen video exclusively for rendering the 3 keyframe snapshots cleanly
let keyframeRenderToken = 0;
async function renderAllKeyframes() {
  if (!state.videoUrl || !state.phases) return;
  const token = ++keyframeRenderToken;

  el.labelTrophy.textContent = `Frame ${state.phases.trophyIdx} (${state.timesS[state.phases.trophyIdx].toFixed(2)}s)`;
  el.labelDrop.textContent = `Frame ${state.phases.racketDropIdx} (${state.timesS[state.phases.racketDropIdx].toFixed(2)}s)`;
  el.labelImpact.textContent = `Frame ${state.phases.impactIdx} (${state.timesS[state.phases.impactIdx].toFixed(2)}s)`;

  const snapVideo = document.createElement("video");
  snapVideo.muted = true;
  snapVideo.playsInline = true;
  snapVideo.preload = "auto";
  snapVideo.src = state.videoUrl;
  snapVideo.load();
  await waitForEvent(snapVideo, "loadeddata", 5000);
  if (token !== keyframeRenderToken) return;

  const jobs = [
    { idx: state.phases.trophyIdx, canvas: el.canvasTrophy, badge: "TROFEO" },
    { idx: state.phases.racketDropIdx, canvas: el.canvasDrop, badge: "RACKET DROP" },
    { idx: state.phases.impactIdx, canvas: el.canvasImpact, badge: "IMPACTO" },
  ];

  for (const job of jobs) {
    if (token !== keyframeRenderToken) return;
    await seekVideo(snapVideo, state.timesS[job.idx]);
    const c = job.canvas;
    c.width = state.procWidth;
    c.height = state.procHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(snapVideo, 0, 0, c.width, c.height);
    drawSkeletonOnContext(ctx, c.width, c.height, job.idx, job.badge, false);
  }
}

function renderDiagnostics() {
  const summary = summarizeMetrics(state.ts, state.phases, state.vis, state.handedness);
  const report = evaluateServe(summary, state.cameraAngle);

  el.diagTitle.textContent = `4. Diagnóstico — ${CAMERA_LABELS[state.cameraAngle]}`;
  el.diagNotes.innerHTML = report.notes
    .map((n) => `<div class="alert alert-info">ℹ️ ${n}</div>`)
    .join("");

  const badgeText = {
    optimal: "🟢 Óptimo",
    improvable: "🟡 Mejorable",
    priority: "🔴 Prioritario",
    unavailable: "⚪ Sin datos",
  };

  el.metricsGrid.innerHTML = report.metrics
    .map(
      (m) => `
      <div class="metric-card">
        <div class="metric-header">
          <div class="metric-title">${m.label}</div>
          <span class="stat-tag tag-${m.status}">${badgeText[m.status]}</span>
        </div>
        <div class="metric-value">${m.valueStr}</div>
        <div class="metric-meta">Obj: ${m.targetStr} · Fiabilidad vista: <strong>${m.reliability.toUpperCase()}</strong></div>
        <p class="metric-desc">${m.explanation}</p>
      </div>
    `
    )
    .join("");

  el.timingSummary.innerHTML = `⏱️ <strong>Cadena cinética:</strong> Trofeo → Racket Drop: <code>${Math.round(
    state.phases.trophyToDropMs
  )} ms</code> · Racket Drop → Impacto: <code>${Math.round(state.phases.dropToImpactMs)} ms</code>`;

  if (report.drills.length) {
    el.drillsSection.classList.remove("hidden");
    el.drillsList.innerHTML = report.drills
      .map(
        (d, i) => `
        <div class="drill-card">
          <h3>${i + 1}. ${d.title}</h3>
          <div class="drill-issue">${d.targetIssue}</div>
          <p>${d.howTo}</p>
          <div class="drill-dose"><strong>Dosis:</strong> ${d.dosage}</div>
        </div>
      `
      )
      .join("");
  } else {
    el.drillsSection.classList.add("hidden");
  }

  el.promptBox.textContent = buildVlmPrompt(summary, state.cameraAngle);
}

function renderKineticChart() {
  const c = el.chartCanvas;
  const dpr = window.devicePixelRatio || 1;
  const rect = c.getBoundingClientRect();
  const W = Math.max(300, Math.round(rect.width));
  const H = 320;
  c.width = W * dpr;
  c.height = H * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, W, H);

  const ts = state.ts;
  const times = ts.timeS;
  if (!times.length) return;

  const padL = 42;
  const padR = 14;
  const padT = 34;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const tMin = times[0];
  const tMax = Math.max(tMin + 0.1, times[times.length - 1]);

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOfDeg = (deg) => padT + (1 - Math.max(0, Math.min(185, deg)) / 185) * plotH;

  // Grid lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px -apple-system, sans-serif";
  for (const deg of [45, 90, 135, 180]) {
    const y = yOfDeg(deg);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(`${deg}°`, 6, y + 4);
  }

  const drawSeries = (arr, color, yMapper, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) {
        started = false;
        continue;
      }
      const x = xOf(times[i]);
      const y = yMapper(arr[i]);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  };

  drawSeries(ts.minKneeDeg, "#38bdf8", yOfDeg);
  drawSeries(ts.elbow2dDeg, "#fb923c", yOfDeg);
  drawSeries(ts.wristHeightNorm, "#c084fc", (v) => padT + (1 - Math.max(0, Math.min(1.6, v)) / 1.6) * plotH, true);

  // Phase vertical markers
  const markers = [
    { idx: state.phases.trophyIdx, label: "Trofeo", color: "#38bdf8" },
    { idx: state.phases.racketDropIdx, label: "Drop", color: "#facc15" },
    { idx: state.phases.impactIdx, label: "Impacto", color: "#ef4444" },
  ];
  for (const m of markers) {
    const x = xOf(times[m.idx]);
    ctx.save();
    ctx.strokeStyle = m.color;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, H - padB);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = m.color;
    ctx.font = "bold 11px -apple-system, sans-serif";
    ctx.fillText(m.label, Math.min(W - 50, Math.max(padL + 2, x - 16)), padT - 8);
  }

  // Legend
  const legend = [
    ["Rodilla (°)", "#38bdf8"],
    ["Codo (°)", "#fb923c"],
    ["Altura muñeca", "#c084fc"],
  ];
  let lx = padL;
  ctx.font = "11px -apple-system, sans-serif";
  for (const [txt, col] of legend) {
    ctx.fillStyle = col;
    ctx.fillRect(lx, H - 14, 10, 4);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(txt, lx + 14, H - 9);
    lx += ctx.measureText(txt).width + 30;
  }
}

function downloadCanvasPng(canvas, filename) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

// Event wiring
el.btnRight.addEventListener("click", () => {
  state.handedness = "right";
  el.btnRight.classList.add("active");
  el.btnLeft.classList.remove("active");
  recomputeAll(true);
});

el.btnLeft.addEventListener("click", () => {
  state.handedness = "left";
  el.btnLeft.classList.add("active");
  el.btnRight.classList.remove("active");
  recomputeAll(true);
});

el.cameraAngle.addEventListener("change", () => {
  state.cameraAngle = el.cameraAngle.value;
  if (state.ts) renderDiagnostics();
});

el.modelVariant.addEventListener("change", () => {
  state.modelVariant = el.modelVariant.value;
});

el.sampleFps.addEventListener("change", () => {
  state.sampleFps = Number(el.sampleFps.value);
});

el.uploadZone.addEventListener("click", () => el.fileInput.click());
el.uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.uploadZone.classList.add("dragover");
});
el.uploadZone.addEventListener("dragleave", () => el.uploadZone.classList.remove("dragover"));
el.uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.uploadZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) analyzeVideoFile(file);
});

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files?.[0];
  if (file) analyzeVideoFile(file);
});

for (const slider of [el.sliderTrophy, el.sliderDrop, el.sliderImpact]) {
  slider.addEventListener("input", () => recomputeAll(false));
}

el.speedButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    el.playerVideo.playbackRate = Number(btn.dataset.speed);
    el.speedButtons.forEach((b) => b.classList.add("btn-secondary"));
    btn.classList.remove("btn-secondary");
  });
});

el.jumpTrophy.addEventListener("click", () => {
  if (!state.phases) return;
  el.playerVideo.pause();
  el.playerVideo.currentTime = state.timesS[state.phases.trophyIdx];
});
el.jumpDrop.addEventListener("click", () => {
  if (!state.phases) return;
  el.playerVideo.pause();
  el.playerVideo.currentTime = state.timesS[state.phases.racketDropIdx];
});
el.jumpImpact.addEventListener("click", () => {
  if (!state.phases) return;
  el.playerVideo.pause();
  el.playerVideo.currentTime = state.timesS[state.phases.impactIdx];
});

el.dlTrophy.addEventListener("click", () => downloadCanvasPng(el.canvasTrophy, "saque_trofeo.png"));
el.dlDrop.addEventListener("click", () => downloadCanvasPng(el.canvasDrop, "saque_racket_drop.png"));
el.dlImpact.addEventListener("click", () => downloadCanvasPng(el.canvasImpact, "saque_impacto.png"));

el.btnDownloadJson.addEventListener("click", () => {
  if (!state.ts || !state.phases) return;
  const summary = summarizeMetrics(state.ts, state.phases, state.vis, state.handedness);
  const payload = {
    video: state.videoName,
    handedness: state.handedness,
    cameraAngle: state.cameraAngle,
    sampleFps: state.sampleFps,
    phases: state.phases,
    summary,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `serve_report_${state.videoName.replace(/\.[^.]+$/, "")}.json`;
  a.click();
});

el.btnCopyPrompt.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(el.promptBox.textContent || "");
    el.btnCopyPrompt.textContent = "✅ Copiado";
    setTimeout(() => (el.btnCopyPrompt.textContent = "Copiar prompt IA"), 1800);
  } catch {
    el.btnCopyPrompt.textContent = "Selecciona el texto manualmente";
  }
});

window.addEventListener("resize", () => {
  if (state.ts && state.phases) renderKineticChart();
});
