import {
  FilesetResolver,
  HolisticLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm";
import { formatGlossesToEnglish } from "./gloss_to_english.js";

// ---------------------------------------------------------------------------
// Landmark layout constants — mirrored from msl/data/landmarks.py
// ---------------------------------------------------------------------------
const POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];
const LEFT_SHOULDER_POS = 1;  // raw index 11
const RIGHT_SHOULDER_POS = 2; // raw index 12
const N_POSE = POSE_INDICES.length; // 15
const N_HAND = 21;

const LIPS_OUTER_INDICES = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
  291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];
const LEFT_EYEBROW_INDICES = [300, 293, 334, 296, 336];
const RIGHT_EYEBROW_INDICES = [70, 63, 105, 66, 107];
const EYE_CORNER_INDICES = [362, 263, 33, 133];
const FACE_INDICES = [
  ...LIPS_OUTER_INDICES,
  ...LEFT_EYEBROW_INDICES,
  ...RIGHT_EYEBROW_INDICES,
  ...EYE_CORNER_INDICES,
];
const N_FACE = FACE_INDICES.length; // 34
const N_LANDMARKS = N_POSE + 2 * N_HAND + N_FACE; // 91
const COORD_DIM = N_LANDMARKS * 2; // 182 (use_z = false)
const BASE_DIM = COORD_DIM + 2;    // 184 (+ left/right hand visibility)

// Skeleton edges for overlay drawing
const POSE_CONNECTIONS = [
  [1, 2], [1, 3], [3, 5], [2, 4], [4, 6],
  [1, 13], [2, 14], [13, 14],
  [5, 7], [5, 9], [5, 11], [7, 9],
  [6, 8], [6, 10], [6, 12], [8, 10],
];
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [1, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// ---------------------------------------------------------------------------
// MotionGate & SubtitleAccumulator — mirrored from msl/infer/realtime.py
// ---------------------------------------------------------------------------
class MotionGate {
  constructor({
    motionThreshold = 0.008,
    minActiveFrames = 2,
    idleFramesThreshold = 6,
  } = {}) {
    this.motionThreshold = motionThreshold;
    this.minActiveFrames = minActiveFrames;
    this.idleFramesThreshold = idleFramesThreshold;
    this.reset();
  }

  reset() {
    this.lastLeftHand = null;
    this.lastRightHand = null;
    this.consecutiveActive = 0;
    this.consecutiveIdle = 0;
    this.isActive = false;
    this.currentEnergy = 0;
  }

  update(frame) {
    const displacements = [];
    if (frame.leftHand && this.lastLeftHand) {
      displacements.push(meanL2(frame.leftHand, this.lastLeftHand));
    }
    if (frame.rightHand && this.lastRightHand) {
      displacements.push(meanL2(frame.rightHand, this.lastRightHand));
    }
    this.lastLeftHand = frame.leftHand;
    this.lastRightHand = frame.rightHand;

    const hasHands = Boolean(frame.leftHand || frame.rightHand);
    let instantEnergy = 0;
    if (hasHands) {
      instantEnergy = displacements.length
        ? Math.max(...displacements)
        : this.motionThreshold * 1.5;
    }

    this.currentEnergy = 0.5 * this.currentEnergy + 0.5 * instantEnergy;
    const isMovingNow = hasHands && instantEnergy >= this.motionThreshold;

    if (isMovingNow) {
      this.consecutiveActive += 1;
      this.consecutiveIdle = 0;
      if (this.consecutiveActive >= this.minActiveFrames) {
        this.isActive = true;
      }
    } else {
      this.consecutiveIdle += 1;
      this.consecutiveActive = 0;
      if (this.consecutiveIdle >= this.idleFramesThreshold) {
        this.isActive = false;
      }
    }
    return this.isActive;
  }
}

function meanL2(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
  }
  return sum / a.length;
}

class SubtitleAccumulator {
  constructor({
    minConfidence = 0.4,
    confirmCount = 2,
    cooldownSeconds = 1.2,
    idleTimeoutSeconds = 5.0,
    maxWords = 7,
  } = {}) {
    this.minConfidence = minConfidence;
    this.confirmCount = confirmCount;
    this.cooldownSeconds = cooldownSeconds;
    this.idleTimeoutSeconds = idleTimeoutSeconds;
    this.maxWords = maxWords;
    this.words = [];
    this.pendingCandidate = null;
    this.pendingCount = 0;
    this.lastCommittedWord = null;
    this.lastCommittedTime = 0;
    this.lastActiveTime = 0;
  }

  update(predictions, isActive, currentTimeSec) {
    if (isActive) {
      this.lastActiveTime = currentTimeSec;
      if (predictions && predictions.length > 0) {
        const top = predictions[0];
        if (top.confidence >= this.minConfidence) {
          if (top.gloss === this.pendingCandidate) {
            this.pendingCount += 1;
          } else {
            this.pendingCandidate = top.gloss;
            this.pendingCount = 1;
          }
          if (this.pendingCount >= this.confirmCount) {
            const sinceCommit = currentTimeSec - this.lastCommittedTime;
            const isDifferent = this.pendingCandidate !== this.lastCommittedWord;
            if (isDifferent || sinceCommit >= this.cooldownSeconds) {
              const committed = this.pendingCandidate;
              this.words.push(committed);
              if (this.words.length > this.maxWords) {
                this.words.shift();
              }
              this.lastCommittedWord = committed;
              this.lastCommittedTime = currentTimeSec;
              this.pendingCandidate = null;
              this.pendingCount = 0;
              return committed;
            }
          }
        } else {
          this.pendingCandidate = null;
          this.pendingCount = 0;
        }
      }
    } else {
      this.pendingCandidate = null;
      this.pendingCount = 0;
      if (
        this.words.length > 0 &&
        currentTimeSec - this.lastActiveTime >= this.idleTimeoutSeconds
      ) {
        this.clear();
      }
    }
    return null;
  }

  commitStroke(predictions, currentTimeSec) {
    if (!predictions || predictions.length === 0) return null;
    this.lastActiveTime = currentTimeSec;
    const top = predictions[0];
    if (top.confidence < this.minConfidence) return null;
    const sinceCommit = currentTimeSec - this.lastCommittedTime;
    const isDifferent = top.gloss !== this.lastCommittedWord;
    if (!isDifferent && sinceCommit < this.cooldownSeconds) return null;

    this.words.push(top.gloss);
    if (this.words.length > this.maxWords) {
      this.words.shift();
    }
    this.lastCommittedWord = top.gloss;
    this.lastCommittedTime = currentTimeSec;
    this.pendingCandidate = null;
    this.pendingCount = 0;
    return top.gloss;
  }

  clear() {
    this.words = [];
    this.pendingCandidate = null;
    this.pendingCount = 0;
    this.lastCommittedWord = null;
  }

  getText() {
    return this.words.join("  ");
  }
}

// ---------------------------------------------------------------------------
// Feature extraction & preprocessing — mirrored from extract.py & loader
// ---------------------------------------------------------------------------
function selectLandmarks(rawList, indices) {
  if (!rawList || rawList.length === 0) return null;
  const pts = Array.isArray(rawList[0]) ? rawList[0] : rawList;
  if (!pts || pts.length === 0) return null;
  if (!indices) {
    return pts.map((p) => ({ x: p.x, y: p.y }));
  }
  const out = new Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    const p = pts[indices[i]];
    if (!p) return null;
    out[i] = { x: p.x, y: p.y };
  }
  return out;
}

function normaliseFrame(frame, width, height, minShoulderDistance = 0.001) {
  const vector = new Float32Array(BASE_DIM);
  if (!frame.pose || frame.pose.length !== N_POSE) {
    return { vector, posePresent: false };
  }

  const aspect = width / height;
  const ls = {
    x: frame.pose[LEFT_SHOULDER_POS].x * aspect,
    y: frame.pose[LEFT_SHOULDER_POS].y,
  };
  const rs = {
    x: frame.pose[RIGHT_SHOULDER_POS].x * aspect,
    y: frame.pose[RIGHT_SHOULDER_POS].y,
  };

  const originX = (ls.x + rs.x) * 0.5;
  const originY = (ls.y + rs.y) * 0.5;
  const scale = Math.hypot(ls.x - rs.x, ls.y - rs.y);
  if (!Number.isFinite(scale) || scale < minShoulderDistance) {
    return { vector, posePresent: false };
  }

  let offset = 0;
  const writeBlock = (pts, expectedLen) => {
    if (pts && pts.length === expectedLen) {
      for (let i = 0; i < expectedLen; i++) {
        vector[offset + i * 2] = (pts[i].x * aspect - originX) / scale;
        vector[offset + i * 2 + 1] = (pts[i].y - originY) / scale;
      }
    }
    offset += expectedLen * 2;
  };

  writeBlock(frame.pose, N_POSE);
  writeBlock(frame.leftHand, N_HAND);
  writeBlock(frame.rightHand, N_HAND);
  writeBlock(frame.face, N_FACE);

  vector[COORD_DIM] = frame.leftHand ? 1.0 : 0.0;
  vector[COORD_DIM + 1] = frame.rightHand ? 1.0 : 0.0;
  return { vector, posePresent: true };
}

function prepareSequenceTensor(frames, seqLen, useVelocity, minShoulderDistance) {
  const T = frames.length;
  const resampled = new Float32Array(seqLen * BASE_DIM);

  if (T === seqLen) {
    for (let t = 0; t < T; t++) {
      resampled.set(frames[t], t * BASE_DIM);
    }
  } else {
    for (let t = 0; t < seqLen; t++) {
      const pos = seqLen > 1 ? (t * (T - 1)) / (seqLen - 1) : 0;
      const lo = Math.floor(pos);
      const hi = Math.min(lo + 1, T - 1);
      const alpha = pos - lo;
      const srcLo = frames[lo];
      const srcHi = frames[hi];
      const dstOffset = t * BASE_DIM;
      for (let c = 0; c < BASE_DIM; c++) {
        resampled[dstOffset + c] = srcLo[c] + alpha * (srcHi[c] - srcLo[c]);
      }
    }
  }

  if (!useVelocity) {
    return resampled;
  }

  // Append frame-to-frame velocity: [coords (182), vel (182), visibility (2)]
  const totalDim = COORD_DIM * 2 + 2; // 366
  const out = new Float32Array(seqLen * totalDim);
  for (let t = 0; t < seqLen; t++) {
    const srcOff = t * BASE_DIM;
    const dstOff = t * totalDim;
    // coords
    for (let c = 0; c < COORD_DIM; c++) {
      out[dstOff + c] = resampled[srcOff + c];
    }
    // visibility
    out[dstOff + COORD_DIM * 2] = resampled[srcOff + COORD_DIM];
    out[dstOff + COORD_DIM * 2 + 1] = resampled[srcOff + COORD_DIM + 1];
  }

  if (seqLen > 1) {
    for (let t = 1; t < seqLen; t++) {
      const curr = t * totalDim;
      const prev = (t - 1) * totalDim;
      for (let c = 0; c < COORD_DIM; c++) {
        out[curr + COORD_DIM + c] = out[curr + c] - out[prev + c];
      }
    }
    // vel[0] = vel[1]
    for (let c = 0; c < COORD_DIM; c++) {
      out[COORD_DIM + c] = out[totalDim + COORD_DIM + c];
    }
  }

  return out;
}

function softmaxTopK(logits, glosses, k = 3) {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxLogit);
    exps[i] = e;
    sum += e;
  }
  const indexed = new Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    indexed[i] = { gloss: glosses[i], confidence: exps[i] / sum };
  }
  indexed.sort((a, b) => b.confidence - a.confidence);
  return indexed.slice(0, k);
}

// ---------------------------------------------------------------------------
// Skeleton overlay renderer
// ---------------------------------------------------------------------------
function drawSkeleton(ctx, frame, width, height) {
  ctx.clearRect(0, 0, width, height);
  if (!frame) return;

  const drawEdges = (pts, edges, color, lineWidth = 2) => {
    if (!pts) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (const [a, b] of edges) {
      if (pts[a] && pts[b]) {
        ctx.moveTo(pts[a].x * width, pts[a].y * height);
        ctx.lineTo(pts[b].x * width, pts[b].y * height);
      }
    }
    ctx.stroke();
  };

  const drawPoints = (pts, color, radius = 3) => {
    if (!pts) return;
    ctx.fillStyle = color;
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(p.x * width, p.y * height, radius, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  drawEdges(frame.pose, POSE_CONNECTIONS, "rgba(148, 163, 184, 0.7)", 2);
  drawPoints(frame.pose, "#cbd5e1", 3);

  drawEdges(frame.leftHand, HAND_CONNECTIONS, "rgba(56, 189, 248, 0.9)", 2);
  drawPoints(frame.leftHand, "#38bdf8", 3.5);

  drawEdges(frame.rightHand, HAND_CONNECTIONS, "rgba(52, 211, 153, 0.9)", 2);
  drawPoints(frame.rightHand, "#34d399", 3.5);

  drawPoints(frame.face, "rgba(251, 191, 36, 0.75)", 1.8);
}

// ---------------------------------------------------------------------------
// App State & UI Wiring
// ---------------------------------------------------------------------------
const els = {
  statusPill: document.getElementById("status-pill"),
  statusText: document.getElementById("status-text"),
  viewport: document.getElementById("viewport"),
  video: document.getElementById("video"),
  overlay: document.getElementById("overlay"),
  btnWebcam: document.getElementById("btn-webcam"),
  fileInput: document.getElementById("file-input"),
  btnClear: document.getElementById("btn-clear"),
  toggleEnglish: document.getElementById("toggle-english"),
  toggleSkeleton: document.getElementById("toggle-skeleton"),
  toggleMirror: document.getElementById("toggle-mirror"),
  motionChip: document.getElementById("motion-chip"),
  motionLabel: document.getElementById("motion-label"),
  leftHandBadge: document.getElementById("left-hand-badge"),
  rightHandBadge: document.getElementById("right-hand-badge"),
  subtitleText: document.getElementById("subtitle-text"),
  subtitleRaw: document.getElementById("subtitle-raw"),
  predictions: document.getElementById("predictions"),
  energyVal: document.getElementById("energy-val"),
  energyBar: document.getElementById("energy-bar"),
  bufferVal: document.getElementById("buffer-val"),
  latencyVal: document.getElementById("latency-val"),
  fpsVal: document.getElementById("fps-val"),
  vocabVal: document.getElementById("vocab-val"),
};

let holistic = null;
let ortSession = null;
let modelConfig = null;
let glosses = [];
let stream = null;
let rafId = null;
let running = false;
let isInferenceBusy = false;
let lastVideoTime = -1;
let lastFrameMs = 0;
let frameCounter = 0;
const PRE_ROLL_FRAMES = 6;
const MIN_STROKE_FRAMES = 14;
const MAX_STROKE_FRAMES = 48;

let preRollFrames = [];
let preRollPose = [];
let strokeFrames = [];
let strokePose = [];
let wasActive = false;
let pendingStroke = null;
const motionGate = new MotionGate();
const subtitles = new SubtitleAccumulator();

function setStatus(text, state = "") {
  els.statusText.textContent = text;
  els.statusPill.className = `status-pill ${state}`.trim();
}

async function initModels() {
  try {
    setStatus("Loading ONNX & MediaPipe in parallel…");
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

    const [metaResp, session, vision] = await Promise.all([
      fetch("./models/model.json"),
      ort.InferenceSession.create("./models/model.onnx", {
        executionProviders: ["wasm"],
      }),
      FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
      ),
    ]);

    if (!metaResp.ok) throw new Error(`Failed to load model.json (${metaResp.status})`);
    const meta = await metaResp.json();
    modelConfig = JSON.parse(meta.config);
    glosses = JSON.parse(meta.glosses);
    els.vocabVal.textContent = String(glosses.length);
    ortSession = session;

    const seqLen = modelConfig.feature?.seq_len ?? 64;
    const useVelocity = modelConfig.feature?.use_velocity ?? true;
    const totalDim = useVelocity ? COORD_DIM * 2 + 2 : BASE_DIM;
    const warmupTensor = new ort.Tensor(
      "float32",
      new Float32Array(seqLen * totalDim),
      [1, seqLen, totalDim]
    );

    const [landmarker] = await Promise.all([
      HolisticLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        minPoseDetectionConfidence: modelConfig.data?.min_pose_confidence ?? 0.5,
        minHandDetectionConfidence: modelConfig.data?.min_hand_confidence ?? 0.5,
        minFaceDetectionConfidence: modelConfig.data?.min_face_confidence ?? 0.5,
      }),
      ortSession.run({ [ortSession.inputNames[0]]: warmupTensor }),
    ]);
    holistic = landmarker;

    setStatus("Ready", "ready");
    els.btnWebcam.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus(`Load error: ${err.message}`, "error");
  }
}

function stopCurrentSource() {
  running = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  els.video.pause();
  els.video.srcObject = null;
  if (els.video.src) {
    URL.revokeObjectURL(els.video.src);
    els.video.removeAttribute("src");
  }
  preRollFrames = [];
  preRollPose = [];
  strokeFrames = [];
  strokePose = [];
  wasActive = false;
  pendingStroke = null;
  motionGate.reset();
  lastVideoTime = -1;
  frameCounter = 0;
  els.bufferVal.textContent = `0 / ${MAX_STROKE_FRAMES}`;
  els.btnWebcam.textContent = "Start Webcam";
}

async function startWebcam() {
  if (stream) {
    stopCurrentSource();
    return;
  }
  stopCurrentSource();
  els.viewport.classList.toggle("mirrored", els.toggleMirror.checked);
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();
    els.btnWebcam.textContent = "Stop Webcam";
    startLoop();
  } catch (err) {
    setStatus(`Camera error: ${err.message}`, "error");
  }
}

function handleVideoUpload(file) {
  if (!file) return;
  stopCurrentSource();
  els.viewport.classList.remove("mirrored");
  els.toggleMirror.checked = false;
  const url = URL.createObjectURL(file);
  els.video.src = url;
  els.video.loop = true;
  els.video.play().then(() => startLoop());
}

function startLoop() {
  running = true;
  lastFrameMs = performance.now();
  const loop = () => {
    if (!running) return;
    processFrame();
    rafId = requestAnimationFrame(loop);
  };
  rafId = requestAnimationFrame(loop);
}

function processFrame() {
  const video = els.video;
  if (!holistic || video.readyState < 2) return;
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const nowMs = performance.now();
  const dt = nowMs - lastFrameMs;
  lastFrameMs = nowMs;
  if (dt > 0) {
    els.fpsVal.textContent = `${Math.round(1000 / dt)}`;
  }

  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;
  if (els.overlay.width !== width || els.overlay.height !== height) {
    els.overlay.width = width;
    els.overlay.height = height;
    els.viewport.style.aspectRatio = `${width} / ${height}`;
  }

  const result = holistic.detectForVideo(video, nowMs);
  const frame = {
    pose: selectLandmarks(result.poseLandmarks, POSE_INDICES),
    leftHand: selectLandmarks(result.leftHandLandmarks, null),
    rightHand: selectLandmarks(result.rightHandLandmarks, null),
    face: selectLandmarks(result.faceLandmarks, FACE_INDICES),
  };

  const ctx = els.overlay.getContext("2d");
  if (els.toggleSkeleton.checked) {
    drawSkeleton(ctx, frame, width, height);
  } else {
    ctx.clearRect(0, 0, width, height);
  }

  els.leftHandBadge.classList.toggle("visible", Boolean(frame.leftHand));
  els.rightHandBadge.classList.toggle("visible", Boolean(frame.rightHand));

  const isActive = motionGate.update(frame);
  els.motionChip.classList.toggle("active", isActive);
  els.motionLabel.textContent = isActive ? "SIGNING" : "RESTING";
  els.energyVal.textContent = motionGate.currentEnergy.toFixed(3);
  els.energyBar.style.width = `${Math.min(100, (motionGate.currentEnergy / 0.04) * 100)}%`;

  const minShoulder = modelConfig.data?.min_shoulder_distance ?? 0.001;
  const { vector, posePresent } = normaliseFrame(frame, width, height, minShoulder);
  const poseFlag = posePresent ? 1 : 0;
  const nowSec = nowMs / 1000;
  frameCounter += 1;

  if (isActive) {
    // Clean onset reset: seed active stroke with resting pre-roll only
    if (!wasActive) {
      strokeFrames = preRollFrames.slice();
      strokePose = preRollPose.slice();
    }
    strokeFrames.push(vector);
    strokePose.push(poseFlag);
    if (strokeFrames.length > MAX_STROKE_FRAMES) {
      strokeFrames.shift();
      strokePose.shift();
    }
    els.bufferVal.textContent = `${strokeFrames.length} / ${MAX_STROKE_FRAMES}`;

    // Fast live preview during the stroke (starts at MIN_STROKE_FRAMES instead of 64)
    if (
      strokeFrames.length >= MIN_STROKE_FRAMES &&
      frameCounter % 4 === 0 &&
      !isInferenceBusy
    ) {
      const poseRate = strokePose.reduce((a, b) => a + b, 0) / strokePose.length;
      if (poseRate >= 0.5) {
        runInference(strokeFrames.slice(), { commitMode: "live", nowSec });
      }
    }
  } else {
    // End-of-stroke evaluation: cleanly evaluate the isolated sign when hands pause
    if (wasActive && strokeFrames.length >= MIN_STROKE_FRAMES) {
      const poseRate = strokePose.reduce((a, b) => a + b, 0) / strokePose.length;
      if (poseRate >= 0.5) {
        const snapshot = strokeFrames.slice();
        if (isInferenceBusy) {
          pendingStroke = { frames: snapshot, nowSec };
        } else {
          runInference(snapshot, { commitMode: "stroke_end", nowSec });
        }
      }
    }
    strokeFrames = [];
    strokePose = [];

    preRollFrames.push(vector);
    preRollPose.push(poseFlag);
    if (preRollFrames.length > PRE_ROLL_FRAMES) {
      preRollFrames.shift();
      preRollPose.shift();
    }
    els.bufferVal.textContent = `0 / ${MAX_STROKE_FRAMES}`;

    subtitles.update(null, false, nowSec);
    syncSubtitleDisplay();
    if (!wasActive && !els.predictions.querySelector(".empty-state")) {
      els.predictions.innerHTML = '<div class="empty-state">Waiting for signing motion…</div>';
      els.latencyVal.textContent = "—";
    }
  }

  wasActive = isActive;
}

function syncSubtitleDisplay() {
  if (subtitles.words.length === 0) {
    els.subtitleText.textContent = "Sign in front of the camera…";
    els.subtitleText.classList.add("placeholder");
    els.subtitleRaw.textContent = "";
    return;
  }

  const rawText = subtitles.getText();
  if (els.toggleEnglish.checked) {
    els.subtitleText.textContent = formatGlossesToEnglish(subtitles.words);
    els.subtitleRaw.textContent = subtitles.words.join(" • ");
  } else {
    els.subtitleText.textContent = rawText;
    els.subtitleRaw.textContent = "";
  }
  els.subtitleText.classList.remove("placeholder");
}

async function runInference(framesSnapshot, { commitMode, nowSec }) {
  isInferenceBusy = true;
  try {
    const seqLen = modelConfig.feature?.seq_len ?? 64;
    const useVelocity = modelConfig.feature?.use_velocity ?? true;
    const totalDim = useVelocity ? COORD_DIM * 2 + 2 : BASE_DIM;

    const tensorData = prepareSequenceTensor(
      framesSnapshot,
      seqLen,
      useVelocity,
      modelConfig.data?.min_shoulder_distance ?? 0.001
    );
    const inputName = ortSession.inputNames[0];
    const outputName = ortSession.outputNames[0];
    const tensor = new ort.Tensor("float32", tensorData, [1, seqLen, totalDim]);

    const t0 = performance.now();
    const outputs = await ortSession.run({ [inputName]: tensor });
    const elapsed = performance.now() - t0;
    els.latencyVal.textContent = `${elapsed.toFixed(1)} ms`;

    const logits = outputs[outputName].data;
    const top3 = softmaxTopK(logits, glosses, 3);
    renderPredictions(top3);

    if (commitMode === "stroke_end") {
      subtitles.commitStroke(top3, nowSec);
    } else {
      subtitles.update(top3, true, nowSec);
    }
    syncSubtitleDisplay();
  } catch (err) {
    console.error("ONNX inference error:", err);
  } finally {
    isInferenceBusy = false;
    if (pendingStroke) {
      const next = pendingStroke;
      pendingStroke = null;
      runInference(next.frames, { commitMode: "stroke_end", nowSec: next.nowSec });
    }
  }
}

function renderPredictions(preds) {
  els.predictions.innerHTML = preds
    .map(
      (p) => `
      <div class="pred-row">
        <div class="pred-header">
          <span class="pred-gloss">${p.gloss}</span>
          <span class="pred-score">${(p.confidence * 100).toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${(p.confidence * 100).toFixed(1)}%"></div>
        </div>
      </div>`
    )
    .join("");
}

els.btnWebcam.addEventListener("click", startWebcam);
els.fileInput.addEventListener("change", (e) => handleVideoUpload(e.target.files[0]));
els.btnClear.addEventListener("click", () => {
  subtitles.clear();
  syncSubtitleDisplay();
});
els.toggleEnglish.addEventListener("change", syncSubtitleDisplay);
els.toggleMirror.addEventListener("change", () => {
  els.viewport.classList.toggle("mirrored", els.toggleMirror.checked);
});

initModels();
