import { MOTION_DIFF_THRESHOLD } from './config.js';

const cropCanvas = document.createElement('canvas');
const cropCtx = cropCanvas.getContext('2d');

const blurCanvas = document.createElement('canvas');
const blurCtx = blurCanvas.getContext('2d');

const vlmCanvas = document.createElement('canvas');
const vlmCtx = vlmCanvas.getContext('2d');

const sharpCanvas = document.createElement('canvas');
sharpCanvas.width = 96;
sharpCanvas.height = 72;
const sharpCtx = sharpCanvas.getContext('2d', { willReadFrequently: true });
const sharpGray = new Float32Array(96 * 72);

const motionCanvas = document.createElement('canvas');
motionCanvas.width = 64;
motionCanvas.height = 48;
const motionCtx = motionCanvas.getContext('2d', { willReadFrequently: true });

let lastAutoScanGray = null;

export function resetMotionGate() {
  lastAutoScanGray = null;
}

export function getSourceDims(source) {
  if (!source) return { width: 0, height: 0 };
  const width = source.videoWidth || source.naturalWidth || source.width || 0;
  const height = source.videoHeight || source.naturalHeight || source.height || 0;
  return { width, height };
}

export function isSourceReady(source) {
  if (!source) return false;
  if (typeof source.readyState === 'number') {
    return source.readyState >= 2 && source.videoWidth > 0 && source.videoHeight > 0;
  }
  const { width, height } = getSourceDims(source);
  return width > 0 && height > 0;
}

export function estimateHeadPose(landmarks, facingMode) {
  const jaw = landmarks.getJawOutline();
  const nose = landmarks.getNose();
  const noseTip = nose[3];
  const leftEdge = jaw[0];
  const rightEdge = jaw[16];

  const distLeft = Math.max(1, noseTip.x - leftEdge.x);
  const distRight = Math.max(1, rightEdge.x - noseTip.x);
  let yaw = (distLeft - distRight) / (distLeft + distRight);

  if (facingMode === 'user') yaw = -yaw;

  if (yaw <= -0.26) return { pose: 'Side Left', yaw };
  if (yaw <= -0.12) return { pose: 'Slight Left', yaw };
  if (yaw >= 0.26) return { pose: 'Side Right', yaw };
  if (yaw >= 0.12) return { pose: 'Slight Right', yaw };
  return { pose: 'Front', yaw };
}

export function cropFaceFromVideo(source, box, facingMode) {
  const { width: srcW, height: srcH } = getSourceDims(source);
  if (!srcW || !srcH) return '';

  const pad = 0.22;
  const x = Math.max(0, box.x - box.width * pad);
  const y = Math.max(0, box.y - box.height * pad);
  const w = Math.min(srcW - x, box.width * (1 + pad * 2));
  const h = Math.min(srcH - y, box.height * (1 + pad * 2));

  cropCanvas.width = 120;
  cropCanvas.height = 120;
  cropCtx.clearRect(0, 0, 120, 120);

  if (facingMode === 'user') {
    cropCtx.save();
    cropCtx.scale(-1, 1);
    cropCtx.drawImage(source, x, y, w, h, -120, 0, 120, 120);
    cropCtx.restore();
  } else {
    cropCtx.drawImage(source, x, y, w, h, 0, 0, 120, 120);
  }

  return cropCanvas.toDataURL('image/jpeg', 0.75);
}

export function drawPrivacyMask(ctx, targetCanvas, source, box, facingMode) {
  const dims = getSourceDims(source);
  const vw = dims.width || targetCanvas.width;
  const vh = dims.height || targetCanvas.height;
  if (!vw || !vh) return;

  const pad = 0.12;
  const sx = Math.max(0, box.x - box.width * pad);
  const sy = Math.max(0, box.y - box.height * pad);
  const sw = Math.min(vw - sx, box.width * (1 + pad * 2));
  const sh = Math.min(vh - sy, box.height * (1 + pad * 2));
  if (sw <= 0 || sh <= 0) return;

  const scaleX = targetCanvas.width / vw;
  const scaleY = targetCanvas.height / vh;
  const dx = (facingMode === 'user' ? vw - sx - sw : sx) * scaleX;
  const dy = sy * scaleY;
  const dw = sw * scaleX;
  const dh = sh * scaleY;

  blurCanvas.width = 10;
  blurCanvas.height = 10;
  blurCtx.clearRect(0, 0, 10, 10);

  if (facingMode === 'user') {
    blurCtx.save();
    blurCtx.scale(-1, 1);
    blurCtx.drawImage(source, sx, sy, sw, sh, -10, 0, 10, 10);
    blurCtx.restore();
  } else {
    blurCtx.drawImage(source, sx, sy, sw, sh, 0, 0, 10, 10);
  }

  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(blurCanvas, 0, 0, 10, 10, dx, dy, dw, dh);
  ctx.restore();
}

function computeSharpnessScore(source) {
  sharpCtx.drawImage(source, 0, 0, 96, 72);
  const data = sharpCtx.getImageData(0, 0, 96, 72).data;
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    sharpGray[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }

  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < 71; y++) {
    for (let x = 1; x < 95; x++) {
      const idx = y * 96 + x;
      const lap = 4 * sharpGray[idx] - sharpGray[idx - 1] - sharpGray[idx + 1] - sharpGray[idx - 96] - sharpGray[idx + 96];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  const mean = sum / count;
  return (sumSq / count) - (mean * mean);
}

function snapshotVideoFrame(source, targetW, facingMode, maskBoxes = []) {
  const { width: srcW, height: srcH } = getSourceDims(source);
  const ratio = (srcH && srcW) ? (srcH / srcW) : 0.75;
  const targetH = Math.round(targetW * ratio);
  vlmCanvas.width = targetW;
  vlmCanvas.height = targetH;
  vlmCtx.clearRect(0, 0, targetW, targetH);

  if (facingMode === 'user') {
    vlmCtx.save();
    vlmCtx.scale(-1, 1);
    vlmCtx.drawImage(source, -targetW, 0, targetW, targetH);
    vlmCtx.restore();
  } else {
    vlmCtx.drawImage(source, 0, 0, targetW, targetH);
  }

  const appliedMaskCount = maskBoxes && maskBoxes.length > 0 ? maskBoxes.length : 0;
  if (appliedMaskCount > 0) {
    for (const box of maskBoxes) {
      drawPrivacyMask(vlmCtx, vlmCanvas, source, box, facingMode);
    }
  }

  return {
    imageDataUrl: vlmCanvas.toDataURL('image/jpeg', 0.84),
    width: targetW,
    height: targetH,
    maskedCount: appliedMaskCount
  };
}

export async function captureSharpestFrame(
  source,
  targetW,
  facingMode,
  isRunningFn,
  burstCount = 3,
  getMaskBoxesFn = null
) {
  const readBoxes = () => (getMaskBoxesFn ? getMaskBoxesFn() : []);
  const firstScore = Math.round(computeSharpnessScore(source));
  let bestSnap = snapshotVideoFrame(source, targetW, facingMode, readBoxes());
  let bestScore = firstScore;
  let bestIdx = 0;
  const burstScores = [firstScore];

  for (let i = 1; i < burstCount; i++) {
    await new Promise(r => setTimeout(r, 70));
    if (!isRunningFn() || !isSourceReady(source)) break;
    const score = Math.round(computeSharpnessScore(source));
    burstScores.push(score);
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
      bestSnap = snapshotVideoFrame(source, targetW, facingMode, readBoxes());
    }
  }

  return {
    ...bestSnap,
    burstScores,
    bestIdx,
    bestScore
  };
}

export function checkSceneMotion(source) {
  motionCtx.drawImage(source, 0, 0, 64, 48);
  const data = motionCtx.getImageData(0, 0, 64, 48).data;
  const current = new Uint8Array(64 * 48);
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    current[j] = (data[i] * 3 + data[i + 1] * 6 + data[i + 2]) / 10;
  }

  if (!lastAutoScanGray) {
    lastAutoScanGray = current;
    return { moved: true, diff: MOTION_DIFF_THRESHOLD, threshold: MOTION_DIFF_THRESHOLD, initial: true };
  }
  let diffSum = 0;
  for (let i = 0; i < current.length; i++) {
    diffSum += Math.abs(current[i] - lastAutoScanGray[i]);
  }
  const diff = diffSum / current.length;
  const moved = diff >= MOTION_DIFF_THRESHOLD;
  if (moved) {
    lastAutoScanGray = current;
  }
  return { moved, diff, threshold: MOTION_DIFF_THRESHOLD, initial: false };
}

export function hasSceneMovedEnough(source) {
  return checkSceneMotion(source).moved;
}