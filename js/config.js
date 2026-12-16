export const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model';
export const DB_KEY = 'ask_your_camera_face_db_v1';

export const DROP_TRIGGER_PCT = 20;
export const MAX_MISSED_FRAMES = 4;
export const MOTION_DIFF_THRESHOLD = 6.5;

export const POSE_SLOTS = ['Side Left', 'Slight Left', 'Front', 'Slight Right', 'Side Right'];
export const POSE_SET = new Set(POSE_SLOTS);

export const IS_MOBILE =
  (navigator.userAgentData && navigator.userAgentData.mobile) ||
  /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
  window.innerWidth <= 768;

export const LOW_RAM = typeof navigator.deviceMemory === 'number' && navigator.deviceMemory <= 4;
export const FACE_LOOP_INTERVAL_MS = IS_MOBILE ? 280 : 160;
export const AUTO_SCAN_INTERVAL_MS = IS_MOBILE ? 6000 : 4000;

export async function detectDeviceProfile(profileBadge, modelSelect) {
  let hasWebGPU = false;
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      hasWebGPU = !!adapter;
    }
  } catch (e) {
    hasWebGPU = false;
  }

  profileBadge.textContent = IS_MOBILE
    ? (hasWebGPU ? 'Mobile • WebGPU Lite' : 'Mobile • CPU/WASM')
    : (hasWebGPU ? 'Desktop • WebGPU' : 'Desktop • CPU/WASM');

  if (!IS_MOBILE && !LOW_RAM && hasWebGPU) {
    modelSelect.value = 'HuggingFaceTB/SmolVLM-500M-Instruct';
  } else {
    modelSelect.value = 'HuggingFaceTB/SmolVLM-256M-Instruct';
  }
  return { hasWebGPU };
}

export function distanceToPercent(dist) {
  return Math.max(0, Math.min(100, Math.round((1 - dist) * 100)));
}

export function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, m => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[m]));
}

export function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}