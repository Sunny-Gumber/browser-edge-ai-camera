import {
  MODEL_URL,
  DROP_TRIGGER_PCT,
  MAX_MISSED_FRAMES,
  POSE_SLOTS,
  IS_MOBILE,
  FACE_LOOP_INTERVAL_MS,
  detectDeviceProfile,
  distanceToPercent,
  escapeHtml
} from './config.js';
import {
  loadDB,
  getDB,
  saveDB,
  removePersonById,
  removePoseByPerson,
  clearAllDB,
  evaluateAllAnglesForPerson,
  matchAgainstDB,
  findConflictingPerson
} from './face-db.js';
import {
  estimateHeadPose,
  cropFaceFromVideo,
  drawPrivacyMask,
  resetMotionGate
} from './vision-utils.js';
import { createVlmController } from './vlm-client.js';
import { createXrayController, drawXrayOverlay } from './xray-panel.js';

const video = document.getElementById('video');
const imageCanvas = document.getElementById('imageCanvas');
const imageCtx = imageCanvas.getContext('2d');
const overlay = document.getElementById('overlay');
const ctx = overlay.getContext('2d');
const profileBadge = document.getElementById('profileBadge');
const modelSelect = document.getElementById('modelSelect');
const hudGuide = document.getElementById('hudGuide');
const hudCaption = document.getElementById('hudCaption');
const statusBadge = document.getElementById('statusBadge');
const perfStats = document.getElementById('perfStats');
const startBtn = document.getElementById('startBtn');
const uploadImgBtn = document.getElementById('uploadImgBtn');
const imageUploadInput = document.getElementById('imageUploadInput');
const flipBtn = document.getElementById('flipBtn');
const stopBtn = document.getElementById('stopBtn');
const rescanBtn = document.getElementById('rescanBtn');
const privacyBlurBtn = document.getElementById('privacyBlurBtn');
const xrayOverlayBtn = document.getElementById('xrayOverlayBtn');
const thresholdSlider = document.getElementById('thresholdSlider');
const thresholdVal = document.getElementById('thresholdVal');
const liveMatchSlot = document.getElementById('liveMatchSlot');
const lockBadge = document.getElementById('lockBadge');
const dbListEl = document.getElementById('dbList');
const dbCountEl = document.getElementById('dbCount');
const clearDbBtn = document.getElementById('clearDbBtn');

let stream = null;
let facingMode = 'user';
let isRunning = false;
let isImageMode = false;
let uploadedImageName = '';
let cachedImageDetections = null;
let cachedImageElapsedMs = 0;
let privacyBlurEnabled = false;
let xrayOverlayEnabled = true;
let detectTimer = null;
let lockedState = null;
let lockedDom = null;
let prevPrimaryBox = null;
let latestUnknownBoxes = [];
let latestLiveSim = 0;
let latestLivePose = 'Front';
let missedFrames = 0;
let thresholdBreachFrames = 0;
let pendingPose = { label: null, streak: 0 };

const xray = createXrayController();

function computeBoxIoU(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;
  if (interArea <= 0) return 0;
  const unionArea = (a.width * a.height) + (b.width * b.height) - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

const vlm = createVlmController({
  video,
  getMediaSource: () => (isImageMode ? imageCanvas : video),
  hudCaption,
  getCameraState: () => ({ isRunning, isImageMode, facingMode }),
  getIdentityState: () => ({
    name: lockedState && lockedState.matchResult.matched ? lockedState.matchResult.best.person.name : null,
    sim: latestLiveSim,
    pose: latestLivePose
  }),
  getPrivacyMaskBoxes: () => (privacyBlurEnabled ? latestUnknownBoxes : []),
  onVlmTelemetry: (ev) => xray.updateVlmTelemetry(ev)
});

function showFeedback(elementId, text, type) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = text;
  el.className = `feedback-msg ${type}`;
}

function renderDB() {
  const db = getDB();
  dbCountEl.textContent = db.length;
  if (db.length === 0) {
    dbListEl.innerHTML = '<div class="empty-state">DB is empty. Detect a face to crop &amp; enroll it from the card above.</div>';
    return;
  }

  dbListEl.innerHTML = db.map(person => `
    <div class="db-person">
      <div class="db-person-head">
        <div>
          <span class="db-person-name">${escapeHtml(person.name)}</span>
          <span class="db-person-count">${person.samples.length}/${POSE_SLOTS.length} poses</span>
        </div>
        <button class="del-btn" data-action="delete-person" data-person-id="${person.id}" title="Remove person">✕ Remove</button>
      </div>
      <div class="sample-strip">
        ${person.samples.map(s => `
          <div class="sample-chip" title="${escapeHtml(s.pose)} (quality ${Math.round((s.score || 0.7) * 100)}%)">
            <button class="pose-del-btn" data-action="delete-pose" data-person-id="${person.id}" data-pose="${s.pose}" title="Delete ${s.pose}">×</button>
            <img src="${s.thumbnail}" alt="${escapeHtml(s.pose)}" />
            <span>${escapeHtml(s.pose)}</span>
          </div>
        `).join('')}
      </div>
    </div>
  `).join('');
}

// Event delegation for DB delete buttons (no global window pollution)
dbListEl.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  const { action, personId, pose } = btn.dataset;

  if (action === 'delete-person') {
    removePersonById(personId);
    renderDB();
    if (lockedState && lockedState.matchResult.matched && lockedState.matchResult.best.person.id === personId) {
      lockedState = null;
      lockedDom = null;
      prevPrimaryBox = null;
      thresholdBreachFrames = 0;
      lockBadge.textContent = 'DB updated — re-scanning...';
      vlm.updateIdentityLabel();
    }
    if (isImageMode) renderUploadedImageState(true);
  } else if (action === 'delete-pose') {
    const person = removePoseByPerson(personId, pose);
    renderDB();
    if (lockedState && lockedState.matchResult.matched && lockedState.matchResult.best.person.id === personId) {
      if (person && person.samples.length > 0 && lockedDom && lockedDom.pillsBox) {
        updatePosePillsInPlace(lockedDom.pillsBox, person, latestLivePose);
        if (lockedDom.poseCountEl) {
          lockedDom.poseCountEl.textContent = `Auto Multi-Angle Capture (${person.samples.length}/${POSE_SLOTS.length})`;
        }
        if (lockedDom.breakdownBox) lockedDom.breakdownBox.dataset.breakdownKey = '';
      } else {
        lockedState = null;
        lockedDom = null;
        prevPrimaryBox = null;
        thresholdBreachFrames = 0;
        vlm.updateIdentityLabel();
      }
    }
    if (isImageMode) renderUploadedImageState(true);
  }
});

clearDbBtn.addEventListener('click', () => {
  if (getDB().length && confirm('Clear all enrolled people and poses from local DB?')) {
    clearAllDB();
    renderDB();
    lockedState = null;
    lockedDom = null;
    prevPrimaryBox = null;
    thresholdBreachFrames = 0;
    hudGuide.style.display = 'none';
    lockBadge.textContent = 'DB cleared — re-scanning...';
    vlm.updateIdentityLabel();
    if (isImageMode) renderUploadedImageState(true);
  }
});

function buildAngleBreakdownHtml(comparisons, matched) {
  if (!comparisons.length) {
    return '<div class="db-row"><span>No enrolled faces in DB yet.</span></div>';
  }

  return comparisons.slice(0, 3).map((c, i) => {
    const angleRows = i === 0
      ? c.perAngle.map(a => `
          <div class="db-row angle-sub ${a.idx === c.bestSampleIdx ? 'best-angle' : ''}" data-role="angle" data-pose="${escapeHtml(a.pose)}">
            <span data-field="angle-label">↳ ${escapeHtml(a.pose)} ${a.idx === c.bestSampleIdx ? '(Best)' : ''}</span>
            <span data-field="angle-metric">dist: ${a.distance.toFixed(3)} (${a.similarity}%)</span>
          </div>
        `).join('') + (c.centroidDist !== null ? `
          <div class="db-row centroid-row" data-role="centroid">
            <span>◆ Multi-Angle Centroid</span>
            <span data-field="centroid-metric">dist: ${c.centroidDist.toFixed(3)} (${c.centroidSim}%)</span>
          </div>
        ` : '')
      : '';

    return `
      <div class="db-row ${i === 0 && matched ? 'winner' : ''}" ${i === 0 ? 'data-role="summary"' : ''}>
        <span ${i === 0 ? 'data-field="summary-label"' : ''}>${i === 0 ? '★ ' : ''}${escapeHtml(c.person.name)} (${c.person.samples.length}/${POSE_SLOTS.length} poses)</span>
        <span ${i === 0 ? 'data-field="summary-metric"' : ''}>best: ${c.distance.toFixed(3)} (${c.similarity}%)</span>
      </div>
      ${angleRows}
    `;
  }).join('');
}

function updateLockedBreakdownInPlace(breakdownBox, lockedEval) {
  if (!breakdownBox) return;
  const key = `${lockedEval.person.id}:${lockedEval.perAngle.map(a => a.pose).join(',')}:${lockedEval.centroidDist !== null}`;
  if (breakdownBox.dataset.breakdownKey !== key) {
    breakdownBox.innerHTML = buildAngleBreakdownHtml([lockedEval], true);
    breakdownBox.dataset.breakdownKey = key;
    return;
  }

  const summaryLabel = breakdownBox.querySelector('[data-field="summary-label"]');
  const summaryMetric = breakdownBox.querySelector('[data-field="summary-metric"]');
  const nextSummaryLabel = `★ ${lockedEval.person.name} (${lockedEval.person.samples.length}/${POSE_SLOTS.length} poses)`;
  const nextSummaryMetric = `best: ${lockedEval.distance.toFixed(3)} (${lockedEval.similarity}%)`;
  if (summaryLabel && summaryLabel.textContent !== nextSummaryLabel) summaryLabel.textContent = nextSummaryLabel;
  if (summaryMetric && summaryMetric.textContent !== nextSummaryMetric) summaryMetric.textContent = nextSummaryMetric;

  const angleRows = breakdownBox.querySelectorAll('[data-role="angle"]');
  for (let i = 0; i < lockedEval.perAngle.length; i++) {
    const a = lockedEval.perAngle[i];
    const row = angleRows[i];
    if (!row) continue;
    const isBest = a.idx === lockedEval.bestSampleIdx;
    row.classList.toggle('best-angle', isBest);
    const labelEl = row.querySelector('[data-field="angle-label"]');
    const metricEl = row.querySelector('[data-field="angle-metric"]');
    const nextLabel = `↳ ${a.pose} ${isBest ? '(Best)' : ''}`;
    const nextMetric = `dist: ${a.distance.toFixed(3)} (${a.similarity}%)`;
    if (labelEl && labelEl.textContent !== nextLabel) labelEl.textContent = nextLabel;
    if (metricEl && metricEl.textContent !== nextMetric) metricEl.textContent = nextMetric;
  }

  if (lockedEval.centroidDist !== null) {
    const centroidMetric = breakdownBox.querySelector('[data-field="centroid-metric"]');
    const nextCentroid = `dist: ${lockedEval.centroidDist.toFixed(3)} (${lockedEval.centroidSim}%)`;
    if (centroidMetric && centroidMetric.textContent !== nextCentroid) centroidMetric.textContent = nextCentroid;
  }
}

function buildPosePillsHtml(person, activePose = null) {
  const savedPoses = new Set(person.samples.map(s => s.pose));
  return POSE_SLOTS.map(slot => {
    const isSaved = savedPoses.has(slot);
    const isActive = activePose === slot;
    return `<span class="pose-pill ${isSaved ? 'saved' : ''} ${isActive ? 'active-now' : ''}" data-pose="${slot}">${isSaved ? '✓ ' : '○ '}${slot}</span>`;
  }).join('');
}

function updatePosePillsInPlace(pillsBox, person, activePose = null) {
  if (!pillsBox) return;
  const pills = pillsBox.querySelectorAll('.pose-pill[data-pose]');
  if (pills.length !== POSE_SLOTS.length) {
    pillsBox.innerHTML = buildPosePillsHtml(person, activePose);
    return;
  }
  const savedPoses = new Set(person.samples.map(s => s.pose));
  for (const pill of pills) {
    const slot = pill.dataset.pose;
    const isSaved = savedPoses.has(slot);
    const isActive = activePose === slot;
    pill.classList.toggle('saved', isSaved);
    pill.classList.toggle('active-now', isActive);
    const nextText = `${isSaved ? '✓ ' : '○ '}${slot}`;
    if (pill.textContent !== nextText) pill.textContent = nextText;
  }
}

function updateHudGuide(person) {
  if (!person || isImageMode) {
    hudGuide.style.display = 'none';
    return;
  }
  const saved = new Set(person.samples.map(s => s.pose));
  const missing = POSE_SLOTS.filter(slot => !saved.has(slot));
  if (missing.length === 0) {
    hudGuide.style.display = 'none';
  } else {
    hudGuide.textContent = `Auto-capture: Turn to "${missing[0]}" (${person.samples.length}/5)`;
    hudGuide.style.display = 'block';
  }
}

function lockAndRenderSidebar(descriptor, score, cropDataUrl, poseLabel, matchResult, bannerMsg = null) {
  const prevPersonId = (lockedState && lockedState.matchResult.matched)
    ? lockedState.matchResult.best.person.id
    : null;
  const nextPersonId = matchResult.matched ? matchResult.best.person.id : null;

  if (prevPersonId !== nextPersonId) {
    resetMotionGate();
    if (!vlm.hasActiveQuestion()) hudCaption.style.display = 'none';
  }

  const baselineSim = matchResult.matched ? matchResult.best.similarity : 100;
  lockedState = { cropDataUrl, descriptor, score, poseLabel, matchResult, baselineSim };
  latestLiveSim = baselineSim;
  latestLivePose = poseLabel;
  thresholdBreachFrames = 0;
  vlm.updateIdentityLabel();

  const threshold = parseFloat(thresholdSlider.value).toFixed(2);
  const { matched, best, comparisons } = matchResult;

  const dbThumb = best ? best.bestThumbnail : '';
  const dbLabel = best ? `${best.person.name} (${best.bestPose})` : 'Not in DB';
  const similarity = best ? best.similarity : 0;
  const distanceText = best ? best.distance.toFixed(3) : 'N/A';
  const barColor = matched ? 'var(--green)' : 'var(--amber)';

  const poseTrackerHtml = matched ? `
    <div class="pose-tracker">
      <div class="pose-tracker-head">
        <span id="poseCountText">Auto Multi-Angle Capture (${best.person.samples.length}/${POSE_SLOTS.length})</span>
        <span id="livePoseText" style="color:var(--accent);">Pose: ${escapeHtml(poseLabel)}</span>
      </div>
      <div id="posePillsBox" class="pose-pills">
        ${buildPosePillsHtml(best.person, poseLabel)}
      </div>
      <div id="autoSaveNotice" class="feedback-msg"></div>
    </div>
  ` : '';

  const enrollHtml = !matched ? `
    <div class="inline-enroll">
      <p>Unmatched face cropped (${escapeHtml(poseLabel)}). Enter name to enroll:</p>
      <div class="inline-enroll-row">
        <input id="sidebarNameInput" type="text" placeholder="Enter name (e.g., Sunny)" />
        <button id="sidebarEnrollBtn" class="primary" type="button">Enroll</button>
      </div>
      <div id="sidebarFeedback" class="feedback-msg"></div>
    </div>
  ` : '';

  liveMatchSlot.innerHTML = `
    <div class="match-card ${matched ? 'is-match' : 'is-unknown'}">
      <div class="match-header">
        <strong>${matched ? escapeHtml(best.person.name) : 'Unknown Face'}</strong>
        <span class="status-tag ${matched ? 'matched' : 'unknown'}">
          ${matched ? 'MATCHED' : 'UNMATCHED'}
        </span>
      </div>

      <div class="lock-banner">
        <span id="liveStabilityText">${isImageMode
          ? 'Static photo • Drag threshold or toggle Privacy Blur to test live'
          : `Locked at ${baselineSim}% • Watching for &gt;${DROP_TRIGGER_PCT}% drop`}</span>
      </div>

      <div class="crop-compare">
        <div class="crop-box">
          <img src="${cropDataUrl}" alt="Captured Face Crop" />
          <span>Captured (${escapeHtml(poseLabel)})</span>
        </div>
        <div class="vs-pill">VS</div>
        <div class="crop-box">
          ${dbThumb
            ? `<img id="dbMatchThumb" src="${dbThumb}" alt="${escapeHtml(dbLabel)}" />`
            : `<div style="width:88px;height:88px;border-radius:8px;border:1px dashed var(--border);margin:0 auto 4px;display:grid;place-items:center;font-size:0.74rem;color:var(--muted);">No Match</div>`}
          <span id="dbMatchLabel">DB: ${escapeHtml(dbLabel)}</span>
        </div>
      </div>

      <div class="bar-track">
        <div id="simBarFill" class="bar-fill" style="width:${similarity}%; background:${barColor};"></div>
      </div>

      <div class="metrics">
        <span>Best Match: <strong id="liveBestPct">${similarity}%</strong></span>
        <span>Distance: <strong id="liveBestDist">${distanceText}</strong> / &le; <span id="liveThresholdSpan">${threshold}</span></span>
      </div>

      ${poseTrackerHtml}

      <div class="db-breakdown">
        <div style="color:var(--accent); font-weight:600; margin-bottom:4px;">Live Per-Angle &amp; Centroid Comparison:</div>
        <div id="angleBreakdownBox">
          ${buildAngleBreakdownHtml(comparisons, matched)}
        </div>
      </div>

      ${enrollHtml}
    </div>
  `;

  lockedDom = {
    stabilityEl: document.getElementById('liveStabilityText'),
    poseCountEl: document.getElementById('poseCountText'),
    poseTextEl: document.getElementById('livePoseText'),
    pillsBox: document.getElementById('posePillsBox'),
    pctEl: document.getElementById('liveBestPct'),
    distEl: document.getElementById('liveBestDist'),
    barEl: document.getElementById('simBarFill'),
    dbThumbEl: document.getElementById('dbMatchThumb'),
    dbLabelEl: document.getElementById('dbMatchLabel'),
    breakdownBox: document.getElementById('angleBreakdownBox'),
    thresholdSpan: document.getElementById('liveThresholdSpan')
  };

  if (matched && comparisons.length === 1 && lockedDom.breakdownBox) {
    lockedDom.breakdownBox.dataset.breakdownKey =
      `${best.person.id}:${best.perAngle.map(a => a.pose).join(',')}:${best.centroidDist !== null}`;
  }

  lockBadge.textContent = matched ? `Locked: ${best.person.name}` : 'Locked: Ready to Enroll';
  lockBadge.style.color = matched ? 'var(--green)' : 'var(--amber)';

  updateHudGuide(matched ? best.person : null);
  if (bannerMsg) showFeedback(matched ? 'autoSaveNotice' : 'sidebarFeedback', bannerMsg.text, bannerMsg.type);
  wireEnrollAction();
}

function wireEnrollAction() {
  const enrollBtn = document.getElementById('sidebarEnrollBtn');
  const nameInput = document.getElementById('sidebarNameInput');
  if (!enrollBtn || !nameInput) return;

  const handleEnroll = () => {
    const name = nameInput.value.trim();
    if (!name) {
      showFeedback('sidebarFeedback', 'Please enter a name first.', 'error');
      nameInput.focus();
      return;
    }

    const threshold = parseFloat(thresholdSlider.value);
    const conflict = findConflictingPerson(lockedState.descriptor, name, threshold);
    if (conflict) {
      showFeedback(
        'sidebarFeedback',
        `Blocked: Face already matches "${conflict.person.name}" (${conflict.similarity}%, dist ${conflict.distance.toFixed(2)}). Cannot enroll under a different name.`,
        'error'
      );
      return;
    }

    const db = getDB();
    const existing = db.find(p => p.name.trim().toLowerCase() === name.toLowerCase());
    let msg = '';

    if (existing) {
      const existingPose = existing.samples.find(s => s.pose === lockedState.poseLabel);
      if (!existingPose) {
        existing.samples.push({
          pose: lockedState.poseLabel,
          score: lockedState.score,
          descriptor: lockedState.descriptor,
          thumbnail: lockedState.cropDataUrl
        });
        msg = `Added ${lockedState.poseLabel} pose to "${existing.name}".`;
      } else {
        existingPose.descriptor = lockedState.descriptor;
        existingPose.thumbnail = lockedState.cropDataUrl;
        existingPose.score = lockedState.score;
        msg = `Updated ${lockedState.poseLabel} pose for "${existing.name}".`;
      }
    } else {
      db.push({
        id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
        name,
        samples: [{
          pose: lockedState.poseLabel,
          score: lockedState.score,
          descriptor: lockedState.descriptor,
          thumbnail: lockedState.cropDataUrl
        }]
      });
      msg = `Enrolled "${name}" (${lockedState.poseLabel}). Slowly turn left/right to auto-save side angles.`;
    }

    saveDB(() => showFeedback('sidebarFeedback', 'Browser storage full — remove an older person.', 'error'));
    renderDB();
    latestUnknownBoxes = [];
    const updatedMatch = matchAgainstDB(lockedState.descriptor, threshold);
    lockAndRenderSidebar(lockedState.descriptor, lockedState.score, lockedState.cropDataUrl, lockedState.poseLabel, updatedMatch, {
      text: msg,
      type: 'ok'
    });
    if (isImageMode) renderUploadedImageState(false);
  };

  enrollBtn.addEventListener('click', handleEnroll);
  nameInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') handleEnroll();
  });
}

function tryAutoAddOrUpgradeAngle(person, primaryDetection, poseLabel, liveDist) {
  const box = primaryDetection.detection.box;
  const score = primaryDetection.detection.score;

  if (box.width < 75 || box.height < 75) return;

  const isSteepSide = poseLabel === 'Side Left' || poseLabel === 'Side Right';
  const minQuality = isSteepSide ? 0.42 : 0.58;
  if (score < minQuality) return;

  const threshold = parseFloat(thresholdSlider.value);
  const autoLearnLimit = Math.min(threshold, 0.46);
  if (liveDist > autoLearnLimit) {
    pendingPose = { label: null, streak: 0 };
    return;
  }

  if (findConflictingPerson(primaryDetection.descriptor, person.name, threshold)) {
    pendingPose = { label: null, streak: 0 };
    return;
  }

  const existingSample = person.samples.find(s => s.pose === poseLabel);
  if (existingSample && score < (existingSample.score || 0.7) + 0.08) {
    pendingPose = { label: null, streak: 0 };
    return;
  }

  if (pendingPose.label === poseLabel) {
    pendingPose.streak += 1;
  } else {
    pendingPose = { label: poseLabel, streak: 1 };
  }

  if (pendingPose.streak >= 2) {
    const newCrop = cropFaceFromVideo(video, box, facingMode);
    let noticeText = '';

    if (existingSample) {
      existingSample.descriptor = primaryDetection.descriptor;
      existingSample.thumbnail = newCrop;
      existingSample.score = score;
      noticeText = `Upgraded "${poseLabel}" (${Math.round(score * 100)}% quality).`;
    } else {
      person.samples.push({
        pose: poseLabel,
        score,
        descriptor: primaryDetection.descriptor,
        thumbnail: newCrop
      });
      noticeText = `Auto-saved "${poseLabel}" for ${person.name} (${person.samples.length}/${POSE_SLOTS.length})!`;
    }

    saveDB(() => showFeedback('autoSaveNotice', 'Browser storage full — remove an older person.', 'error'));
    renderDB();
    pendingPose = { label: null, streak: 0 };
    updateHudGuide(person);

    if (lockedDom && lockedDom.pillsBox) {
      updatePosePillsInPlace(lockedDom.pillsBox, person, poseLabel);
    }
    if (lockedDom && lockedDom.poseCountEl) {
      lockedDom.poseCountEl.textContent = `Auto Multi-Angle Capture (${person.samples.length}/${POSE_SLOTS.length})`;
    }
    if (lockedDom && lockedDom.breakdownBox) {
      lockedDom.breakdownBox.dataset.breakdownKey = '';
    }
    showFeedback('autoSaveNotice', noticeText, 'ok');
    return true;
  }
  return false;
}

function buildXrayMatchInfo(lockedPerson, lockedEval, matchResult) {
  if (lockedPerson && lockedEval) {
    const bestSample = lockedPerson.samples[lockedEval.bestSampleIdx];
    return {
      dbDescriptor: bestSample ? bestSample.descriptor : null,
      matchSummary: {
        matched: true,
        distance: lockedEval.distance,
        similarity: lockedEval.similarity,
        personName: lockedPerson.name,
        bestPose: lockedEval.bestPose,
        centroidDist: lockedEval.centroidDist
      }
    };
  }
  if (matchResult && matchResult.best) {
    const best = matchResult.best;
    const bestSample = best.person.samples[best.bestSampleIdx];
    return {
      dbDescriptor: bestSample ? bestSample.descriptor : null,
      matchSummary: {
        matched: matchResult.matched,
        distance: best.distance,
        similarity: best.similarity,
        personName: best.person.name,
        bestPose: best.bestPose,
        centroidDist: best.centroidDist
      }
    };
  }
  return { dbDescriptor: null, matchSummary: null };
}

function drawFaceLabelBox(box, label, boxColor, modeFacing) {
  const scale = Math.max(1, Math.max(overlay.width, overlay.height) / 640);
  const drawX = modeFacing === 'user' ? overlay.width - box.x - box.width : box.x;
  ctx.strokeStyle = boxColor;
  ctx.lineWidth = Math.max(2, Math.round(3 * scale));
  ctx.strokeRect(drawX, box.y, box.width, box.height);

  const fontSize = Math.round(13 * scale);
  const padX = Math.round(6 * scale);
  const tagH = Math.round(24 * scale);
  ctx.font = `bold ${fontSize}px system-ui`;
  const textWidth = ctx.measureText(label).width;
  const tagW = textWidth + padX * 2;
  const tagX = Math.max(0, Math.min(overlay.width - tagW, drawX));
  const tagY = Math.max(0, box.y - tagH);

  ctx.fillStyle = boxColor;
  ctx.fillRect(tagX, tagY, tagW, tagH);
  ctx.fillStyle = '#041318';
  ctx.fillText(label, tagX + padX, tagY + tagH - Math.round(7 * scale));
}

function renderUploadedImageState(relockSidebar = true) {
  if (!isImageMode || !cachedImageDetections) return;

  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const detections = cachedImageDetections;
  const threshold = parseFloat(thresholdSlider.value);
  const sourceLabel = `Upload ${imageCanvas.width}×${imageCanvas.height}`;

  if (detections.length === 0) {
    latestUnknownBoxes = [];
    lockedState = null;
    lockedDom = null;
    vlm.updateIdentityLabel();
    hudGuide.style.display = 'none';
    liveMatchSlot.innerHTML = '<div class="empty-state">No faces detected in uploaded image. You can still ask Scene AI visual questions below!</div>';
    lockBadge.textContent = 'Uploaded Image • 0 faces';
    lockBadge.style.color = 'var(--muted)';
    xray.updateFaceFrame({
      sourceLabel,
      elapsedMs: cachedImageElapsedMs,
      faceCount: 0,
      primaryBox: null,
      threshold,
      maskedCount: 0
    });
    return;
  }

  const sorted = [...detections].sort(
    (a, b) => (b.detection.box.width * b.detection.box.height) - (a.detection.box.width * a.detection.box.height)
  );
  const primary = sorted[0];
  const frameUnknownBoxes = [];

  // Evaluate & draw secondary faces
  for (let i = 1; i < sorted.length; i++) {
    const sec = sorted[i];
    const secMatch = matchAgainstDB(sec.descriptor, threshold);
    const secBox = sec.detection.box;
    if (!secMatch.matched) {
      frameUnknownBoxes.push(secBox);
      if (privacyBlurEnabled) {
        drawPrivacyMask(ctx, overlay, imageCanvas, secBox, 'environment');
      }
    }
    const secLabel = secMatch.matched
      ? `${secMatch.best.person.name} (${secMatch.best.similarity}%)`
      : (privacyBlurEnabled ? 'Unknown • Masked' : 'Unknown');
    drawFaceLabelBox(secBox, secLabel, secMatch.matched ? '#22c55e' : '#f59e0b', 'environment');
  }

  const box = primary.detection.box;
  const score = primary.detection.score;
  const poseInfo = estimateHeadPose(primary.landmarks, 'environment');
  const poseLabel = poseInfo.pose;
  latestLivePose = poseLabel;

  const matchResult = matchAgainstDB(primary.descriptor, threshold);
  if (relockSidebar || !lockedState) {
    const cropUrl = cropFaceFromVideo(imageCanvas, box, 'environment');
    lockAndRenderSidebar(primary.descriptor, score, cropUrl, poseLabel, matchResult);
  }

  const isMatched = matchResult.matched;
  const liveSimForOverlay = matchResult.best ? matchResult.best.similarity : 0;
  latestLiveSim = liveSimForOverlay;

  if (!isMatched) {
    frameUnknownBoxes.push(box);
    if (privacyBlurEnabled) {
      drawPrivacyMask(ctx, overlay, imageCanvas, box, 'environment');
    }
  }
  latestUnknownBoxes = frameUnknownBoxes;

  if (xrayOverlayEnabled) {
    drawXrayOverlay(ctx, overlay, primary, poseInfo, null, 'environment', isMatched);
  }

  const label = isMatched
    ? `${matchResult.best.person.name} (${liveSimForOverlay}%) • ${poseLabel}`
    : (privacyBlurEnabled ? 'Unknown • Masked' : `Unknown • ${poseLabel}`);
  drawFaceLabelBox(box, label, isMatched ? '#22c55e' : '#f59e0b', 'environment');

  const { dbDescriptor, matchSummary } = buildXrayMatchInfo(null, null, matchResult);
  xray.updateFaceFrame({
    sourceLabel,
    elapsedMs: cachedImageElapsedMs,
    faceCount: sorted.length,
    primaryBox: box,
    primaryScore: score,
    poseInfo,
    iou: null,
    iouJumped: false,
    liveDescriptor: primary.descriptor,
    dbDescriptor,
    matchSummary,
    threshold,
    maskedCount: privacyBlurEnabled ? frameUnknownBoxes.length : 0
  });
}

async function handleUploadedImageFile(file) {
  if (!file) return;
  stopCamera(false);

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Could not decode image file.'));
      el.src = objectUrl;
    });

    const maxSide = 1280;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
    const targetW = Math.max(1, Math.round(img.naturalWidth * scale));
    const targetH = Math.max(1, Math.round(img.naturalHeight * scale));

    imageCanvas.width = targetW;
    imageCanvas.height = targetH;
    imageCtx.clearRect(0, 0, targetW, targetH);
    imageCtx.drawImage(img, 0, 0, targetW, targetH);

    overlay.width = targetW;
    overlay.height = targetH;
    overlay.classList.add('contain-mode');
    video.style.display = 'none';
    imageCanvas.style.display = 'block';

    isImageMode = true;
    uploadedImageName = file.name;
    cachedImageDetections = null;
    lockedState = null;
    lockedDom = null;
    prevPrimaryBox = null;
    latestUnknownBoxes = [];
    resetMotionGate();

    startBtn.disabled = false;
    flipBtn.disabled = true;
    stopBtn.disabled = false;
    stopBtn.textContent = 'Clear Image';
    rescanBtn.disabled = false;
    privacyBlurBtn.disabled = false;
    xrayOverlayBtn.disabled = false;
    perfStats.textContent = 'Analyzing photo...';
    xray.updateSource(`Upload ${targetW}×${targetH}`);

    const t0 = performance.now();
    const options = new window.faceapi.SsdMobilenetv1Options({ minConfidence: 0.25 });
    cachedImageDetections = await window.faceapi
      .detectAllFaces(imageCanvas, options)
      .withFaceLandmarks()
      .withFaceDescriptors();
    cachedImageElapsedMs = Math.round(performance.now() - t0);
    const shortFile = uploadedImageName.length > 22 ? `${uploadedImageName.slice(0, 19)}...` : uploadedImageName;
    perfStats.textContent = `${shortFile} • ${cachedImageElapsedMs} ms (${cachedImageDetections.length} face${cachedImageDetections.length === 1 ? '' : 's'})`;

    renderUploadedImageState(true);
    vlm.syncButtons();
  } catch (err) {
    alert('Image upload failed: ' + (err.message || err));
    stopCamera();
  } finally {
    URL.revokeObjectURL(objectUrl);
    imageUploadInput.value = '';
  }
}

async function runDetectionLoop() {
  if (!isRunning || video.readyState < 2) return;

  const t0 = performance.now();
  const options = new window.faceapi.SsdMobilenetv1Options({ minConfidence: 0.25 });

  const detections = await window.faceapi
    .detectAllFaces(video, options)
    .withFaceLandmarks()
    .withFaceDescriptors();

  const elapsed = Math.round(performance.now() - t0);
  perfStats.textContent = `${elapsed} ms / frame`;
  const sourceLabel = `${facingMode === 'user' ? 'Front' : 'Rear'} ${video.videoWidth}×${video.videoHeight}`;
  const threshold = parseFloat(thresholdSlider.value);

  if (detections.length === 0) {
    missedFrames += 1;
    pendingPose = { label: null, streak: 0 };
    if (missedFrames >= MAX_MISSED_FRAMES) {
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      prevPrimaryBox = null;
      latestUnknownBoxes = [];
      if (lockedDom && lockedDom.stabilityEl && lockedState) {
        const msg = 'Face out of frame • Sidebar crop preserved';
        if (lockedDom.stabilityEl.textContent !== msg) {
          lockedDom.stabilityEl.textContent = msg;
        }
      }
      xray.updateFaceFrame({
        sourceLabel,
        elapsedMs: elapsed,
        faceCount: 0,
        primaryBox: null,
        threshold,
        maskedCount: 0
      });
    }
  } else {
    missedFrames = 0;
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    const sorted = [...detections].sort(
      (a, b) => (b.detection.box.width * b.detection.box.height) - (a.detection.box.width * a.detection.box.height)
    );
    const primary = sorted[0];
    const frameUnknownBoxes = [];

    if (privacyBlurEnabled && sorted.length > 1) {
      for (let i = 1; i < sorted.length; i++) {
        const sec = sorted[i];
        if (!matchAgainstDB(sec.descriptor, threshold).matched) {
          frameUnknownBoxes.push(sec.detection.box);
          drawPrivacyMask(ctx, overlay, video, sec.detection.box, facingMode);
        }
      }
    }

    const box = primary.detection.box;
    const score = primary.detection.score;
    const poseInfo = estimateHeadPose(primary.landmarks, facingMode);
    const poseLabel = poseInfo.pose;
    latestLivePose = poseLabel;
    let liveSimForOverlay = 0;
    let lockedPerson = null;
    let lockedEval = null;

    const currentIoU = prevPrimaryBox ? computeBoxIoU(prevPrimaryBox, box) : null;
    const boxJumped = !!(lockedState && currentIoU !== null && currentIoU < 0.25);
    prevPrimaryBox = { x: box.x, y: box.y, width: box.width, height: box.height };

    if (!lockedState || boxJumped) {
      thresholdBreachFrames = 0;
      pendingPose = { label: null, streak: 0 };
      const cropUrl = cropFaceFromVideo(video, box, facingMode);
      const matchResult = matchAgainstDB(primary.descriptor, threshold);
      lockAndRenderSidebar(primary.descriptor, score, cropUrl, poseLabel, matchResult);
      liveSimForOverlay = lockedState.baselineSim;
    } else {
      let liveDist;

      if (lockedState.matchResult.matched) {
        lockedPerson = getDB().find(p => p.id === lockedState.matchResult.best.person.id);
        if (lockedPerson && lockedPerson.samples.length) {
          lockedEval = evaluateAllAnglesForPerson(primary.descriptor, lockedPerson);
          liveDist = lockedEval.distance;
        } else {
          liveDist = window.faceapi.euclideanDistance(primary.descriptor, lockedState.descriptor);
        }
      } else {
        liveDist = window.faceapi.euclideanDistance(primary.descriptor, lockedState.descriptor);
      }

      const liveSim = distanceToPercent(liveDist);
      if (lockedState.matchResult.matched && liveSim > lockedState.baselineSim) {
        lockedState.baselineSim = liveSim;
      }

      const dropPct = lockedState.baselineSim - liveSim;
      liveSimForOverlay = liveSim;
      latestLiveSim = liveSim;

      if (lockedState.matchResult.matched && liveDist > threshold + 0.02) {
        thresholdBreachFrames += 1;
      } else {
        thresholdBreachFrames = 0;
      }

      if ((dropPct > DROP_TRIGGER_PCT) || (thresholdBreachFrames >= 2)) {
        thresholdBreachFrames = 0;
        const cropUrl = cropFaceFromVideo(video, box, facingMode);
        const matchResult = matchAgainstDB(primary.descriptor, threshold);
        lockAndRenderSidebar(primary.descriptor, score, cropUrl, poseLabel, matchResult);
        liveSimForOverlay = lockedState.baselineSim;
        lockedPerson = null;
        lockedEval = null;
      } else {
        if (lockedDom && lockedDom.stabilityEl) {
          const dropDisplay = Math.max(0, dropPct);
          const nextStability = `Locked • Live: ${liveSim}% (Drop: ${dropDisplay}% / >${DROP_TRIGGER_PCT}% to re-scan)`;
          if (lockedDom.stabilityEl.textContent !== nextStability) {
            lockedDom.stabilityEl.textContent = nextStability;
          }
        }

        if (lockedPerson && lockedEval) {
          if (tryAutoAddOrUpgradeAngle(lockedPerson, primary, poseLabel, liveDist)) {
            lockedEval = evaluateAllAnglesForPerson(primary.descriptor, lockedPerson);
          }

          if (lockedDom) {
            const nextPoseText = `Pose: ${poseLabel}`;
            if (lockedDom.poseTextEl && lockedDom.poseTextEl.textContent !== nextPoseText) {
              lockedDom.poseTextEl.textContent = nextPoseText;
            }

            if (lockedDom.pillsBox) {
              updatePosePillsInPlace(lockedDom.pillsBox, lockedPerson, poseLabel);
            }

            const nextPct = `${lockedEval.similarity}%`;
            if (lockedDom.pctEl && lockedDom.pctEl.textContent !== nextPct) {
              lockedDom.pctEl.textContent = nextPct;
            }
            const nextDist = lockedEval.distance.toFixed(3);
            if (lockedDom.distEl && lockedDom.distEl.textContent !== nextDist) {
              lockedDom.distEl.textContent = nextDist;
            }
            if (lockedDom.barEl && lockedDom.barEl.style.width !== nextPct) {
              lockedDom.barEl.style.width = nextPct;
            }
            if (lockedDom.dbThumbEl && lockedDom.dbThumbEl.getAttribute('src') !== lockedEval.bestThumbnail) {
              lockedDom.dbThumbEl.src = lockedEval.bestThumbnail;
            }
            const nextDbLabel = `DB: ${lockedPerson.name} (${lockedEval.bestPose})`;
            if (lockedDom.dbLabelEl && lockedDom.dbLabelEl.textContent !== nextDbLabel) {
              lockedDom.dbLabelEl.textContent = nextDbLabel;
            }
            if (lockedDom.breakdownBox) {
              updateLockedBreakdownInPlace(lockedDom.breakdownBox, lockedEval);
            }
          }
        }
      }
    }

    const isMatched = !!(lockedState && lockedState.matchResult.matched);

    if (!isMatched) {
      frameUnknownBoxes.push(box);
      if (privacyBlurEnabled) {
        drawPrivacyMask(ctx, overlay, video, box, facingMode);
      }
    }
    latestUnknownBoxes = frameUnknownBoxes;

    if (xrayOverlayEnabled) {
      drawXrayOverlay(ctx, overlay, primary, poseInfo, currentIoU, facingMode, isMatched);
    }

    const label = isMatched
      ? `${lockedState.matchResult.best.person.name} (${liveSimForOverlay}%) • ${poseLabel}`
      : (privacyBlurEnabled ? 'Unknown • Masked' : `Unknown • ${poseLabel}`);
    drawFaceLabelBox(box, label, isMatched ? '#22c55e' : '#f59e0b', facingMode);

    const { dbDescriptor, matchSummary } = buildXrayMatchInfo(lockedPerson, lockedEval, lockedState ? lockedState.matchResult : null);
    xray.updateFaceFrame({
      sourceLabel,
      elapsedMs: elapsed,
      faceCount: sorted.length,
      primaryBox: box,
      primaryScore: score,
      poseInfo,
      iou: currentIoU,
      iouJumped: boxJumped,
      liveDescriptor: primary.descriptor,
      dbDescriptor,
      matchSummary,
      threshold,
      maskedCount: privacyBlurEnabled ? frameUnknownBoxes.length : 0
    });
  }

  if (isRunning) {
    detectTimer = setTimeout(runDetectionLoop, FACE_LOOP_INTERVAL_MS);
  }
}

async function startCamera() {
  stopCamera(false);
  try {
    const idealW = IS_MOBILE ? 480 : 640;
    const idealH = IS_MOBILE ? 640 : 480;
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: idealW }, height: { ideal: idealH } },
      audio: false
    });
    video.style.display = 'block';
    imageCanvas.style.display = 'none';
    overlay.classList.remove('contain-mode');
    video.srcObject = stream;
    video.classList.toggle('mirrored', facingMode === 'user');

    await new Promise(resolve => {
      video.onloadedmetadata = () => {
        video.play();
        resolve();
      };
    });

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;

    isRunning = true;
    isImageMode = false;
    cachedImageDetections = null;
    missedFrames = 0;
    thresholdBreachFrames = 0;
    prevPrimaryBox = null;
    latestUnknownBoxes = [];
    pendingPose = { label: null, streak: 0 };
    resetMotionGate();

    startBtn.disabled = true;
    flipBtn.disabled = false;
    stopBtn.disabled = false;
    stopBtn.textContent = 'Stop Camera';
    rescanBtn.disabled = false;
    privacyBlurBtn.disabled = false;
    xrayOverlayBtn.disabled = false;
    flipBtn.textContent = facingMode === 'user' ? 'Switch to Rear' : 'Switch to Front';
    xray.updateSource(`${facingMode === 'user' ? 'Front' : 'Rear'} ${video.videoWidth}×${video.videoHeight}`);
    vlm.syncButtons();

    runDetectionLoop();
  } catch (err) {
    alert('Camera access failed: ' + err.message);
  }
}

function stopCamera(resetXray = true) {
  isRunning = false;
  isImageMode = false;
  uploadedImageName = '';
  cachedImageDetections = null;
  prevPrimaryBox = null;
  latestUnknownBoxes = [];
  vlm.stopAutoScan();
  vlm.cancelQuestionSession();
  if (detectTimer) clearTimeout(detectTimer);
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  video.style.display = 'block';
  imageCanvas.style.display = 'none';
  overlay.classList.remove('contain-mode');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  hudGuide.style.display = 'none';
  hudCaption.style.display = 'none';
  startBtn.disabled = false;
  flipBtn.disabled = true;
  stopBtn.disabled = true;
  stopBtn.textContent = 'Stop Camera';
  rescanBtn.disabled = true;
  privacyBlurBtn.disabled = true;
  perfStats.textContent = 'Stopped';
  if (resetXray) xray.resetToIdle();
  vlm.syncButtons();
}

async function initFaceModels() {
  try {
    statusBadge.textContent = 'Loading Face AI...';
    await Promise.all([
      window.faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL),
      window.faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
      window.faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL)
    ]);
    statusBadge.textContent = 'Face AI Ready';
    statusBadge.style.color = 'var(--green)';
    startBtn.disabled = false;
    uploadImgBtn.disabled = false;
  } catch (err) {
    console.error(err);
    statusBadge.textContent = 'Face AI Failed';
    statusBadge.style.color = 'var(--red)';
  }
}

// --- Camera & UI Events ---
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', () => stopCamera(true));
uploadImgBtn.addEventListener('click', () => imageUploadInput.click());
imageUploadInput.addEventListener('change', (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) handleUploadedImageFile(file);
});

flipBtn.addEventListener('click', () => {
  facingMode = facingMode === 'user' ? 'environment' : 'user';
  startCamera();
});

rescanBtn.addEventListener('click', () => {
  lockedState = null;
  lockedDom = null;
  prevPrimaryBox = null;
  thresholdBreachFrames = 0;
  lockBadge.textContent = 'Re-scanning...';
  vlm.updateIdentityLabel();
  if (isImageMode) renderUploadedImageState(true);
});

privacyBlurBtn.addEventListener('click', () => {
  privacyBlurEnabled = !privacyBlurEnabled;
  privacyBlurBtn.textContent = privacyBlurEnabled ? 'Privacy Blur: ON' : 'Privacy Blur: OFF';
  privacyBlurBtn.classList.toggle('active-toggle', privacyBlurEnabled);
  if (isImageMode) renderUploadedImageState(false);
});

xrayOverlayBtn.addEventListener('click', () => {
  xrayOverlayEnabled = !xrayOverlayEnabled;
  xrayOverlayBtn.textContent = xrayOverlayEnabled ? 'X-Ray Overlay: ON' : 'X-Ray Overlay: OFF';
  xrayOverlayBtn.classList.toggle('active-toggle', xrayOverlayEnabled);
  if (isImageMode) renderUploadedImageState(false);
});

thresholdSlider.addEventListener('input', () => {
  const val = parseFloat(thresholdSlider.value).toFixed(2);
  thresholdVal.textContent = val;
  const liveThresh = (lockedDom && lockedDom.thresholdSpan) || document.getElementById('liveThresholdSpan');
  if (liveThresh) liveThresh.textContent = val;
  xray.updateThresholdExplainer(val);
  if (isImageMode) renderUploadedImageState(true);
});

// --- Boot ---
loadDB();
renderDB();
detectDeviceProfile(profileBadge, modelSelect);
vlm.updateIdentityLabel();
xray.updateThresholdExplainer(thresholdSlider.value);
xray.resetToIdle();
initFaceModels();