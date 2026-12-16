import { MOTION_DIFF_THRESHOLD } from './config.js';

const STAGE_EXPLAINERS = {
  1: 'Stage 1 (Input): Frames come straight from your webcam or an uploaded photo. Nothing leaves the browser.',
  2: 'Stage 2 (SSD MobileNet v1): Finds face boxes (x, y, w x h) and confidence scores. Faces narrower than 75px are skipped for auto-enrollment because distant faces lose detail.',
  3: 'Stage 3 (68 Landmarks & Pose): Maps jaw, eyes, nose, and mouth points, then compares nose-to-jaw distances to estimate head yaw for multi-angle capture.',
  4: 'Stage 4 (128-D Vector & Mask): Converts each face into 128 floats, compares Euclidean distance against saved poses + mean centroid, and pixelates unmatched faces.',
  5: 'Stage 5 (Router & Local VLM): Identity questions ("Who am I?") answer in 0 ms from the Face DB. Visual questions mask unknown faces first, then stream from local q4 SmolVLM.'
};

function vectorNorm(vec) {
  if (!vec || !vec.length) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  return Math.sqrt(sum);
}

function drawPolyline(ctx, pts, mapX, close = false) {
  if (!pts || pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(mapX(pts[0].x), pts[0].y);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(mapX(pts[i].x), pts[i].y);
  }
  if (close) ctx.closePath();
  ctx.stroke();
}

export function drawXrayOverlay(ctx, overlay, detection, poseInfo, iou, facingMode, isMatched) {
  const box = detection.detection.box;
  const confPct = Math.round(detection.detection.score * 100);
  const landmarks = detection.landmarks;
  const mapX = (x) => (facingMode === 'user' ? overlay.width - x : x);
  const primaryColor = isMatched ? '#22c55e' : '#38e8ff';
  const scale = Math.max(1, Math.max(overlay.width, overlay.height) / 640);

  ctx.save();

  if (landmarks) {
    // Subtle contour lines connecting the 68 facial landmarks
    ctx.strokeStyle = isMatched ? 'rgba(34, 197, 94, 0.6)' : 'rgba(56, 232, 255, 0.6)';
    ctx.lineWidth = 1.3 * scale;
    drawPolyline(ctx, landmarks.getJawOutline(), mapX, false);
    drawPolyline(ctx, landmarks.getLeftEyeBrow(), mapX, false);
    drawPolyline(ctx, landmarks.getRightEyeBrow(), mapX, false);
    drawPolyline(ctx, landmarks.getNose(), mapX, false);
    drawPolyline(ctx, landmarks.getLeftEye(), mapX, true);
    drawPolyline(ctx, landmarks.getRightEye(), mapX, true);
    drawPolyline(ctx, landmarks.getMouth(), mapX, true);

    // Draw all 68 landmark dots
    const allPts = landmarks.positions || [];
    const dotR = 1.7 * scale;
    ctx.fillStyle = primaryColor;
    for (let i = 0; i < allPts.length; i++) {
      ctx.beginPath();
      ctx.arc(mapX(allPts[i].x), allPts[i].y, dotR, 0, Math.PI * 2);
      ctx.fill();
    }

    // Highlight the 3 yaw-estimation anchor points (left jaw, nose tip, right jaw)
    const jaw = landmarks.getJawOutline();
    const nose = landmarks.getNose();
    if (jaw && jaw.length >= 17 && nose && nose.length >= 4) {
      const leftPt = { x: mapX(jaw[0].x), y: jaw[0].y };
      const nosePt = { x: mapX(nose[3].x), y: nose[3].y };
      const rightPt = { x: mapX(jaw[16].x), y: jaw[16].y };

      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6 * scale;
      ctx.setLineDash([4 * scale, 3 * scale]);
      ctx.beginPath();
      ctx.moveTo(leftPt.x, leftPt.y);
      ctx.lineTo(nosePt.x, nosePt.y);
      ctx.lineTo(rightPt.x, rightPt.y);
      ctx.stroke();
      ctx.setLineDash([]);

      const anchorR = 3.4 * scale;
      for (const anchor of [leftPt, nosePt, rightPt]) {
        ctx.beginPath();
        ctx.arc(anchor.x, anchor.y, anchorR, 0, Math.PI * 2);
        ctx.fillStyle = '#f59e0b';
        ctx.fill();
      }

      if (poseInfo && typeof poseInfo.yaw === 'number') {
        const yawTag = `yaw ${poseInfo.yaw >= 0 ? '+' : ''}${poseInfo.yaw.toFixed(2)}`;
        const yawFont = Math.round(11 * scale);
        const padX = Math.round(5 * scale);
        const boxH = Math.round(16 * scale);
        ctx.font = `bold ${yawFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        const tw = ctx.measureText(yawTag).width;
        const tx = Math.max(padX + 2, Math.min(overlay.width - tw - padX - 2, nosePt.x - tw / 2));
        const ty = Math.max(boxH + 4, Math.min(overlay.height - 6 * scale, nosePt.y + 20 * scale));
        ctx.fillStyle = 'rgba(7, 19, 24, 0.88)';
        ctx.fillRect(tx - padX, ty - boxH + Math.round(4 * scale), tw + padX * 2, boxH);
        ctx.fillStyle = '#f59e0b';
        ctx.fillText(yawTag, tx, ty);
      }
    }
  }

  // Telemetry strip anchored at bottom of the face bounding box
  const drawX = facingMode === 'user' ? overlay.width - box.x - box.width : box.x;
  const sizeOk = box.width >= 75 && box.height >= 75;
  const iouStr = typeof iou === 'number' ? `IoU:${iou.toFixed(2)}` : 'IoU:init';
  const metaText = `(${Math.round(box.x)},${Math.round(box.y)}) ${Math.round(box.width)}×${Math.round(box.height)}px • ${confPct}% • ${iouStr}${sizeOk ? '' : ' • <75px'}`;

  const metaFont = Math.round(11 * scale);
  const pillPad = Math.round(6 * scale);
  const pillH = Math.round(20 * scale);
  ctx.font = `600 ${metaFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const textW = ctx.measureText(metaText).width;
  const pillW = Math.min(overlay.width - 8 * scale, textW + pillPad * 2);
  const pillX = Math.max(4 * scale, Math.min(overlay.width - pillW - 4 * scale, drawX));
  const pillY = Math.min(overlay.height - pillH - 4 * scale, box.y + box.height + 5 * scale);

  ctx.fillStyle = 'rgba(7, 19, 24, 0.88)';
  ctx.fillRect(pillX, pillY, pillW, pillH);
  ctx.strokeStyle = sizeOk ? 'rgba(56, 232, 255, 0.5)' : 'rgba(245, 158, 11, 0.8)';
  ctx.lineWidth = Math.max(1, scale);
  ctx.strokeRect(pillX, pillY, pillW, pillH);
  ctx.fillStyle = sizeOk ? '#e6f4f8' : '#fbbf24';
  ctx.fillText(metaText, pillX + pillPad, pillY + pillH - Math.round(5.5 * scale));

  ctx.restore();
}

export function createXrayController() {
  const togglePanelBtn = document.getElementById('toggleXrayPanelBtn');
  const panelBody = document.getElementById('xrayPanelBody');
  const thresholdTradeoff = document.getElementById('thresholdTradeoff');

  const stageEls = [1, 2, 3, 4, 5].map(n => document.getElementById(`pipeStage${n}`));
  const stageMetricEls = [1, 2, 3, 4, 5].map(n => document.getElementById(`pipeMetric${n}`));
  const pipeTakeaway = document.getElementById('pipeTakeaway');

  const xrayCoords = document.getElementById('xrayCoords');
  const xrayConf = document.getElementById('xrayConf');
  const xraySizeGate = document.getElementById('xraySizeGate');
  const xrayYaw = document.getElementById('xrayYaw');
  const xrayIoU = document.getElementById('xrayIoU');
  const xrayFaces = document.getElementById('xrayFaces');

  const dnaCanvas = document.getElementById('dnaCanvas');
  const dnaCtx = dnaCanvas ? dnaCanvas.getContext('2d') : null;
  const dnaEquation = document.getElementById('dnaEquation');
  const dnaMeta = document.getElementById('dnaMeta');

  const vlmPreviewImg = document.getElementById('vlmPreviewImg');
  const vlmPreviewEmpty = document.getElementById('vlmPreviewEmpty');
  const vlmPreviewMeta = document.getElementById('vlmPreviewMeta');
  const burstBars = document.getElementById('burstBars');

  const motionDiffVal = document.getElementById('motionDiffVal');
  const motionBarFill = document.getElementById('motionBarFill');
  const motionStatus = document.getElementById('motionStatus');

  const routerBadge = document.getElementById('routerBadge');
  const routerPrompt = document.getElementById('routerPrompt');
  const routerStats = document.getElementById('routerStats');

  let panelOpen = true;
  let selectedStage = 4;

  function setText(el, val) {
    if (el && el.textContent !== val) el.textContent = val;
  }

  function highlightStage(stageNum, isSelected = false) {
    if (isSelected) {
      selectedStage = stageNum;
      setText(pipeTakeaway, STAGE_EXPLAINERS[stageNum] || '');
    }
    stageEls.forEach((el, idx) => {
      if (!el) return;
      const num = idx + 1;
      el.classList.toggle('selected-stage', num === selectedStage);
    });
  }

  function pulseStage(stageNum, metricText) {
    const idx = stageNum - 1;
    if (stageMetricEls[idx] && metricText !== undefined) {
      setText(stageMetricEls[idx], metricText);
    }
    if (stageEls[idx]) {
      stageEls[idx].classList.add('active-stage');
    }
  }

  function clearActiveStages(fromStage = 1) {
    for (let i = fromStage - 1; i < stageEls.length; i++) {
      if (stageEls[i]) stageEls[i].classList.remove('active-stage');
    }
  }

  stageEls.forEach((el, idx) => {
    if (!el) return;
    el.addEventListener('click', () => highlightStage(idx + 1, true));
  });
  highlightStage(4, true);

  if (togglePanelBtn && panelBody) {
    togglePanelBtn.addEventListener('click', () => {
      panelOpen = !panelOpen;
      panelBody.style.display = panelOpen ? 'block' : 'none';
      togglePanelBtn.textContent = panelOpen ? 'Hide Inspector' : 'Show Inspector';
      togglePanelBtn.classList.toggle('active-toggle', panelOpen);
    });
  }

  function updateThresholdExplainer(val) {
    if (!thresholdTradeoff) return;
    const num = Number(val);
    let text;
    let color;
    if (num <= 0.40) {
      text = `Strict Security (${num.toFixed(2)}) • Low FAR (fewest false accepts), higher FRR (may reject side angles or dim light)`;
      color = 'var(--amber)';
    } else if (num <= 0.52) {
      text = `Balanced Edge ID (${num.toFixed(2)}) • Recommended CCTV / Access Control balance between FAR & FRR`;
      color = 'var(--green)';
    } else {
      text = `Lenient Match (${num.toFixed(2)}) • Low FRR (easy match across angles), higher FAR (higher lookalike risk)`;
      color = 'var(--accent)';
    }
    setText(thresholdTradeoff, text);
    thresholdTradeoff.style.color = color;
  }

  function drawDnaHeatmap(liveDesc, dbDesc) {
    if (!dnaCanvas || !dnaCtx) return;
    const rawW = dnaCanvas.width;
    const rawH = dnaCanvas.height;
    const scaleX = rawW / 480;
    const scaleY = rawH / 76;
    const w = 480;
    const h = 76;

    dnaCtx.save();
    dnaCtx.setTransform(scaleX, 0, 0, scaleY, 0, 0);
    dnaCtx.clearRect(0, 0, w, h);

    // Dark background
    dnaCtx.fillStyle = '#071318';
    dnaCtx.fillRect(0, 0, w, h);

    if (!liveDesc || !liveDesc.length) {
      dnaCtx.fillStyle = '#8aaab5';
      dnaCtx.font = '11px system-ui';
      dnaCtx.fillText('Waiting for a detected face to visualize 128-D float embeddings...', 10, h / 2 + 4);
      dnaCtx.restore();
      return;
    }

    const labelW = 54;
    const barAreaW = w - labelW - 6;
    const dims = liveDesc.length;
    const colW = barAreaW / dims;
    const rowH = 18;
    const gap = 5;
    const topPad = 6;

    const rows = [
      { label: 'LIVE 128', y: topPad },
      { label: 'DB 128', y: topPad + rowH + gap },
      { label: '|DIFF|', y: topPad + (rowH + gap) * 2 }
    ];

    dnaCtx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    for (const r of rows) {
      dnaCtx.fillStyle = '#9cc0cc';
      dnaCtx.fillText(r.label, 4, r.y + 12.5);
    }

    // Row 1: Live 128-D vector
    for (let i = 0; i < dims; i++) {
      const v = liveDesc[i];
      const mag = Math.min(1, Math.abs(v) / 0.25);
      dnaCtx.fillStyle = v >= 0
        ? `rgba(56, 232, 255, ${(0.18 + mag * 0.82).toFixed(2)})`
        : `rgba(245, 158, 11, ${(0.18 + mag * 0.82).toFixed(2)})`;
      dnaCtx.fillRect(labelW + i * colW, rows[0].y, Math.max(1, colW - 0.5), rowH);
    }

    // Row 2 & Row 3: DB vector + absolute diff
    if (dbDesc && dbDesc.length === dims) {
      for (let i = 0; i < dims; i++) {
        const v = dbDesc[i];
        const mag = Math.min(1, Math.abs(v) / 0.25);
        dnaCtx.fillStyle = v >= 0
          ? `rgba(34, 197, 94, ${(0.18 + mag * 0.82).toFixed(2)})`
          : `rgba(168, 85, 247, ${(0.18 + mag * 0.82).toFixed(2)})`;
        dnaCtx.fillRect(labelW + i * colW, rows[1].y, Math.max(1, colW - 0.5), rowH);

        const diff = Math.abs(liveDesc[i] - dbDesc[i]);
        if (diff < 0.035) {
          dnaCtx.fillStyle = 'rgba(34, 197, 94, 0.85)';
        } else if (diff < 0.08) {
          dnaCtx.fillStyle = 'rgba(245, 158, 11, 0.9)';
        } else {
          dnaCtx.fillStyle = 'rgba(239, 68, 68, 0.95)';
        }
        dnaCtx.fillRect(labelW + i * colW, rows[2].y, Math.max(1, colW - 0.5), rowH);
      }
    } else {
      dnaCtx.fillStyle = '#122a33';
      dnaCtx.fillRect(labelW, rows[1].y, barAreaW, rowH);
      dnaCtx.fillRect(labelW, rows[2].y, barAreaW, rowH);
      dnaCtx.fillStyle = '#8aaab5';
      dnaCtx.font = '10px system-ui';
      dnaCtx.fillText('Enroll a face to compare against DB 128-D vector & dimension-by-dimension diff', labelW + 8, rows[1].y + 12.5);
    }

    dnaCtx.restore();
  }

  function updateSource(label) {
    pulseStage(1, label);
  }

  function updateFaceFrame({
    sourceLabel,
    elapsedMs,
    faceCount,
    primaryBox,
    primaryScore,
    poseInfo,
    iou,
    iouJumped,
    liveDescriptor,
    dbDescriptor,
    matchSummary,
    threshold,
    maskedCount
  }) {
    pulseStage(1, sourceLabel);
    pulseStage(2, `${elapsedMs} ms • ${faceCount} face${faceCount === 1 ? '' : 's'}`);

    if (!primaryBox) {
      setText(xrayCoords, 'No face detected');
      setText(xrayConf, '—');
      setText(xraySizeGate, '—');
      setText(xrayYaw, '—');
      setText(xrayIoU, '—');
      setText(xrayFaces, '0 faces');
      clearActiveStages(3);
      setText(stageMetricEls[2], 'Waiting');
      setText(stageMetricEls[3], 'Waiting');
      drawDnaHeatmap(null, null);
      setText(dnaEquation, 'Point camera at a face or upload a photo to inspect 128-D embeddings.');
      setText(dnaMeta, '128 floating-point dimensions • Euclidean distance comparison');
      return;
    }

    const yawVal = poseInfo ? poseInfo.yaw : 0;
    const poseName = poseInfo ? poseInfo.pose : 'Front';
    pulseStage(3, `${poseName} (${yawVal >= 0 ? '+' : ''}${yawVal.toFixed(2)})`);

    const sizeOk = primaryBox.width >= 75 && primaryBox.height >= 75;
    setText(xrayCoords, `(${Math.round(primaryBox.x)}, ${Math.round(primaryBox.y)}) ${Math.round(primaryBox.width)}×${Math.round(primaryBox.height)} px`);
    setText(xrayConf, `${Math.round(primaryScore * 100)}% (min 25%)`);
    setText(xraySizeGate, sizeOk ? `${Math.round(Math.min(primaryBox.width, primaryBox.height))} px • PASS (≥75px)` : `${Math.round(Math.min(primaryBox.width, primaryBox.height))} px • TOO SMALL (<75px)`);
    if (xraySizeGate) xraySizeGate.style.color = sizeOk ? 'var(--green)' : 'var(--amber)';

    setText(xrayYaw, `${poseName} (yaw ${yawVal >= 0 ? '+' : ''}${yawVal.toFixed(2)})`);
    if (typeof iou === 'number') {
      setText(xrayIoU, iouJumped ? `${iou.toFixed(2)} • JUMP (<0.25 re-match!)` : `${iou.toFixed(2)} • Track stable`);
      if (xrayIoU) xrayIoU.style.color = iouJumped ? 'var(--amber)' : 'var(--green)';
    } else {
      setText(xrayIoU, 'Initial lock');
      if (xrayIoU) xrayIoU.style.color = 'var(--accent)';
    }
    setText(xrayFaces, faceCount > 1 ? `${faceCount} faces (1 primary + ${faceCount - 1} secondary)` : '1 face detected');

    // Stage 4: Vector match + privacy shield
    const liveNorm = vectorNorm(liveDescriptor);
    if (matchSummary) {
      const distStr = matchSummary.distance.toFixed(3);
      const cmp = matchSummary.matched ? '≤' : '>';
      const verdict = matchSummary.matched ? `MATCH (${matchSummary.similarity}%)` : `UNMATCHED (${matchSummary.similarity}%)`;
      const stage4Text = maskedCount > 0 ? `Dist ${distStr} • ${maskedCount} masked` : `Dist ${distStr} (${matchSummary.matched ? 'Match' : 'Unknown'})`;
      pulseStage(4, stage4Text);

      setText(dnaEquation, `d = √Σ(liveᵢ − dbᵢ)² = ${distStr} ${cmp} ${threshold.toFixed(2)} → ${verdict}`);
      if (dnaEquation) dnaEquation.style.color = matchSummary.matched ? 'var(--green)' : 'var(--amber)';

      const centroidPart = matchSummary.centroidDist !== null
        ? ` • Cached centroid: ${matchSummary.centroidDist.toFixed(3)}`
        : ' • Centroid activates at 2+ poses';
      setText(dnaMeta, `Live ||v|| = ${liveNorm.toFixed(3)} (ResNet-34 raw) • Closest: ${matchSummary.personName} (${matchSummary.bestPose})${centroidPart}`);
    } else {
      pulseStage(4, maskedCount > 0 ? `No DB • ${maskedCount} masked` : 'No DB enrolled');
      setText(dnaEquation, `128-D vector extracted (||v|| = ${liveNorm.toFixed(3)}) — enroll in sidebar to run Euclidean matching`);
      if (dnaEquation) dnaEquation.style.color = 'var(--accent)';
      setText(dnaMeta, 'Cyan = positive dims • Amber = negative dims • Face ID compares 128 floats, never raw pixels');
    }

    drawDnaHeatmap(liveDescriptor, dbDescriptor);
  }

  function updateVlmTelemetry(event) {
    if (!event) return;

    if (event.type === 'motion') {
      const pct = Math.min(100, Math.round((event.diff / (event.threshold * 2)) * 100));
      setText(motionDiffVal, `Δ ${event.diff.toFixed(1)} / ${event.threshold.toFixed(1)}`);
      if (motionBarFill) {
        motionBarFill.style.width = `${pct}%`;
        motionBarFill.style.background = event.moved ? 'var(--green)' : 'var(--muted)';
      }
      setText(
        motionStatus,
        event.initial
          ? 'Baseline captured — triggering initial scan'
          : (event.moved ? 'Motion ≥ threshold — running VLM' : 'Scene static — skipping VLM to save GPU/battery')
      );
      return;
    }

    if (event.type === 'face-db') {
      pulseStage(5, '0 ms • Face DB');
      if (routerBadge) {
        routerBadge.textContent = 'Route: Local Face DB (0 ms • VLM skipped)';
        routerBadge.className = 'route-pill is-db';
      }
      setText(routerPrompt, `Deterministic query matched locally: "${event.rawQuestion}"`);
      setText(routerStats, '0 tokens • 0 ms GPU/WASM cost • Answered directly from in-memory Face DB');
      return;
    }

    if (event.type === 'frame') {
      pulseStage(5, `Streaming (${(event.device || 'wasm').toUpperCase()})`);
      if (vlmPreviewImg && event.imageDataUrl) {
        vlmPreviewImg.src = event.imageDataUrl;
        vlmPreviewImg.style.display = 'block';
      }
      if (vlmPreviewEmpty) vlmPreviewEmpty.style.display = 'none';
      const maskNote = event.maskedCount > 0
        ? `Privacy Masked (${event.maskedCount} unknown face${event.maskedCount === 1 ? '' : 's'})`
        : 'Unmasked frame';
      setText(vlmPreviewMeta, `${event.width}×${event.height} JPEG • ${maskNote}`);
      if (vlmPreviewMeta) vlmPreviewMeta.style.color = event.maskedCount > 0 ? 'var(--green)' : 'var(--muted)';

      if (burstBars && Array.isArray(event.burstScores)) {
        const maxScore = Math.max(1, ...event.burstScores);
        burstBars.innerHTML = event.burstScores.map((s, idx) => {
          const pct = Math.max(10, Math.round((s / maxScore) * 100));
          const isBest = idx === event.bestIdx;
          const label = event.burstScores.length === 1 ? 'Static' : `F${idx + 1}`;
          return `
            <div class="burst-item ${isBest ? 'is-best' : ''}">
              <span>${label}: <strong>${s}</strong>${isBest && event.burstScores.length > 1 ? ' ★' : ''}</span>
              <div class="bar-track" style="margin:3px 0 0; height:5px;">
                <div class="bar-fill" style="width:${pct}%; background:${isBest ? 'var(--green)' : 'var(--accent)'};"></div>
              </div>
            </div>
          `;
        }).join('');
      }

      if (routerBadge) {
        const dev = (event.device || 'wasm').toUpperCase();
        const shortModel = (event.modelId || 'SmolVLM').split('/').pop().replace('-Instruct', '');
        routerBadge.textContent = `Route: ${shortModel} q4 • ${dev} Worker`;
        routerBadge.className = 'route-pill is-vlm';
      }
      setText(routerPrompt, `Prompt → "${event.prompt}"`);
      setText(routerStats, `Encoding ${event.width}×${event.height} frame & awaiting first token...`);
      return;
    }

    if (event.type === 'stream') {
      setText(routerStats, `Prefill/TTFT: ${(event.ttftMs / 1000).toFixed(2)}s • Streaming chunk #${event.chunks}...`);
      return;
    }

    if (event.type === 'result') {
      const dev = (event.device || 'wasm').toUpperCase();
      pulseStage(5, `${event.tokensPerSec || 0} tok/s • ${dev}`);
      const ttftSec = (event.ttftMs / 1000).toFixed(2);
      const totalSec = (event.elapsedMs / 1000).toFixed(2);
      setText(
        routerStats,
        `Prefill/TTFT: ${ttftSec}s • Decode: ${event.tokensPerSec} tok/s • ${event.generatedTokens} tokens (${totalSec}s total • q4 ${dev})`
      );
      return;
    }

    if (event.type === 'reset-motion') {
      setText(motionDiffVal, `Δ 0.0 / ${MOTION_DIFF_THRESHOLD.toFixed(1)}`);
      if (motionBarFill) motionBarFill.style.width = '0%';
      setText(motionStatus, 'Auto-Scan idle (live camera motion gate)');
    }
  }

  function resetToIdle() {
    clearActiveStages(1);
    setText(stageMetricEls[0], 'Idle');
    setText(stageMetricEls[1], 'Idle');
    setText(stageMetricEls[2], 'Idle');
    setText(stageMetricEls[3], 'Idle');
    setText(xrayCoords, 'Waiting for camera or uploaded image');
    setText(xrayConf, '—');
    setText(xraySizeGate, '—');
    setText(xrayYaw, '—');
    setText(xrayIoU, '—');
    setText(xrayFaces, '0 faces');
    drawDnaHeatmap(null, null);
    setText(dnaEquation, 'Start the camera or upload an image to inspect live 128-D face vectors.');
    setText(dnaMeta, '128 floating-point dimensions • Euclidean distance comparison');
    updateVlmTelemetry({ type: 'reset-motion' });
  }

  return {
    updateThresholdExplainer,
    updateSource,
    updateFaceFrame,
    updateVlmTelemetry,
    resetToIdle
  };
}
