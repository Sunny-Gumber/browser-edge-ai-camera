import { IS_MOBILE, AUTO_SCAN_INTERVAL_MS, escapeHtml, escapeRegExp } from './config.js';
import { getDB } from './face-db.js';
import { captureSharpestFrame, checkSceneMotion, isSourceReady, resetMotionGate } from './vision-utils.js';

export function createVlmController({
  video,
  getMediaSource = () => video,
  hudCaption,
  getCameraState,
  getIdentityState,
  getPrivacyMaskBoxes = () => [],
  onVlmTelemetry = () => {}
}) {
  const vlmBadge = document.getElementById('vlmBadge');
  const vlmPerf = document.getElementById('vlmPerf');
  const modelSelect = document.getElementById('modelSelect');
  const loadVlmBtn = document.getElementById('loadVlmBtn');
  const scanSceneBtn = document.getElementById('scanSceneBtn');
  const autoScanBtn = document.getElementById('autoScanBtn');
  const speakBtn = document.getElementById('speakBtn');
  const vlmLoadBar = document.getElementById('vlmLoadBar');
  const vlmLoadStatus = document.getElementById('vlmLoadStatus');
  const vlmLoadPct = document.getElementById('vlmLoadPct');
  const vlmLoadFill = document.getElementById('vlmLoadFill');
  const vlmPromptInput = document.getElementById('vlmPromptInput');
  const askBtn = document.getElementById('askBtn');
  const quickChipBtns = Array.from(document.querySelectorAll('#quickChips .chip-btn'));
  const vlmIdentityTag = document.getElementById('vlmIdentityTag');
  const vlmLatencyTag = document.getElementById('vlmLatencyTag');
  const vlmAnswer = document.getElementById('vlmAnswer');
  const activityLog = document.getElementById('activityLog');

  let vlmWorker = null;
  let vlmReady = false;
  let vlmBusy = false;
  let vlmDevice = 'wasm';
  let loadedModelId = null;
  let autoScanTimer = null;
  let qaCooldownUntil = 0;
  let voiceEnabled = false;
  let lastSpokenText = '';

  let nextRequestId = 0;
  let activeLoadRequestId = 0;
  let activeAnalyzeRequestId = 0;
  let activeRequestMeta = null;

  function allocateRequestId() {
    nextRequestId += 1;
    return nextRequestId;
  }

  function syncButtons() {
    const { isRunning, isImageMode = false } = getCameraState();
    const hasInput = isRunning || isImageMode;
    const canScan = vlmReady && hasInput && !vlmBusy;
    const canAsk = hasInput && !vlmBusy;
    scanSceneBtn.disabled = !canScan;
    askBtn.disabled = !canAsk;
    vlmPromptInput.disabled = !hasInput;
    autoScanBtn.disabled = !(vlmReady && isRunning);
    quickChipBtns.forEach(btn => { btn.disabled = !canAsk; });
  }

  function updateIdentityLabel() {
    const { name } = getIdentityState();
    vlmIdentityTag.textContent = name ? `Active Identity: ${name}` : 'Active Identity: Unknown Person';
    vlmIdentityTag.style.color = name ? 'var(--green)' : 'var(--muted)';
  }

  function appendActivityLog(text, isQA = false) {
    activityLog.style.display = 'flex';
    const timeStr = new Date().toTimeString().slice(0, 8);
    const item = document.createElement('div');
    item.className = `log-item ${isQA ? 'is-qa' : ''}`;
    item.innerHTML = `<span class="log-time">[${timeStr}]</span><span>${escapeHtml(text)}</span>`;
    activityLog.prepend(item);
    while (activityLog.children.length > 12) {
      activityLog.removeChild(activityLog.lastChild);
    }
  }

  function speakIfEnabled(text) {
    if (!voiceEnabled || !('speechSynthesis' in window)) return;
    if (text.toLowerCase() === lastSpokenText.toLowerCase()) return;
    lastSpokenText = text;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.05;
    window.speechSynthesis.speak(utter);
  }

  function personalizeCaption(rawText, personName) {
    if (!personName) return rawText;
    const trimmed = rawText.trim();
    const replaced = trimmed.replace(
      /^(in this image,?\s*)?((a|the|this)\s+(young\s+|bearded\s+|smiling\s+)?(man|woman|person|guy|individual)|he|she)\b/i,
      personName
    );
    return replaced !== trimmed ? replaced : `${personName} — ${trimmed}`;
  }

  function isPersonQuestion(question, personName) {
    const q = question.toLowerCase();
    if (personName && q.includes(personName.toLowerCase())) return true;
    return /\b(i\s+am|am\s+i|he|she|him|her|person|man|woman|wearing|wear|doing|holding|smiling|looking)\b/i.test(q);
  }

  function tryAnswerFromFaceDB(rawQuestion) {
    const q = rawQuestion.toLowerCase().trim();
    const db = getDB();

    if (/\b(in\s+(the\s+)?(db|database)|enrolled|how\s+many\s+people|list\s+people)\b/i.test(q)) {
      if (db.length === 0) return 'No one is enrolled in the local Face DB yet.';
      const names = db.map(p => `${p.name} (${p.samples.length}/5 poses)`).join(', ');
      return `Enrolled in local DB (${db.length}): ${names}.`;
    }

    if (/\b(my\s+name|who\s+am\s+i|who\s+i\s+am|who\s+is\s+(this|in\s+front|on\s+camera|looking|here)|identify\s+me|do\s+you\s+know\s+me|recognize\s+me)\b/i.test(q)) {
      const { name, sim, pose } = getIdentityState();
      if (name) return `You are ${name} (matched at ${sim}% confidence, ${pose} pose).`;
      return 'You are not matched in the local Face DB yet. Enroll your face in the sidebar on the right.';
    }

    return null;
  }

  function cancelQuestionSession() {
    activeAnalyzeRequestId = 0;
    activeRequestMeta = null;
    vlmBusy = false;
    syncButtons();
  }

  function stopAutoScan() {
    if (autoScanTimer) {
      clearInterval(autoScanTimer);
      autoScanTimer = null;
    }
    autoScanBtn.textContent = 'Auto-Scan: OFF';
    autoScanBtn.classList.remove('active-toggle');
  }

  async function disposeAndTerminateWorker() {
    const worker = vlmWorker;
    if (!worker) return;
    vlmWorker = null;

    const disposeRequestId = allocateRequestId();
    await new Promise((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timeoutId);
        worker.onmessage = null;
        worker.onerror = null;
        try {
          worker.terminate();
        } catch (e) {}
        resolve();
      };

      const timeoutId = setTimeout(finish, 1500);
      worker.onmessage = (ev) => {
        if (ev.data && ev.data.type === 'disposed' && ev.data.requestId === disposeRequestId) {
          finish();
        }
      };
      worker.onerror = finish;

      try {
        worker.postMessage({ type: 'dispose', requestId: disposeRequestId });
      } catch (e) {
        finish();
      }
    });
  }

  function initWorker() {
    const worker = new Worker(new URL('./vlm-worker.js', import.meta.url), { type: 'module' });
    vlmWorker = worker;

    worker.onerror = (err) => {
      if (worker !== vlmWorker) return;
      activeLoadRequestId = 0;
      activeAnalyzeRequestId = 0;
      activeRequestMeta = null;
      vlmReady = false;
      vlmBusy = false;
      loadedModelId = null;
      vlmLoadBar.style.display = 'none';
      vlmBadge.textContent = 'Scene AI Error';
      vlmBadge.style.color = 'var(--red)';
      vlmAnswer.textContent = `Worker error: ${err.message || 'Unexpected crash'}`;
      loadVlmBtn.disabled = false;
      loadVlmBtn.textContent = 'Reload Scene AI';
      modelSelect.disabled = false;
      syncButtons();
    };

    worker.onmessage = (e) => {
      if (worker !== vlmWorker) return;
      const msg = e.data;
      if (!msg) return;

      if (msg.type === 'status') {
        if (msg.requestId !== activeLoadRequestId) return;
        vlmLoadStatus.textContent = msg.text;
      } else if (msg.type === 'progress') {
        if (msg.requestId !== activeLoadRequestId) return;
        vlmLoadPct.textContent = `${msg.pct}%`;
        vlmLoadFill.style.width = `${msg.pct}%`;
        vlmLoadStatus.textContent = `Downloading ${msg.file}...`;
      } else if (msg.type === 'ready') {
        if (msg.requestId !== activeLoadRequestId) return;
        activeLoadRequestId = 0;
        vlmReady = true;
        vlmBusy = false;
        vlmDevice = msg.device;
        loadedModelId = msg.modelId;
        const shortName = msg.modelId.split('/').pop().replace('-Instruct', '');
        vlmLoadBar.style.display = 'none';
        loadVlmBtn.textContent = `Ready (${msg.device.toUpperCase()})`;
        loadVlmBtn.disabled = true;
        modelSelect.disabled = false;
        vlmBadge.textContent = `${shortName} • ${msg.device.toUpperCase()}`;
        vlmBadge.style.color = 'var(--green)';
        vlmPerf.textContent = `${shortName} • ${msg.device.toUpperCase()}`;
        vlmLatencyTag.textContent = 'Ready to scan';
        vlmAnswer.textContent = `${shortName} ready on ${msg.device.toUpperCase()}! Click "Scan Activity", turn on Auto-Scan, or tap a quick question.`;
        syncButtons();
      } else if (msg.type === 'stream') {
        if (msg.requestId !== activeAnalyzeRequestId || !activeRequestMeta) return;
        const partial = (msg.text || '').replace(/^Assistant:\s*/i, '').trimStart();
        if (!partial) return;
        vlmAnswer.textContent = partial;
        hudCaption.textContent = partial;
        hudCaption.style.display = 'block';
        onVlmTelemetry({
          type: 'stream',
          ttftMs: msg.ttftMs,
          chunks: msg.chunks
        });
      } else if (msg.type === 'result') {
        if (msg.requestId !== activeAnalyzeRequestId || !activeRequestMeta) return;
        const meta = activeRequestMeta;
        activeAnalyzeRequestId = 0;
        activeRequestMeta = null;
        vlmBusy = false;

        const rawText = (msg.text || 'Could not describe the scene.').replace(/^Assistant:\s*/i, '').trim();

        if (meta.kind === 'qa') {
          const finalAnswer = meta.aboutPerson
            ? personalizeCaption(rawText, meta.personName)
            : rawText;
          qaCooldownUntil = Date.now() + 6000;
          vlmAnswer.textContent = finalAnswer;
          vlmLatencyTag.textContent = `Live Q&A • ${(msg.elapsedMs / 1000).toFixed(2)}s`;
          hudCaption.textContent = finalAnswer;
          hudCaption.style.display = 'block';
          appendActivityLog(`Q: "${meta.rawQuestion}" → ${finalAnswer}`, true);
          speakIfEnabled(finalAnswer);
        } else {
          const { name } = getIdentityState();
          const cleanText = personalizeCaption(rawText, name);
          vlmAnswer.textContent = cleanText;
          vlmLatencyTag.textContent = `Activity • ${(msg.elapsedMs / 1000).toFixed(2)}s`;
          hudCaption.textContent = cleanText;
          hudCaption.style.display = 'block';
          appendActivityLog(cleanText, false);
          speakIfEnabled(cleanText);
        }
        onVlmTelemetry({
          type: 'result',
          elapsedMs: msg.elapsedMs,
          ttftMs: msg.ttftMs ?? msg.elapsedMs,
          generatedTokens: msg.generatedTokens ?? 0,
          tokensPerSec: msg.tokensPerSec ?? 0,
          device: vlmDevice,
          modelId: loadedModelId
        });
        syncButtons();
      } else if (msg.type === 'error') {
        if (msg.requestId === activeLoadRequestId) {
          activeLoadRequestId = 0;
          activeAnalyzeRequestId = 0;
          activeRequestMeta = null;
          vlmReady = false;
          vlmBusy = false;
          loadedModelId = null;
          vlmLoadBar.style.display = 'none';
          vlmBadge.textContent = 'Scene AI Error';
          vlmBadge.style.color = 'var(--red)';
          vlmAnswer.textContent = `Error: ${msg.error}`;
          loadVlmBtn.disabled = false;
          loadVlmBtn.textContent = 'Load Selected AI';
          modelSelect.disabled = false;
          syncButtons();
        } else if (msg.requestId === activeAnalyzeRequestId) {
          activeAnalyzeRequestId = 0;
          activeRequestMeta = null;
          vlmBusy = false;
          vlmLatencyTag.textContent = 'Scan failed';
          vlmAnswer.textContent = `Error: ${msg.error}`;
          syncButtons();
        }
      }
    };
  }

  async function startVerifiedQuestion(overrideQuestion = null) {
    const { isRunning, isImageMode = false, facingMode } = getCameraState();
    const hasInput = isRunning || isImageMode;
    const source = getMediaSource();
    if (!hasInput || vlmBusy || !isSourceReady(source)) return;

    const rawQuestion = (overrideQuestion !== null ? overrideQuestion : vlmPromptInput.value).trim();
    if (!rawQuestion) {
      if (vlmReady) triggerActivityScan(true);
      return;
    }

    vlmPromptInput.value = '';

    const instantAnswer = tryAnswerFromFaceDB(rawQuestion);
    if (instantAnswer) {
      qaCooldownUntil = Date.now() + 6000;
      vlmAnswer.textContent = instantAnswer;
      vlmLatencyTag.textContent = 'Face DB • Instant (0.00s)';
      hudCaption.textContent = instantAnswer;
      hudCaption.style.display = 'block';
      appendActivityLog(`Q: "${rawQuestion}" → ${instantAnswer}`, true);
      speakIfEnabled(instantAnswer);
      onVlmTelemetry({
        type: 'face-db',
        rawQuestion,
        answer: instantAnswer
      });
      return;
    }

    if (!vlmReady || !vlmWorker) {
      vlmAnswer.textContent = 'Load Scene AI first to answer visual questions (identity questions like "Who am I?" work instantly).';
      return;
    }

    const { name: personName } = getIdentityState();
    const aboutBackground = /\b(background|behind|room|office|surroundings|around)\b/i.test(rawQuestion);
    const aboutPerson = !aboutBackground && isPersonQuestion(rawQuestion, personName);

    let normalizedQ = rawQuestion;
    if (aboutPerson) {
      if (personName) {
        normalizedQ = normalizedQ.replace(new RegExp(`\\b${escapeRegExp(personName)}\\b`, 'gi'), 'the person');
      }
      normalizedQ = normalizedQ.replace(/\bam\s+i\b/gi, 'is the person');
    }

    const prompt = aboutBackground
      ? 'Ignore the person in the foreground. In one short, factual sentence, describe the room, objects, and setting visible in the background behind them.'
      : `Answer this question in one short, complete, factual sentence based only on what is clearly visible: ${normalizedQ}`;

    const requestId = allocateRequestId();
    activeAnalyzeRequestId = requestId;
    activeRequestMeta = {
      requestId,
      kind: 'qa',
      rawQuestion,
      personName,
      aboutPerson
    };
    vlmBusy = true;
    syncButtons();
    vlmAnswer.textContent = `Asking: "${rawQuestion}"...`;
    vlmLatencyTag.textContent = isImageMode ? 'Preparing uploaded frame...' : 'Capturing sharpest frame...';

    try {
      const targetW = (!IS_MOBILE && vlmDevice === 'webgpu') ? 512 : 448;
      const burstCount = isImageMode ? 1 : 3;
      const capture = await captureSharpestFrame(
        source,
        targetW,
        isImageMode ? 'environment' : facingMode,
        () => {
          const st = getCameraState();
          return (st.isRunning || st.isImageMode) && activeAnalyzeRequestId === requestId;
        },
        burstCount,
        getPrivacyMaskBoxes
      );

      const stAfter = getCameraState();
      if (activeAnalyzeRequestId !== requestId || !(stAfter.isRunning || stAfter.isImageMode) || !vlmWorker) {
        if (activeAnalyzeRequestId === requestId) {
          cancelQuestionSession();
        }
        return;
      }

      onVlmTelemetry({
        type: 'frame',
        ...capture,
        prompt,
        rawQuestion,
        device: vlmDevice,
        modelId: loadedModelId
      });

      vlmLatencyTag.textContent = 'Streaming answer...';
      vlmWorker.postMessage({
        type: 'analyze',
        requestId,
        imageDataUrl: capture.imageDataUrl,
        prompt,
        stream: true
      });
    } catch (err) {
      if (activeAnalyzeRequestId === requestId) {
        cancelQuestionSession();
        vlmAnswer.textContent = `Capture error: ${err.message || err}`;
      }
    }
  }

  async function triggerActivityScan(isManual = true) {
    const { isRunning, isImageMode = false, facingMode } = getCameraState();
    const hasInput = isRunning || isImageMode;
    const source = getMediaSource();
    if (!vlmReady || !vlmWorker || !hasInput || vlmBusy || activeAnalyzeRequestId || !isSourceReady(source)) return;

    if (!isManual) {
      if (!isRunning) return;
      if (Date.now() < qaCooldownUntil) return;
      const motion = checkSceneMotion(source);
      onVlmTelemetry({ type: 'motion', ...motion });
      if (!motion.moved) {
        vlmLatencyTag.textContent = 'Scene unchanged • Saving CPU/battery';
        return;
      }
    }

    const requestId = allocateRequestId();
    activeAnalyzeRequestId = requestId;
    activeRequestMeta = { requestId, kind: 'activity' };
    vlmBusy = true;
    syncButtons();

    const prompt = 'Describe what the person in this image is doing right now in one short, factual sentence. Only state what is clearly visible.';
    vlmLatencyTag.textContent = isImageMode
      ? 'Preparing uploaded frame...'
      : (isManual ? 'Capturing sharpest frame...' : 'Motion detected • Scanning...');

    try {
      const targetW = (IS_MOBILE || vlmDevice === 'wasm') ? 384 : 448;
      const burstCount = isImageMode ? 1 : 3;
      const capture = await captureSharpestFrame(
        source,
        targetW,
        isImageMode ? 'environment' : facingMode,
        () => {
          const st = getCameraState();
          return (st.isRunning || st.isImageMode) && activeAnalyzeRequestId === requestId;
        },
        burstCount,
        getPrivacyMaskBoxes
      );

      const stAfter = getCameraState();
      if (activeAnalyzeRequestId !== requestId || !(stAfter.isRunning || stAfter.isImageMode) || !vlmWorker) {
        if (activeAnalyzeRequestId === requestId) {
          cancelQuestionSession();
        }
        return;
      }

      onVlmTelemetry({
        type: 'frame',
        ...capture,
        prompt,
        rawQuestion: 'Activity Scan',
        device: vlmDevice,
        modelId: loadedModelId
      });

      vlmLatencyTag.textContent = 'Streaming activity...';
      vlmWorker.postMessage({
        type: 'analyze',
        requestId,
        imageDataUrl: capture.imageDataUrl,
        prompt,
        stream: true
      });
    } catch (err) {
      if (activeAnalyzeRequestId === requestId) {
        cancelQuestionSession();
        vlmAnswer.textContent = `Capture error: ${err.message || err}`;
      }
    }
  }

  // --- Wire VLM UI Events ---
  modelSelect.addEventListener('change', () => {
    stopAutoScan();
    cancelQuestionSession();
    if (modelSelect.value !== loadedModelId) {
      vlmReady = false;
      loadVlmBtn.disabled = false;
      loadVlmBtn.textContent = 'Load Selected AI';
    } else if (vlmWorker && loadedModelId) {
      vlmReady = true;
      loadVlmBtn.disabled = true;
      loadVlmBtn.textContent = `Ready (${vlmDevice.toUpperCase()})`;
    }
    syncButtons();
  });

  loadVlmBtn.addEventListener('click', async () => {
    const selectedModel = modelSelect.value;
    stopAutoScan();
    cancelQuestionSession();
    vlmReady = false;
    vlmBusy = false;
    loadedModelId = null;
    loadVlmBtn.disabled = true;
    modelSelect.disabled = true;
    vlmLoadBar.style.display = 'block';
    vlmLoadFill.style.width = '0%';
    vlmLoadPct.textContent = '0%';
    vlmLoadStatus.textContent = vlmWorker ? 'Disposing previous model...' : 'Initializing worker...';
    vlmBadge.textContent = 'Scene AI: Loading...';
    vlmBadge.style.color = 'var(--amber)';
    syncButtons();

    const loadRequestId = allocateRequestId();
    activeLoadRequestId = loadRequestId;

    await disposeAndTerminateWorker();
    if (activeLoadRequestId !== loadRequestId) return;

    vlmLoadStatus.textContent = 'Initializing worker...';
    initWorker();
    vlmWorker.postMessage({ type: 'load', requestId: loadRequestId, modelId: selectedModel });
  });

  scanSceneBtn.addEventListener('click', () => triggerActivityScan(true));
  askBtn.addEventListener('click', () => startVerifiedQuestion());
  vlmPromptInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') startVerifiedQuestion();
  });

  quickChipBtns.forEach(btn => {
    btn.addEventListener('click', () => startVerifiedQuestion(btn.dataset.q));
  });

  autoScanBtn.addEventListener('click', () => {
    if (autoScanTimer) {
      stopAutoScan();
    } else {
      resetMotionGate();
      qaCooldownUntil = 0;
      triggerActivityScan(false);
      autoScanTimer = setInterval(() => triggerActivityScan(false), AUTO_SCAN_INTERVAL_MS);
      autoScanBtn.textContent = `Auto-Scan (${AUTO_SCAN_INTERVAL_MS / 1000}s): ON`;
      autoScanBtn.classList.add('active-toggle');
    }
  });

  speakBtn.addEventListener('click', () => {
    voiceEnabled = !voiceEnabled;
    speakBtn.textContent = voiceEnabled ? 'Voice: ON' : 'Voice: OFF';
    speakBtn.classList.toggle('active-toggle', voiceEnabled);
    if (!voiceEnabled && 'speechSynthesis' in window) window.speechSynthesis.cancel();
  });

  return {
    syncButtons,
    updateIdentityLabel,
    stopAutoScan,
    cancelQuestionSession,
    hasActiveQuestion: () => !!(activeRequestMeta && activeRequestMeta.kind === 'qa')
  };
}