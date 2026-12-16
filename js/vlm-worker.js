import {
  AutoProcessor,
  AutoModelForVision2Seq,
  RawImage,
  TextStreamer,
  env
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';

env.allowLocalModels = false;

let processor = null;
let model = null;
let activeDevice = 'wasm';

async function detectWebGPU() {
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      return !!adapter;
    }
  } catch (e) {}
  return false;
}

async function disposeCurrentModel() {
  const prevModel = model;
  model = null;
  processor = null;
  if (prevModel && typeof prevModel.dispose === 'function') {
    try {
      await prevModel.dispose();
    } catch (err) {
      console.warn('Model dispose warning:', err);
    }
  }
}

self.onmessage = async (event) => {
  const { type, requestId = 0, modelId, imageDataUrl, prompt, stream = false } = event.data;

  if (type === 'dispose') {
    await disposeCurrentModel();
    self.postMessage({ type: 'disposed', requestId });
    return;
  }

  if (type === 'load') {
    const fileProgress = new Map();
    const progressCallback = (p) => {
      if (p.status === 'progress' && p.file) {
        fileProgress.set(p.file, { loaded: p.loaded || 0, total: p.total || 1 });
        let sumLoaded = 0;
        let sumTotal = 0;
        for (const v of fileProgress.values()) {
          sumLoaded += v.loaded;
          sumTotal += v.total;
        }
        const pct = Math.min(100, Math.round((sumLoaded / Math.max(1, sumTotal)) * 100));
        self.postMessage({ type: 'progress', requestId, pct, file: p.file });
      }
    };

    const shortName = modelId.split('/').pop();
    const canTryWebGPU = await detectWebGPU();

    try {
      await disposeCurrentModel();

      processor = await AutoProcessor.from_pretrained(modelId, {
        progress_callback: progressCallback
      });

      if (canTryWebGPU) {
        try {
          self.postMessage({ type: 'status', requestId, text: `Loading ${shortName} on WEBGPU (fast q4)...` });
          model = await AutoModelForVision2Seq.from_pretrained(modelId, {
            dtype: {
              embed_tokens: 'fp16',
              vision_encoder: 'q4',
              decoder_model_merged: 'q4'
            },
            device: 'webgpu',
            progress_callback: progressCallback
          });
          activeDevice = 'webgpu';
        } catch (gpuErr) {
          self.postMessage({ type: 'status', requestId, text: `WebGPU unavailable -> loading ${shortName} on CPU/WASM...` });
          model = await AutoModelForVision2Seq.from_pretrained(modelId, {
            dtype: {
              embed_tokens: 'fp32',
              vision_encoder: 'q4',
              decoder_model_merged: 'q4'
            },
            device: 'wasm',
            progress_callback: progressCallback
          });
          activeDevice = 'wasm';
        }
      } else {
        self.postMessage({ type: 'status', requestId, text: `Loading ${shortName} on CPU/WASM...` });
        model = await AutoModelForVision2Seq.from_pretrained(modelId, {
          dtype: {
            embed_tokens: 'fp32',
            vision_encoder: 'q4',
            decoder_model_merged: 'q4'
          },
          device: 'wasm',
          progress_callback: progressCallback
        });
        activeDevice = 'wasm';
      }

      self.postMessage({ type: 'ready', requestId, device: activeDevice, modelId });
    } catch (err) {
      self.postMessage({ type: 'error', requestId, error: err.message || String(err) });
    }
    return;
  }

  if (type === 'analyze') {
    if (!processor || !model) {
      self.postMessage({ type: 'error', requestId, error: 'Scene AI is not loaded yet.' });
      return;
    }
    try {
      const t0 = performance.now();
      const image = await RawImage.fromURL(imageDataUrl);
      const messages = [
        {
          role: 'user',
          content: [
            { type: 'image' },
            { type: 'text', text: prompt }
          ]
        }
      ];

      const text = processor.apply_chat_template(messages, {
        add_generation_prompt: true
      });

      const inputs = await processor(text, [image], {
        do_image_splitting: false
      });

      let streamedText = '';
      let firstTokenMs = null;
      let streamedChunks = 0;
      const streamer = stream && processor.tokenizer
        ? new TextStreamer(processor.tokenizer, {
            skip_prompt: true,
            skip_special_tokens: true,
            callback_function: (chunk) => {
              if (!chunk) return;
              if (firstTokenMs === null) {
                firstTokenMs = Math.round(performance.now() - t0);
              }
              streamedChunks += 1;
              streamedText += chunk;
              self.postMessage({
                type: 'stream',
                requestId,
                chunk,
                text: streamedText,
                ttftMs: firstTokenMs,
                chunks: streamedChunks
              });
            }
          })
        : undefined;

      const generatedIds = await model.generate({
        ...inputs,
        max_new_tokens: 45,
        do_sample: false,
        ...(streamer ? { streamer } : {})
      });

      const promptLen = inputs.input_ids.dims.at(-1);
      const totalLen = generatedIds.dims.at(-1);
      const generatedTokens = Math.max(0, totalLen - promptLen);

      const output = processor.batch_decode(
        generatedIds.slice(null, [promptLen, null]),
        { skip_special_tokens: true }
      );

      const elapsedMs = Math.round(performance.now() - t0);
      const effectiveTtftMs = firstTokenMs ?? elapsedMs;
      const decodeMs = Math.max(1, elapsedMs - effectiveTtftMs);
      const decodeTokens = generatedTokens > 1 && firstTokenMs !== null ? (generatedTokens - 1) : generatedTokens;
      const tokensPerSec = decodeTokens > 0
        ? Number(((decodeTokens / (generatedTokens > 1 && firstTokenMs !== null ? decodeMs : Math.max(1, elapsedMs))) * 1000).toFixed(1))
        : 0;

      self.postMessage({
        type: 'result',
        requestId,
        text: (output[0] || streamedText || '').trim(),
        elapsedMs,
        ttftMs: effectiveTtftMs,
        decodeMs,
        generatedTokens,
        tokensPerSec
      });
    } catch (err) {
      self.postMessage({ type: 'error', requestId, error: err.message || String(err) });
    }
  }
};