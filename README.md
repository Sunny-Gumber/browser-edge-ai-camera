# Ask Your Camera — Edge Face ID, Scene AI & Privacy Shield

An experimental, 100% browser-based Computer Vision and Vision-Language demo that runs **without any backend server, API keys, or build step**.

I built this to explore and demonstrate what actually happens behind the scenes in modern Edge AI / CCTV analytics—face detection, 68-point facial landmarks, 128-D face embeddings, unknown-face privacy masking, and local Vision-Language Models (SmolVLM) running directly on WebGPU or WebAssembly.

## What It Does

- **Live Camera & Photo Upload:** Works with your front camera, rear camera, or any uploaded image.
- **Multi-Angle Face ID (`localStorage` DB):** Enrolls faces locally across 5 head poses (`Side Left`, `Slight Left`, `Front`, `Slight Right`, `Side Right`), auto-captures missing angles as you turn, and matches using both per-angle Euclidean distance and a cached mean centroid.
- **Real-Time Privacy Blur:** Pixelates unmatched/unknown faces on the live feed *and* masks them inside the frame before it reaches the Vision-Language Model.
- **Local Scene AI (`SmolVLM-256M` / `500M`):** Runs in a dedicated Web Worker via `@huggingface/transformers` (WebGPU `q4` with automatic WASM fallback) and streams answers token-by-token.
- **0 ms Hybrid Query Routing:** Questions like *"Who am I?"* or *"Who is in the DB?"* answer instantaneously from the local Face DB without touching the VLM.
- **Under-the-Hood X-Ray Lab:** Visualizes the live 5-stage pipeline, 68-point facial landmarks + yaw geometry, IoU track continuity, 128-D embedding heatmap (`LIVE 128` vs `DB 128` vs `|DIFF|`), Laplacian sharpness burst scores, motion-gate pixel diff, and VLM prefill/decode speed (`TTFT` and `tok/s`).

## How It Works (Architecture)

Everything runs in two browser threads with zero external API calls for inference:

1. **Main Thread (`js/main.js`, `js/face-db.js`, `js/vision-utils.js`, `js/xray-panel.js`):**
   - Runs `@vladmandic/face-api` (`ssdMobilenetv1` + `faceLandmark68Net` + `faceRecognitionNet`).
   - Tracks face continuity with box IoU (`< 0.25` forces an immediate re-match on face swaps).
   - Stores face descriptors and 120×120 thumbnails in `localStorage` and caches the unnormalized mean centroid in memory.
2. **Web Worker (`js/vlm-worker.js`, `js/vlm-client.js`):**
   - Loads `HuggingFaceTB/SmolVLM-256M-Instruct` (~220 MB) or `SmolVLM-500M-Instruct` (~400 MB) in `q4` precision.
   - Uses `TextStreamer` for live token streaming and `requestId` tracking to drop stale responses.

## Run Locally

Since the app uses ES modules (`<script type="module">`) and a module Web Worker, serve the folder over HTTP (opening `index.html` via `file://` will be blocked by browser CORS):

```bash
python -m http.server 8000
```

Then open `http://localhost:8000` in Chrome or Edge (WebGPU works best on recent Chromium browsers; Firefox/Safari and mobile devices fall back to WASM).

## Deploy to GitHub Pages

There is no `npm install` or build step:

1. Push this repository to GitHub.
2. Go to **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch**, choose `main` and `/ (root)`, and save.

## Project Structure

```text
├── index.html          # App layout, pipeline strip, X-Ray lab markup
├── styles.css          # Responsive dark UI styling
├── js/
│   ├── config.js       # Thresholds, intervals, device/WebGPU profile detection
│   ├── face-db.js      # localStorage persistence, multi-angle + centroid matching
│   ├── vision-utils.js # Head pose yaw, face crops, privacy mask, sharpness & motion gate
│   ├── vlm-worker.js   # Transformers.js WebGPU/WASM worker with TextStreamer & dispose()
│   ├── vlm-client.js   # Hybrid router, requestId concurrency guard, VLM UI controller
│   ├── xray-panel.js   # 68-pt overlay renderer, 128-D heatmap, pipeline & VLM telemetry
│   └── main.js         # Camera/image loop, IoU tracker, enrollment & UI wiring
├── LICENSE
└── README.md
```

## Notes & Practical Trade-offs

- **Unnormalized Centroids:** `face-api` ResNet-34 descriptors are not unit-length (`||v||` is typically ~`1.6–1.7`). Averaging them without L2-normalizing preserves Euclidean distance scale when matching against raw samples.
- **First Load Time:** Face AI models (~6 MB) load quickly; Scene AI (`220–400 MB`) downloads from Hugging Face on first click and is cached by the browser afterward.
- **Browser Storage:** Enrolled faces stay in `localStorage` on your device and are never uploaded anywhere.

## License

[MIT](LICENSE)
