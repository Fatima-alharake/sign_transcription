# ASL Recognition - Real-Time American Sign Language Recognition - In Progress
A landmark-based American Sign Language (ASL)  recognition system built on MediaPipe, Temporal Convolutional Networks (TCN), Supervised Contrastive Learning (SupCon), and ONNX Runtime for ultra-low latency pure CPU execution.

---

## System Architecture

```
                  ┌───────────────────────────────────────────────┐
                  │          Live Webcam / Video Frames           │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                  ┌───────────────────────────────────────────────┐
                  │      MediaPipe Holistic Landmark Extractor    │
                  │        (Pose, Left Hand, Right Hand, Face)    │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                  ┌───────────────────────────────────────────────┐
                  │    Landmark Normalisation & Velocity Append   │
                  │           Input Tensor: (B, 64, 366)          │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                  ┌───────────────────────────────────────────────┐
                  │     ONNX Accelerated Model (1.14 ms on CPU)   │
                  └───────────────┬───────────────────────┬───────┘
                                  │                       │
                     (Logits)     │                       │  (L2 Embedding)
                                  ▼                       ▼
                  ┌───────────────────────┐   ┌───────────────────────────┐
                  │ Softmax Probabilities │   │  Metric Retrieval Gallery │
                  │     Top-k Ranking     │   │    (Cosine Similarity)    │
                  └───────────────┬───────┘   └───────────┬───────────────┘
                                  │                       │
                                  └───────────┬───────────┘
                                              ▼
                  ┌───────────────────────────────────────────────┐
                  │        Out-of-Vocabulary (OOV) Filter         │
                  │   (Rejects if Cosine Sim < 0.50 Threshold)    │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                  ┌───────────────────────────────────────────────┐
                  │    Live HUD: Debounced Subtitle Accumulator   │
                  │      Top-3 Candidates Bar + [LR] Tracking     │
                  └───────────────────────────────────────────────┘
```

---

## Free Browser Deployment (Zero Server CPU)

The `docs/` directory contains a 100% client-side web app powered by `@mediapipe/tasks-vision` (HolisticLandmarker) and `onnxruntime-web` running [model.onnx](docs/models/model.onnx) directly in the browser.

### Run Locally
```bash
python -m http.server 8000 -d docs
```
Then open `http://localhost:8000`.

### Deploy for Free
Because all inference runs in the user's browser via WebAssembly, you can host `docs/` with **no server CPU limits**:
- **GitHub Pages:** Repo Settings → Pages → Deploy from branch `main` → `/docs`.
- **Cloudflare Pages / Vercel / Netlify:** Set the publish directory to `docs`.
- **Hugging Face Static Space:** Create a Space with `sdk: static` and upload the contents of `docs/`.

---
