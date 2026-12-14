# Deployment Guide ($0 Forever / Scale-to-Zero)

This app runs **FastAPI + ONNX Runtime CPU + MediaPipe** in a slim Docker container (no PyTorch or CUDA), so it wakes up quickly and stays within free tiers.

> **Before deploying**: ensure `checkpoints/wlasl100_tcn_supcon/` contains `model.onnx`, `model.json`, and `gallery.npz`. The `Dockerfile` automatically downloads `assets/holistic_landmarker.task` during the image build.

---

## Option 1: Hugging Face Spaces (Recommended — $0 Forever, No Credit Card)

- Free forever, **no credit card required**, **zero risk of surprise bills**.
- Sleeps after ~48 hours of inactivity; wakes up in ~5–15 seconds from the prebuilt Docker image.

1. Create a new **Space** on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker (Blank)** as the SDK.
2. Push this repo to your Space's git remote (making sure `checkpoints/wlasl100_tcn_supcon/{model.onnx,model.json,gallery.npz}` are included).
3. In the Space's `README.md` frontmatter, set `app_port: 8000` (HF Spaces will route traffic to port `8000` automatically).

---

## Option 2: Render Free Tier ($0 Forever, No Credit Card)

- Free forever for Docker Web Services; sleeps after 15 minutes of inactivity and wakes up on request (~10–25s).
- Automatically sets `PORT`, which `Dockerfile` reads via `${PORT:-8000}`.

1. Push the repo (with the 3 inference files in `checkpoints/wlasl100_tcn_supcon/`) to GitHub.
2. On [render.com](https://render.com), create **New → Web Service**, connect your repo, select **Docker**, and choose the **Free** plan.

---

## Option 3: Local Docker

```bash
docker build -t asl-recognition .
docker run -p 8000:8000 asl-recognition
```

Open `http://localhost:8000` in your browser.
