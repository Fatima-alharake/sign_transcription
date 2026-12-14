"""FastAPI WebSocket server for real-time ASL recognition over ONNX Runtime."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from msl.config import DataConfig
from msl.data.extract import LandmarkExtractor
from msl.infer.realtime import MotionGate, OnnxSignPredictor, SubtitleAccumulator

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_MODEL_DIR = Path(os.getenv("ASL_MODEL_DIR", "checkpoints/wlasl100_tcn_supcon"))
DEFAULT_ASSETS_DIR = Path(os.getenv("ASL_ASSETS_DIR", "assets"))
DEFAULT_HOLISTIC_TASK = os.getenv("ASL_HOLISTIC_TASK", "holistic_landmarker.task")
DEFAULT_FPS = float(os.getenv("ASL_TARGET_FPS", "15.0"))
DEFAULT_OOV_THRESHOLD = float(os.getenv("ASL_OOV_THRESHOLD", "0.50"))

_predictor: OnnxSignPredictor | None = None


def get_predictor() -> OnnxSignPredictor:
    global _predictor
    if _predictor is None:
        onnx_path = DEFAULT_MODEL_DIR / "model.onnx"
        meta_path = DEFAULT_MODEL_DIR / "model.json"
        gallery_path = DEFAULT_MODEL_DIR / "gallery.npz"
        _predictor = OnnxSignPredictor(
            onnx_path=onnx_path,
            metadata_path=meta_path,
            gallery_path=gallery_path if gallery_path.is_file() else None,
            fps=DEFAULT_FPS,
            oov_threshold=DEFAULT_OOV_THRESHOLD,
        )
    return _predictor


@asynccontextmanager
async def lifespan(_: FastAPI):
    onnx_path = DEFAULT_MODEL_DIR / "model.onnx"
    if onnx_path.is_file():
        get_predictor()
    yield


app = FastAPI(title="ASL Live Sign Recognition", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _predictor is not None,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def recognize_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    predictor = get_predictor()
    data_cfg = DataConfig(
        assets_dir=str(DEFAULT_ASSETS_DIR),
        holistic_task=DEFAULT_HOLISTIC_TASK,
    )

    frame_history: deque = deque(maxlen=predictor.window_frames)
    motion_gate = MotionGate()
    subtitles = SubtitleAccumulator()
    started_at = time.monotonic()
    last_timestamp_ms = -1
    frame_index = 0
    last_preds: list[dict[str, Any]] = []
    last_sim: float | None = None
    last_oov = False

    try:
        with LandmarkExtractor(data_cfg) as extractor:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                text_data = message.get("text")
                if text_data is not None:
                    try:
                        cmd = json.loads(text_data)
                    except json.JSONDecodeError:
                        cmd = {}
                    if cmd.get("type") == "clear":
                        subtitles.clear()
                        await websocket.send_json({"subtitle": subtitles.get_text()})
                    continue

                raw_bytes = message.get("bytes")
                if not raw_bytes:
                    continue

                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue

                height, width = bgr.shape[:2]
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int((time.monotonic() - started_at) * 1000),
                )
                last_timestamp_ms = timestamp_ms
                landmarks = extractor.detect_rgb_frame(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    timestamp_ms,
                )

                frame_history.append(landmarks)
                is_active = motion_gate.update(landmarks)
                collecting: str | None = None

                if is_active:
                    if len(frame_history) < predictor.window_frames:
                        collecting = f"{len(frame_history)}/{predictor.window_frames}"
                    elif frame_index % predictor.prediction_interval == 0:
                        preds, max_sim, is_oov = predictor.predict_with_status(
                            list(frame_history),
                            width=width,
                            height=height,
                        )
                        last_sim = max_sim
                        last_oov = is_oov
                        if preds is not None:
                            last_preds = [
                                {"gloss": p.gloss, "confidence": round(p.confidence, 4)}
                                for p in preds
                            ]
                            subtitles.update(
                                [] if is_oov else preds,
                                is_active=True,
                                current_time=time.monotonic(),
                            )
                else:
                    last_preds = []
                    last_sim = None
                    last_oov = False
                    subtitles.update(None, is_active=False, current_time=time.monotonic())

                frame_index += 1
                await websocket.send_json(
                    {
                        "is_active": is_active,
                        "is_oov": last_oov,
                        "similarity": round(last_sim, 3) if last_sim is not None else None,
                        "collecting": collecting,
                        "predictions": last_preds,
                        "subtitle": subtitles.get_text(),
                    }
                )
    except WebSocketDisconnect:
        pass
