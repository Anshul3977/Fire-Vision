# Fire-Vision

[![CI](https://github.com/Anshul3977/Fire-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Anshul3977/Fire-Vision/actions/workflows/ci.yml)

Detects fire and smoke in photos and video, tracks how a fire spreads and which way smoke moves, and raises an alert after repeated positive frames. Built by **Anshul Palarpwar**.

**Live demos**

- **In-browser demo (Hugging Face Space):** https://huggingface.co/spaces/ANSHUL3977/fire-vision-demo. The model runs in the browser with ONNX Runtime Web. Nothing is uploaded.
- **REST API (FastAPI + ONNX Runtime on Vercel):** https://fire-vision-anshul.vercel.app ([OpenAPI docs](https://fire-vision-anshul.vercel.app/docs)). Source is `service/`.
- **Flask demo (Render free plan):** [https://fire-vision.onrender.com](https://fire-vision.onrender.com). This hostname is the intended URL for the Blueprint in `render.yaml`. If that name is taken, Render assigns another `onrender.com` host. A free instance sleeps after 15 minutes without a request and takes about a minute to wake.

SMS and call alerts stay off unless Twilio credentials are set on the Render service. The FastAPI and in-browser demos never send them.

## Render free service

`render.yaml` is one web service:

| Setting | Value |
| --- | --- |
| Type | `web` |
| Runtime | `docker` (`./Dockerfile`, context `.`) |
| Plan | `free` (0.1 CPU, 512 MB RAM) |
| Region | `singapore` |
| Health check | `/health` |
| Start | image `CMD`: `python code_web/app.py` |
| Port | Render sets `PORT`. The process binds `0.0.0.0:$PORT` (local default `5000`) |

`/health` returns JSON immediately and does not load the network. No database, disk, worker, or other paid resource is declared. No secret is required. Leave `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE`, and `ALERT_PHONE` empty; they are `sync: false`, so the dashboard can store them later and they never enter git. Empty means demo mode: the SMS and call text is logged, not sent.

### One-time setup

1. In the [Render Dashboard](https://dashboard.render.com), choose **New → Blueprint**.
2. Connect `Anshul3977/Fire-Vision` and select `main` after this change is merged.
3. Confirm the service name `fire-vision`, plan **Free**, region **Singapore**, health check path `/health`.
4. Leave the four Twilio variables empty.
5. Apply the Blueprint. The first boot has to answer `/health` before Render sends traffic.

Free-plan limits that matter here: one instance, no persistent disk, local files wiped on sleep or redeploy, and a 512 MB memory cap. Uploaded clips are deleted after processing. A second clip is refused until the first one finishes.

The root `vercel.json` tells a repo-root Vercel project to skip its build. That project is set to FastAPI, and this Flask app is the Render target. The FastAPI service deploys from `service/` (`service/vercel.json`), locally, or its own Docker image.

## Two runtimes

```mermaid
flowchart LR
  visitor[Browser] -->|sample or short upload| flask[Flask on Render]
  flask --> loop[One decode pass]
  loop --> rules[7-rule fire mask and HSV smoke mask]
  rules --> flow[Farneback optical flow]
  flow --> graphs[4-panel dashboard]
  loop --> yolo[YOLOv8-OBB nano ONNX]
  graphs -->|Socket.IO| visitor
  yolo -->|Socket.IO| visitor
  api[FastAPI in service/] --> letter[Letterbox]
  letter --> dfire[YOLOv8n ONNX fire + smoke]
  dfire --> nms[Decode and class-aware NMS]
```

- **`service/`** is the FastAPI API and the in-browser Space. Inference is ONNX Runtime. The default model is `fire_smoke_dfire.onnx` (fire and smoke boxes). `obb-v1` is the original rotated-box checkpoint.
- **`code_web/`** is the Flask + Socket.IO demo packaged for Render’s free instance. It runs `models/yoloNano.onnx` (YOLOv8n-OBB, class `fire`, imgsz 320), the original seven color rules, and Farneback flow. PyTorch is not in that image. Frames are downscaled to a long edge of 480 px and every 4th frame is processed. One SMS and one call per fire per video; later frames are ignored.

## Results

**D-Fire accuracy.** `fire_smoke_dfire.onnx` is YOLOv8n fine-tuned on 8,000 D-Fire images (12 epochs, CPU) and evaluated on the full D-Fire test split (4,302 images, 5,186 boxes):

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| all | 0.643 | 0.568 | 0.611 | 0.324 |
| smoke | 0.671 | 0.638 | 0.675 | 0.381 |
| fire | 0.614 | 0.498 | 0.547 | 0.267 |

**CPU latency.** 200 iterations after 20 warm-up runs on a shared 8 vCPU Intel Xeon VM. *Pipeline* is letterbox + inference + decode + NMS on a real 960×720 photo.

| Model | Runtime | Input | Threads | Forward p50 / p95 | Pipeline p50 / p95 | Pipeline FPS |
| --- | --- | --- | --- | --- | --- | --- |
| fire_smoke_dfire | ONNX Runtime | 416 | 1 | 29.9 / 34.6 ms | 35.0 / 56.4 ms | 25.7 |
| fire_smoke_dfire | ONNX Runtime | 416 | 4 | 15.7 / 16.8 ms | 18.0 / 21.6 ms | 54.0 |
| fire_smoke_dfire | PyTorch (fused) | 416 | 4 | 23.5 / 29.5 ms | n/a | n/a |
| fire_obb (v1) | ONNX Runtime | 640 | 4 | 42.1 / 44.7 ms | 44.6 / 53.1 ms | 22.9 |
| yoloNano (original) | PyTorch | 640 | 4 | 48.7 / 55.7 ms | n/a | n/a |

Raw numbers are in `service/benchmarks/results/`. Reproduce with `python service/benchmarks/latency.py --threads 1 4 --iters 200`.

**Original OBB training runs** (different dataset; see `notebooks/` and `code_web/static/model_data.json`):

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- |
| YOLO-v8-obb PT v0 | 92.5% | 89.2% | 94.5% | 63.2% |
| YOLO-v8 PT | 90.0% | 83.0% | 89.0% | 55.3% |
| YOLO-v5-NU | 89.9% | 81.1% | 87.2% | 55.2% |

The Render service does not load `yoloSmall.pt` or `yoloFire.pt`.

### What the free CPU actually does

Measured on the Render deploy path (ONNX Runtime, OpenCV, Matplotlib), not on a Render machine:

| Run | Limit | Frames | Wall time | Peak RSS |
| --- | --- | --- | --- | --- |
| Web process serving a browser | dev CPU | 49 | 3.3 s | 237 MB |
| Same pipeline, no HTTP server | none | 49 | 3.1 s | 163 MB |
| cgroup quota, no HTTP server | 512 MB, swap off, 0.1 CPU | 49 | 37.2 s (1.32 fps) | 164 MB |

The 0.1 CPU figure is a quota on a fast development core (`cpu.max = 10000 100000`). Render’s shared core can be slower, so the same 6.7 second sample can take closer to a minute there. The pipeline stops itself at 150 seconds.

PyTorch + Ultralytics on the same `.pt`, one 640×360 frame, imgsz 320, reached **395 MB** RSS before optical flow or the dashboard. That stack is not in the Render image.

## API

```bash
curl -F file=@service/public/samples/forest-burn.jpg https://fire-vision-anshul.vercel.app/api/detect
curl -F file=@service/public/samples/forest-burn-pan.mp4 "https://fire-vision-anshul.vercel.app/api/detect/video?sample_fps=2"
```

| Endpoint | What it does |
| --- | --- |
| `GET /api/health` | Model, classes, input size, runtime |
| `GET /api/models` | Available models (`dfire` default, `obb-v1`) |
| `POST /api/detect` | One image: boxes, labels, confidences, timings |
| `POST /api/detect/video` | Short clip sampled at `sample_fps`; reports when an alert would fire |

```bash
cd service && pip install -r requirements.txt && uvicorn index:app --port 8000
# or
docker build -t fire-vision-api service && docker run -p 7860:7860 fire-vision-api
```

The container listens on `0.0.0.0:$PORT` (`PORT` defaults to `7860` in that image). Health check path is `/api/health`.

## Run the Flask demo locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python code_web/app.py
```

Open http://localhost:5000 and press **Run bundled sample**. Copy `.env.example` only if you want a real Twilio number. Notebook training pins, including PyTorch, are in `requirements-notebooks.txt` and are not what the web image installs.

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `PORT` | Set by Render | HTTP port. The process binds `0.0.0.0:$PORT`. |
| `TWILIO_ACCOUNT_SID` | No | Account SID. All four Twilio vars must be set for a real alert. |
| `TWILIO_AUTH_TOKEN` | No | Auth token. Never commit this. |
| `TWILIO_PHONE` | No | From number, E.164. |
| `ALERT_PHONE` | No | To number, E.164. |
| `FRAME_STRIDE` | No | Process every Nth frame. Blueprint default `4`. |
| `YOLO_IMGSZ` | No | Letterbox size. The exported graph is 320. |
| `MAX_EDGE` | No | Longest side before the masks and the detector. Default `480`. |
| `MAX_UPLOAD_BYTES` | No | Default `8388608` (8 MB). |
| `MAX_DURATION_SEC` | No | Default `15`. |
| `MAX_PROCESS_SEC` | No | Wall-clock cap for one clip. Default `150`. |
| `MAX_VIDEO_FRAMES` | No | Default `450`. |
| `YOLO_CONF` | No | Default `0.35`. |
| `GRAPH_DPI` | No | Default `80`. |

Socket.IO uses the same port as the site. Render’s proxy terminates TLS. The app wraps the stack in Werkzeug’s `ProxyFix` so the handshake sees `https`.

## Tests

Flask demo (Python 3.11):

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check code_web tests
pytest
```

FastAPI service (Python 3.12, separate environment — the pins differ):

```bash
pip install -r service/requirements-dev.txt
pytest service/tests
```

GitHub Actions runs both suites, then builds both Docker images and checks `/health` (Render image, alerts in demo mode, model file present) and `/api/health` plus a real image and clip (service image).

## Layout

```
code_web/           Flask app for the Render free instance
models/             yoloNano.pt, its ONNX export, unused larger checkpoints
samples/            CC BY-SA demo clip
render.yaml         free Docker web service, Singapore
Dockerfile          Render image, no PyTorch
service/            FastAPI + ONNX API, D-Fire model, benchmarks, HF Space
service/tests/      API and detector tests
tests/              Flask pytest
notebooks/          original training notebooks
```

## Sample clip and limits

`samples/sample_fire.mp4` is a 640×360 H.264 copy of [Mountain Forest Fire in Pauri Garhwal District](https://commons.wikimedia.org/wiki/File:Mountain_Forest_Fire_in_Pauri_Garhwal_District.webm) by RachnaChaudhary1, **CC BY-SA 4.0**. Details are in `samples/ATTRIBUTION.md`. Service sample photos are U.S. Fish & Wildlife Service, public domain. D-Fire training data is Venâncio et al., 2022, CC BY 4.0.

The smoke mask keeps low-saturation pixels, so sky and hillside can light up. Alerts on the Flask demo fire on fire detection, not on that mask alone. One visitor at a time. This is not a safety device.

## License note

Application code in this repo is the author’s. The YOLOv8 weights were trained with Ultralytics, which is AGPL-3.0, and Ultralytics treats those weights as AGPL-3.0. The public demos run ONNX exports so they do not import that library. `NOTICE` records that. ONNX Runtime itself is MIT. This is not legal advice.
