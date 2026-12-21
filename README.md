# Inertis

Inertis takes one video of a road crash (CCTV, dashcam or phone) and rebuilds it as a 3D replay. It tracks the vehicles, estimates the road geometry, finds the likely moment of contact, and gives speeds and impact values as ranges. It runs on your own computer, in your browser, and sends nothing to the internet while it processes a video.

It is a research prototype.

## What it does not do

- It does not assign fault, blame or liability.
- It is not validated for use in court or in insurance decisions. Treat every result as a starting point for checking, not a finding.
- It supports four-wheeled vehicles only (car, truck, bus). A crash with a two-wheeler is returned as unsupported.
- It does not always work. When the video is too poor, it says so instead of giving a number.

## What is not in this repository

- **Detector weights and ranker file.** These two files come from the team and are not included. The app starts without them, but it cannot process a video.
- **Data.** No video, image or dataset is included. In particular, no ACCIDENT data is included.

## What you need

- Windows 10 or 11 (tested on Windows 11)
- Python 3.13, 64-bit
- Git (some packages are installed from GitHub)
- Google Chrome or Microsoft Edge (draws the 3D pictures and the PDF report)
- About 5 GB of free disk space, and 8 GB of memory or more

No graphics card is needed. Everything runs on the CPU.

## Install

Open PowerShell in the project folder and run these one at a time:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check that it works. The tests need no data and no weights:

```powershell
.venv\Scripts\python.exe -m pytest
```

Download the public MoGe-2 depth model once (about 1.3 GB). The app blocks network access while it processes a video, so this must be done before the first run:

```powershell
.venv\Scripts\python.exe scripts\download_models.py
```

Ask the team for the two private files and put them exactly here:

```text
models\yolo26m_detrac\best.pt
models\stage8_ranker_v2.json
```

## Run

```powershell
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser, choose **New case**, and add an `.mp4` file of up to 60 seconds from a fixed camera. To stop the app, press Ctrl+C in PowerShell.

Close other programs first. The detector runs in PyTorch and takes seconds per frame on a laptop CPU, so even a short clip can take many minutes. This is slower than the ONNX mode used for the timing in the paper.

If a model file is missing, the app tells you which one when you start a case.

## Result labels

Each case gets one of three labels: no quality flags, flagged, or not reconstructed. No 3D replay or speed is shown for a case that was not reconstructed.

## Before you commit

Turn on the commit check once in your copy. It refuses videos, images, weights, archives, files over 10 MB and text that looks like a key:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_hooks.ps1
```

Never commit videos, weights or labels.

## Folders

| Folder | What is in it |
| --- | --- |
| `app/` | Local web server, job runner, pages and 3D viewer |
| `src/inertis/` | The pipeline: detection, tracking, calibration, contact detection, physics, replay, report |
| `src/inertis_research/` | Optional code: simulator, ranker training, classical baseline, evaluation, speed validation |
| `config/` | All settings. Values marked ASSUMPTION are not measured |
| `schemas/` | Format of the files passed between steps |
| `scripts/` | Model download and commit check setup |
| `tests/` | Unit tests |

Some comments name a numbered "decision" or "stage". These refer to the team's design notes, which are not included.

The app does not use the optional code. To run it, first install the project with `.venv\Scripts\python.exe -m pip install --no-deps -e .`, then point the files in `config\research\` at your own labelled data.

## Team

| Member | Role |
| --- | --- |
| Vattikuti Uday Kiran | Team lead. Stage 8 collision reasoning (the core decision step), pipeline integration, evaluation and audit protocol, final release. |
| Manepalli Naga Sai Sitaram | Vehicle detector |
| Pilla Purushottam | Tracking |
| Geddam Sai Praneeth | Calibration, physics, speed validation |
| Yalamarthi Sai Nikhilesh | Simulation, ranker training, baselines |
| Kandregula Mourya Mani Deep | App, 3D viewer, replay, report, vehicle models |

Mentor: Dr. Harpreet Kaur

## Third-party parts

The vehicle models, the Inter font and three.js keep their own licences, stored next to them in `app/static/`.
