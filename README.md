# Inertis

**Turns one CCTV video of a road crash into a 3D replay, with speeds and impact time given as ranges.**

![Inertis demo: a CCTV video on the left, the 3D crash replay on the right](docs/media/inertis_demo.gif)

Demo video (90 s): https://drive.google.com/file/d/10blwcLYITaQr5XoPrxUW3WkBbjKzGTXW/view?usp=sharing

![The Inertis app: 3D replay beside the original video, with estimated speeds for each vehicle](docs/media/inertis_app.png)

The crash in the demo is simulated and was made by the team. The speeds shown are estimates.

## What it does

- Takes one `.mp4` video of up to 60 seconds from a fixed camera.
- Finds and tracks the vehicles, works out the road geometry, and finds the likely moment and place of contact.
- Estimates speeds before and after the impact. Every estimate is a range, not a single number.
- Shows a 3D replay in the browser, beside the original video, and writes a PDF report.
- Runs on your own computer and sends nothing to the internet while it processes a video.

## What it does not do

- It does not assign fault, blame or liability.
- It is a research prototype. It is not validated for use in court or in insurance decisions.
- It supports four-wheeled vehicles only (car, truck, bus).
- It does not always work. When the video is too poor, it says so instead of giving a number.

## Architecture

A video goes through six stages. The result is a 3D replay and a report.

```mermaid
flowchart LR
    V([CCTV video]) --> A[Stage 1: Check<br/>video quality]
    A --> B[Stage 2: Track<br/>vehicles]
    B --> C[Stage 3: Calibrate<br/>camera and road]
    C --> D[Stage 4: Map<br/>paths in metres]
    D --> E[Stage 5: Detect<br/>collision]
    E --> F[Stage 6: Estimate<br/>speeds]
    F --> R([3D replay and report])
```

| Folder | What it holds |
| --- | --- |
| `src/inertis/io/` | Video reading and quality checks (stage 1) |
| `src/inertis/detect/` | Vehicle detector and tracking (stage 2) |
| `src/inertis/geometry/` | Automatic camera and road calibration (stage 3) |
| `src/inertis/traj/` | Vehicle paths in metres (stage 4) |
| `src/inertis/stage8/` | Collision detection (stage 5) |
| `src/inertis/stage9/` | Impact physics and speed estimates (stage 6) |
| `src/inertis/replay/`, `report/`, `display/` | 3D replay data, PDF report and viewer settings |
| `src/inertis_research/` | Optional code: simulator, ranker training, classical baseline, evaluation, speed validation |
| `app/` | Local web server, job runner, pages and 3D viewer |
| `config/` | All settings. Values marked ASSUMPTION are not measured |
| `schemas/` | Format of the files passed between stages |
| `scripts/` | Model download and commit check setup |
| `tests/` | Unit tests |

The code uses the team's own stage numbers, so `stage8` is collision detection and `stage9` is impact physics.

## Install

You need:

- Windows 10 or 11 (tested on Windows 11)
- Python 3.13, 64-bit
- Git
- Google Chrome or Microsoft Edge, for the 3D pictures and the PDF report
- About 5 GB of free disk space and at least 8 GB of memory

No graphics card is needed. Everything runs on the CPU.

**1. Install the packages.** Open PowerShell in the project folder and run these one at a time:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Download the public MoGe-2 depth model** (about 1.3 GB, once only):

```powershell
.venv\Scripts\python.exe scripts\download_models.py
```

**3. Add the two team files.** The detector weights and the ranker file are not in this repository. Ask the team for them and put them here:

```text
models\yolo26m_detrac\best.pt
models\stage8_ranker_v2.json
```

## Run

```powershell
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, choose **New case** and add your video. To stop the app, press Ctrl+C in PowerShell.

The app starts without the model files, but it cannot process a video until they are in place. It tells you which one is missing.

Close other programs first. The detector can take seconds per frame on a laptop CPU, so even a short clip can take several minutes.

Each case gets one of three labels: no quality flags, flagged, or not reconstructed. No 3D replay or speed is shown for a case that was not reconstructed.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

The tests need no data and no model files.

## Results

- **Finding the crash is still hard.** On 115 real two-vehicle crash videos kept aside for one final test, Inertis got the event, the time and the place all right in 21 (18%). In a separate group of night or rain videos it was 3 of 29. In the first group it also reported a two-vehicle collision in 9 of 29 single-vehicle crashes (31%).
- **Speed is closer on ordinary traffic.** On two public datasets with measured speeds, the median error was about 5 km/h (229 vehicles) and 12 km/h (35 vehicles). The true speed was inside the given range for 62% and 97% of them. The second set has much wider ranges.

Treat every result as a starting point for checking, not a finding.

No ACCIDENT data is included in this repository, and no other dataset either.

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

## Contributing

[OWNERSHIP.md](OWNERSHIP.md) lists who looks after each file. Turn on the commit check once in your copy:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_hooks.ps1
```

It refuses videos, weights, archives, files over 10 MB and text that looks like a key. The only pictures it accepts are the logos and the demo media in `docs/media/`.

The vehicle models, fonts and three.js keep their own licences, stored next to them in `app/static/`.
