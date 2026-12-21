# Ownership

Every file has exactly one owner. Ask the owner before you change their files. Shared files need the team lead's agreement.

| Owner | Part | Files |
| --- | --- | --- |
| Vattikuti Uday Kiran | Team lead. Stage 8 collision reasoning (the core decision step), pipeline integration, evaluation and audit protocol, final release. | 26 |
| Manepalli Naga Sai Sitaram | Vehicle detector | 6 |
| Pilla Purushottam | Tracking, video reading, trajectories | 14 |
| Geddam Sai Praneeth | Calibration, physics, speed validation | 18 |
| Yalamarthi Sai Nikhilesh | Simulation, ranker training, baselines | 11 |
| Kandregula Mourya Mani Deep | App, 3D viewer, replay, report, vehicle models | 99 |
| Shared (base) | README, setup, shared settings, file formats, shared tests | 29 |

Mentor: Dr. Harpreet Kaur (owns no files).

## Vattikuti Uday Kiran

- `src/inertis/stage8/*`
- `src/inertis/run_pipeline.py`
- `src/inertis_research/evaluation/*`
- `config/research/real_eval.yaml`
- `config/research/sim_eval.yaml`
- `tests/stage8/*`
- `tests/research/test_scoring.py`
- `tests/research/test_real_batch.py`

## Manepalli Naga Sai Sitaram

- `src/inertis/detect/__init__.py`
- `src/inertis/detect/yolo_track.py`
- `src/inertis/detect/rescue.py`
- `tests/detector/*`

## Pilla Purushottam

- `src/inertis/detect/tracks.py`
- `src/inertis/detect/annotate.py`
- `src/inertis/traj/*`
- `src/inertis/io/*`
- `src/inertis/run_stage1.py`
- `config/trackers/*`
- `tests/tracking/*`

## Geddam Sai Praneeth

- `src/inertis/geometry/*`
- `src/inertis/stage9/*`
- `src/inertis_research/speed/*`
- `config/research/speed_validation.yaml`
- `tests/physics/*`

## Yalamarthi Sai Nikhilesh

- `src/inertis_research/simulation/*`
- `src/inertis_research/ranker/*`
- `src/inertis_research/baselines/*`
- `tests/research/test_ranker.py`

## Kandregula Mourya Mani Deep

- `app/*`
- `src/inertis/replay/*`
- `src/inertis/report/*`
- `src/inertis/display/*`
- `src/inertis/run_replay.py`
- `config/app.yaml`
- `config/display.yaml`
- `config/replay.yaml`
- `config/report.yaml`
- `config/viewer.yaml`
- `tests/app/*`

## Shared (base)

- `README.md`
- `OWNERSHIP.md`
- `.gitignore`
- `.gitattributes`
- `.githooks/*`
- `requirements.txt`
- `pyproject.toml`
- `scripts/*`
- `schemas/*`
- `config/pipeline.yaml`
- `config/physics.yaml`
- `config/final_pipeline.yaml`
- `src/inertis/__init__.py`
- `src/inertis/config.py`
- `src/inertis_research/__init__.py`
- `tests/conftest.py`
- `tests/test_schemas.py`
- `tests/test_commit_check.py`
