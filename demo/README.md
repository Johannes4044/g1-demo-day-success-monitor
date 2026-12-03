# demo/ - the demo-day screen

Not part of the library and not graded: it wires `success_monitor` to a video source and a
browser page. No tests, no strict typing (ruff and mypy skip this folder).

```
simulator + policy --frames--> live.py (EpisodeHook) --> LiveMonitor --> events -+
        +-- renders 4 cameras -> one JPEG -----------------------------> video -+
                                                                     server.py -+-> index.html
```

- `server.py`: stdlib HTTP server. `/` the page, `/video.mjpg` the camera grid (MJPEG),
  `/events` what the monitor says (server-sent events). Binds to 127.0.0.1 only.
- `live.py`: runs episodes in g1-datagen's `TaskWorld` (tray task, scene `tabletop_trays`) with
  any policy, never faster than real time. The front camera is a free MuJoCo camera, so the
  scene is unchanged.
- `index.html`: the TV page. Header says LIVE or REPLAY and which policy drives the robot.

## Live, on omacode (RTX 3080)

`demo/omacode.sh`, run on the Mac in the repository root, does all of it: fetches the joint
data of the 200 VLA episodes, trains `models/vla.joblib` on them, copies code and model over,
adds scikit-learn to `pydeps` if missing, and starts the screen as the user service
`g1-demo-screen`. By hand:

Environment: the shared `~/so101/.venv` (torch, lerobot 0.6.1) used read-only, plus
`~/g1-demo/pydeps` (MuJoCo 3.12, imageio, scikit-learn and what it needs), g1-datagen at
9621bb7 in `~/g1-demo/g1-datagen`, and `~/g1-demo/vla_policy.py` (the v7 checkpoint wrapper).

```bash
cd ~/g1-demo/g1-success-monitor
PYTHONPATH=~/g1-demo/pydeps:~/g1-demo/g1-datagen/src:~/g1-demo:src:demo \
MUJOCO_GL=egl HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
~/so101/.venv/bin/python demo/server.py live --model models/vla.joblib
```

On the Mac: `ssh -N -L 8000:localhost:8000 omacode`, then open http://localhost:8000 full
screen (Chrome: `--kiosk`).

## Live, on a Mac without a GPU (scripted expert)

The scripted expert reads the object's true position; the screen labels it "reference, not
the VLA". Useful to rehearse the screen anywhere.

```bash
PYTHONPATH=src:demo uv run --project ~/Developer/g1-datagen --with scikit-learn --with joblib \
  python demo/server.py live --model models/predictor.joblib --policy g1.data.expert:ScriptedExpert
```

## Replay (fallback, no simulator)

Recorded episodes at their recorded speed. Video comes from the episode's WebP clip
(`eval_policy.py --clips all` writes them to `../clips/`). Only replay episodes the model was
not trained on: the report from `train-success-monitor` lists the held-out ones.

```bash
uv run python demo/server.py replay path/to/episodes --model models/predictor.joblib
```
