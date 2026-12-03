#!/bin/bash
# Bring the live demo up on omacode, from the Mac, in the repository root:
#   demo/omacode.sh            fetch the VLA episodes' joints, train, deploy, start the screen
# Then: ssh -N -L 8000:localhost:8000 omacode  and open http://localhost:8000
set -euo pipefail
HOST=${HOST:-omacode}
RUNS=g1-demo/out/vla_s300000_n200          # the 200 VLA rollouts (with images) on omacode
DATA=${DATA:-$HOME/Developer/g1-data-vla/vla_s300000_n200}
PY=/home/johd/so101/.venv/bin/python
PYPATH=/home/johd/g1-demo/pydeps:/home/johd/g1-demo/g1-datagen/src:/home/johd/g1-demo:src:demo

echo "1/4 joint data of the VLA episodes (images stay on $HOST)"
ssh "$HOST" "mkdir -p g1-demo/out/vla_joints/episodes && cd $RUNS && $PY -c '
import glob, shutil, numpy as np
for p in sorted(glob.glob(\"episodes/*.npz\")):
    out = \"../vla_joints/\" + p
    with np.load(p) as z:
        np.savez_compressed(out, **{k: z[k] for k in z.files if not k.startswith(\"observation.images\")})
    shutil.copy(p[:-4] + \".json\", out[:-4] + \".json\")
'"
mkdir -p "$DATA" && rsync -a "$HOST:g1-demo/out/vla_joints/" "$DATA/"

echo "2/4 train on them"
uv run train-success-monitor "$DATA/episodes" --out models/vla.joblib --report models/vla-report.json

echo "3/4 code, model and scikit-learn to $HOST"
rsync -a --delete --exclude .venv --exclude .git --exclude mutants --exclude '*_cache' ./ "$HOST:g1-demo/g1-success-monitor/"
if ! ssh "$HOST" "PYTHONPATH=$PYPATH $PY -c 'import sklearn'" 2>/dev/null; then
  wheels=$(mktemp -d)
  python3 -m pip download -q --only-binary=:all: --python-version 312 \
    --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 \
    -d "$wheels" scikit-learn scipy threadpoolctl joblib --no-deps
  scp -q "$wheels"/*.whl "$HOST:g1-demo/wheels/"
  ssh "$HOST" 'cd ~/g1-demo/pydeps && for w in ~/g1-demo/wheels/{scikit_learn,scipy,threadpoolctl,joblib}*.whl; do python3 -m zipfile -e "$w" .; done'
fi

echo "4/4 start the screen as user service g1-demo-screen"
ssh "$HOST" "systemctl --user stop g1-demo-screen 2>/dev/null || true; cd g1-demo/g1-success-monitor && \
  systemd-run --user --unit=g1-demo-screen --collect --working-directory=/home/johd/g1-demo/g1-success-monitor \
  -E PYTHONPATH=$PYPATH -E MUJOCO_GL=egl -E HF_HUB_OFFLINE=1 -E TOKENIZERS_PARALLELISM=false \
  -p StandardOutput=file:/home/johd/g1-demo/screen.log -p StandardError=file:/home/johd/g1-demo/screen.log \
  $PY demo/server.py live --model models/vla.joblib"
echo "running. Stop with: ssh $HOST systemctl --user stop g1-demo-screen"
