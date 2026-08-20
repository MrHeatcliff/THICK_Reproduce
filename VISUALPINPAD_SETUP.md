# Reproducing THICK on VisualPinPad

This guide reproduces the VisualPinPad protocol used by THICK on a fresh Linux
GPU server. It covers the tested software environment, W&B setup, smoke tests,
paper-scale training, monitoring, and resuming interrupted Plan2Explore runs.

## 1. Protocol implemented by this repository

For each of `three`, `four`, and `five`, the pipeline:

1. trains two Plan2Explore initializations (seeds 0 and 1) for 500K environment
   steps each;
2. selects the initialization with the higher mean training return;
3. initializes every downstream replay buffer with the selected 500K-step
   exploration dataset; and
4. trains THICK Dreamer for 1M online environment steps for seeds 0 through 6.

This matches Sec. F.4--F.5 of the THICK supplementary material. VisualPinPad is
a continuing environment with 2,000-step episodes. Discount prediction and
replay end prioritization are disabled by the repository presets.

Important: the full protocol is large. Use at least 100 GB of free disk space.
The setup was validated on an NVIDIA RTX A5000 with 24 GB VRAM. A GPU with at
least 16 GB VRAM is recommended.

## 2. Clone the reproduction repository

```bash
git clone https://github.com/MrHeatcliff/THICK_Reproduce.git
cd THICK_Reproduce
```

## 3. Host prerequisites

The host must have a working NVIDIA driver. CUDA itself is installed inside the
Conda environment; do not install a second system CUDA toolkit just for this
project.

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake bison flex libbz2-dev zlib1g-dev \
  libsqlite3-dev libncurses5-dev libncursesw5-dev liblzma-dev \
  tmux git
```

Verify that the driver sees the GPU:

```bash
nvidia-smi
```

## 4. Create the tested Conda environment

The working environment is intentionally based on Python 3.8. Newer Python
versions are incompatible with several historical TensorFlow, MiniHack, NLE,
and NumPy pins used by the original implementation.

```bash
conda create -n thick python=3.8.20 pip=24.2 -y
conda activate thick

conda install -y -c conda-forge \
  cudatoolkit=11.0.221 cudnn=8.9.2.26 \
  bzip2=1.0.8 bison=3.7.5 flex=2.6.4

python -m pip install \
  setuptools==75.1.0 wheel==0.44.0
python -m pip install -r requirements.txt
```

Why these pins matter:

- `sklearn` was removed from `requirements.txt`; the deprecated PyPI shim now
  aborts installation. The actual package is `scikit-learn`.
- `nevergrad==0.13.0` was removed because it requires NumPy >=1.24, whereas
  TensorFlow 2.4.2 requires the repository's NumPy 1.19.5 stack.
- `keras==2.9.0` was removed because it conflicts with TensorFlow 2.4.2.
- TensorBoard, Google Auth, Cachetools, and GitPython are pinned to versions
  compatible with TensorFlow 2.4 and Python 3.8.
- NLE 0.9.0 builds native code. `libbz2-dev` fixes the `bzlib.h: No such file
  or directory` error; Bison and Flex are also installed explicitly.

If NLE still cannot find BZip2 headers, expose the Conda prefix and retry only
that package before installing the remaining requirements:

```bash
export CMAKE_PREFIX_PATH="$CONDA_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
python -m pip install --no-cache-dir nle==0.9.0
python -m pip install -r requirements.txt
```

## 5. Validate TensorFlow and package versions

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python - <<'PY'
import tensorflow as tf
import gym, minihack, nle, numpy, wandb

print('TensorFlow:', tf.__version__)
print('NumPy:', numpy.__version__)
print('Gym:', gym.__version__)
print('MiniHack:', minihack.__version__)
print('NLE:', nle.__version__)
print('W&B:', wandb.__version__)
print('GPUs:', tf.config.experimental.list_physical_devices('GPU'))
assert tf.config.experimental.list_physical_devices('GPU'), 'TensorFlow cannot see a GPU'
PY
```

Expected core versions:

```text
Python       3.8.20
TensorFlow   2.4.2
CUDA toolkit 11.0.221
cuDNN        8.9.2.26
NumPy        1.19.5
Gym          0.17.2
MiniHack     0.1.5
NLE          0.9.0
W&B          0.15.10
```

If TensorFlow reports missing CUDA libraries, make the Conda library path
persistent for this environment:

```bash
conda env config vars set \
  LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
conda deactivate
conda activate thick
```

## 6. Configure Weights & Biases

Never put an API key in `thick/configs.yaml` or commit it to Git.

Interactive login:

```bash
wandb login
wandb status
```

For a non-interactive server, export the key only in the shell or job manager:

```bash
export WANDB_API_KEY='YOUR_KEY_HERE'
```

The launcher defaults to project `THICK-VisualPinPad`. Override it if needed:

```bash
export WANDB_PROJECT='THICK-VisualPinPad'
```

To test without uploading anything:

```bash
export WANDB_OFFLINE=True
```

## 7. Run the smoke test first

Run all three smoke tests sequentially on one physical GPU (GPU 0 here):

```bash
conda activate thick
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./scripts/smoke_visualpinpad_pipeline.sh three 0
./scripts/smoke_visualpinpad_pipeline.sh four 0
./scripts/smoke_visualpinpad_pipeline.sh five 0
```

All three commands must exit with code 0. Confirm the markers:

```bash
test -f logs/smoke/visualpinpad/three/PASS
test -f logs/smoke/visualpinpad/four/PASS
test -f logs/smoke/visualpinpad/five/PASS
```

## 8. Run the paper-scale protocol on one GPU

The following tmux session runs Three, Four, then Five sequentially on GPU 0.
Disconnecting SSH will not stop it.

```bash
tmux new-session -d -s thick_visualpinpad \
  "source '$CONDA_PREFIX/etc/profile.d/conda.sh' && \
   conda activate thick && \
   cd '$PWD' && \
   export WANDB_PROJECT='THICK-VisualPinPad' && \
   ./scripts/train_visualpinpad_pipeline.sh three 0 && \
   ./scripts/train_visualpinpad_pipeline.sh four 0 && \
   ./scripts/train_visualpinpad_pipeline.sh five 0"
```

Monitor it with:

```bash
tmux attach -t thick_visualpinpad
# Detach without stopping: Ctrl-b, then d
```

Or inspect without attaching:

```bash
tmux capture-pane -pt thick_visualpinpad:0 -S -40
nvidia-smi
```

Run only one task if desired:

```bash
./scripts/train_visualpinpad_pipeline.sh three 0
```

Useful overrides:

```bash
export PINPAD_LOG_ROOT=/data/experiments/visualpinpad
export WANDB_PROJECT=THICK-VisualPinPad
export WANDB_OFFLINE=False
```

For a short integration run, without changing the paper defaults permanently:

```bash
PINPAD_P2E_STEPS=20000 \
PINPAD_TRAIN_STEPS=20000 \
PINPAD_SEEDS='0' \
WANDB_OFFLINE=True \
./scripts/train_visualpinpad_pipeline.sh three 0
```

## 9. Output structure and completion checks

```text
logs/visualpinpad/<three|four|five>/
├── plan2explore/
│   ├── 0/
│   ├── 1/
│   └── selection.txt
├── thick/
│   ├── 0/
│   ├── ...
│   └── 6/
└── .pipeline_complete
```

Each run contains `config.yaml`, `metrics.jsonl`, TensorBoard events,
`variables.pkl`, replay episodes, and a local W&B directory. Completion markers
prevent finished stages from running twice.

```bash
find logs/visualpinpad -name '.training_complete' -o -name '.pipeline_complete'
```

The selected exploration seed and both candidate scores are recorded in:

```bash
cat logs/visualpinpad/three/plan2explore/selection.txt
```

## 10. Resume and troubleshooting

- Re-run the same pipeline command with the same log root. Completed stages are
  skipped. Plan2Explore reloads its replay and `variables.pkl`.
- Prefer tmux so a downstream THICK run is not interrupted mid-stage.
- `No GPU found`: check `nvidia-smi`, `LD_LIBRARY_PATH`, and the TensorFlow GPU
  validation command above.
- `bzlib.h` missing: install `libbz2-dev` and use the NLE retry commands above.
- `ResolutionImpossible` mentioning NumPy and Nevergrad: ensure this repository's
  updated `requirements.txt` is being used; do not add Nevergrad 0.13.
- Error about deprecated `sklearn`: remove the `sklearn` shim and install
  `scikit-learn` as specified by `requirements.txt`.
- W&B authentication failure: run `wandb login --relogin` or set
  `WANDB_API_KEY` in the job environment.
- W&B network outage: set `WANDB_OFFLINE=True`; later run `wandb sync` on the
  corresponding local run directory.

