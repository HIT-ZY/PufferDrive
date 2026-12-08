# PufferDrive_MoE_Transformer

[![Unit Tests](https://github.com/Emerge-Lab/PufferDrive/actions/workflows/utest.yml/badge.svg)](https://github.com/Emerge-Lab/PufferDrive/actions/workflows/utest.yml)

<img align="left" style="width:260px" src="https://github.com/Emerge-Lab/PufferDrive/blob/main/pufferlib/resources/drive/pufferdrive_20fps_long.gif" width="288px">

**PufferDrive is a fast and friendly driving simulator to train and test RL-based models.**

<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>

---

**Docs**: https://emerge-lab.github.io/PufferDrive

---

### See our 2.0 release video

<a href="https://www.youtube.com/watch?v=LfQ324R-cbE">
  <img src="https://img.youtube.com/vi/LfQ324R-cbE/0.jpg" alt="PufferDrive 2.0" width="300">
</a>

## Installation

Clone the repo
```bash
https://github.com/Emerge-Lab/PufferDrive.git
```

Make a venv (`uv venv`), activate the venv
```
source .venv/bin/activate
```

Inside the venv, install the dependencies
```
uv pip install -e .
```

Compile the C code
```
python setup.py build_ext --inplace --force
```
Run this while your virtual environment is active so the extension is built against the right interpreter.

To test your setup, you can run
```
puffer train puffer_drive
```
See also the [puffer docs](https://puffer.ai/docs.html).


## Quick start

Start a training run
```
puffer train puffer_drive
```

## Dataset

<details>
<summary>Downloading and using data</summary>

### Data preparation

To train with PufferDrive, you need to convert JSON files to map binaries. Run the following command with the path to your data folder:

```bash
python pufferlib/ocean/drive/drive.py
```

### Downloading Waymo Data

You can download the WOMD data from Hugging Face in two versions:

- **Mini dataset**: [GPUDrive_mini](https://huggingface.co/datasets/EMERGE-lab/GPUDrive_mini) contains 1,000 training files and 300 test/validation files
- **Medium dataset**: [10,000 files from the training dataset](https://huggingface.co/datasets/daphne-cornelisse/pufferdrive_train)
- **Large dataset**: [GPUDrive](https://huggingface.co/datasets/EMERGE-lab/GPUDrive) contains 100,000 unique scenes

**Note**: Replace 'GPUDrive_mini' with 'GPUDrive' in your download commands if you want to use the full dataset.

### Additional Data Sources

For more training data compatible with PufferDrive, see [ScenarioMax](https://github.com/valeoai/ScenarioMax). The GPUDrive data format is fully compatible with PufferDrive.
</details>


## Drive model selection

Choose the architecture when training:

```bash
puffer train puffer_drive --model-type mlp
puffer train puffer_drive --model-type lstm
```

Both models share the Drive observation encoder and actor/value heads. With the
default configuration, `mlp` adds `Linear(256, 256) → ReLU → Linear(256, 256) → Tanh`
between the encoder and heads. `lstm` uses the existing single-layer LSTM with
256 input and hidden units. The MLP widths follow `policy.hidden_size`.

`--model-type` overrides `policy_name` and `rnn_name` and sets the training
recurrence flag automatically. Omitting it preserves the INI settings (LSTM by
default). The original feedforward Drive remains available with `--rnn-name None`
and no `--model-type`; it is a different architecture from the new two-layer MLP.

Both feedforward variants always use Tanh before the actor/value heads. This
replaces the final ReLU before the actor/value heads and bounds each input
feature to [-1, 1], including negative values. It does not bound the final action
logits or value prediction. For the original feedforward Drive, the replacement
is at the encoder output; for DriveMLP, it is after the second MLP linear layer.
The LSTM path keeps its original ReLU encoder input and recurrent output.

Both feedforward variants initialize the shared encoder and actor/value linear
layers with orthogonal gain 1 and zero biases, matching the LSTM policy's
initialization. LayerNorm weights remain 1 and biases 0. The two additional MLP
layers retain orthogonal gain sqrt(2). This aligns initialization schemes, not
the exact random weights: the LSTM wrapper still reinitializes its policy.

Use the same selector when evaluating the resulting checkpoint:

```bash
python scripts/evaluate_test.py --checkpoint /path/to/model.pt --model-type mlp
# For an LSTM checkpoint, use --model-type lstm instead.
```

### Sliding-window LSTM

`lstm_seq` uses the same encoder, LSTM parameters, initialization, and actor/value
heads as `lstm`. Each action is predicted from the last N raw observations,
including the current observation. Training and inference both start the LSTM
from zero state for each window and use only its final output. Callers retain
observation history, never a recurrent hidden state.

```bash
puffer train puffer_drive --model-type lstm_seq --sequence-length 8
python scripts/evaluate_test.py --checkpoint /path/to/model.pt --model-type lstm_seq --sequence-length 8
puffer eval puffer_drive --load-model-path /path/to/model.pt --model-type lstm_seq --sequence-length 8
```

N defaults to 8 and is independent of `train.rollout_horizon`. Short histories
repeat the first observation on the left. Each vehicle's history resets on
termination/truncation; environment resets and map changes also clear history.
History survives rollout-batch boundaries and optimizer updates. Use the same
model selector and N when loading a weight-only checkpoint for evaluation.
For older checkpoints trained with a 32-frame window, pass `--sequence-length 32`.

Set `--sequence-chunks` independently of N in training and all evaluation entrypoints:

```bash
puffer train puffer_drive --model-type lstm_seq --sequence-length 16 --sequence-chunks 8
python scripts/evaluate_test.py --checkpoint /path/to/model.pt --model-type lstm_seq --sequence-length 16 --sequence-chunks 4
puffer eval puffer_drive --load-model-path /path/to/model.pt --model-type lstm_seq --sequence-length 16 --sequence-chunks 4
```

The default `--sequence-chunks 0` preserves automatic chunking, with at most
`max(1, train.max_minibatch_size // N)` complete windows per chunk. A positive K
overrides that rule and splits each actual training minibatch, or each inference
observation batch, into K balanced chunks. Sizes differ by at most one; if there
are fewer than K samples, each sample gets its own chunk. `--sequence-chunks 1`
processes the whole batch at once. N must match training when evaluating; the
chunk count may differ and does not change the checkpoint architecture.

For an actual minibatch of 32768 samples, N=16 and K=8 means eight chunks of 4096
complete sequences. The existing `train.minibatch_size` / `train.max_minibatch_size`
rules still determine the actual minibatch and optimizer accumulation schedule;
changing K alone does not change those settings. Training reconstructs windows
on demand, normalizes advantages over the minibatch and weights each chunk's
loss by its sample count before accumulating gradients. Each N-step sequence stays
intact, and clipping/optimizer updates keep their original timing. More chunks
reduce activation memory per call, while observation history and rollout buffers
still occupy memory. The original `lstm` and both feedforward modes are unchanged.

### Fixed-window Transformer

`transformer` uses the same observation windows and PPO chunking as `lstm_seq`:

```bash
puffer train puffer_drive --model-type transformer --sequence-length 8 --sequence-chunks 4
python scripts/evaluate_test.py --checkpoint /path/to/model.pt --model-type transformer --sequence-length 8 --sequence-chunks 4
puffer eval puffer_drive --load-model-path /path/to/model.pt --model-type transformer --sequence-length 8 --sequence-chunks 4
```

The model applies the shared Drive encoder to each frame, adds fixed sinusoidal
positions 0…N−1, and runs a bidirectional Transformer encoder with Pre-LayerNorm,
GELU and zero dropout. A final LayerNorm and Tanh on the last frame feed the shared
actor/value heads. Only these head-input features are bounded to [-1, 1]; logits
and value predictions are not bounded. Attention covers only the current and
past observations in the window. Repeated first frames are valid context, with
no causal or padding mask. Every call recomputes the full window; there is no
recurrent hidden state or KV cache between calls.

The `[transformer]` INI section and the following CLI flags are shared by training
and evaluation:

| Flag | Default |
| --- | --- |
| `--transformer.num-layers` | 1 |
| `--transformer.num-heads` | 4 |
| `--transformer.dim-feedforward` | 512 |

Width comes from `[policy] hidden_size` (default 256) and must be divisible by the
head count. All dimensions must be positive integers. For a different width, use
`--policy.hidden-size` when training or using `puffer eval`, and a matching
`--config` INI with `scripts/evaluate_test.py`. Defaults give 615,516 parameters
for discrete actions, compared with LSTM's 614,236 (about 0.21% more). The shared
encoder and heads use the LSTM initialization; attention/feedforward matrices
use independent Xavier uniform initialization in every layer.

Use the same model type, N, policy dimensions and Transformer structure when
loading weights. `sequence-chunks` may differ between training and evaluation:
0 selects automatic chunking, 1 processes the whole batch, and positive K splits
it into K balanced chunks. All self-play, human replay and WOSAC entrypoints use
these settings. Logs, `trainer_state.pt` and evaluation reports record the model,
window/chunk settings and Transformer dimensions; model `.pt` files remain plain
state dictionaries. Full-window recomputation increases work, and attention
memory grows with N; this model does not guarantee better results or speed.

### Sparse MoETransformer

`--model-type moe_transformer` selects a window Transformer with a top-1
mixture of experts in each feedforward block. Each token represents one
agent at one time step. The router selects one expert per token and scales
its output by that expert's softmax probability. All tokens reach their
selected expert. Each expert uses the configured Transformer feedforward
width and GELU. The attention, window, actor and value heads follow the
fixed-window Transformer described above.

```bash
puffer train puffer_drive --model-type moe_transformer --moe.num-experts 4 --sequence-length 8
python scripts/evaluate_test.py --checkpoint /path/to/moe_model.pt --model-type moe_transformer --moe.num-experts 4 --sequence-length 8 --output-dir ./results/moe_transformer
```

The default is four experts per layer. Supply the training expert count,
Transformer dimensions and window length when evaluating a checkpoint.
Training uses the existing PPO objective. Logs report the fraction of PPO
window tokens routed to each expert since the last log, summed across workers
before normalization (for example, `moe/layer_0/expert_0_fraction`).
Checkpoint metadata and the test report record `num_experts` and `top_k`.

## Visualizer

<details>
<summary>Dependencies and usage</summary>

## Local rendering

To launch an interactive renderer, first build:
```
bash scripts/build_ocean.sh drive local
```

then launch:
```bash
./drive
```
this will run `demo()` with an existing model checkpoint.

## Headless server setup

Run the Raylib visualizer on a headless server and export as .mp4. This will rollout the pre-trained policy in the env.

### Install dependencies

```bash
sudo apt update
sudo apt install ffmpeg xvfb
```

For HPC (There are no root privileges), so install into the conda environment
```bash
conda install -c conda-forge xorg-x11-server-xvfb-cos6-x86_64
conda install -c conda-forge ffmpeg
```

- `ffmpeg`: Video processing and conversion
- `xvfb`: Virtual display for headless environments

### Build and run

1. Build the application:
```bash
bash scripts/build_ocean.sh visualize local
```

2. Run with virtual display:
```bash
xvfb-run -s "-screen 0 1280x720x24" ./visualize
```

The `-s` flag sets up a virtual screen at 1280x720 resolution with 24-bit color depth.

---

> To force a rebuild, you can delete the cached compiled executable binary using `rm ./visualize`.

---

</details>


## Benchmarks

### Distributional realism

We provide a PufferDrive implementation of the [Waymo Open Sim Agents Challenge (WOSAC)](https://waymo.com/open/challenges/2025/sim-agents/) for fast, easy evaluation of how well your trained agent matches distributional properties of human behavior. See documentation [here](https://emerge-lab.github.io/PufferDrive/wosac/).

WOSAC evaluation with random policy:
```bash
puffer eval puffer_drive --eval.wosac-realism-eval True
```

WOSAC evaluation with your checkpoint (must be .pt file):
```bash
puffer eval puffer_drive --eval.wosac-realism-eval True --load-model-path <your-trained-policy>.pt
```

### Human-compatibility

You may be interested in how compatible your agent is with human partners. For this purpose, we support an eval where your policy only controls the self-driving car (SDC). The rest of the agents in the scene are stepped using the logs. While it is not a perfect eval since the human partners here are static, it will still give you a sense of how closely aligned your agent's behavior is to how people drive. You can run it like this:
```bash
puffer eval puffer_drive --eval.human-replay-eval True --load-model-path <your-trained-policy>.pt
```

## Development

<details><summary>Documentation and browser demo</summary>

**Docs**

A browsable documentation site now lives under `docs/` and is configured with mkbooks. To preview locally:
```
brew install mdbook
mdbook serve --open docs
```
Open the served URL to see a local version of the docs.

**Interactive demo**

To edit the browser demo, follow these steps:
- Download [emscripten](https://github.com/emscripten-core/emscripten)
- emscripten install latest
- Activate: `source emsdk/emsdk_env.sh`
- Run `bash scripts/build_ocean.sh drive web`
- This generates a number of `game*` files, move them to `assets/` to include them on the webpage

</details>


## Citation

If you use PufferDrive in your research, please cite:
```bibtex
@software{pufferdrive2025github,
  author = {Daphne Cornelisse* and Spencer Cheng* and Pragnay Mandavilli and Julian Hunt and Kevin Joseph and Waël Doulazmi and Valentin Charraut and Aditya Gupta and Joseph Suarez and Eugene Vinitsky},
  title = {{PufferDrive}: A Fast and Friendly Driving Simulator for Training and Evaluating {RL} Agents},
  url = {https://github.com/Emerge-Lab/PufferDrive},
  version = {2.0.0},
  year = {2025},
}
```
