<p align="center">
  <img src=".assets/vita.png" alt="VITA" />
</p>

# 🌊 VITA: Vision-to-Action Flow Matching Policy

This repository provides the official implementation of the paper **VITA: Vision-to-Action Flow Matching Policy** (ICLR 2026).

**VITA** is a **noise-free, conditioning-free** policy learning framework that learns visuomotor policies by directly mapping latent images to latent actions.

VITA achieves state-of-the-art performance and precision, while significantly reducing time and space overheads, and speeds up convergence compared to conventional methods. Furthermore, VITA naturally learns action-centric visual representations, thereby closely aligning latent manifolds of vision and action. Such inductive bias enables MLP-only architectures to achieve strong performance.

> **✨ Accepted to ICLR 2026!**

<p align="center">
  <img src="https://img.shields.io/badge/ICLR-2026-5B5EA6.svg" alt="ICLR 2026">
  <a href="https://ucd-dare.github.io/VITA/"><img src="https://img.shields.io/badge/Project%20Page-%F0%9F%94%8D-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2507.13231"><img src="https://img.shields.io/badge/arXiv-2507.13231-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2507.13231"><img src="https://img.shields.io/badge/PDF-%F0%9F%93%84-blue" alt="PDF"></a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License">
</p>

---

<p align="center">
  <img src="https://raw.githubusercontent.com/ucd-dare/VITA/refs/heads/gh-pages/static/videos/vita_anim.gif" width="100%" />
</p>

---


> \[!NOTE\]
> - **Jan 2026** Accepted to ICLR 2026.
> - **Dec 2025** ArXiv updated to V3 which includes several new real-world tasks and more discussions.
> - **Nov 2025:** We have integrated our `VITA` and Diffusion Transformer implementation into [RoboVerse](https://github.com/RoboVerseOrg/RoboVerse) [PR#580](https://github.com/RoboVerseOrg/RoboVerse/pull/580).
> - **Oct 2025:** Code released. ArXiv updated to V2.
> - **July 2025** Paper on ArXiv.

---

## 🚀 Getting Started

This section covers installation, dataset preprocessing, and training.

* **Policy and training:** `./flare`
* **Simulation:** [AV-ALOHA](https://soltanilara.github.io/av-aloha/) tasks (`gym-av-aloha`) and [Robomimic](https://robomimic.github.io/) tasks (`gym-robomimic`)
* **Datasets:** Built on [LeRobot](https://github.com/huggingface/lerobot) Hugging Face formats, with optimized preprocessing into offline Zarr for faster training

---

### 🔧 Setup


> \[!IMPORTANT\]
> - Please follow the instructions below in order when setting up the environment. Otherwise, certain package versions may reduce numerical precision. The setup has been successfully tested on NVIDIA A100, H200, and RTX 4090 GPUs.

```bash
git clone git@github.com:ucd-dare/VITA.git
cd VITA
conda create --name vita python==3.10.18
conda activate vita
conda install cmake
# Install LeRobot dependencies
pip install -e ./lerobot
# Install ffmpeg for dataset processing
conda install -c conda-forge ffmpeg
# Install VITA
pip install -e .
pip install -r requirements.txt
```

Set the dataset storage path:

```bash
echo 'export FLARE_DATASETS_DIR=<PATH_TO_VITA>/gym-av-aloha/outputs' >> ~/.bashrc
# Reload bashrc
source ~/.bashrc
conda activate vita
```

Install benchmark dependencies for AV-ALOHA and/or Robomimic as needed:


```bash
# AV-ALOHA
pip install -e ./gym-av-aloha
pip install -e ./gym-robomimic
# Robomimic
```

---

### 📦 Dataset Preprocessing

Our dataloaders extend [LeRobot](https://github.com/huggingface/lerobot), converting datasets into offline zarr format for faster training. We host datasets on HuggingFace. To list available datasets:

```bash
cd gym-av-aloha/scripts
python convert.py --ls
```

As of Sept 2025, available datasets include:

```yaml
- iantc104/av_aloha_sim_cube_transfer
- iantc104/av_aloha_sim_thread_needle
- iantc104/av_aloha_sim_pour_test_tube
- iantc104/av_aloha_sim_slot_insertion
- iantc104/av_aloha_sim_hook_package
- iantc104/robomimic_sim_square
- iantc104/robomimic_sim_can
- lerobot/pusht
```

Convert a HuggingFace dataset (conversion may take >10 minutes) to offline zarr datasets. For example:

```bash
# Replace the dataset flag to use other tasks...

# AV-ALOHA
python convert.py -r iantc104/av_aloha_sim_thread_needle
python convert.py -r iantc104/av_aloha_sim_cube_transfer
python convert.py -r iantc104/av_aloha_sim_hook_package
...

# Robomimic
python convert.py -r  iantc104/robomimic_sim_square
python convert.py -r iantc104/robomimic_sim_can
...
```

Datasets will be stored in `./gym-av-aloha/outputs`.

---

### 📊 Logging

We use [WandB](https://wandb.ai/) for experiment tracking. Log in with `wandb login`, then set your entity in `./flare/configs/default_policy.yaml` (or append `wandb.entity=YOUR_ENTITY_NAME` to the training command):

```yaml
wandb:
  entity: "YOUR_WANDB_ENTITY"
```

We log: offline validation results, online simulator validation results, as well as visualizations of the ODE denoising process, which helps interpret how action trajectories evolve during ODE solving using different algorithms.

`Example:` VITA learns action-centric visual representations: visual latents can be directly decoded by the action decoder into smooth action trajectories. The closely aligned manifolds of vision and action explain why MLP suffcies for VITA, while conventional flow matching may struggle to transport from an unstructured Gaussian to a structured action space.

<p align="center">
  <img src="https://raw.githubusercontent.com/ucd-dare/VITA/refs/heads/gh-pages/static/images/denoising.png" alt="VITA denoising" />
</p>

---

### 🏋️ Training

```bash
python flare/train.py policy=vita task=hook_package session=test
```

* Use `session` to name checkpoints/logs (and WandB runs).
* Default config: `./flare/configs/default_policy.yaml`
* Policy config: `./flare/configs/policy/vita.yaml`
* Task config: `./flare/configs/task/hook_package.yaml`
* These override defaults when specified, e.g. `policy=vita task=hook_package`.

Override flags as needed:

```bash
# Example 1: Use a specific GPU
python flare/train.py policy=vita task=hook_package session=test device=cuda:2

# Example 2: Change online validation frequency and episodes
python flare/train.py policy=vita task=hook_package session=test \
  val.val_online_freq=2000 val.eval_n_episodes=10

# Example 3: Run an ablation
python flare/train.py policy=vita task=hook_package session=ablate \
  policy.vita.decode_flow_latents=False wandb.notes=ablation
```

#### 🎮 Available Tasks

Available task configs are located in ./flare/config/tasks. To launch training with a specific task, set the `task` flag (e.g., `task=cube_transfer` to load `cube_transfer.yaml`).

```yaml
# AV-ALOHA tasks
cube_transfer
hook_package
pour_test_tube
slot_insertion
thread_needle
# Robomimic
robomimic_can
robomimic_square
# PushT
pusht
```

---

<p align="center">
  <img src=".assets/rollout.png" alt="VITA rollout" />
</p>

---

## 🌐 Links

* 🧪 [Project Page](https://ucd-dare.github.io/VITA/)
* 📄 [arXiv Paper](https://arxiv.org/abs/2507.13231)
* 📑 [PDF](https://arxiv.org/pdf/2507.13231)

We gratefully acknowledge open-source codebases that inspired VITA:
[AV-ALOHA](https://soltanilara.github.io/av-aloha/), [Robomimic](https://robomimic.github.io/), [LeRobot](https://github.com/huggingface/lerobot),  [CrossFlow](https://github.com/qihao067/CrossFlow) ([Qihao Liu](https://qihao067.github.io/))!

---

## 📖 Citation

```bibtex
@article{gao2025vita,
  title={VITA: Vision-to-Action Flow Matching Policy},
  author={Gao, Dechen and Zhao, Boqi and Lee, Andrew and Chuang, Ian and Zhou, Hanchu and Wang, Hang and Zhao, Zhe and Zhang, Junshan and Soltani, Iman},
  journal={arXiv preprint arXiv:2507.13231},
  year={2025}
}

@misc{zhao2026vitawammanifoldalignedworldactionmodeling,
  title={VITA-WAM: Manifold-Aligned World-Action Modeling for Real-Time Robot Control},
  author={Boqi Zhao and Dechen Gao and Hanchu Zhou and Hang Wang and Junshan Zhang},
  year={2026},
  eprint={2611.31195},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.31195},
}
```

---
