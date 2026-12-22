<h1 align="center">SoftCache</h1>
<h3 align="center">Adaptive Step Size Caching for Diffusion Transformers</h3>

<p align="center">
  Shimon Malnick<sup>1</sup> ·
  Nadav Orenstein<sup>1</sup> ·
  Ohad Fried<sup>2</sup> ·
  Shai Avidan<sup>1</sup>
  <br>
  <sup>1</sup>Tel Aviv University &nbsp;&nbsp; <sup>2</sup>Reichman University
  <br><br>
  <b>ICLR 2027</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.22369"><img src="https://img.shields.io/badge/arXiv-2610.22369-b31b1b" alt="arXiv"></a>
  <a href="https://www.malnick.net/softcache/"><img src="https://img.shields.io/badge/Project-Page-1B6898" alt="Project page"></a>
  <a href="https://huggingface.co/spaces/ShimonM/softcache"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Hugging%20Face%20Space-ffd21e" alt="Hugging Face demo"></a>
  <a href="https://registry.comfy.org/nodes/softcache"><img src="https://img.shields.io/badge/ComfyUI-Registry-2B2B2B" alt="ComfyUI Registry"></a>
  <a href="https://pypi.org/project/softcache/"><img src="https://img.shields.io/pypi/v/softcache?color=3775A9" alt="PyPI"></a>
  <a href="https://github.com/vipshop/cache-dit/blob/main/docs/user_guide/CACHE_API.md"><img src="https://img.shields.io/badge/cache--dit-integrated-6C3FC5" alt="cache-dit"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ShimonMalnick/softcache/main/assets/teaser_dark.png">
    <img src="https://raw.githubusercontent.com/ShimonMalnick/softcache/main/assets/teaser.png" width="75%" alt="SoftCache sets how far each cached step goes: a reused step skips several scheduled nodes and lands between them">
  </picture>
</p>

**Official implementation of [SoftCache](https://arxiv.org/abs/2610.22369).** Training-free, 3.5×–6.9× faster sampling for FLUX.1-dev, HunyuanVideo and Wan2.1.
Hard caching only decides whether to refresh or reuse. SoftCache also uses the cache's *headroom*
to set how far each cached step jumps, even between scheduled nodes, and it is ahead of every
baseline on all four fidelity metrics.

<p align="center">
  <img src="https://raw.githubusercontent.com/ShimonMalnick/softcache/main/assets/qualitative.jpg" width="100%" alt="FLUX.1-dev on DrawBench at about 5.2x: reference, TeaCache, TaylorSeer, SeaCache, DPCache and SoftCache, with zoomed insets">
  <br><sub>FLUX.1-dev on DrawBench at ≈5.2× (Fig. 4 of the paper). Red ellipses mark structural errors, and each inset enlarges one region.</sub>
</p>

## Quick start

From a clone (the exact tested stack, pinned in `uv.lock`):

```bash
git clone --recursive https://github.com/ShimonMalnick/softcache && cd softcache    # SeaCache is a submodule
uv sync --extra diffusers
uv run softcache --prompts prompts.json --out outputs      # --model-family flux | hunyuan | wan
```

Or with pip (newest compatible `torch`, `diffusers` and `transformers`):

```bash
pip install "softcache[diffusers]"    # or: pip install "softcache[diffusers] @ git+https://github.com/ShimonMalnick/softcache"
softcache --prompts prompts.json --out outputs
```

With pip, SeaCache's code is downloaded once from its repository into `~/.cache/softcache` on first use.

`prompts.json`: `[{"prompt": "A zebra to the right of a fire hydrant.", "seed": 0}]`

To use it from your own code, set the config once, then call `generate` for your model:

```python
import torch
from softcache import Config
cfg = Config(tau=0.8, beta=0.5)    # the paper's 5.2x FLUX band; lower tau = slower, closer to the reference
```

FLUX.1-dev:
```python
from diffusers import FluxPipeline
from softcache import flux

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")
# stats: the step actions and node counts
image, stats = flux.generate(pipe, "A zebra to the right of a fire hydrant.", seed=0, cfg=cfg)
image.save("zebra.png")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/ShimonMalnick/softcache/main/assets/demo.jpg" width="70%" alt="Reference and SoftCache on FLUX.1-dev for the prompt: A zebra to the right of a fire hydrant">
  <br><sub>This prompt with <code>tau=0.8, beta=0.5</code>, the paper's 5.2× FLUX band (5.44× band mean).</sub>
</p>

HunyuanVideo:
```python
from diffusers import HunyuanVideoPipeline
from diffusers.utils import export_to_video
from softcache import hunyuan

pipe = HunyuanVideoPipeline.from_pretrained("hunyuanvideo-community/HunyuanVideo", torch_dtype=torch.bfloat16).to("cuda")
pipe.vae.enable_tiling()
frames, stats = hunyuan.generate(pipe, "A cat walks on grass.", seed=0, cfg=cfg)
export_to_video(frames, "cat.mp4", fps=8)
```

Wan2.1:
```python
from diffusers import WanPipeline
from diffusers.utils import export_to_video
from softcache import wan

pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16).to("cuda")
pipe.vae.enable_tiling()
frames, stats = wan.generate(pipe, "A cat walks on grass.", seed=0, cfg=cfg)
export_to_video(frames, "cat.mp4", fps=16)
```

## Options

| flag | default | |
|---|---|---|
| `--tau` | 0.30 | higher = faster; `0` = no caching (the baseline to time against) |
| `--beta` | 1.0 | 1.0 below ~4x speedup, 0.5 above |
| `--jf-max` | 8.0 | max jump length |
| `--device` | `cuda:0` | GPU to run on |
| `--low-memory` | off | encode all prompts first, then move the text encoders to the CPU |
| `--solver` | `euler` | Wan only: `unipc` keeps Wan's own UniPC scheduler |
| `--model`, `--steps`, `--height`, `--width`, `--num-frames`, `--guidance` | per model | |

FLUX.1-dev is gated on Hugging Face: accept its license and run `huggingface-cli login`.
Wan uses first-order Euler instead of its default UniPC scheduler unless you pass `--solver unipc`.
## Gradio demo

FLUX only. Fits a 32 GB GPU (the text encoders and the transformer take turns on it).

```bash
uv run --with gradio python app.py              # add --share for a temporary public link
```

It opens with the zebra prompt at the ~5.4× preset. Pick a speed (3.8×, 5.4×, 6.9×), tick *Also run
uncached FLUX* to see the measured speedup on your GPU. Renders are cached in `demo_cache/`.

## Docker

```bash
docker build -t softcache .                      # clone with --recursive first (SeaCache submodule)
docker run --rm --gpus all -e HF_TOKEN -v ~/.cache/huggingface:/hf -v "$PWD":/work -w /work \
    softcache --prompts prompts.json --out outputs
```

Needs the NVIDIA Container Toolkit. The image runs the CLI, so every flag in *Options* works.

## ComfyUI

FLUX nodes for ComfyUI: see [`comfyui/ComfyUI-SoftCache`](comfyui/ComfyUI-SoftCache/README.md).

## cache-dit

SoftCache is also built into [cache-dit](https://github.com/vipshop/cache-dit) (v1.5.8+) as an opt-in DBCache mode, with Residual Motion as a calibrator ([#1418](https://github.com/vipshop/cache-dit/pull/1418)).

```bash
pip install -U cache-dit
python3 -m cache_dit.generate flux \
    --cache-config 'type=SoftCache,ws=1,mc=-1,mcc=-1,seacache_feature_shape=64x64,softcache_tau=0.5' \
    --calibrator-config type=residual_motion
```

## Acknowledgements

This code is built on top of [SeaCache](https://github.com/jiwoogit/SeaCache) (used as the `third_party/SeaCache` submodule) and 🤗 [Diffusers](https://github.com/huggingface/diffusers).

## License

The SoftCache code is released under the [MIT License](LICENSE). The SeaCache submodule is not
part of this repository and stays under its authors' terms.

## Citation

```bibtex
@misc{malnick2026softcacheadaptivestepsize,
      title={SoftCache: Adaptive Step Size Caching for Diffusion Transformers},
      author={Shimon Malnick and Nadav Orenstein and Ohad Fried and Shai Avidan},
      year={2026},
      eprint={2610.22369},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.22369},
}
```
