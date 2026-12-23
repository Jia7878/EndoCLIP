# EndoCLIP

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![OpenCLIP](https://img.shields.io/badge/built%20on-OpenCLIP%20v3.3.0-8a2be2.svg)](https://github.com/mlfoundations/open_clip)

**EndoCLIP** is a vision–language model for colonoscopy. It learns to match
colonoscopy frames to individual findings in clinical reports.

**EndoReport100 was used only for evaluation.** We did not use any of
its 100 cases for EndoCLIP pretraining or fine-tuning.

This repository provides the [OpenCLIP](https://github.com/mlfoundations/open_clip)
v3.3.0 code and examples for working with your own image–text pairs. The
[paper](https://arxiv.org/abs/2607.28466) describes how we constructed the
pretraining corpus and evaluated EndoCLIP.

---

## Table of Contents

- [Features](#features)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
  - [Pretraining corpus](#pretraining-corpus)
  - [EndoReport100 evaluation benchmark](#endoreport100-evaluation-benchmark)
- [Usage](#usage)
  - [Loading a model](#loading-a-model)
  - [Training](#training)
  - [Zero-shot evaluation](#zero-shot-evaluation)
- [Upstream OpenCLIP Documentation](#upstream-openclip-documentation)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Features

- **Contrastive image–text pretraining** over endoscopic frames and de-identified report text.
- **Wide model coverage** — ResNet, ViT, ConvNeXt, CoCa, SigLIP and timm-backed towers, all
  configurable through JSON model configs in [`src/open_clip/model_configs/`](src/open_clip/model_configs).
- **Distributed training** with PyTorch DDP / FSDP, mixed precision (`amp`, `amp_bf16`),
  gradient checkpointing, and gradient accumulation.
- **WebDataset and CSV pipelines**, so both sharded video-frame archives and simple
  `filepath,caption` tables can be used without code changes.
- **Zero-shot classification and retrieval evaluation** built into the training loop.

---

## Repository Layout

```text
EndoCLIP/
├── src/
│   ├── open_clip/            # model definitions, tokenizer, losses, pretrained registry
│   │   └── model_configs/    # JSON architecture configs
│   └── open_clip_train/      # training entry point, data pipelines, schedulers, zero-shot eval
├── scripts/                  # helper launch scripts
├── docs/                     # upstream documentation, pretrained model tables, notebooks
├── tests/                    # unit / regression tests
├── tutorials/                # notebook tutorials
├── requirements.txt          # inference dependencies
├── requirements-training.txt # additional training dependencies
├── requirements-test.txt     # test dependencies
├── OPENCLIP_README.md        # unmodified upstream OpenCLIP README
├── CITATION_openclip.cff     # unmodified upstream OpenCLIP citation metadata
└── LICENSE                   # MIT license inherited from OpenCLIP
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/Jia7878/EndoCLIP.git
cd EndoCLIP

# 2. Create an environment
conda create -n endoclip python=3.10 -y
conda activate endoclip

# 3. Install PyTorch matching your CUDA version (see https://pytorch.org)
pip install torch torchvision

# 4. Install EndoCLIP in editable mode
pip install -e .

# 5. Extra dependencies for training
pip install -r requirements-training.txt
```

Verify the installation with the following command.

```bash
python -c "import open_clip; print(open_clip.__version__)"
```

---

## Data

### Pretraining corpus

We used 280,476 routine colonoscopy reports and their corresponding frames to
construct **125,756 lesion-level image–text pairs** for contrastive pretraining.
Each pair links one frame to a sentence describing the lesion. Access to the
clinical corpus requires institutional approval. See the paper’s
[data availability statement](https://arxiv.org/html/2607.28466v1#S5).

### EndoReport100 evaluation benchmark

[EndoReport100 on Figshare](https://doi.org/10.6084/m9.figshare.33085637)
contains **100 multi-lesion cases**, **217 lesions** and **7,002 frame-level
annotations**. Clinicians linked each lesion to a representative frame and a
finding sentence. We used this independent benchmark to evaluate lesion-level
image–text retrieval and frame-level polyp detection.

See [Section 2.2 of the paper](https://arxiv.org/html/2607.28466v1#S2.SS2) for
the retrieval protocol. Please respect the privacy of patients and do not
attempt to re-identify individuals in the de-identified data.

---

## Usage

### Loading a model

We will publicly release the **pretrained EndoCLIP weights** once our paper
is accepted for publication.

This example uses the final EndoCLIP architecture (`ViT-L-14`). Supply a
compatible checkpoint and an image of your choice.

```python
import torch
from PIL import Image
import open_clip

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="/path/to/endoclip_checkpoint.pt"
)
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-L-14")

image = preprocess(Image.open("/path/to/frame.jpg")).unsqueeze(0)
prompts = ["a colonoscopy frame of a polyp", "a colonoscopy frame of normal mucosa"]
text = tokenizer(prompts)

with torch.inference_mode():
    logits, _ = model.get_logits(image, text)
    scores = logits.softmax(dim=-1)[0]

print(dict(zip(prompts, scores.tolist())))
```

### Training

These examples use four GPUs on one node to train OpenCLIP on **your own
image–text pairs**. Replace the paths and choose a model and hyperparameters
for your data. The paper describes our three-stage pretraining procedure in
[Section 4.4.2](https://arxiv.org/html/2607.28466v1#S4.SS4.SSS2).

#### CSV

Create separate training and validation files with one image–text pair per row.
Use absolute image paths or paths relative to the working directory.

```csv
filepath,caption
images/001.jpg,"Sessile polyp in the sigmoid colon, approximately 8 mm."
images/002.jpg,"Normal mucosa with clear vascular pattern."
```

```bash
torchrun --nproc_per_node 4 -m open_clip_train.main \
    --model ViT-B-16 \
    --pretrained openai \
    --train-data /path/to/your_data/train.csv \
    --val-data /path/to/your_data/val.csv \
    --csv-separator ',' \
    --csv-img-key filepath \
    --csv-caption-key caption \
    --dataset-type csv \
    --batch-size 128 \
    --lr 1e-5 \
    --wd 0.1 \
    --epochs 30 \
    --warmup 500 \
    --workers 8 \
    --precision amp \
    --logs ./logs \
    --name example-vitb16-csv
```

#### WebDataset

Store image and caption files with the same key (for example, `001.jpg` and
`001.txt`) in each `.tar` shard. Adjust the shard range and set
`TRAIN_NUM_SAMPLES` to the total number of pairs in your training shards.

```bash
torchrun --nproc_per_node 4 -m open_clip_train.main \
    --model ViT-B-16 \
    --dataset-type webdataset \
    --train-data "/path/to/your_data/shards/train-{000000..000031}.tar" \
    --train-num-samples "$TRAIN_NUM_SAMPLES" \
    --batch-size 128 --epochs 30 --precision amp \
    --logs ./logs --name example-vitb16-wds
```

All available flags are documented in
[`src/open_clip_train/params.py`](src/open_clip_train/params.py).

### Zero-shot evaluation

This optional OpenCLIP example evaluates ImageNet classification. The
`--imagenet-val` flag expects the ImageNet validation directory. OpenCLIP uses
ImageNet class names and prompts for this evaluation.

```bash
python -m open_clip_train.main \
    --model ViT-B-16 \
    --resume ./logs/example-vitb16-csv/checkpoints/epoch_30.pt \
    --imagenet-val /path/to/imagenet/val \
    --batch-size 128 \
    --precision amp
```

For broader benchmarking we recommend the
[CLIP Benchmark](https://github.com/LAION-AI/CLIP_benchmark) suite, which consumes
OpenCLIP-format checkpoints directly.

---

## Upstream OpenCLIP Documentation

The following documents cover the upstream OpenCLIP implementation.

| Topic | Document |
| --- | --- |
| Full upstream README | [`OPENCLIP_README.md`](OPENCLIP_README.md) |
| Pretrained model zoo | [`docs/PRETRAINED.md`](docs/PRETRAINED.md) |
| DataComp models | [`docs/datacomp_models.md`](docs/datacomp_models.md) |
| CLIPA training | [`docs/clipa.md`](docs/clipa.md) |
| Conceptual Captions walkthrough | [`docs/clip_conceptual_captions.md`](docs/clip_conceptual_captions.md) |
| Interactive notebook | [`docs/Interacting_with_open_clip.ipynb`](docs/Interacting_with_open_clip.ipynb) |
| Release history | [`HISTORY.md`](HISTORY.md) |

---

## Citation

If you use EndoCLIP or EndoReport100, please cite our paper,
[A report-grounded vision-language foundation model for colonoscopy from 280,000 routine reports](https://arxiv.org/abs/2607.28466).

Please **also** cite OpenCLIP, whose implementation this work is built on. The upstream
citation metadata is preserved in [`CITATION_openclip.cff`](CITATION_openclip.cff).

```bibtex
@software{ilharco_gabriel_2021_5143773,
  author    = {Ilharco, Gabriel and Wortsman, Mitchell and Wightman, Ross and
               Gordon, Cade and Carlini, Nicholas and Taori, Rohan and
               Dave, Achal and Shankar, Vaishaal and Namkoong, Hongseok and
               Miller, John and Hajishirzi, Hannaneh and Farhadi, Ali and
               Schmidt, Ludwig},
  title     = {OpenCLIP},
  month     = jul,
  year      = 2021,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.5143773},
  url       = {https://doi.org/10.5281/zenodo.5143773}
}
```

---

## License

The code in this repository is distributed under the **MIT license** inherited from
OpenCLIP — see [`LICENSE`](LICENSE). The original copyright notice of the OpenCLIP authors
is retained unmodified.

---

## Acknowledgements

**This project is built on [OpenCLIP](https://github.com/mlfoundations/open_clip).**

The entire `src/`, `docs/`, `scripts/`, `tests/` and `tutorials/` trees in this repository are
copied from OpenCLIP release **v3.3.0**
([`mlfoundations/open_clip@v3.3.0`](https://github.com/mlfoundations/open_clip/tree/v3.3.0)),
with EndoCLIP-specific configurations and endoscopy adaptations layered on top. The upstream
README and citation file are preserved unmodified as [`OPENCLIP_README.md`](OPENCLIP_README.md)
and [`CITATION_openclip.cff`](CITATION_openclip.cff), and the upstream MIT
[`LICENSE`](LICENSE) is retained in full.

We thank the OpenCLIP authors and the wider LAION / mlfoundations community for releasing
their work openly. Please follow the upstream
[OpenCLIP citation guidance](https://github.com/mlfoundations/open_clip#citing) when using
this code.
