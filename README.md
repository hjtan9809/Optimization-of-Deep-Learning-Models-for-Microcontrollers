# Optimization of Deep Learning Models for Microcontrollers

An end-to-end pipeline that takes an image classifier from training to **quantized C code running on an
STM32 microcontroller**, built on top of ST's image-classification reference application. It is used
here to study how much accuracy survives when a model has to fit in a few hundred kilobytes of ROM and
RAM.

The repository adds a lightweight architecture of its own — `Proposal model` — and a set of experiments
comparing it with MobileNetV2/V3, fdMobileNet and EfficientNetV2 under identical MCU budgets.

<p align="center">
  <img src="assets/Model%20performance.png" alt="Accuracy, ROM, MACs and RAM for the proposed model against MobileNetV2/V3, fdMobileNet and EfficientNetV2" width="760">
</p>

## Why this exists

MCUs do not give you the luxury of a GPU, a floating-point unit that is fast enough, or gigabytes of
memory. A classifier that scores 85 % on a desktop will simply not link if it needs 2 MB of weights when
the part has 512 KB of flash. Every stage of this project exists to answer one question: *what is left of
the accuracy once the model actually fits?*

That constraint is what drives the design choices throughout the pipeline — small input resolutions,
narrow width multipliers, eight-bit integer arithmetic, and architectures whose operator set maps onto
what CMSIS-NN can accelerate.

## Features

- **Training** from scratch, from ImageNet weights, or via partial fine-tuning (`frozen_layers`)
- **Quantization**: post-training int8 conversion to TensorFlow Lite with a representative dataset
  (`uint8` input, `float` output)
- **Evaluation** with accuracy, loss, confusion matrix and per-class report for float and quantized models
- **Benchmarking** of ROM, RAM, MACs and inference time on real STM32 targets, either through
  STM32Cube.AI Developer Cloud or a local `stm32ai` installation
- **Deployment**: C code generation, project build and flash for the DCMI-camera demo application
- **Chained modes** that run several of the above in one shot
- Config-driven (Hydra + OmegaConf), with MLflow tracking every run

## Pipeline

The entry point is `image_classification/src/stm32ai_main.py`. `operation_mode` in the YAML config
selects what runs:

| `operation_mode` | What it does |
| ---------------- | ------------ |
| `training` | Trains or fine-tunes a model, saves `.h5` and `.tflite` |
| `evaluation` | Reports accuracy, confusion matrix, classification report |
| `quantization` | PTQ to int8 TFLite using a representative dataset |
| `benchmarking` | Footprint and latency on a chosen STM32 board |
| `deployment` | Generates C code, builds and flashes the application |
| `prediction` | Runs host-side inference over a folder of images |
| `chain_tqe` | train → quantize → evaluate |
| `chain_eqe` | evaluate float → quantize → evaluate quantized |
| `chain_qb` | quantize → benchmark |
| `chain_qd` | quantize → deploy |
| `chain_eqeb` | evaluate → quantize → evaluate → benchmark |
| `chain_tbqeb` | train → benchmark → quantize → evaluate → benchmark |

Data flow inside a run: `preprocess` builds `tf.data` pipelines (train / valid / quantization / test),
`train`, `quantize`, `evaluate`, `benchmark` and `deploy` each consume the Hydra config, and every run
gets its own timestamped output directory plus an MLflow record.

## Results

Accuracy against cost for one experiment. Rows marked ✓ are the variants evaluated with
out-of-distribution handling enabled:

| Model | OOD | Acc (%) | ROM (KB) | MACs (M) | RAM (KB) |
| ----- | :-: | ------: | -------: | -------: | -------: |
| **proposed model_0.5** | – | 85.54 | 262.5 | **19.1** | **152.9** |
| **proposed model_0.5** | ✓ | **87.89** | 262.9 | **19.1** | **152.9** |
| MobileNetV3_0.5 | – | 85.17 | 627.2 | 20.1 | 152.9 |
| MobileNetV3_0.5 | ✓ | 87.7 | 628.5 | 20.1 | 152.9 |
| MobileNetV2_0.25 | – | 79.7 | 247.9 | 36.4 | 606.9 |
| MobileNetV2_0.25 | ✓ | 83.07 | 249.2 | 36.4 | 606.9 |
| fdMobileNet_0.5 | – | 81.5 | 479.3 | 39.9 | 206.8 |
| fdMobileNet_0.5 | ✓ | 84.94 | 479.8 | 39.9 | 206.8 |
| EfficientNetV2_b0 | – | 85.36 | 130.55 | 30.6 | 245.64 |
| EfficientNetV2_b0 | ✓ | 87.65 | 131.32 | 30.6 | 245.64 |

The trade-off is visible at a glance: the proposed model reaches MobileNetV3-level accuracy in **less
than half the ROM** and roughly the same MAC count, while MobileNetV2 buys its smaller flash footprint
with four times the RAM.

<p align="center">
  <img src="assets/inference.png" alt="Accuracy versus measured inference time per model" width="460">
</p>

Accuracy versus measured inference time on the target, and the ranking is not the one you would get on a
GPU. The proposed model sits at the top left — 85.54 % at roughly 168 ms — while EfficientNetV2 and
MobileNetV3 land within a point of it at around 192 ms. fdMobileNet drops to 81.5 %, and MobileNetV2 at
0.25 width is the worst point on both axes: 79.7 % at 265 ms.

<p align="center">
  <img src="assets/confusion%20matrix.png" alt="Confusion matrix of the quantized model on a 39-class skin-lesion test set, 82.56% accuracy" width="620">
</p>

A realistic run: the quantized model on a 39-class skin-lesion test set reaches **82.56 %** top-1
accuracy. The diagonal is clean, and the confusions that do occur are between visually similar
dermatological classes rather than random — the expected behaviour after int8 quantization.

## The model

`image_classification/src/models/MyModel.py` defines `Proposal model`, a MobileNet-style network with
one deliberate change: the three early stages use `MLPBneck` blocks instead of plain inverted residuals.
A normal inverted residual expands the channel count and then spends a 3×3 depthwise convolution on that
wide tensor. `MLPBneck` runs the 3×3 convolution at the *narrow* width instead, and does the expansion
in a two-layer 1×1 bottleneck MLP (hidden = 2 × output width, optional squeeze-and-excite in between),
projecting back with BatchNorm. The depthwise stage disappears, and no activation tensor is ever wider
than the block output.

```python
# stage 1-3: MLP bottleneck
x = MLPBneck(x, 16, 32, 3, model_width, strides=2, use_se=True)
x = MLPBneck(x, 16, 64, 3, model_width, strides=2, use_se=False)
x = MLPBneck(x, 16, 80, 3, model_width, strides=1, use_se=False)

# stage 4-6: standard inverted residual, 5x5 kernels
x = Bneck(x, 80, 480, 5, model_width, strides=1, use_se=True)
```

`model_width` is the multiplier that produces the `proposed model_0.5` entry in the table above.
`get_scratch_model(input_shape, model_width, num_classes, dropout)` returns the compiled Keras model.

## Repository layout

```
image_classification/
├── src/
│   ├── stm32ai_main.py           # entry point, all operation modes
│   ├── models/MyModel.py         # Proposal model
│   ├── preprocessing/            # tf.data pipelines, dataset integrity checks
│   ├── data_augmentation/        # flip / rotation / zoom / contrast / erasing layers
│   ├── training/                 # training loop, LR schedulers, boards.json, models.json
│   ├── quantization/             # int8 PTQ, TFLiteConverter wrapper
│   ├── evaluation/               # metrics, confusion matrix, reports
│   ├── benchmarking/             # cloud / local footprint and latency
│   ├── prediction/               # host-side inference on image folders
│   ├── utils/                    # config parsing, model management, H-file generation
│   └── config_file_examples/     # ready-to-run YAML configs for every mode
├── deployment/
│   ├── deploy.py                 # C code generation, build, flash
│   └── imageclassification_deploy.ipynb
common/
├── common_benchmark.py           # STM32Cube.AI cloud / local benchmarking
├── common_deploy.py              # build and flash orchestration
├── stm32ai_dc/                   # Python client for STM32Cube.AI Developer Cloud
└── stm_ai_driver/                # local compiler / runner driver
```

## Getting started

**Python 3.8 to 3.10.** `requirements.txt` pins `tensorflow==2.8.3`, which has no wheels for 3.11 and
later; anything newer than 3.10 will fail at install time.

```bash
git clone https://github.com/HongjieTan/Optimization-of-Deep-Learning-Models-for-Microcontrollers.git
cd Optimization-of-Deep-Learning-Models-for-Microcontrollers

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Datasets and pretrained weights are **not** included. The configs expect:

- a dataset in folder-per-class layout at `../datasets/...`, or the TensorFlow Flowers set for the
  examples (`flower_photos`, `flower_photos_testset`)
- pretrained `.h5` / `.tflite` models under `image_classification/pretrained_models/...` if you want to
  skip training

## Running

There is no `user_config.yaml` in the repo, so point Hydra at one of the example configs:

```bash
cd image_classification/src

# train MobileNetV2 0.35 on the flowers dataset
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml

# evaluate a pretrained float model
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml

# footprint and latency of a quantized model on an STM32H747I-DISCO
python stm32ai_main.py --config-path ./config_file_examples/ --config-name benchmarking_config.yaml

# full train → quantize → evaluate chain
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

Any YAML key can be overridden on the command line:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml \
    training.epochs=50 training.batch_size=32 training.model.alpha=0.25
```

Each run writes to `experiments_outputs/<timestamp>/` (models, generated C code, logs,
`stm32ai_main.log`) and logs parameters and metrics to MLflow:

```bash
mlflow ui     # then open the printed localhost URL
```

## Configuration

| Section | Purpose |
| ------- | ------- |
| `general` | `project_name`, `model_path`, output dirs, `global_seed`, `gpu_memory_limit` |
| `operation_mode` | Which stage or chain to run |
| `dataset` | `name`, `class_names`, `training_path`, `validation_path`, `test_path`, `validation_split`, `quantization_split` |
| `preprocessing` | `rescaling` (scale/offset), `resizing` (interpolation, aspect ratio), `color_mode` |
| `data_augmentation` | `random_flip`, `random_rotation`, `random_zoom`, `random_translation`, `random_contrast`, `random_brightness` |
| `training` | `model` (name, version, alpha, input_shape, pretrained_weights), `frozen_layers`, batch size, epochs, dropout, optimizer, callbacks |
| `quantization` | `quantizer`, `quantization_type`, input/output types, `export_dir` |
| `tools` | `stm32ai.version`, `optimization` (`balanced`/`time`/`ram`), `on_cloud`, `path_to_stm32ai`, `path_to_cubeIDE` |
| `benchmarking` | `board` |
| `deployment` | `c_project_path`, `IDE`, `hardware_setup` (serie, board, input, output) |
| `prediction` | `test_images_path` |
| `mlflow`, `hydra` | Tracking URI and per-run output directory pattern |

Supported architectures (`src/training/doc/models.json`): MobileNet v1/v2, FdMobileNet, ResNet v1
(depth 8/20/32), SqueezeNet v1.0/v1.1, plus `custom` for your own Keras model.

Benchmarkable boards: STM32H747I-DISCO, STM32H7B3I-DK, STM32H735G-DK, STM32F769I-DISCO,
STM32F746G-DISCO, STM32F469I-DISCO, STM32L4R9I-DISCO, B-U585I-IOT02A, NUCLEO-H743ZI2, NUCLEO-G474RE,
NUCLEO-F401RE.

## Deployment

Deployment targets the DCMI camera application: a B-CAMS-OMV camera module on the DCMI connector, the
framebuffer streamed to the host over USB, or pushed to an SPI LCD on the NUCLEO-H743ZI2.

<p align="center">
  <img src="image_classification/deployment/doc/img/hardware_setup.JPG" alt="STM32H747I-DISCO with a B-CAMS-OMV camera over a flex cable" width="560">
</p>

`deploy.py` currently supports **STM32H747I-DISCO** and **NUCLEO-H743ZI2**, with `serie: STM32H7`,
`IDE: GCC`. It needs the ST application code at `deployment.c_project_path`
(`stm32ai_application_code/image_classification/`, not part of this repository) and STM32CubeIDE if you
want it to build and flash rather than only generate C code.

For cloud benchmarking or code generation, export your myST credentials before running:

```bash
export STM32AI_USERNAME="you@example.com"
export STM32AI_PASSWORD="..."
```

Set `tools.stm32ai.on_cloud: False` and `path_to_stm32ai` to a local X-CUBE-AI `stm32ai` executable to
work offline — footprint numbers are local, but measured latency requires real hardware or the cloud.

## Notes and caveats

- `assets/` holds the figures used in this README; commit it, or the images will not render on GitHub.
- The `chain_eqe` / `chain_qb` / `chain_eqeb` / `chain_qd` entry points need `general.model_path` set —
  they start from an existing model rather than training one.
- Cloud benchmarking queues jobs on shared STM32 boards, so timings vary between runs; compare
  footprints (deterministic) before comparing latencies.
- Int8 quantization with `uint8` input means the model expects raw 0–255 pixels; the `rescaling` block in
  the config has to match what the quantizer used, otherwise accuracy collapses silently.
- `gpu_memory_limit: 0` forces CPU execution — useful when a GPU is present but too small for the batch.

## Credits and license

The pipeline, config system, cloud client and C application templates come from
[STMicroelectronics' STM32 Model Zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo); the
`Proposal model` architecture, the experiment configurations and the comparative study are this
project's contribution.

- Root `LICENSE`: Apache License 2.0
- `image_classification/src`, `common/`: ST SLA0044 / Apache 2.0, see the `LICENSE.md` in each folder
- Deployment notebook: BSD-3-Clause (STMicroelectronics)

If you use the pretrained baselines or the deployment flow, cite ST's model zoo alongside this
repository.
> （注：部分内容由豆包 AI 生成）