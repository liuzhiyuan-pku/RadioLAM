# A Fine-Grained 3D Radio Map Construction Paradigm with Ultra-Low Sampling Rates by Large Generative Models

<p align="left">

<a href="https://ieeexplore.ieee.org/document/11455177" alt="IEEE">
    <img src="https://img.shields.io/badge/IEEE-JSAC-0d6efd.svg?style=flat" /></a>

<a href="https://arxiv.org/abs/2503.12004" alt="arXiv">
    <img src="https://img.shields.io/badge/arXiv-2503.12004-b31b1b.svg?style=flat" /></a>
</p>

This is the official implementation of **"A Fine-Grained 3D Radio Map Construction Paradigm with Ultra-Low Sampling Rates by Large Generative Models"** (IEEE JSAC 2026).

<img src="img/overview.svg" alt="RadioLAM Overview">

## Preparation

### Python Environment Config

1. Install PyTorch matching your CUDA version (see [PyTorch Get Started](https://pytorch.org/get-started/locally/)), for example:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```
2. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** If you use DeepSpeed ZeRO-2 (`acc_config/train.yaml`), also install `deepspeed`. For standard multi-GPU / single-GPU runs without DeepSpeed, use `acc_config/test.yaml` or run `accelerate config`.

### Accelerate Environment Config
The model uses the Hugging Face Accelerate library for multi-GPU training and inference. See [Accelerate Documentation](https://huggingface.co/docs/accelerate/index).

The Accelerate configuration files are located in the `acc_config` folder (`acc_config/train.yaml` for training and `acc_config/test.yaml` for testing). You can check the meaning of each parameter in the [Accelerate CLI reference](https://huggingface.co/docs/accelerate/package_reference/cli).

After configuring your environment, verify your setup with:
```bash
accelerate test
```

### Dataset Config
1. Obtain the dataset from [SpectrumNet](https://spectrum-net.github.io/) (see also the [SpectrumNet GitHub repository](https://github.com/spectrum-net/spectrum-net.github.io)).
2. Download and unzip `PPData5D-success.zip`.

<img src="img/sample.png" alt="SpectrumNet Sample">

3. Remove the **bad data**. Their characteristic is that only part of the radio map area is valid; an easy-to-spot indicator is that only one dimension of the corresponding terrain information is valid, while the other dimension has identical values across rows/columns.

<img src="img/bad.png" alt="Bad Data Example">

4. Configure the dataset path using any of the following options:
   - Export an environment variable: `export SPECTRUMNET_PATH=/path/to/PPData5D-success`
   - Pass `--dataset-path /path/to/PPData5D-success` to any training/test script
   - Or set `SpectrumNetDatasetPath` in `data_process/dataset.py` (or `DATASET_PATH` in `configs.py`)

## Training

All scripts read default parameters from `configs.py` and also accept CLI flags (run `python <script>.py --help` to see all options).

### Cold Start Phase: Expert Training
1. Open `configs.py` and configure `TRAIN_3D_UNet` (save path, batch size, epochs, scheduler, and `Geographic_type`, e.g., `'urban'` for the shared expert, or `'05.Suburban'`, `'06.DenseUrban'`, `'07.Rural'`, `'08.OrdinaryUrban'` for domain experts).
2. Launch training:
   ```bash
   accelerate launch --config_file acc_config/train.yaml muti_train_gen.py \
       --dataset-path /path/to/PPData5D-success \
       --geo-type urban \
       --model-path work_dirs/checkpoints
   ```

### Cold Start Phase: Router Training
1. Open `configs.py` and configure `ROUTER_CONFIG` (or pass CLI flags).
2. Launch training:
   ```bash
   accelerate launch --config_file acc_config/train.yaml muti_train_router.py \
       --dataset-path /path/to/PPData5D-success \
       --model-path work_dirs/checkpoints
   ```

### Fine-tune Phase Training
1. Open `configs.py` and configure `FT_CONFIG` with the trained `router_path` and all expert `weight_path` entries.
2. Launch fine-tuning:
   ```bash
   accelerate launch --config_file acc_config/train.yaml muti_FT.py \
       --dataset-path /path/to/PPData5D-success \
       --model-path work_dirs/checkpoints
   ```
   Pass `--no-fast` when approaching convergence to enable the full Hata + free-space physics projection.

## Inference

### Inference Config
Open `configs.py` and configure `MoG_TEST_CONFIG` with your `router_path` and expert `weight_path` entries.

### Test
Run inference across all geographic environments and target altitudes (`1.5m`, `30m`, `200m`):
```bash
accelerate launch --config_file acc_config/test.yaml muti_test.py \
    --dataset-path /path/to/PPData5D-success \
    --output-dir work_dirs
```
Useful flags:
- `--select-mode {min,mean,topk}` (with `--top-k 16`): choose candidate election strategy — lowest sparse-point loss (`min`), mean over all candidates (`mean`), or mean over top-K lowest sparse-loss candidates (`topk`).
- `--preload-experts`: keep all domain experts in GPU memory to avoid reloading weights when the router switches experts.
- `--sample-num 64 --ddim-steps 10 --sparse-num 50`: override inference hyperparameters without editing `configs.py`.
- `--geo-types 05.Suburban,06.DenseUrban --heights 0,1,2`: evaluate a subset of environments or altitudes.

## BibTex Formatted Citation

If you find this repo useful, please cite:
```bibtex
@ARTICLE{RadioLAM,
  author={Liu, Zhiyuan and Liu, Qingyu and Zhang, Shuhang and Zhang, Hongliang and Song, Lingyang},
  journal={IEEE Journal on Selected Areas in Communications}, 
  title={A Fine-Grained {3D} Radio Map Construction Paradigm With Ultra-Low Sampling Rates by Large Generative Models}, 
  year={2026},
  volume={44},
  number={},
  pages={4397-4413},
  keywords={Three-dimensional displays;Sensors;Voting;Solid modeling;Radio propagation;Artificial intelligence;Biological system modeling;Radio transmitters;Base stations;Training;Fine-grained radio map;3D radio map construction;large AI model;generative AI;mixture of experts},
  doi={10.1109/JSAC.2026.3677149}}
```

## Acknowledgement

We acknowledge the authors of the following repos:

- https://github.com/huggingface/accelerate (Accelerate)
- https://github.com/SingleZombie/DL-Demos/tree/master/dldemos/ddim (DDIM code reference)
- https://github.com/deepseek-ai/DeepSeek-MoE (MoE reference)
- https://github.com/spectrum-net/spectrum-net.github.io (Dataset)
