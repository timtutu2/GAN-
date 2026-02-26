# ECE 285 HW3 - WikiArt GAN (DCGAN Baseline)

This folder provides an end-to-end PyTorch implementation for Homework 3:

- Train a GAN on WikiArt (`train_dcgan.py`)
- Generate images from a checkpoint (`generate_samples.py`)
- Compute FID and Inception Score (`evaluate_metrics.py`)

The dataset layout expected by this code:

```text
public/wikiart/
  Abstract_Expressionism/
  ...
  Ukiyo_e/
```

You can train on a single style (for example `Ukiyo_e`) or all styles.

## 1) Setup

```bash
cd HW3/code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train DCGAN

Single style:

```bash
python train_dcgan.py \
  --data_root /path/to/public/wikiart \
  --style Ukiyo_e \
  --epochs 100 \
  --batch_size 128 \
  --image_size 64 \
  --out_dir runs/ukiyoe_dcgan
```

All styles:

```bash
python train_dcgan.py \
  --data_root /path/to/public/wikiart \
  --style all \
  --epochs 100 \
  --batch_size 128 \
  --image_size 64 \
  --out_dir runs/all_styles_dcgan
```

Outputs include:

- `checkpoints/epoch_XXX.pt`
- `samples/epoch_XXX.png`
- `losses.csv`
- `train_config.json`

## 3) Generate Images

```bash
python generate_samples.py \
  --checkpoint runs/ukiyoe_dcgan/checkpoints/epoch_100.pt \
  --num_images 10000 \
  --batch_size 256 \
  --out_dir runs/ukiyoe_dcgan/generated_10000
```

## 4) Evaluate FID + IS

```bash
python evaluate_metrics.py \
  --real_root /path/to/public/wikiart \
  --style Ukiyo_e \
  --fake_root runs/ukiyoe_dcgan/generated_10000 \
  --batch_size 64 \
  --device cuda \
  --out_json runs/ukiyoe_dcgan/metrics.json
```

If `torchmetrics` fails due to missing optional dependencies, install:

```bash
pip install torchmetrics[image]
```

## Notes for report

- Hyperparameters: saved in `train_config.json`
- Loss curves: from `losses.csv`
- Generated examples: from `samples/` and `generated_10000/`
- FID/IS: saved in `metrics.json`
