# [ICLR 2027 Submission] BIDETA: Brain-Inspired Data-Efficient Tactile Adaptation for Unseen Sensors

Anonymous code for SITR and TacVerse Shape classification and TacQuad identity ranking. BIDETA adapts a frozen tactile encoder using a small labeled support set and predicts an unlabeled query batch jointly.

## Key Components

- **Rapid support memory** fits a shrinkage LDA classifier to each readout and fuses their class probabilities.
- **Support-conditioned spectral graph** uses within-class support variation to rescale query features and connects neighbors shared by both readouts.
- **Reliability-gated recurrence** propagates evidence through the query graph while retaining the initial predictions and normalizing against the support class prior.

## Quick Start

Use Python 3.10 with CUDA-enabled PyTorch. For Sparsh extraction, install the `tactile_ssl` package from the Sparsh release in the same environment.

```bash
cd BIDETA
python -m pip install -r requirements.txt
python run_classification.py --help
```

## Data and Checkpoints

Prepare the SITR classification, TacVerse Shape, and TacQuad RGB data. Store the published checkpoints under `weights/` and prepare one image manifest per dataset.

| Backbone | Checkpoint |
|---|---|
| TVL ViT-Small | `weights/tvl_enc_vits.pth` |
| Sparsh-DINO Small | `weights/dino_vitsmall.safetensors` |

| Dataset | Manifest columns | Split |
|---|---|---|
| SITR | `image_path`, `sensor`, `split`, `label` | Map `train_set` and `val_set` to `train` and `test`. Map the 16 class IDs in the YAML to consecutive labels in the listed order. |
| TacVerse Shape | `image_path`, `sensor`, `split`, `label` | Use the ordered 300/100/100 split per sensor and class. Include the `train` and `test` rows. |
| TacQuad | `image_path`, `sensor`, `trial`, `frame_order`, `previous_path` (Sparsh) | Use the 56 complete trials and 20 selected frames per sensor and trial. Use sensor IDs 0, 1, and 2 for DIGIT, GelSight Mini, and DuraGel. |

Image paths are relative to `--image-root`. For SITR-Calib, include `train_calibration` rows with `label=-1` and `sample_id` set to `0` for the background and `1` through `18` for the calibration contacts.

SITR and TacVerse use bicubic resize and duplicate the current frame for Sparsh. TacQuad uses bilinear resize with antialiasing. Sparsh concatenates the current frame with the paired earlier frame from the same sensor and trial specified by `previous_path`.

## Usage

Extract frozen features, then run each experiment from the package root.

```bash
python extract_features.py --config configs/sitr_tvl.yaml --manifest data/sitr/manifest.csv --image-root data/sitr
python run_classification.py --config configs/sitr_tvl.yaml --output outputs/sitr_tvl
python run_ablation.py --config configs/sitr_tvl.yaml --output outputs/ablation_tvl

python extract_features.py --config configs/tacverse_tvl.yaml --manifest data/tacverse/manifest.csv --image-root data/tacverse
python run_classification.py --config configs/tacverse_tvl.yaml --output outputs/tacverse_tvl

python extract_features.py --config configs/tacquad_tvl.yaml --manifest data/tacquad/input.csv --image-root data/tacquad
python run_tacquad.py --model tvl --modes frame --output outputs/tacquad_tvl
```

For Sparsh, use the corresponding `_sparsh.yaml` files and select `--model sparsh` for TacQuad. Use a separate output directory for each run.



## Project Structure

```text
BIDETA/
  extract_features.py
  run_classification.py
  run_tacquad.py
  run_ablation.py
  bideta/
  encoders/
  configs/
  requirements.txt
```

`bideta/` contains the adaptation and baseline implementations. `encoders/` contains the frozen feature extractors. The runners cover classification (Tables 1–2), identity ranking (Table 3), and component ablations (Table 4).
