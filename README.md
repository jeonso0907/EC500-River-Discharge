# EC500: Seasonal River Sensor Prediction Demo

This inference-only repository demonstrates our trained Cross-Modal Attention Regression algorithm on eight held-out NEON river-camera images. It contains two trained attention checkpoints, the original example images, their frozen DINOv3 patch tokens, and the matching sensor measurements. Training code and the full dataset are not required.

## Examples

| Site | Prediction target | Transformation | Example selection |
| --- | --- | --- | --- |
| HOPB | Dissolved oxygen (DO, mg/L) | Raw | One image per season used in our DO visualization |
| FLNT | pH | Raw | One image per season used in our pH visualization |

The seasonal visualization samples were originally selected by minimum absolute prediction error within each season for the corresponding prediction target. Both groups reuse their original seasonal visualization examples. The examples are illustrative, not an unbiased estimate of test performance. The full-site metrics and selection provenance are recorded separately in `examples/provenance.json`.

The model takes an image and up to eight measured auxiliary environmental variables. The prediction target itself is excluded from the sensor input. It reads initial and final frozen DINOv3 patch embeddings using two cross-attention stages and applies self-attention among sensor tokens at each stage. Missing sensor values are masked, and a learned null token remains active.

## 1. Installation (Python 3.11 recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. The default demo runs on CPU. No SCC account, GPU, Colab, or Hugging Face access is needed after installation.

## 2. Run the demo

```bash
python demo.py
```

The script runs both learned attention models on the supplied frozen visual tokens and contemporaneous sensor measurements, computes new predictions in the original measurement scale, and compares them with the ground truth and archived predictions. Archived predictions are not used as model inputs. Each result is printed to the terminal and written to `outputs/predictions.csv`. The summary includes RMSE and MAE separately for each target (four examples per target). Small differences from the archived GPU BF16 predictions are expected when using CPU FP32.

The script also generates actual attention visualizations directly from the inference tensors, not from stored plots. For each sample:

- `cross_attention_output_mean_overlay.png`: mean of the second cross-attention maps over observed sensor queries, or the null query when no sensor is present. Color scaling uses the 99th percentile of the valid second-layer sensor-query weights for that sample; the original camera banner is not overlaid.
- `cross_attention_output_overlays.png`: individual sensor-query overlays and the mean overlay; missing sensors are identified.
- `self_attention_mean.png`: arithmetic mean of both self-attention layers (each already averaged over heads). Missing rows and columns are gray. The figure displays real sensor tokens only, without renormalizing after excluding the null token.
- `selected_attention.npz`: numerical tensors for both cross-attention and both self-attention stages, the layer-mean self-attention matrix, token names, masks, and geometry. Full self-attention CSVs include the null token.

For each target, the script additionally produces `seasonal_cross_attention.png` (four seasons, original images and second-layer overlays), `seasonal_self_attention.png` (four seasonal heatmaps), and `four_season_self_attention_mean.png` (mean across both layers and the four samples, using only samples for which each query/key pair is valid). The combined overlay uses a relative colorbar because each image has its own percentile scaling. Attention is a model-internal association, not a proof of causal or physical dependency.

## 3. Optional: run directly from the original JPEGs

```bash
python -m pip install -r requirements-image.txt
# Request access and authenticate to the DINOv3 model on Hugging Face if needed.
python demo.py --mode image
```

This mode extracts patch tokens using the original preprocessing and exact backbone revision recorded in `weights/backbone_spec.json`. The pretrained DINOv3 backbone is not bundled. An authorized local copy of the same revision can be supplied via `--backbone-path /path/to/model`. For GPU inference, use `--device cuda` with a CUDA-enabled PyTorch installation and a BF16-capable GPU. The cached mode is recommended for the lightweight course-project verification because CPU image extraction can produce slightly different features from the original BF16 cache.

## Repository layout

```text
model.py
demo.py
visualize.py
requirements.txt
requirements-image.txt
checksums.json
weights/
   backbone_spec.json
   dissolved_oxygen/best_model.pt
   dissolved_oxygen/run_spec.json
   pH/best_model.pt
   pH/run_spec.json
examples/
   images/                       # Eight original JPEGs
   samples.csv                   # Native sensor inputs, ground truth, archived predictions
   tokens.npz                    # Actual frozen patch tokens in matching order
   provenance.json
outputs/                        # Generated by demo.py, ignored by Git
```

`model.py` contains the original inference architecture. `demo.py` verifies the exported files, applies training-set preprocessing statistics, loads the two trained checkpoints, and evaluates the examples. `visualize.py` generates the figures. Empty auxiliary fields in `samples.csv` indicate missing sensor measurements.

## Data and model attribution

Images: National Ecological Observatory Network (NEON), Land--Water Interface Images (DP1.20002.001), archived by the PhenoCam Network. Sensor observations: NEON Continuous Discharge (DP4.00130.001), radiation (DP1.00023.001 / DP1.20032.001), surface PAR (DP1.20042.001), water quality (DP1.20288.001) and nitrate (DP1.20033.001). Vision backbone: Meta DINOv3 ViT-B/16. See https://data.neonscience.org/ for NEON documentation and https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m for backbone access and terms. The two learned attention heads are independent course-project checkpoints, not redistributed backbone weights.
