# ISTVT: Interpretable Spatial-Temporal Video Transformer

This repository reproduces the novel method from **"ISTVT: Interpretable Spatial-Temporal Video Transformer for Deepfake Detection" (IEEE TIFS 2023)**.

Implemented paper contributions:

- Xception entry-flow feature extractor only
- 1x1 tokenization of the `19x19x728` feature map without a linear patch projection
- Learnable positional embeddings
- Spatial and temporal classification tokens
- Temporal-first decomposed spatial-temporal self-attention
- Self-subtract mechanism applied only before temporal Query and Key projection
- Binary prediction head trained with `BCEWithLogitsLoss`
- Training, validation, testing, inference, cross-dataset evaluation, and Algorithm 1 style visualization

No baseline architectures are implemented.

## Folder Structure

```text
ISTVT/
|-- attention/
|-- configs/
|-- datasets/
|-- engine/
|-- evaluation/
|-- losses/
|-- models/
|-- modules/
|-- scripts/
|   `-- cross_dataset_eval.py
|-- trainer/
|-- utils/
|-- visualization/
|-- train.py
|-- test.py
|-- infer.py
|-- inference.py
|-- visualize.py
|-- requirements.txt
`-- README.md
```

## Installation

```bash
cd ISTVT
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Dataset Preparation

The loader supports FaceForensics++, Celeb-DF, DFDC, FaceShifter, and DeeperForensics. It reads videos, detects faces with MTCNN, crops using the nose tip as the box center, uses a 1.25 face-box scale, resizes to `300x300`, and samples exactly `6` consecutive frames.

Use auto-discovery for common dataset layouts:

```bash
python train.py --dataset faceforensics --data-root D:\datasets\FaceForensics++
python train.py --dataset celebdf --data-root D:\datasets\Celeb-DF
python train.py --dataset dfdc --data-root D:\datasets\DFDC
python train.py --dataset faceshifter --data-root D:\datasets\FaceShifter
python train.py --dataset deeperforensics --data-root D:\datasets\DeeperForensics
```

Or provide CSV manifests:

```csv
path,label,video_id,dataset
D:\data\real\000.mp4,0,000,faceforensics
D:\data\fake\001.mp4,1,001,faceforensics
```

Labels are `0` for real and `1` for fake. DFDC `metadata.json` files are parsed automatically when present.

## Training

Paper-selected defaults are in [configs/default.yaml](configs/default.yaml):

- Frames: `6`
- Image size: `300x300`
- Xception entry-flow output: `19x19x728`
- Transformer blocks: `12`
- Attention heads: `8`
- Optimizer: `SGD`
- Learning rate: `0.0005`
- Epochs: `100`
- Loss: `BCEWithLogitsLoss`

```bash
python train.py ^
  --dataset faceforensics ^
  --data-root D:\datasets\FaceForensics++ ^
  --output-dir checkpoints\ffpp_istvt
```

Resume training:

```bash
python train.py ^
  --dataset faceforensics ^
  --data-root D:\datasets\FaceForensics++ ^
  --resume checkpoints\ffpp_istvt\last.pth
```

Training includes deterministic seeding, mixed precision, optional multi-GPU `DataParallel`, gradient accumulation, gradient clipping, warmup cosine scheduling, checkpoint saving, best checkpoint saving, TensorBoard logging, optional Weights and Biases logging, and early stopping.

## Testing

```bash
python test.py ^
  --dataset faceforensics ^
  --data-root D:\datasets\FaceForensics++ ^
  --checkpoint checkpoints\ffpp_istvt\best.pth ^
  --output-dir test_outputs\ffpp
```

Outputs:

- `metrics.json`
- `clip_predictions.csv`
- `video_predictions.csv`
- `frame_predictions.csv`
- `roc_curve.csv`
- `roc_curve.png`
- `confusion_matrix.json`
- `confusion_matrix.png`

Metrics include video-level, clip-level, and frame-level accuracy, AUROC, precision, recall, F1, and confusion-matrix counts.

## Cross-Dataset Evaluation

Train on one dataset, then evaluate the same checkpoint on unseen target datasets:

```bash
python scripts\cross_dataset_eval.py ^
  --checkpoint checkpoints\ffpp_istvt\best.pth ^
  --target celebdf=D:\datasets\Celeb-DF ^
  --target dfdc=D:\datasets\DFDC ^
  --manifest-target faceshifter=D:\splits\faceshifter_test.csv ^
  --output-root test_outputs\cross_dataset
```

Each target gets its own evaluation folder with prediction CSVs, ROC curve, confusion matrix, and config snapshot. The script also writes `summary.json` and `summary.csv` under the output root.

## Inference

```bash
python infer.py --video demo.mp4 --checkpoint checkpoints\ffpp_istvt\best.pth
```

`inference.py` is kept as a compatibility wrapper around `infer.py`.

## Visualization

```bash
python visualize.py --video sample.mp4 --checkpoint checkpoints\ffpp_istvt\best.pth
```

Outputs:

```text
heatmap_spatial.mp4
heatmap_temporal.mp4
```

The visualization follows the paper's Algorithm 1. Each transformer block stores temporal and spatial attention maps, backpropagation records their gradients, Eq. (4) forms relevance-weighted attention matrices, Eq. (5) rolls them through the transformer depth, and class-token relevance is reshaped and bilinearly upsampled to the input frame size.

## Notes

The paper specifies a warmup strategy but does not state the warmup duration. This implementation uses configurable linear warmup, defaulting to `5` epochs, while preserving the paper's base learning rate of `0.0005`.

Reported paper metrics are goals for reproduction, not hardcoded outputs. Actual performance depends on the dataset split, preprocessing, random seed, training length, and checkpoint selection.
