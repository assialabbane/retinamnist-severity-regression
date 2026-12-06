# Medical Image Ordinal Regression with PyTorch

An educational medical-AI project that predicts the ordered diabetic-retinopathy severity level (0-4) from retinal fundus images in RetinaMNIST. It compares a custom CNN with ImageNet-pretrained ResNet18 and EfficientNet-B0 using ordinal classification rather than treating disease severity as an unordered class or an unconstrained continuous value.

> **Research and education only.** This project is not a medical device and must not be used for diagnosis, treatment, or clinical decision-making.

## Motivation

Severity levels have a natural order: confusing levels 1 and 2 is not equivalent to confusing levels 0 and 4. The project therefore uses a cumulative ordinal objective, reports distance-aware regression metrics, inspects errors by severity, and generates Grad-CAM visualizations for ResNet18.

## Model architecture

All models produce four cumulative logits corresponding to the events `severity > 0`, `severity > 1`, `severity > 2`, and `severity > 3`.

- **Ordinal head:** a shared scalar severity score and strictly ordered learned thresholds produce rank-consistent logits. Binary cross-entropy over the four threshold targets trains the ordinal model. The expected severity is the sum of the four predicted exceedance probabilities.
- **Custom CNN:** three convolutional blocks with batch normalization and pooling.
- **ResNet18:** ImageNet-pretrained backbone, first trained with a frozen backbone and then fine-tuned at its final residual block.
- **EfficientNet-B0:** ImageNet-pretrained backbone, trained with the same two-stage strategy. It can be omitted by selecting a different `--model`.

Transfer-learning runs use early stopping on validation MAE and a `ReduceLROnPlateau` scheduler. The best validation checkpoint is restored before the test split is evaluated.

## Data pipeline

- Official RetinaMNIST train, validation, and test splits; input resolutions of 128 or 224 pixels.
- Training-only random horizontal flip, small rotation, affine translation/scale, and modest color jitter.
- Validation and test use deterministic tensor conversion and ImageNet normalization.
- A `WeightedRandomSampler` balances the expected training exposure across severity levels. The notebook and CLI report the actual class counts for each split.

The test set is reserved for final evaluation. It is not used for checkpoint selection or training.

## Training

Python 3.10+ is recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train and compare all three architectures at 128×128:

```bash
python train.py --model all --size 128 --epochs 20 --stage1-epochs 5 --batch-size 32 --seed 42
```

For a higher-resolution run, reduce the batch size to fit available GPU memory:

```bash
python train.py --model all --size 224 --epochs 20 --stage1-epochs 5 --batch-size 16 --seed 42
```

Train one architecture:

```bash
python train.py --model resnet18 --size 128 --epochs 20 --stage1-epochs 5
python train.py --model efficientnet_b0 --size 224 --epochs 20 --stage1-epochs 5 --batch-size 16
```

The dataset downloads to `~/.medmnist` by default. To use a local dataset directory:

```bash
python train.py --model all --size 128 --data-root path/to/medmnist
```

The ResNet18 and EfficientNet-B0 ImageNet weights may need to download on the first run. On Kaggle, enable a GPU accelerator and Internet access if the weights are not already cached.

### Kaggle notebook

The notebook at [notebooks/medical-image-regression-retinamnist.ipynb](notebooks/medical-image-regression-retinamnist.ipynb) runs the same package on Kaggle. Add the MedMNIST input containing `retinamnist_128.npz` and a Kaggle Input containing the project source. Preserve the root `train.py` and `src/` folder, or upload `retinamnist-source.zip` with that structure; the notebook extracts the archive into `/kaggle/working` when needed. A flat upload is not sufficient because the root launcher and `src/train.py` are distinct files.

## Inference

Use a checkpoint produced by training:

```bash
python predict.py --image path/to/retinal_image.png --model resnet18 --size 128
```

Output includes the expected severity score and its rounded class. Use `--checkpoint` to specify another checkpoint path; `--device cpu` or `--device cuda` can override automatic device selection.

## Evaluation and outputs

The final comparison reports MAE, RMSE, R², and rounded accuracy against a mean-score baseline. The table below records a run with 128x128 images, seed 42, and a Tesla T4 GPU. The official test split contains 400 images; severity level 4 has only 20 test examples, so per-class results should be interpreted cautiously.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Accuracy ↑ |
|---|---:|---:|---:|---:|
| Mean-score baseline | 1.183 | 1.309 | 0.000 | 11.5% |
| Custom CNN | 0.824 | 1.075 | 0.325 | 40.3% |
| ResNet18 | **0.711** | **0.960** | **0.462** | **46.8%** |
| EfficientNet-B0 | 0.769 | 1.019 | 0.394 | 43.8% |

Artifacts are written to `results/` and `checkpoints/`:

- `comparison_<size>.csv`: final test comparison table.
- Per-model prediction CSV, training-history JSON, learning curves, confusion matrix, and class-wise MAE CSV.
- `results/gradcam/`: Grad-CAM overlays for ResNet18, selected from the test split for qualitative inspection only.
- `checkpoints/<model>_<size>_best.pt`: best validation-MAE checkpoint.

Checkpoints are excluded from Git. The included evaluation bundle is in `results/retinamnist-evaluation/`; it contains metrics, predictions, plots, run metadata, and Grad-CAM examples, but not the model checkpoints. Grad-CAM overlays and metric artifacts can be reviewed and selectively committed after a run.

### Historical continuous-regression reference

These are results from the earlier, non-ordinal implementation and are kept only as historical context. They are **not comparable** to the ordinal models above.

| Previous model | MAE ↓ | RMSE ↓ | R² ↑ | Rounded accuracy ↑ |
|---|---:|---:|---:|---:|
| CNN | 0.7364 | 1.0451 | 0.3627 | 0.5050 |
| ResNet18 | 0.5970 | 0.8706 | 0.5578 | 0.5625 |

## Explainability

ResNet18 Grad-CAM uses the final residual block and the differentiable expected-severity score as its target. The generated overlays are qualitative model explanations, not evidence that the model attends only to clinically relevant anatomy. Inspect them under `results/gradcam/` after a run.

## Project structure

```text
.
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   └── gradcam.py
├── tests/
│   └── test_ordinal.py
├── notebooks/
│   └── medical-image-regression-retinamnist.ipynb
├── results/
├── checkpoints/
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

## Validation

Run the focused ordinal-regression tests with:

```bash
python -m unittest discover -s tests
```

## Limitations and future work

RetinaMNIST is a small benchmark, so scores from one seed are uncertain and should not be interpreted as clinical performance. Augmentations can alter meaningful color or geometric cues; their suitability needs expert review. Confirm patient-level separation before making any claim about generalization to unseen patients or external clinical data.

Useful next steps include repeated seeds with confidence intervals, ordinal calibration analysis, external validation, more detailed error review with domain experts, and benchmarking alternative ordinal objectives.

## References

- Yang et al. (2023), “MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification,” *Scientific Data*.
- Cao, Mirjalili, and Raschka (2020), “Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation,” *Pattern Recognition Letters*.
- Selvaraju et al. (2017), “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.”
- Tan and Le (2019), “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.”
