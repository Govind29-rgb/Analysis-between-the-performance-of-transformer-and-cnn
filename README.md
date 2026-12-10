# ViT vs CNN: grocery image classification

Fine-tunes a Vision Transformer and a CNN on the same grocery image dataset, with identical data splits and training settings, then compares their accuracy on held-out images.

## Result

**These scores are not reliable.** The dataset (6,309 images, 11 classes) has consecutive images that are almost identical in the sample checked, so a random 80/20 split puts near-copies in both training and validation. A fair comparison needs a test set kept apart from the training frames.

![Grocery classification accuracy: ViT vs CNN](vit_vs_cnn_accuracy.png)

| Model | Pretrained checkpoint | Validation accuracy |
| --- | --- | --- |
| Vision Transformer | `google/vit-base-patch16-224` | **100.00%** |
| CNN | `microsoft/resnet-50` | 94.47% |

Both models are fine-tuned from pretrained weights, evaluated on the same 20% validation split.

## How the comparison is kept fair

- **Same data:** one 80/20 train/validation split with a fixed seed (`seed=42`), shared by both models.
- **Same training settings:** `train_cnn.py` reuses the exact training arguments from `train_vit.py`.
- **Same metric:** `compare_models.py` evaluates both models on the validation images and plots the accuracy chart.

## Project layout

| File | What it does |
| --- | --- |
| `split_data.py` | Splits `raw_data/` (one folder per class) into `data_split/train` and `data_split/validation` |
| `train_vit.py` | Fine-tunes the Vision Transformer with the Hugging Face `Trainer` |
| `train_cnn.py` | Fine-tunes the ResNet-50 baseline with the same settings |
| `compare_models.py` | Evaluates both models and saves `vit_vs_cnn_accuracy.png` |
| `predict.py` | Classifies a single image with the trained ViT |

## Tech stack

Python, PyTorch, Hugging Face Transformers and Datasets, Matplotlib.

## How to run

```bash
pip install torch transformers datasets accelerate split-folders matplotlib tqdm pillow

# 1. Put your images in raw_data/<class_name>/*.jpg, then split them
python split_data.py

# 2. Train both models
python train_vit.py
python train_cnn.py

# 3. Compare them
python compare_models.py

# 4. Classify one image with the trained ViT
python predict.py
```

`predict.py` reads the model from `./final_grocery_model` and the image from `IMAGE_PATH`, both set at the top of the file.

## What I took from it

The Vision Transformer scored higher than the CNN on this split, but because of the leakage noted above this does not show that either model generalises better. Next steps are a leak-free test set, then attention maps to see what each model looks at.
