# Part 2: CNN Computer Vision, Manufacturing Defect Classification

CNN-based prototype for multi-class image classification of synthetic product surface images (normal, scratch, dent, stain).

## Dataset

- Name: Synthetic Manufacturing Defect Image Dataset
- Local path (not committed): ../data/part_2_cnn_computer_vision/
- Source: Shared Google Drive folder (synthetic dataset pack, Part 2)
- Files: images with subfolders normal, scratch, dent, stain; labels.csv
- Dictionary: ../data/part_2_cnn_computer_vision/data_dictionary.md

## Problem type (Task 1)

Image classification: each image has one label (defect type or normal). The dataset does not provide bounding boxes or pixel masks, so object detection and segmentation are not appropriate.

## Project structure

part-2-cnn-computer-vision/
  README.md
  notebook.ipynb
  requirements.txt
  sample_predictions/
    prediction_outputs.png
  results/
    accuracy_loss_curves.png
    confusion_matrix.png

## Setup

cd part-2-cnn-computer-vision
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb

Run all cells to train the model and regenerate plots under results/ and sample_predictions/.

## Approach (summary)

| Step | Description |
|------|-------------|
| Exploration | 4 classes, 120 images each, 96x96 RGB |
| Preprocessing | Resize to 64x64, scale pixels to [0, 1], stratified train/test split, light augmentation on training |
| Model | Conv2D, ReLU, MaxPooling (2 blocks), Flatten, Dense, Softmax (4 classes) |
| Evaluation | Train/val/test metrics, confusion matrix, sample prediction grid |

---

## Task 6: CNN concept explanation

### What is convolution?

A convolution slides small learnable filters (kernels) over an image. Each filter detects local patterns (edges, textures, defect shapes) by multiplying weights over a patch of pixels and summing the result. Stacking conv layers builds hierarchies: early layers see simple edges; deeper layers combine them into defect-like structures.

### Why is pooling used?

Pooling (e.g. max pooling) downsamples feature maps by taking the maximum (or average) in each window. It reduces spatial size, lowers computation, and adds tolerance to small shifts; the same scratch slightly moved still activates similar pooled features.

### Why is ReLU commonly used in CNNs?

ReLU (max(0, x)) is cheap, avoids vanishing gradients for positive activations, and introduces sparsity (many zeros), which helps training speed and representation (same size vectors). It works well after conv and dense hidden layers before the final softmax output.

### Why are CNNs better than feed-forward networks for images?

A plain feed-forward network flattens the image and treats every pixel independently, needing huge parameter counts and no spatial prior. CNNs exploit locality and translation structure: the same filter is reused across the image (parameter sharing), and depth builds spatial hierarchies, which suits visual patterns like scratches and stains.

---

## Task 7: Business use case mapping, Manufacturing

In manufacturing quality inspection, cameras on the production line capture images of parts or surfaces. A CNN classifier like this prototype can automatically sort images into normal vs defect type (scratch, dent, stain).

Benefits:

- Faster, consistent inspection than manual sampling alone
- Early detection of recurring defect modes (tool wear, handling damage, contamination)
- Data for root-cause analysis and process adjustment

Typical workflow: image capture, preprocessing (resize, normalize), CNN inference, alert or reject gate, log defect class for analytics. This maps directly to the synthetic dataset goal: automated surface defect categorization on a factory floor.

---

## Results

After running notebook.ipynb:

- results/accuracy_loss_curves.png: training and validation loss and accuracy
- results/confusion_matrix.png: test-set confusion matrix
- sample_predictions/prediction_outputs.png: sample test images with true vs predicted labels

