
## we have created from scratch "Convolutional Neural Networks"
# CNN from Scratch — Fashion MNIST

**Course:** Deep Learning Theory and Practice (DLTP)  
**Assignment:** 1  
**USN:** PES1PG25CS022

---

## Overview

A Convolutional Neural Network built entirely from first principles using NumPy. No `torch.nn`, no Keras — every operation is hand-coded to demonstrate understanding of how CNNs work internally.

---

## Implemented Tasks

| Task | Description | Code |
|---|---|---|
| Convolution Operation | Sliding-window dot product definition | `convolution_operation()` |
| Conv Layer Forward | im2col → matrix multiply | `ConvLayer.forward()` |
| Conv Layer Backward | dW, dX, db via col2im | `ConvLayer.backward()` |
| MaxPool | Argmax mask — forward & backward | `MaxPool` |
| Flatten | Reshape feature maps to vector | `Flatten` |
| Fully Connected Layer | `Y = XW + b` with ReLU / Softmax | `FCLayer`, `ReLU`, `softmax()` |
| Training Function | Mini-batch SGD, calls all layers in order | `train()` |
| Evaluation | Overall + per-class accuracy on test set | `evaluate()` |

---

## Architecture

```
Input       (N, 1, 28, 28)
Conv1       1 → 8 channels, 3×3 kernel     →  (N, 8, 26, 26)
ReLU
MaxPool     2×2, stride 2                  →  (N, 8, 13, 13)
Conv2       8 → 16 channels, 3×3 kernel    →  (N, 16, 11, 11)
ReLU
MaxPool     2×2, stride 2                  →  (N, 16, 5, 5)
Flatten                                    →  (N, 400)
FC1         400 → 128  +  ReLU
FC2         128 → 10   +  Softmax
```

---

## Dataset

**Fashion-MNIST** — 70,000 grayscale 28×28 images, 10 classes:  
T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

The dataset is downloaded automatically on first run.

---

## Requirements

```
Python 3.x
numpy
```

No other dependencies.

---

## How to Run

```bash
pip install numpy
python cnn_fashion_mnist.py
```

---

## Training Output

```
=== Loading Fashion-MNIST ===
Train: (60000, 1, 28, 28)  Test: (10000, 1, 28, 28)

=== Building CNN ===

=== Training (5 epochs, batch=32) ===
Epoch 1/5  loss=0.7001  train_acc=0.7452  val_acc=0.8064
Epoch 2/5  loss=0.4863  train_acc=0.8237  val_acc=0.8336
Epoch 3/5  loss=0.4344  train_acc=0.8443  val_acc=0.8412
Epoch 4/5  loss=0.4027  train_acc=0.8559  val_acc=0.8514
Epoch 5/5  loss=0.3807  train_acc=0.8645  val_acc=0.8504

=== Evaluation ===
============================================
  Overall Test Accuracy : 85.04%
============================================
Class             Correct    Total     Acc%
--------------------------------------------
T-shirt/top           740     1000   74.00%
Trouser               960     1000   96.00%
Pullover              726     1000   72.60%
Dress                 919     1000   91.90%
Coat                  599     1000   59.90%
Sandal                973     1000   97.30%
Shirt                 748     1000   74.80%
Sneaker               928     1000   92.80%
Bag                   963     1000   96.30%
Ankle boot            948     1000   94.80%
```

---

## Screenshots

### Training Progress
<!-- PASTE SCREENSHOT OF TRAINING OUTPUT HERE -->
![Training Output](screenshots/training.png)

### Evaluation Results
<!-- PASTE SCREENSHOT OF EVALUATION OUTPUT HERE -->
![Evaluation Output](screenshots/evaluation.png)

---

## Results Summary

| Metric | Value |
|---|---|
| Overall Test Accuracy | **85.04%** |
| Best Class | Sandal — 97.30% |
| Hardest Class | Coat — 59.90% |
| Epochs | 5 |
| Batch Size | 32 |
| Learning Rate | 0.01 |

---

## Project Structure

```
UE24CS645BC2_PES1PG25CS025_Fashion_MNIST_CNN/
├── cnn_fashion_mnist.py   ← all layers + training + evaluation
├── README.md
├── screenshots/
│   ├── training.png       ← paste your screenshot here
│   └── evaluation.png     ← paste your screenshot here
└── data/                  ← auto-created on first run
```

---

## Author

**Name:** Dereddy MaheswaraReddy 
**USN:** PES1PG25CS022  
**Email:** dereddymaheswarareddy@gmail.com
**Submitted to:** paragjainpes@gmail.com  
**Subject:** DLTP_Assignment_1
## we have changed some more in it like imported pandas and matplotlib.pyplot

##this is particularly i can say that we made a changes 
