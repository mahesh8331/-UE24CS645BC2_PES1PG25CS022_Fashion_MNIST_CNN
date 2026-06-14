"""
DLTP Assignment 1 — CNN from Scratch on Fashion MNIST
USN: UE24CS645BC2

Tasks implemented:
  1. Convolution operation + ConvLayer (forward + backward)
  2. MaxPool layer
  3. Flatten layer
  4. Fully Connected layer with ReLU / Softmax
  5. Training function
  6. Evaluation
"""

import numpy as np
import struct, gzip, os, urllib.request
import pandas as pd
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')
import seaborn as sns
# ─────────────────────────────────────────────────────────────
# DATASET — Fashion MNIST
# ─────────────────────────────────────────────────────────────

def download_fashion_mnist(data_dir='data'):
    os.makedirs(data_dir, exist_ok=True)
    base = 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/'
    files = [
        'train-images-idx3-ubyte.gz',
        'train-labels-idx1-ubyte.gz',
        't10k-images-idx3-ubyte.gz',
        't10k-labels-idx1-ubyte.gz',
    ]
    for fname in files:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f'  Downloading {fname}...')
            req = urllib.request.Request(base + fname,
                    headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as r, open(fpath, 'wb') as f:
                f.write(r.read())

def load_images(path):
    with gzip.open(path, 'rb') as f:
        _, n, r, c = struct.unpack('>IIII', f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 1, r, c)
        return imgs.astype(np.float32) / 255.0

def load_labels(path):
    with gzip.open(path, 'rb') as f:
        _, n = struct.unpack('>II', f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int32)

def load_data(data_dir='data'):
    download_fashion_mnist(data_dir)
    X_tr = load_images(f'{data_dir}/train-images-idx3-ubyte.gz')
    y_tr = load_labels(f'{data_dir}/train-labels-idx1-ubyte.gz')
    X_te = load_images(f'{data_dir}/t10k-images-idx3-ubyte.gz')
    y_te = load_labels(f'{data_dir}/t10k-labels-idx1-ubyte.gz')
    return X_tr, y_tr, X_te, y_te

def one_hot(y, n_classes=10):
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out

CLASS_NAMES = ['T-shirt/top','Trouser','Pullover','Dress','Coat',
               'Sandal','Shirt','Sneaker','Bag','Ankle boot']


# ─────────────────────────────────────────────────────────────
# TASK 1 — CONVOLUTION OPERATION & CONV LAYER
# ─────────────────────────────────────────────────────────────

def convolution_operation(X, W, b):
    """
    Single-call convolution (no batching) for conceptual clarity.

    X : (C, H, W)      — input feature map
    W : (F, C, kH, kW) — filters
    b : (F,)            — biases
    Returns Y : (F, out_H, out_W)
    """
    C, H, Ww = X.shape
    F, _, kH, kW = W.shape
    out_H = H - kH + 1
    out_W = Ww - kW + 1
    Y = np.zeros((F, out_H, out_W), dtype=np.float32)
    for f in range(F):
        for i in range(out_H):
            for j in range(out_W):
                patch = X[:, i:i+kH, j:j+kW]          # (C, kH, kW)
                Y[f, i, j] = np.sum(W[f] * patch) + b[f]
    return Y


class ConvLayer:
    """
    Convolution layer — forward and backward pass.

    Uses im2col to turn convolution into a matrix multiply,
    which is the same approach cuDNN uses internally.

    W : (F, C, K, K)
    b : (F,)
    """

    def __init__(self, in_channels, out_channels, kernel_size, lr=0.01):
        self.K  = kernel_size
        self.lr = lr
        fan_in  = in_channels * kernel_size * kernel_size
        scale   = np.sqrt(2.0 / fan_in)            # He init (good for ReLU)
        self.W  = np.random.randn(out_channels, in_channels,
                                  kernel_size, kernel_size).astype(np.float32) * scale
        self.b  = np.zeros(out_channels, dtype=np.float32)

    # ── im2col / col2im ─────────────────────────────────────

    @staticmethod
    def im2col(X, K):
        """Unfold X into column matrix for batch convolution."""
        N, C, H, W = X.shape
        out_H = H - K + 1
        out_W = W - K + 1
        col = np.zeros((N, C, K, K, out_H, out_W), dtype=X.dtype)
        for kh in range(K):
            for kw in range(K):
                col[:, :, kh, kw, :, :] = X[:, :, kh:kh+out_H, kw:kw+out_W]
        return col.reshape(N, C * K * K, out_H * out_W)

    @staticmethod
    def col2im(col, X_shape, K):
        """Fold column matrix back into image shape (accumulates grads)."""
        N, C, H, W = X_shape
        out_H = H - K + 1
        out_W = W - K + 1
        col_r = col.reshape(N, C, K, K, out_H, out_W)
        dX = np.zeros(X_shape, dtype=col.dtype)
        for kh in range(K):
            for kw in range(K):
                dX[:, :, kh:kh+out_H, kw:kw+out_W] += col_r[:, :, kh, kw, :, :]
        return dX

    # ── forward pass ────────────────────────────────────────

    def forward(self, X):
        """
        X : (N, C, H, W)
        Y : (N, F, out_H, out_W)
        """
        self.X = X
        N, C, H, W = X.shape
        F = self.W.shape[0]
        K = self.K
        out_H = H - K + 1
        out_W = W - K + 1

        self.col = self.im2col(X, K)           # (N, C*K*K, out_H*out_W)
        W_col = self.W.reshape(F, -1)          # (F, C*K*K)

        # (F, C*K*K) x (N, C*K*K, out_H*out_W) → (N, F, out_H*out_W)
        Y = np.einsum('fc,nco->nfo', W_col, self.col)
        Y = Y.reshape(N, F, out_H, out_W)
        Y += self.b[None, :, None, None]
        return Y

    # ── backward pass ───────────────────────────────────────

    def backward(self, dY):
        """
        dY : (N, F, out_H, out_W)
        returns dX : (N, C, H, W)

        Gradients:
          dW = sum_n  dY_n  x  col_n^T      (filter gradient)
          db = sum_{n,i,j}  dY[n,f,i,j]    (bias gradient)
          dX = col2im( W^T x dY )           (input gradient)
        """
        N, F, out_H, out_W = dY.shape
        K = self.K

        dY_r = dY.reshape(N, F, -1)            # (N, F, out_H*out_W)
        W_col = self.W.reshape(F, -1)           # (F, C*K*K)

        # gradient w.r.t. W
        dW = np.einsum('nfo,nco->fc', dY_r, self.col)
        self.dW = dW.reshape(self.W.shape)

        # gradient w.r.t. b
        self.db = dY.sum(axis=(0, 2, 3))

        # gradient w.r.t. X
        dcol = np.einsum('fc,nfo->nco', W_col, dY_r)   # (N, C*K*K, out_H*out_W)
        dX = self.col2im(dcol, self.X.shape, K)

        # SGD update
        self.W -= self.lr * self.dW
        self.b -= self.lr * self.db

        return dX


# ─────────────────────────────────────────────────────────────
# ACTIVATION — ReLU
# ─────────────────────────────────────────────────────────────

class ReLU:
    def forward(self, X):
        self.mask = (X > 0)
        return X * self.mask

    def backward(self, dY):
        return dY * self.mask


# ─────────────────────────────────────────────────────────────
# TASK 2 — MAXPOOL LAYER
# ─────────────────────────────────────────────────────────────

class MaxPool:
    """
    2×2 Max Pooling with stride 2.

    Forward  : keep the maximum value in each 2×2 window.
    Backward : route gradient only to the position of the max
               (all other positions receive zero gradient).
    """

    def __init__(self, pool_size=2, stride=2):
        self.P = pool_size
        self.S = stride

    def forward(self, X):
        """X : (N, C, H, W)  →  Y : (N, C, out_H, out_W)"""
        N, C, H, W = X.shape
        P, S = self.P, self.S
        out_H = (H - P) // S + 1
        out_W = (W - P) // S + 1

        self.X_shape  = X.shape
        self.max_mask = np.zeros_like(X, dtype=np.float32)
        Y = np.zeros((N, C, out_H, out_W), dtype=X.dtype)

        for i in range(out_H):
            for j in range(out_W):
                patch = X[:, :, i*S:i*S+P, j*S:j*S+P]        # (N, C, P, P)
                flat  = patch.reshape(N, C, -1)
                idx   = flat.argmax(axis=2)                    # (N, C)
                Y[:, :, i, j] = flat[np.arange(N)[:,None],
                                     np.arange(C)[None,:], idx]
                # build gradient mask
                mask_flat = np.zeros_like(flat)
                mask_flat[np.arange(N)[:,None],
                          np.arange(C)[None,:], idx] = 1
                self.max_mask[:, :, i*S:i*S+P, j*S:j*S+P] += \
                    mask_flat.reshape(N, C, P, P)

        return Y

    def backward(self, dY):
        """dY : (N, C, out_H, out_W)  →  dX : (N, C, H, W)"""
        N, C, out_H, out_W = dY.shape
        P, S = self.P, self.S
        dX = np.zeros(self.X_shape, dtype=dY.dtype)

        for i in range(out_H):
            for j in range(out_W):
                mask = self.max_mask[:, :, i*S:i*S+P, j*S:j*S+P]
                dX[:, :, i*S:i*S+P, j*S:j*S+P] += \
                    mask * dY[:, :, i:i+1, j:j+1]

        return dX


# ─────────────────────────────────────────────────────────────
# FLATTEN LAYER
# ─────────────────────────────────────────────────────────────

class Flatten:
    """Reshape (N, C, H, W) → (N, C*H*W) for the FC layers."""

    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dY):
        return dY.reshape(self.shape)


# ─────────────────────────────────────────────────────────────
# TASK 3 — FULLY CONNECTED LAYER
# ─────────────────────────────────────────────────────────────

class FCLayer:
    """
    Y = X @ W + b

    Activation is applied separately (ReLU or Softmax),
    keeping the layer itself activation-agnostic.
    """

    def __init__(self, in_features, out_features, lr=0.01):
        self.lr = lr
        scale   = np.sqrt(2.0 / in_features)
        self.W  = np.random.randn(in_features, out_features).astype(np.float32) * scale
        self.b  = np.zeros(out_features, dtype=np.float32)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dY):
        self.dW = self.X.T @ dY
        self.db = dY.sum(axis=0)
        dX = dY @ self.W.T
        self.W -= self.lr * self.dW
        self.b -= self.lr * self.db
        return dX


# ─────────────────────────────────────────────────────────────
# SOFTMAX + CROSS-ENTROPY LOSS
# ─────────────────────────────────────────────────────────────

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)   # numerical stability
    e = np.exp(Z)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(probs, y_oh):
    return -np.mean(np.sum(y_oh * np.log(probs + 1e-12), axis=1))

def softmax_ce_backward(probs, y_oh):
    """Fused gradient: d(CE)/d(logits) = (probs - y) / N"""
    return (probs - y_oh) / probs.shape[0]


# ─────────────────────────────────────────────────────────────
# CNN MODEL
# ─────────────────────────────────────────────────────────────

class CNN:
    """
    Architecture (valid conv, no padding):
      Input  : (N, 1, 28, 28)
      Conv1  : (N, 8, 26, 26)   ← 1→8 ch, 3×3
      ReLU
      Pool1  : (N, 8, 13, 13)   ← 2×2 MaxPool
      Conv2  : (N, 16, 11, 11)  ← 8→16 ch, 3×3
      ReLU
      Pool2  : (N, 16, 5, 5)    ← 2×2 MaxPool
      Flatten: (N, 400)
      FC1    : (N, 128)  + ReLU
      FC2    : (N, 10)   + Softmax
    """

    def __init__(self, lr=0.01):
        self.conv1 = ConvLayer(1,  8,  3, lr=lr)
        self.relu1 = ReLU()
        self.pool1 = MaxPool()
        self.conv2 = ConvLayer(8,  16, 3, lr=lr)
        self.relu2 = ReLU()
        self.pool2 = MaxPool()
        self.flat  = Flatten()
        self.fc1   = FCLayer(400, 128, lr=lr)
        self.relu3 = ReLU()
        self.fc2   = FCLayer(128,  10, lr=lr)

    def forward(self, X):
        x = self.conv1.forward(X)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)
        x = self.conv2.forward(x)
        x = self.relu2.forward(x)
        x = self.pool2.forward(x)
        x = self.flat.forward(x)
        x = self.fc1.forward(x)
        x = self.relu3.forward(x)
        x = self.fc2.forward(x)
        return softmax(x)

    def backward(self, probs, y_oh):
        g = softmax_ce_backward(probs, y_oh)
        g = self.fc2.backward(g)
        g = self.relu3.backward(g)
        g = self.fc1.backward(g)
        g = self.flat.backward(g)
        g = self.pool2.backward(g)
        g = self.relu2.backward(g)
        g = self.conv2.backward(g)
        g = self.pool1.backward(g)
        g = self.relu1.backward(g)
        g = self.conv1.backward(g)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


# ─────────────────────────────────────────────────────────────
# TASK 4 — TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────

def train(model, X_train, y_train, X_val, y_val,
          epochs=5, batch_size=32):
    """
    Mini-batch SGD loop.

    Each iteration:
      1. Forward pass  → probabilities
      2. Cross-entropy loss
      3. Backward pass → gradient updates
    """
    N = len(X_train)
    history = {'loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(N)
        X_train, y_train = X_train[idx], y_train[idx]

        total_loss, correct = 0.0, 0

        for start in range(0, N, batch_size):
            Xb = X_train[start:start + batch_size]
            yb = y_train[start:start + batch_size]
            yb_oh = one_hot(yb)

            probs = model.forward(Xb)
            loss  = cross_entropy(probs, yb_oh)
            model.backward(probs, yb_oh)

            total_loss += loss * len(Xb)
            correct    += (probs.argmax(1) == yb).sum()

            # progress dot every 200 batches
            step = start // batch_size
            if step % 200 == 0:
                print('.', end='', flush=True)

        train_acc = correct / N
        avg_loss  = total_loss / N

        # validation accuracy
        val_preds = np.concatenate([
            model.predict(X_val[s:s+256]) for s in range(0, len(X_val), 256)
        ])
        val_acc = (val_preds == y_val).mean()

        history['loss'].append(avg_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f'\nEpoch {epoch}/{epochs}  '
              f'loss={avg_loss:.4f}  '
              f'train_acc={train_acc:.4f}  '
              f'val_acc={val_acc:.4f}')

    return history


# ─────────────────────────────────────────────────────────────
# TASK 5 — EVALUATE
# ─────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test):
    """Overall accuracy + per-class breakdown."""
    preds = np.concatenate([
        model.predict(X_test[s:s+256]) for s in range(0, len(X_test), 256)
    ])
    overall = (preds == y_test).mean()
    print(f'\n{"="*44}')
    print(f'  Overall Test Accuracy : {overall*100:.2f}%')
    print(f'{"="*44}')
    print(f'{"Class":<16} {"Correct":>8} {"Total":>8} {"Acc%":>8}')
    print('-' * 44)
    for c, name in enumerate(CLASS_NAMES):
        mask = (y_test == c)
        corr = (preds[mask] == y_test[mask]).sum()
        tot  = mask.sum()
        print(f'{name:<16} {corr:>8} {tot:>8} {100*corr/tot:>7.2f}%')
    return overall


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    np.random.seed(42)

    print('=== Loading Fashion-MNIST ===')
    X_train, y_train, X_test, y_test = load_data()
    print(f'Train: {X_train.shape}  Test: {X_test.shape}')

    print('\n=== Building CNN ===')
    model = CNN(lr=0.01)

    print('\n=== Training (5 epochs, batch=32) ===')
    history = train(model, X_train, y_train, X_test, y_test,
                    epochs=5, batch_size=32)

    print('\n=== Evaluation ===')
    evaluate(model, X_test, y_test)