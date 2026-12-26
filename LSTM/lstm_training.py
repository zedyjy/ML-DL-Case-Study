# %%
# Training helpers shared by the smoke test, the 5-fold CV run and the final model:
#     from lstm_training import make_loss, train_one_epoch, predict
# Kept in one place so every script trains and predicts in exactly the same way.
import time

import numpy as np
import torch
from torch import nn

import lstm_config as cfg
import model_inputs as mi


def loss_weights(d: dict) -> np.ndarray:
    # model_inputs gives full inverse-frequency weights (mean 1). Raising them to a power
    # below 1 softens them: 0.5 = square root. Renormalised so the average stays 1.
    w = d["class_weights"].astype(np.float64) ** cfg.CLASS_WEIGHT_POWER
    return (w / w.mean()).astype(np.float32)


def make_loss(d: dict, device) -> nn.Module:
    # Cross-entropy with class weights: a stairs window counts more than a sitting window,
    # so the model cannot score well by ignoring rare classes.
    weights = torch.tensor(loss_weights(d), device=device)
    return nn.CrossEntropyLoss(weight=weights)


def train_one_epoch(model, d: dict, optimizer, loss_fn, device, seed: int) -> dict:
    # One pass over all training windows in random order. model_inputs.train_batches does
    # rotation augmentation + scaling per batch; a new seed per epoch = new order + new angles.
    model.train()                     # dropout ON
    total_loss, n_seen = 0.0, 0
    start = time.time()
    for xb, yb in mi.train_batches(d, cfg.BATCH_SIZE, augment=cfg.AUGMENT_ROTATION, seed=seed):
        xb = torch.from_numpy(xb).to(device)
        yb = torch.from_numpy(yb).long().to(device)

        optimizer.zero_grad()         # forget the gradients of the previous batch
        loss = loss_fn(model(xb), yb) # how wrong the model is on this batch
        loss.backward()               # gradient of the loss for every weight
        # Clip very large gradients: LSTMs occasionally produce a huge step that ruins training.
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()              # move the weights a little downhill

        total_loss += loss.item() * len(yb)
        n_seen += len(yb)
    return {"train_loss": total_loss / n_seen, "seconds": time.time() - start}


@torch.no_grad()                      # no gradients needed: faster, less memory
def predict_logits(model, X: np.ndarray, device, batch_size: int = 1024) -> torch.Tensor:
    # X is already scaled (d["X_val"], d["X_heldout"], d["X_har70"]); no augmentation here.
    # Returns the 7 class scores per window, on the CPU.
    model.eval()                      # dropout OFF
    out = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(device)
        out.append(model(xb).cpu())
    return torch.cat(out)


def predict(model, X: np.ndarray, device) -> np.ndarray:
    # Predicted class number per window = the class with the highest score.
    return predict_logits(model, X, device).argmax(dim=1).numpy()


def evaluate(model, X: np.ndarray, y: np.ndarray, loss_fn, device) -> dict:
    # Predictions + loss on a fixed set (used for the early-stopping people every epoch).
    # Same weighted loss as in training, so "val loss" measures the same thing.
    logits = predict_logits(model, X, device)
    loss = nn.functional.cross_entropy(logits, torch.from_numpy(y).long(),
                                       weight=loss_fn.weight.cpu()).item()
    return {"y_pred": logits.argmax(dim=1).numpy(), "loss": loss}
