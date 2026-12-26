# %%
# The LSTM network, and nothing else. Training and evaluation scripts import it:
#     from lstm_model import LSTMClassifier
#
# How it reads one window (128 time steps x 6 sensor values):
#   1. The LSTM walks through the 128 steps in order. At each step it updates a memory of
#      64 numbers (the hidden state) from the new sensor values and what it remembered.
#   2. The memories are turned into one summary of the 2.56 s window (cfg.POOLING):
#      "last" = the memory after the final step, "mean" = the average over all 128 steps.
#   3. A linear layer turns those 64 numbers into 7 scores, one per class ("logits").
#      The highest score is the prediction; softmax would turn them into probabilities,
#      but CrossEntropyLoss does that internally, so the model returns raw scores.
import torch
from torch import nn

import lstm_config as cfg
import config


class LSTMClassifier(nn.Module):
    def __init__(self, n_channels=cfg.N_CHANNELS, hidden_size=cfg.HIDDEN_SIZE,
                 num_layers=cfg.NUM_LAYERS, dropout=cfg.DROPOUT, n_classes=len(config.CLASSES),
                 pooling=None):
        super().__init__()
        # Read cfg.POOLING when the model is built (not at import), so a run's setting applies.
        self.pooling = pooling or cfg.POOLING
        if self.pooling not in ("last", "mean"):
            raise ValueError(f"pooling must be 'last' or 'mean', got {self.pooling!r}")
        # batch_first=True: input is (batch, time, channels) = (N, 128, 6), the layout
        # model_inputs gives for "lstm". dropout= acts between the two stacked layers.
        self.lstm = nn.LSTM(n_channels, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        # A second dropout on the summary, before the classifier, against overfitting.
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x):                   # x: (batch, 128, 6)
        out, _ = self.lstm(x)               # out: (batch, 128, hidden) - memory after every step
        if self.pooling == "last":
            summary = out[:, -1, :]         # memory after the final step: (batch, hidden)
        else:
            summary = out.mean(dim=1)       # average memory over all 128 steps: (batch, hidden)
        return self.head(self.dropout(summary))   # (batch, 7) class scores


def count_parameters(model: nn.Module) -> int:
    # Number of weights the optimiser can change.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    # Apple-silicon GPU if available, otherwise CPU.
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# %%
# Sanity check: push a fake batch and one real batch through an untrained model.
if __name__ == "__main__":
    torch.manual_seed(cfg.SEED)
    device = get_device()
    model = LSTMClassifier().to(device)
    print(model)
    print(f"Trainable parameters: {count_parameters(model):,}")
    print("Device:", device)

    # 1. Fake batch: checks the shapes only.
    fake = torch.randn(cfg.BATCH_SIZE, config.WINDOW_SIZE, cfg.N_CHANNELS, device=device)
    logits = model(fake)
    print(f"\nFake batch in: {tuple(fake.shape)} -> out: {tuple(logits.shape)}")
    assert logits.shape == (cfg.BATCH_SIZE, len(config.CLASSES))

    # 2. One real training batch from model_inputs (rotation + scaling applied).
    import numpy as np
    import model_inputs as mi
    d = mi.prepare("lstm", fold=0)
    xb, yb = next(mi.train_batches(d, cfg.BATCH_SIZE, augment=cfg.AUGMENT_ROTATION, seed=cfg.SEED))
    xb, yb = torch.from_numpy(xb).to(device), torch.from_numpy(yb).long().to(device)
    print(f"Real batch in: {tuple(xb.shape)} {xb.dtype}, mean {xb.mean():.3f}, std {xb.std():.3f}")

    model.eval()
    with torch.no_grad():
        logits = model(xb)
    loss = nn.CrossEntropyLoss()(logits, yb).item()
    # Untrained model guesses ~evenly over 7 classes, so the loss should be near ln(7) = 1.95.
    print(f"Real batch out: {tuple(logits.shape)}, untrained loss {loss:.3f} "
          f"(expected about ln(7) = {np.log(7):.3f})")
    print("Labels in this batch:", {config.CLASSES[c]: int((yb == c).sum()) for c in yb.unique()})
