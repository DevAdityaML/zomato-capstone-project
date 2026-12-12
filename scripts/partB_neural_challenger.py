"""Part B Stage 3: neural-network challenger (PyTorch MLP) for the cancellation task.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural_challenger.py
Needs the Stage 2 outputs: models/cancel_pipeline.joblib and models/cancel_threshold.json.
Writes reports/partB_neural_challenger.md and models/cancel_mlp.pt.
Protocol: early stopping, the learning-rate schedule and the network's threshold use only the 20% validation part of
the training set; the test set is used once, for the final comparison.
"""
import json
import os
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import SEED, TARGET_CANCEL
from src.reporting import Report

t0 = time.time()
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
os.makedirs("models", exist_ok=True)

COST_FN, COST_FP = 120, 15
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8
MODEL_PATH = "models/cancel_mlp.pt"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train[TARGET_CANCEL].astype(int).to_numpy()
y_test = test[TARGET_CANCEL].astype(int).to_numpy()

# ---------------------------------------------------------------- the same fitted preprocessing as Stage 2
stage2 = joblib.load("models/cancel_pipeline.joblib")       # a file we created ourselves (trusted source)
with open("models/cancel_threshold.json") as f:
    stage2_cfg = json.load(f)
prep = Pipeline([("features", stage2.named_steps["features"]), ("prep", stage2.named_steps["prep"])])
X_all = np.asarray(prep.transform(train), dtype=np.float32)    # dense arrays
X_test = np.asarray(prep.transform(test), dtype=np.float32)
idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_train, random_state=SEED)
X_tr, X_val, y_tr, y_val = X_all[idx_tr], X_all[idx_val], y_train[idx_tr], y_train[idx_val]
n_in = X_all.shape[1]
print(f"Stage 2 model: {stage2_cfg['model']} (threshold {stage2_cfg['threshold']}); input features {n_in}; "
      f"fit {len(y_tr)} / validation {len(y_val)} rows")


# ---------------------------------------------------------------- Task 17: the network
class CancelMLP(nn.Module):
    """n_in -> 64 -> 32 -> 1. Each hidden linear layer: BatchNorm BEFORE ReLU. Output layer: plain linear (a logit)."""

    def __init__(self, n_inputs):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):                  # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                                 # raw logit; sigmoid is inside the loss


model = CancelMLP(n_in)
linear_params = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
bn_params = 2 * 64 + 2 * 32                                           # scale (gamma) and shift (beta) per unit
formula_count = linear_params + bn_params
torch_count = sum(p.numel() for p in model.parameters())
assert formula_count == torch_count
print(f"Parameters: formula {formula_count} = torch {torch_count}")

# ---------------------------------------------------------------- Task 18: loss and optimiser
pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

# ---------------------------------------------------------------- Task 19-20: training loop, scheduler, early stopping
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
X_val_t = torch.from_numpy(X_val)


def logits_of(net, X):
    net.eval()
    with torch.no_grad():                                             # evaluation without gradient tracking
        return net(torch.as_tensor(X)).numpy()


history, best_ap, best_epoch, bad_epochs = [], -1.0, 0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()           # 1. zero the gradients
        logits = model(xb)              # 2. forward pass
        loss = loss_fn(logits, yb)      # 3. loss
        loss.backward()                 # 4. backward pass
        optimizer.step()                # 5. optimiser step
        running += loss.item() * len(yb)
    train_loss = running / len(y_tr)
    val_logits = logits_of(model, X_val)
    val_loss = float(loss_fn(torch.from_numpy(val_logits), torch.from_numpy(y_val.astype(np.float32))))
    val_ap = float(average_precision_score(y_val, val_logits))
    lr_now = optimizer.param_groups[0]["lr"]                           # learning rate used in this epoch
    improved = val_ap > best_ap
    if improved:
        best_ap, best_epoch, bad_epochs = val_ap, epoch, 0
        torch.save(model.state_dict(), MODEL_PATH)                     # keep the best weights
        best_val_logits = val_logits.copy()                            # logits of the model as saved
    else:
        bad_epochs += 1
    history.append({"epoch": epoch, "train loss": train_loss, "val loss": val_loss, "val PR-AUC": val_ap,
                    "learning rate": lr_now, "best so far": "yes" if improved else ""})
    scheduler.step(val_ap)
    if bad_epochs >= PATIENCE:
        print(f"Early stopping at epoch {epoch}: no validation PR-AUC gain for {PATIENCE} epochs "
              f"(best {best_ap:.4f} at epoch {best_epoch})")
        break
stopped_epoch = history[-1]["epoch"]
early_stopped = bad_epochs >= PATIENCE
os.makedirs("reports", exist_ok=True)
pd.DataFrame(history).to_csv("reports/neural_epochs.csv", index=False)   # per-epoch log as a CSV file
print(f"Epoch log saved to reports/neural_epochs.csv ({len(history)} epochs)")

# Reload the best weights into a freshly constructed model and check the logits match.
best_model = CancelMLP(n_in)
best_model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
max_diff = float(np.max(np.abs(logits_of(best_model, X_val) - best_val_logits)))
assert max_diff < 1e-6
assert abs(float(average_precision_score(y_val, logits_of(best_model, X_val))) - best_ap) < 1e-9
print(f"Checkpoint reload: max |logit difference| on validation = {max_diff:.2e}")


# ---------------------------------------------------------------- Task 21: comparison on the test set
def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
val_prob = sigmoid(logits_of(best_model, X_val))
val_costs = [cost_per_1000(y_val, (val_prob >= t).astype(int)) for t in thresholds]
mlp_t = float(thresholds[int(np.argmin(val_costs))])                  # same rule as Stage 2, on validation data
s2_t = float(stage2_cfg["threshold"])                                  # Stage 2 threshold (training out-of-fold)

mlp_prob = sigmoid(logits_of(best_model, X_test))
s2_prob = stage2.predict_proba(test)[:, 1]


def summary(name, prob, t):
    pred = (prob >= t).astype(int)
    return {"model": name, "threshold": t, "PR-AUC": float(average_precision_score(y_test, prob)),
            "recall": float(recall_score(y_test, pred)), "precision": float(precision_score(y_test, pred, zero_division=0)),
            "cost per 1,000 orders (INR)": cost_per_1000(y_test, pred), "orders flagged": int(pred.sum())}


s2_row = summary(f"Stage 2: {stage2_cfg['model']}", s2_prob, s2_t)
mlp_row = summary("Stage 3: MLP 64-32", mlp_prob, mlp_t)
cmp = pd.DataFrame([s2_row, mlp_row])
print(f"Test: Stage 2 PR-AUC {s2_row['PR-AUC']:.4f}, cost {s2_row['cost per 1,000 orders (INR)']:.1f} | "
      f"MLP PR-AUC {mlp_row['PR-AUC']:.4f}, cost {mlp_row['cost per 1,000 orders (INR)']:.1f}")

mlp_wins = (mlp_row["cost per 1,000 orders (INR)"] < s2_row["cost per 1,000 orders (INR)"]
            and mlp_row["PR-AUC"] > s2_row["PR-AUC"])
cost_gap = s2_row["cost per 1,000 orders (INR)"] - mlp_row["cost per 1,000 orders (INR)"]
s2_short = stage2_cfg["model"].split(") ", 1)[-1]
if mlp_wins:
    recommendation = (
        f"Serve the MLP. On the same test orders it beats the Stage 2 model ({s2_short}) on PR-AUC "
        f"({mlp_row['PR-AUC']:.3f} vs {s2_row['PR-AUC']:.3f}) and saves INR {cost_gap:.0f} per 1,000 orders "
        f"at its cost-chosen threshold. The price is interpretability: the network has no SHAP explanation or rule "
        f"set yet, so operations staff cannot see why an order was flagged, and it needs PyTorch at serving time. "
        f"Before switching, confirm the gain holds on fresh data, because the margin is small relative to the "
        f"fold-to-fold spread seen in Stage 2.")
else:
    recommendation = (
        f"Keep serving the Stage 2 model ({s2_short}). On the same test orders the MLP does not beat it: PR-AUC "
        f"{mlp_row['PR-AUC']:.3f} vs {s2_row['PR-AUC']:.3f}, and cost INR "
        f"{mlp_row['cost per 1,000 orders (INR)']:.0f} vs {s2_row['cost per 1,000 orders (INR)']:.0f} per 1,000 "
        f"orders, each at its own cost-chosen threshold. The Stage 2 model is also easier to trust and operate: it is "
        f"explained per order with SHAP or coefficients, it is a small scikit-learn pipeline with no PyTorch "
        f"dependency at serving time, and it trains in seconds. On about 9,500 tabular rows with a weak signal, "
        f"the network has no structure to exploit that the simpler model misses.")
n_words = len(recommendation.split())
assert n_words <= 150, f"recommendation has {n_words} words"

# ---------------------------------------------------------------- report
rep = Report("Part B Stage 3 - Neural-network challenger (PyTorch)")
rep.p("All numbers are produced by `scripts/partB_neural_challenger.py`. Inputs are the Stage 2 training and test "
      f"files transformed by the **same fitted preprocessing** as the saved Stage 2 pipeline "
      f"(`models/cancel_pipeline.joblib`: build_features then its fitted column transformer), as dense float32 arrays "
      f"with {n_in} columns. A stratified 20% of the training set (seed 42) is held out as the validation set: "
      f"{len(y_tr):,} fit rows ({int(y_tr.sum())} cancelled) and {len(y_val):,} validation rows ({int(y_val.sum())} "
      f"cancelled). Seeds: Python, NumPy and PyTorch set to 42; deterministic algorithms on.")

rep.h("1. Architecture and parameter count (task 17)")
rep.p(f"`CancelMLP(nn.Module)`: Linear({n_in}, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> "
      f"ReLU -> Linear(32, 1). Batch normalisation sits **before** each ReLU; the output layer has neither batch "
      f"normalisation nor ReLU, so it returns a raw logit. All three linear layers use He (Kaiming normal) "
      f"initialisation for ReLU, with zero biases.")
rep.table(pd.DataFrame([
    {"part": f"Linear({n_in}, 64)", "formula": f"{n_in} x 64 + 64", "parameters": n_in * 64 + 64},
    {"part": "BatchNorm1d(64)", "formula": "64 scale + 64 shift", "parameters": 128},
    {"part": "Linear(64, 32)", "formula": "64 x 32 + 32", "parameters": 64 * 32 + 32},
    {"part": "BatchNorm1d(32)", "formula": "32 scale + 32 shift", "parameters": 64},
    {"part": "Linear(32, 1)", "formula": "32 x 1 + 1", "parameters": 33},
    {"part": "**total by formula**", "formula": "", "parameters": formula_count},
    {"part": "**sum(p.numel() for p in model.parameters())**", "formula": "", "parameters": torch_count},
]))
rep.p("The two counts are asserted equal. (BatchNorm's running mean and variance are buffers, not trainable "
      "parameters, so they are in neither count.)")

rep.h("2. Loss and optimiser (task 18)")
rep.p(f"`nn.BCEWithLogitsLoss(pos_weight={float(pos_weight):.3f})`: binary cross-entropy on the logit (the sigmoid is "
      f"inside the loss, which is numerically safer than a separate sigmoid). `pos_weight` = fit-part negatives / "
      f"positives, so each cancellation weighs about {float(pos_weight):.0f} times more, countering the imbalance. "
      f"Optimiser: Adam, initial learning rate 0.001.")

rep.h("3. Training loop, scheduler and early stopping (tasks 19-20)")
rep.p(f"DataLoader with mini-batches of {BATCH}, shuffled each epoch (seeded generator). For every batch the loop "
      f"runs the five steps in order: `optimizer.zero_grad()`, forward pass, loss, `loss.backward()`, "
      f"`optimizer.step()`. Validation runs in `model.eval()` mode inside `torch.no_grad()`, so BatchNorm uses its "
      f"running statistics and no gradients are tracked.")
rep.p(f"Scheduler: `ReduceLROnPlateau(mode=\"max\", factor=0.5, patience=3)` on validation PR-AUC - the learning rate "
      f"halves after 3 epochs without improvement. Early stopping: patience {PATIENCE} on validation PR-AUC, cap "
      f"{MAX_EPOCHS} epochs; the best weights are saved with `torch.save(model.state_dict(), \"{MODEL_PATH}\")`.")
rep.p("Per-epoch log (learning rate read with `optimizer.param_groups[0][\"lr\"]`, the rate used during that epoch):")
rep.table(pd.DataFrame(history), decimals=5)
lrs = [h["learning rate"] for h in history]
drops = [h["epoch"] for i, h in enumerate(history) if i and h["learning rate"] < history[i - 1]["learning rate"]]
rep.p((f"**Early stopping triggered at epoch {stopped_epoch}**" if early_stopped else
       f"**Training ran to the {MAX_EPOCHS}-epoch cap**") +
      f": the best validation PR-AUC was **{best_ap:.4f} at epoch {best_epoch}**"
      + (f", followed by {PATIENCE} epochs without improvement" if early_stopped else "") + ". "
      + (f"The scheduler lowered the learning rate at epoch(s) {', '.join(map(str, drops))} "
         f"(from {lrs[0]:g} to {lrs[-1]:g})." if drops else "The learning rate never needed to drop."))
rep.p(f"**Checkpoint reload:** the saved state_dict was loaded into a freshly constructed `CancelMLP`; its validation "
      f"logits match those the model produced at epoch {best_epoch}, when the weights were saved, within {max_diff:.1e} (asserted below 1e-6), and its validation PR-AUC "
      f"equals the best value recorded during training.")

rep.h("4. Comparison with the Stage 2 model on the test set (task 21)")
rep.p(f"Threshold rule (never the test set): the Stage 2 model keeps its threshold {s2_t:.2f}, chosen by business "
      f"cost on training out-of-fold predictions (`models/cancel_threshold.json`); the network's threshold "
      f"{mlp_t:.2f} is chosen by the same cost rule (INR {COST_FN} per missed cancellation, INR {COST_FP} per "
      f"unnecessary call) on its validation predictions.")
rep.table(cmp)
rep.p(f"No-skill PR-AUC on the test set = positive rate = {y_test.mean():.4f}.")
rep.p(f"**Recommendation ({n_words} words):** {recommendation}")

rep.save("reports/partB_neural_challenger.md")
print(f"Saved {MODEL_PATH}; report written to reports/partB_neural_challenger.md ({time.time() - t0:.0f} s)")