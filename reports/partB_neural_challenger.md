# Part B Stage 3 - Neural-network challenger (PyTorch)

All numbers are produced by `scripts/partB_neural_challenger.py`. Inputs are the Stage 2 training and test files transformed by the **same fitted preprocessing** as the saved Stage 2 pipeline (`models/cancel_pipeline.joblib`: build_features then its fitted column transformer), as dense float32 arrays with 34 columns. A stratified 20% of the training set (seed 42) is held out as the validation set: 7,654 fit rows (501 cancelled) and 1,914 validation rows (125 cancelled). Seeds: Python, NumPy and PyTorch set to 42; deterministic algorithms on.


## 1. Architecture and parameter count (task 17)

`CancelMLP(nn.Module)`: Linear(34, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1). Batch normalisation sits **before** each ReLU; the output layer has neither batch normalisation nor ReLU, so it returns a raw logit. All three linear layers use He (Kaiming normal) initialisation for ReLU, with zero biases.

| part | formula | parameters |
|---|---|---|
| Linear(34, 64) | 34 x 64 + 64 | 2,240 |
| BatchNorm1d(64) | 64 scale + 64 shift | 128 |
| Linear(64, 32) | 64 x 32 + 32 | 2,080 |
| BatchNorm1d(32) | 32 scale + 32 shift | 64 |
| Linear(32, 1) | 32 x 1 + 1 | 33 |
| **total by formula** |  | 4,545 |
| **sum(p.numel() for p in model.parameters())** |  | 4,545 |

The two counts are asserted equal. (BatchNorm's running mean and variance are buffers, not trainable parameters, so they are in neither count.)


## 2. Loss and optimiser (task 18)

`nn.BCEWithLogitsLoss(pos_weight=14.277)`: binary cross-entropy on the logit (the sigmoid is inside the loss, which is numerically safer than a separate sigmoid). `pos_weight` = fit-part negatives / positives, so each cancellation weighs about 14 times more, countering the imbalance. Optimiser: Adam, initial learning rate 0.001.


## 3. Training loop, scheduler and early stopping (tasks 19-20)

DataLoader with mini-batches of 256, shuffled each epoch (seeded generator). For every batch the loop runs the five steps in order: `optimizer.zero_grad()`, forward pass, loss, `loss.backward()`, `optimizer.step()`. Validation runs in `model.eval()` mode inside `torch.no_grad()`, so BatchNorm uses its running statistics and no gradients are tracked.

Scheduler: `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on validation PR-AUC - the learning rate halves after 3 epochs without improvement. Early stopping: patience 8 on validation PR-AUC, cap 60 epochs; the best weights are saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`.

Per-epoch log (learning rate read with `optimizer.param_groups[0]["lr"]`, the rate used during that epoch):

| epoch | train loss | val loss | val PR-AUC | learning rate | best so far |
|---|---|---|---|---|---|
| 1 | 1.30031 | 1.16075 | 0.16554 | 0.00100 | yes |
| 2 | 1.14172 | 1.10725 | 0.20918 | 0.00100 | yes |
| 3 | 1.07841 | 1.09369 | 0.22899 | 0.00100 | yes |
| 4 | 1.04242 | 1.07863 | 0.25013 | 0.00100 | yes |
| 5 | 1.00982 | 1.07614 | 0.26183 | 0.00100 | yes |
| 6 | 0.98731 | 1.07382 | 0.27289 | 0.00100 | yes |
| 7 | 0.96357 | 1.07529 | 0.27328 | 0.00100 | yes |
| 8 | 0.94378 | 1.08178 | 0.27212 | 0.00100 |  |
| 9 | 0.93052 | 1.07958 | 0.27942 | 0.00100 | yes |
| 10 | 0.91579 | 1.08918 | 0.27467 | 0.00100 |  |
| 11 | 0.90558 | 1.08601 | 0.27407 | 0.00100 |  |
| 12 | 0.88798 | 1.10723 | 0.26636 | 0.00100 |  |
| 13 | 0.87163 | 1.09976 | 0.27099 | 0.00100 |  |
| 14 | 0.85678 | 1.10989 | 0.27128 | 0.00050 |  |
| 15 | 0.84847 | 1.11242 | 0.27009 | 0.00050 |  |
| 16 | 0.84743 | 1.11099 | 0.26805 | 0.00050 |  |
| 17 | 0.83967 | 1.11905 | 0.26672 | 0.00050 |  |

**Early stopping triggered at epoch 17**: the best validation PR-AUC was **0.2794 at epoch 9**, followed by 8 epochs without improvement. The scheduler lowered the learning rate at epoch(s) 14 (from 0.001 to 0.0005).

**Checkpoint reload:** the saved state_dict was loaded into a freshly constructed `CancelMLP`; its validation logits match those the model produced at epoch 9, when the weights were saved, within 0.0e+00 (asserted below 1e-6), and its validation PR-AUC equals the best value recorded during training.


## 4. Comparison with the Stage 2 model on the test set (task 21)

Threshold rule (never the test set): the Stage 2 model keeps its threshold 0.60, chosen by business cost on training out-of-fold predictions (`models/cancel_threshold.json`); the network's threshold 0.57 is chosen by the same cost rule (INR 120 per missed cancellation, INR 15 per unnecessary call) on its validation predictions.

| model | threshold | PR-AUC | recall | precision | cost per 1,000 orders (INR) | orders flagged |
|---|---|---|---|---|---|---|
| Stage 2: (e) XGBoost, scale_pos_weight | 0.6000 | 0.3370 | 0.5605 | 0.2239 | 5,374.1639 | 393 |
| Stage 3: MLP 64-32 | 0.5700 | 0.2718 | 0.5541 | 0.1776 | 6,038.8796 | 490 |

No-skill PR-AUC on the test set = positive rate = 0.0656.

**Recommendation (97 words):** Keep serving the Stage 2 model (XGBoost, scale_pos_weight). On the same test orders the MLP does not beat it: PR-AUC 0.272 vs 0.337, and cost INR 6039 vs 5374 per 1,000 orders, each at its own cost-chosen threshold. The Stage 2 model is also easier to trust and operate: it is explained per order with SHAP or coefficients, it is a small scikit-learn pipeline with no PyTorch dependency at serving time, and it trains in seconds. On about 9,500 tabular rows with a weak signal, the network has no structure to exploit that the simpler model misses.
