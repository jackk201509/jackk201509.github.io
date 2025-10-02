---
layout: post
title: "Temporal Fusion Transformer — a practical intro"
description: "What TFT is, when to use it, and a minimal example"
tags: [time-series, forecasting, deep-learning]
---

*Last updated: Oct 1, 2025*

## TL;DR
Temporal Fusion Transformer (TFT) is a neural forecasting architecture that **mixes LSTM encoders with attention layers** to handle:
- **Static covariates** (per-entity attributes),
- **Observed covariates** (known only up to now: weather so far, demand so far),
- **Known future inputs** (calendar features, prices/promotions, holidays),
- **Multi-horizon forecasts** (e.g., predict the next 24/168 steps at once).

It’s built for **interpretable** multi-variate, multi-horizon forecasting with variable selection and attention visualizations.

---

## Why/when to use TFT
- You have **many related series** (stores, routes, sensors) and want a **global model**.
- You have **known future features** (calendar, planned events, tariffs, closures) you want the model to leverage.
- You care about **feature importance** and **temporal attention** to understand drivers.

**Maybe not the best fit** if:
- You only have a single short series with no covariates (try classical methods first).
- You need **strictly online** ultra-low-latency updates (TFT is heavier than, say, ARIMA/ETS or a small RNN).

---

## Core ideas in 30 seconds
- **Gating & variable selection:** per variable gates learn which inputs matter and when.
- **LSTM encoders:** capture local temporal patterns per entity.
- **Attention decoder:** fuses information across time for multi-step prediction.
- **Static enrichment:** injects entity metadata to shift/scale dynamics (e.g., route type, station class).
- **Interpretability hooks:** attention maps + variable selection weights.

---

## Minimal code example (PyTorch Forecasting)
> This snippet shows the shape of things. Replace the dataset part with your own data frame.
> Requires: `pytorch-forecasting`, `pytorch-lightning`, `torch`, `pandas`.

```python
import pandas as pd
import numpy as np
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_lightning import Trainer
import torch

# --- 1) make or load data ---
# Columns needed (common pattern):
# group_id (entity id), time_idx (integer time), value (target)
# known_future (e.g., day-of-week), observed_past (e.g., lagged features)
N_ENTITIES = 20
H = 24  # prediction length
T = 365 * 2
rng = np.random.default_rng(0)

df = []
for g in range(N_ENTITIES):
    base = rng.normal(0, 1, T).cumsum() + 10 * np.sin(np.arange(T) * 2*np.pi/7)  # weekly seasonality
    for t in range(T):
        df.append({
            "group_id": f"series_{g}",
            "time_idx": t,
            "value": base[t] + rng.normal(0, 1),
            "dow": t % 7,                          # known future (calendar)
            "promo_flag": int((t % 30) in [1,2]),  # known future (toy)
            "static_cat": f"type_{g % 3}",         # static covariate
        })
df = pd.DataFrame(df)

# --- 2) define dataset objects ---
max_encoder_length = 7*4           # history length (e.g., 4 weeks)
max_prediction_length = H          # forecast horizon

training_cutoff = df["time_idx"].max() - max_prediction_length
train_ds = TimeSeriesDataSet(
    df[lambda x: x.time_idx <= training_cutoff],
    time_idx="time_idx",
    target="value",
    group_ids=["group_id"],
    static_categoricals=["static_cat"],
    time_varying_known_reals=["time_idx", "dow", "promo_flag"],
    time_varying_unknown_reals=["value"],
    max_encoder_length=max_encoder_length,
    max_prediction_length=max_prediction_length,
    target_normalizer=None,  # add normalization if needed
    categorical_encoders={"group_id": NaNLabelEncoder().fit(df.group_id)}
)

val_ds = TimeSeriesDataSet.from_dataset(train_ds, df, predict=True, stop_randomization=True)
train_loader = train_ds.to_dataloader(train=True, batch_size=64, num_workers=0)
val_loader = val_ds.to_dataloader(train=False, batch_size=64, num_workers=0)

# --- 3) define model ---
tft = TemporalFusionTransformer.from_dataset(
    train_ds,
    learning_rate=3e-3,
    hidden_size=32,
    attention_head_size=4,
    dropout=0.1,
    hidden_continuous_size=16,
    loss=QuantileLoss(),  # pinball loss for probabilistic forecasts
)

# --- 4) train ---
trainer = Trainer(max_epochs=3, enable_checkpointing=False, logger=False, accelerator="cpu")
trainer.fit(tft, train_loader, val_loader)

# --- 5) predict ---
raw_pred = tft.predict(val_loader, return_x=True)
pred = raw_pred[0]  # tensor: [batch, horizon]
# You can also visualize interpretability:
# tft.interpret_output(raw_pred, reduction="sum")
