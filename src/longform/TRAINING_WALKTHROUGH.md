# Long-form training: step by step

What `train_longform(dataset_id, ...)` in `src/longform/train.py` does, read from the code
(`train.py`, `prepare_series.py`, `src/modeling/lstm_autoencoder.py`). For settings and the saved model
format, see `README.md` in this folder.

## 1. Setup

- Loads the training config, `config/model_configs/default.yaml` unless a path is given. Defaults: window 60,
  stride 20, hidden size 32, 1 layer, 3 epochs, batch size 128, learning rate 0.001, threshold at the 95th
  percentile, `train_test_split` 0.2.
- Takes a `LongFormConfig` for the long-form settings: `series`, `start`, `end`, `min_readings` (200),
  `max_gap_seconds` (3600), `normalize_fraction` (0.2), `max_windows_per_series` (500).
- Refuses to run if `min_readings` is less than `window_size`, because no series could then fill a window.

## 2. Per-series data preparation

For each row in `series_catalog` for the dataset (or only the keys in `long_config.series`):

### Load (`load_readings`)

Reads the series from `samples` in time order, limited to `start` and `end` if set.

**Numeric series**

- **Value choice.** `value_eu` if every reading in the range has it, otherwise `value_dn`. Chosen once per
  series, never per row. `long_config.value` can force `eu` or `dn`.
- **Duplicates.** Readings at the same timestamp keep the last one (ordered by time, then `sample_id`).
- **Non-finite values** are dropped.
- **No outlier removal.** Every finite reading is kept, including corrupt ones such as 1e37 (see the
  consequences below).
- **Too short.** The series is skipped if fewer than `min_readings` readings remain.

**Categorical (STATUS) series**

- Readings are the `status` text, with the same last-reading-per-timestamp rule.
- The states are sorted and numbered.
- No outlier rule is applied.

### Normalize

- Numeric series: mean and standard deviation from the first 20% of the series' readings. A constant series gets a
  standard deviation of 1.
- Categorical series: mean 0 and standard deviation 1, which has no effect.

### Build windows (`build_windows`)

- Each reading becomes one step with two features:
  1. the z-scored value;
  2. the time since the previous reading, `log1p(dt) / log1p(max_gap_seconds)`, with `dt` capped at
     `max_gap_seconds`.
- A categorical step is `[0, time feature, one-hot of the state]`.
- The series is cut into runs wherever two consecutive readings are more than `max_gap_seconds` (3600 s) apart.
  Sliding windows (`window_size` 60, `stride` 20) are taken inside each run, so a window never crosses a long
  silence such as the days between contact passes.
- The time feature of the first step of every window is set to 0.

### Train split and cap

- The first `train_test_split` fraction of the series' windows, in time order, is kept for training. With the
  default of 0.2 that is the first 20%. Despite the name this is a train fraction, as the config comments say.
- If that is more than `max_windows_per_series` (500), 500 windows are picked evenly across time.
- The rest of the windows are not used for anything. They are not trained on or evaluated.

## 3. Training

- **Feature width.** Categorical series have different numbers of states, so every window is zero-padded to the
  widest series. The model has `2 + (most states)` features, named `value`, `time_since_previous`, `state_0`,
  `state_1`, ...
- **Model.** One `LSTMAutoencoder` shared by all series.
  - The encoder LSTM reads the 60-step window and keeps its final hidden state.
  - That state is repeated 60 times and fed to a decoder LSTM.
  - A linear layer maps the decoder output back to the feature width.
- **Loop.** All series' training windows are concatenated and shuffled. Adam on MSE reconstruction loss, for
  `epochs` passes (3 by default). The mean loss of each epoch is recorded.

## 4. Threshold and save

- The mean squared error is computed per training window, and the `threshold_percentile` (95th) of those errors is
  the anomaly threshold. It comes from the training windows, not from held-out ones.
- A `.pt` file is saved with the weights, feature names, config, threshold, `long_config` and `series_stats`
  (series id, kind, mean, standard deviation and categories per series). A detector needs `series_stats` to scale
  new data the same way.
- A row is written to the `models` table with `pipeline: long_form`, the loss history, and the training and total
  window counts.

## Consequences of this design

- **Corrupt values are not filtered.** A reading like 5.9e37 in the first 20% of a series wrecks that series'
  standard deviation. A value near 1e307 becomes `inf` in float32 and can make the loss and the saved model `NaN`.
  Use `series`, `start` or `end` to avoid affected channels.
- **No cross-channel learning.** Each window holds one series, so the model never sees relationships between
  channels.
- **Mixed kinds share one threshold.** Categorical windows are easy to reconstruct and pull the percentile down.
  In one real run the loss was 0.054 with 4 numeric and 5 categorical series, against about 0.29 for the same
  numeric series alone.
- **The time feature is also reconstructed.** It is part of the MSE, so the model is partly scored on predicting
  the irregular timing.
- **Memory.** All training windows are held in memory at once. With 900+ series and a 500-window cap, a
  full-dataset run needs `series`, `start` or `end` to keep it small.
- **Training only.** There is no long-form detection or evaluation yet, so nothing shows whether the model
  catches real anomalies.
