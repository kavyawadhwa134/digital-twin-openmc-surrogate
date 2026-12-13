# 6. Digital-twin demonstrator: state estimation with calibrated uncertainty

A monitoring-workflow demonstrator: a recurrent network forecasts the reactor state 5 s ahead
with an uncertainty band, and flags anomalies when observations leave that band.

**It runs on simulated data only** (point kinetics with two-node thermal hydraulics) and is
decoupled from the neutronics surrogates of components 1–4. It is not a twin of a real plant.

<p align="center"><img src="../docs/img/lstm_state_forecaster_forecast_uq.png" width="720"></p>

## Results

- PyTorch LSTM (2 layers, hidden 96, dropout 0.15 kept on at inference for MC-dropout), 20 s
  look-back, 5 s horizon.
- Raw MC-dropout intervals are badly over-confident (16 % inside 1σ). After per-signal variance
  recalibration: **77 % within 1σ, 94 % within 2σ** (ideal 68 / 95 %).
- Anomaly alarm under 2 s after onset in the test transients, with no false alarms.
- A plain MLP baseline gives **lower** endpoint error (fuel temperature 1.2 K vs 1.6 K RMSE); the
  LSTM is kept for its uncertainty, not its accuracy.

## Scripts

| Script | Purpose |
|---|---|
| `simulate_reactor_dynamics.py` | Physics-grounded transients (point kinetics + thermal-hydraulics ODEs). |
| `generate_state_sequences.py` | Labelled sliding-window sequences, anomaly injection. |
| `train_lstm_forecaster.py` | LSTM + MC-dropout + recalibration. |
| `train_state_forecaster.py` | MLP baseline forecaster. |
| `evaluate_digital_twin_robustness.py` | Coverage, horizon degradation, fault classification. |
| `run_first_pipeline.sh` | Minimal end-to-end run. |
