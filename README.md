# cafeFin

Let the market steep while you sip.

cafeFin is a Vietnam equity signal research and monitoring CLI. It helps you
ingest market data, scan cross-sectional signals, backtest long-only
portfolios, run robustness sweeps, and monitor research-backed signals without
staring at charts all day.

cafeFin is not affiliated with CafeF. The name refers to cafe-style finance:
patient, low-noise, research-driven market monitoring.

It supports two complementary workflows:

- pair research for a two-ticker relationship such as `VHM` and `VIC`
- universe research for multi-name signal generation, scanning, backtesting,
  and robustness sweeps

This project is for research diagnostics and workflow automation. It is not
investment advice.

## What Regular Users Can Do

With the CLI you can:

- fetch and normalize local market data
- run lead-lag diagnostics on a ticker pair
- generate a latest one-step forecast
- backtest simple pair models
- study gap events and spread mean reversion
- build a Vietnam equity universe and evaluate ranking signals
- run signal robustness sweeps across costs and portfolio settings
- audit market regimes and test risk guardrails using only universe price and volume data
- monitor research-backed signals for review candidates and warnings without generating trading instructions

## Installation

Base install:

```bash
python -m pip install -e .
```

Developer install:

```bash
python -m pip install -e ".[dev]"
```

Vietnam market workflow with `vnstock` support:

```bash
python -m pip install -e ".[vnstock]"
```

Developer install with `vnstock` support:

```bash
python -m pip install -e ".[dev,vnstock]"
```

If you are in an offline or controlled environment and isolated builds are a
problem, use:

```bash
python -m pip install --no-build-isolation -e .
```

After installation, the CLI entry point is:

```bash
cafefin --help
```

Compatibility note:

- the legacy `vvleadlag` command may still work during the transition, but it
  is deprecated

## Quick Start

### Pair workflow

Fetch data for a two-ticker pair and generate a latest forecast:

```bash
cafefin fetch --tickers VHM VIC --start 2018-01-01 --source yahoo --force
cafefin forecast --tickers VHM VIC
```

Vietnam-preferred variant with `vnstock`:

```bash
cafefin fetch --tickers VHM VIC --start 2018-01-01 --source vnstock --force
cafefin forecast --tickers VHM VIC
```

### Universe workflow

Create a universe template, fetch the panel, and run a signal scan:

```bash
cafefin universe-template --output configs/vn30_universe.csv

cafefin fetch-universe \
  --universe configs/vn30_universe.csv \
  --start 2018-01-01 \
  --source vnstock \
  --force

cafefin signal-scan \
  --universe configs/vn30_universe.csv \
  --signals reversal_1d momentum_5d momentum_20d gap_z volume_z vol_adjusted_momentum_5d \
  --horizons 1 5 10 20 \
  --top-n 3 \
  --cost-bps 30
```

## Common CLI Workflows

### 1. Pair diagnostics

Generate lagged correlation, Granger, cointegration, spread diagnostics, and a
Markdown report:

```bash
cafefin diagnose --tickers VHM VIC
```

### 2. Walk-forward pair backtest

Compare several simple forecasting models:

```bash
cafefin backtest \
  --tickers VHM VIC \
  --train-window 500 \
  --horizon 1 \
  --models naive_zero rolling_mean var spread_ecm gap_rule
```

### 3. Latest pair forecast

Produce the latest one-step-ahead forecast from processed local data:

```bash
cafefin forecast --tickers VHM VIC
```

### 4. Gap-event study

Study follower response after large gap events:

```bash
cafefin gap-study \
  --tickers VHM VIC \
  --threshold 2.0 \
  --gap-vol-window 60 \
  --min-abs-pct 0.015 \
  --horizons 1 2 3 5 10
```

### 5. Spread mean-reversion study

Study spread episodes and forward reversion:

```bash
cafefin spread-study \
  --tickers VHM VIC \
  --beta-mode static_full_sample \
  --z-window 252 \
  --z-entry 2.0 \
  --z-exit 0.5 \
  --horizons 1 5 10 20 60
```

### 6. Signal scan on a universe

Rank cross-sectional signals and inspect information coefficients and net
top-bucket returns:

```bash
cafefin signal-scan \
  --universe configs/vn30_universe.csv \
  --signals momentum_5d momentum_20d vol_adjusted_momentum_5d \
  --horizons 1 5 10 20 \
  --top-n 3 \
  --cost-bps 30
```

### 7. Signal backtest

Run a walk-forward long-only portfolio backtest:

```bash
cafefin signal-backtest \
  --universe configs/vn30_universe.csv \
  --signals momentum_20d momentum_5d vol_adjusted_momentum_5d \
  --rebalance 20 \
  --top-n 3 \
  --cost-bps 30
```

### 8. Signal robustness sweep

Stress-test a signal across rebalancing, portfolio size, and transaction cost:

```bash
cafefin signal-robustness \
  --universe configs/vn30_universe.csv \
  --signals momentum_20d momentum_5d vol_adjusted_momentum_5d \
  --rebalances 5 10 20 40 \
  --top-ns 2 3 5 \
  --cost-bps-grid 10 30 50 100
```

### 9. Monitoring

Build a latest monitoring snapshot that stays downstream of research and
validation:

```bash
cafefin signal-monitor \
  --universe configs/vn30_universe.csv \
  --signals momentum_20d \
  --watchlist VHM VIC FPT \
  --config configs/monitoring.yaml
```

Monitoring consumes already-defined signals, regime features, and latest local
data. It does not generate trading instructions or new alpha ideas. The output
uses labels such as candidate, warning, research flag, and requires review.

## Regime and Risk Guardrails

cafeFin can test whether `momentum_20d` works better in supportive market
regimes and can optionally move a backtest to cash when requested guardrails
fail. This first guardrail layer uses only current-universe price and volume
data.

```bash
cafefin regime-audit --universe configs/vn30_universe.csv

cafefin signal-regime \
  --universe configs/vn30_universe.csv \
  --signal momentum_20d \
  --rebalance 20 \
  --top-n 3 \
  --cost-bps 30

cafefin signal-backtest \
  --universe configs/vn30_universe.csv \
  --signals momentum_20d \
  --rebalance 20 \
  --top-n 3 \
  --cost-bps 30 \
  --guardrails trend_up_20d breadth_regime_positive not_extreme_vol liquidity_ok
```

Caveats:

- Guardrails can overfit.
- Regime rules must be validated out of sample.
- Moving to cash may reduce drawdown but can also miss rebounds.
- This is research software, not investment advice.

## Outputs and Project Layout

The CLI writes outputs into a shared project layout:

- `data/raw/`
  - vendor-specific raw price downloads
- `data/processed/`
  - normalized pair-level prices, returns, and features
- `data/processed/universe/`
  - wide universe matrices such as `adj_close.csv`, `signals.csv`, `volume.csv`,
    and `regime_features.csv`
- `outputs/tables/`
  - machine-readable CSV outputs
- `outputs/figures/`
  - charts written by the analysis pipelines
- `outputs/reports/`
  - Markdown reports for human review
- `outputs/forecasts/`
  - latest forecast tables

## Data Sources

Supported data source modes:

- `yahoo`
  - easy fallback for pair workflows
- `vnstock`
  - preferred for Vietnam workflows when available

`vnstock` support is optional and requires the `.[vnstock]` extra.

## Important Caveats

- This toolkit is designed for research, diagnostics, and workflow
  reproducibility.
- Results depend on data quality, universe design, transaction costs, and
  liquidity assumptions.
- If adjusted prices are unavailable and `close` is reused as `adj_close`,
  corporate actions can distort results.
- Robust-looking signals should still be stress-tested across universes,
  parameter choices, and implementation assumptions.

## Where to Go Next

- Power-users and Python callers:
  [docs/api_poweruser.md](docs/api_poweruser.md)
- Contributors and maintainers:
  [docs/api_developer.md](docs/api_developer.md)
