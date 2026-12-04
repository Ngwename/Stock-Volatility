# Stock Volatility Forecasting: HAR vs. Transformer

This project compares econometric, machine learning, and deep learning models for forecasting next-trading-session realized variance in U.S. equities and exchange-traded funds (ETFs). Its main objective is to evaluate whether a multi-scale Transformer can improve upon the Heterogeneous Autoregressive model estimated by Ordinary Least Squares (HAR-OLS).

The complete research workflow is implemented in [Stock_Volatility_Forecasting_HAR_Transformer-3.ipynb](Stock_Volatility_Forecasting_HAR_Transformer-3.ipynb), from data preprocessing to out-of-sample evaluation and statistical robustness testing.

## 1. Dataset and download

The notebook expects historical one-minute OHLCV (open, high, low, close, volume) observations from the Investors Exchange (IEX) feed.

| Dataset characteristic | Description |
| --- | --- |
| Market | U.S. equities and ETFs |
| Date range | March 7, 2022 – November 11, 2026, inclusive |
| Raw frequency | One minute |
| Exchange feed | IEX |
| Trading hours | Regular NYSE-calendar sessions, Eastern Time |
| Original universe | 20 assets |
| Final modeling universe | 19 assets (XLK excluded for insufficient training-period coverage) |
| Forecast target | Next-session realized variance constructed from five-minute bars |

**Where to download the data:** [Alpaca Market Data](https://alpaca.markets/) provides historical IEX stock bars through its API. IEX is available without a paid market-data subscription, subject to account eligibility and API limits. Register for an account and obtain API credentials to retrieve the data.

- [Historical stock data documentation](https://docs.alpaca.markets/us/docs/historical-stock-data-1)
- [Historical bars API reference](https://docs.alpaca.markets/us/reference/stockbars)
- [Alpaca Python SDK documentation](https://alpaca.markets/sdks/python/market_data.html)

The notebook identifies the feed as IEX but does not record the original download provider, price-adjustment setting, or a public archive URL. Alpaca is a documented source for reconstructing a compatible dataset, not a verified link to the exact original CSV files. The original data snapshot is required for exact replication.

### Asset universe

```text
AAPL, BAC, CAT, CVX, HD, IWM, JNJ, JPM, MCD, MRK,
MSFT, NVDA, PG, QQQ, SPY, UNP, WMT, XLF, XLK, XOM
```

### Required CSV format

Save one CSV file per ticker in the `raw/` directory, using uppercase ticker symbols and the `_raw.csv` suffix (for example, `AAPL_raw.csv`). Each file must contain the following columns:

```text
datetime,open,high,low,close,volume,source
```

Timestamps must be timezone-naive local New York time (e.g., `2022-03-07 09:30:00`), and the `source` column must contain `iex`. Do not substitute consolidated SIP data if the goal is to reproduce the IEX-based experiment.

### Download using Python (optional)

If the original CSV files are unavailable, install the Alpaca SDK:

```bash
python -m pip install alpaca-py pandas pandas-market-calendars
```

Set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` as environment variables using your own Alpaca credentials. Never commit credentials to version control. Run the following example from the project root. It uses raw (unadjusted) prices as an explicit reconstruction choice because the original adjustment setting is undocumented.

```python
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

symbols = [
    "AAPL", "BAC", "CAT", "CVX", "HD", "IWM", "JNJ", "JPM", "MCD", "MRK",
    "MSFT", "NVDA", "PG", "QQQ", "SPY", "UNP", "WMT", "XLF", "XLK", "XOM"
]

ny = ZoneInfo("America/New_York")
start = datetime(2022, 3, 7, tzinfo=ny)
end = datetime(2026, 11, 12, tzinfo=ny)
raw_dir = Path("raw")
raw_dir.mkdir(exist_ok=True)

client = StockHistoricalDataClient(
    os.environ["APCA_API_KEY_ID"],
    os.environ["APCA_API_SECRET_KEY"]
)

schedule = mcal.get_calendar("NYSE").schedule("2022-03-07", "2026-11-11")
opens = schedule["market_open"].dt.tz_convert(ny).dt.tz_localize(None)
closes = schedule["market_close"].dt.tz_convert(ny).dt.tz_localize(None)

for symbol in symbols:
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=DataFeed.IEX,
        adjustment=Adjustment.RAW
    )
    df = client.get_stock_bars(request).df.reset_index()
    if df.empty:
        raise RuntimeError(f"No bars returned for {symbol}")

    df["datetime"] = (
        pd.to_datetime(df["timestamp"], utc=True)
        .dt.tz_convert(ny)
        .dt.tz_localize(None)
    )
    session = df["datetime"].dt.normalize()
    df = df.loc[
        (df["datetime"] >= session.map(opens))
        & (df["datetime"] < session.map(closes))
    ].copy()
    df["source"] = "iex"
    columns = ["datetime", "open", "high", "low", "close", "volume", "source"]
    df[columns].sort_values("datetime").to_csv(
        raw_dir / f"{symbol}_raw.csv", index=False
    )
    print(f"{symbol}: {len(df):,} rows saved")
```

This example is not part of the original notebook and has not been executed against the authenticated API. Data revisions, corporate-action adjustments, feed availability, or API limits may affect replication. Review the provider's data-use and redistribution terms before publishing downloaded files.

## 2. Installation and execution

Python 3.12 is recommended (the notebook metadata records Python 3.12.14). Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
```

Install the notebook dependencies:

```bash
python -m pip install numpy pandas matplotlib pandas-market-calendars torch scikit-learn arch scipy statsmodels jupyter
```

The exact package versions from the original environment are not recorded. GPU acceleration is optional; the notebook automatically selects CUDA, Apple Metal Performance Shaders (MPS), or CPU when available.

### Project structure

```text
project/
├── README.md
├── Stock_Volatility_Forecasting_HAR_Transformer-3.ipynb
├── raw/
│   ├── AAPL_raw.csv
│   ├── BAC_raw.csv
│   └── ... (one CSV per ticker)
└── processed/
    └── results/  # generated by the notebook
```

Once the raw files are in place, launch Jupyter from the project root:

```bash
jupyter notebook Stock_Volatility_Forecasting_HAR_Transformer-3.ipynb
```

Select the Python environment containing the dependencies, then restart the kernel and run all cells in order. Full execution includes model tuning, ablation experiments, bootstrap tests, and repeated neural network training.

## 3. Methodology

- Clean and validate minute-level OHLCV data, remove duplicate timestamps, and retain IEX observations.
- Align data to regular NYSE-calendar sessions and aggregate minute bars into five-minute OHLCV bars.
- Calculate daily realized variance as the sum of squared intraday log returns. Retain sessions with at least 80% minute coverage and all expected five-minute intervals.
- Select assets with at least 90% usable training-period sessions, engineer historical volatility and market/sector features, and predict next-session variance.
- Split the observations chronologically (65% training, 20% validation, 15% testing), based on target dates. Estimate feature normalization parameters using training observations only and retain explicit missing-value masks.
- Train neural models using 60-session input sequences, masked QLIKE loss, AdamW optimization, and validation-based early stopping.
- Evaluate all models on common valid observations using QLIKE, RMSE, and MAE, then perform statistical and robustness analyses.

### Chronological data split

| Split | Target-date range | Sessions | Valid asset-session targets |
| --- | --- | ---: | ---: |
| Training | 2022-03-08 – 2025-03-24 | 764 | 14,347 |
| Validation | 2025-03-25 – 2026-03-02 | 235 | 4,449 |
| Test | 2026-03-03 – 2026-11-11 | 177 | 3,362 |

The training counts precede the 60-session sequence warm-up.

## 4. Forecasting models

The notebook compares eight forecasting models:

| Category | Models |
| --- | --- |
| Statistical/econometric | Persistence, Exponentially Weighted Moving Average (EWMA), HAR-OLS, GARCH |
| Machine learning | Ridge regression, Histogram Gradient Boosting |
| Deep learning | CNN-LSTM, Base Transformer |

The **Base Transformer** is a multi-scale architecture that summarizes the latest 1, 5, 22, and 60 trading sessions into four horizon tokens for each asset. It uses learned horizon and asset embeddings, a four-head Transformer encoder layer, and a forecast head applied to the encoded one-session token. The selected configuration uses a hidden dimension of 32 and dropout of 0.1, with 11,009 trainable parameters.

## 5. Results

The following QLIKE (quasi-likelihood) scores are taken from the saved notebook outputs. Lower scores indicate better forecasting performance.

| Model | Validation QLIKE | Test QLIKE |
| --- | ---: | ---: |
| **Base Transformer** | **0.199328** | **0.145358** |
| HAR-OLS | 0.220968 | 0.145859 |
| CNN-LSTM | 0.203920 | 0.149945 |
| Ridge | 0.200840 | 0.150003 |
| EWMA | 0.270597 | 0.153041 |
| Gradient Boosting | 0.225737 | 0.167128 |
| Persistence | 0.273726 | 0.216582 |
| GARCH | 0.418510 | 0.235258 |

The Base Transformer achieves the lowest QLIKE on both validation and test observations. Relative to HAR-OLS, its QLIKE is approximately 9.79% lower on validation and 0.34% lower on testing. However, the test-set difference against HAR-OLS is not statistically significant (adjusted Diebold–Mariano p-value = 0.840265), and the Transformer does not achieve the lowest test RMSE or MAE. These results indicate a modest out-of-sample QLIKE advantage rather than conclusive evidence of superiority over HAR-OLS.

Additional robustness analyses include Diebold–Mariano tests with multiple-comparison correction, a Model Confidence Set with bootstrap block-length sensitivity, horizon-pooling ablation, volatility-regime analysis, and random-seed stability (1729, 42, and 2026).

## 6. Generated outputs

The notebook saves tables, forecasts, and figures to `processed/results/`, including:

- `validation_results.csv` and `test_results.csv`: aggregate forecasting metrics.
- `asset_performance.csv` and `test_forecasts.csv`: asset-level evaluation and realized versus predicted variance.
- `statistical_tests.csv`, `ablation_results.csv`, `regime_performance.csv`, `mcs_results.csv`, `mcs_sensitivity.csv`, `seed_stability.csv`, and `stability_summary.csv`: statistical and robustness results.
- `model_comparison.png`, `asset_performance.png`, `ablation.png`, and `training_convergence.png`: publication-ready figures.

Additional CSV tables document data quality, coverage, descriptive statistics, feature construction, data splits, hyperparameter selection, and training performance.

## 7. Reproducibility and limitations

The primary random seed is 1729. Actual results may vary across hardware, library versions, and data snapshots. IEX represents a single exchange rather than the consolidated U.S. market, and the variance target excludes overnight returns. The findings are specific to the selected assets and study period. This project is intended for financial forecasting research, not as a trading strategy or evidence of investment profitability.
