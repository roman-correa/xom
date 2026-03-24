

# 📈 XOM-ML-Pipeline: Financial Forecasting & Macro Correlation

An end-to-end Python pipeline designed to ingest financial data, engineer technical and macro-economic features, and prepare a scaled, training-ready dataset for Machine Learning models.

## 🚀 Overview
This project automates the workflow of a Financial Data Scientist. It specifically targets **Exxon Mobil (XOM)**, correlating its price action with energy sector benchmarks like WTI Crude Oil and the XLE ETF.

### Key Features
* **Automated Ingestion:** Dual-mode fetching (Historical & Incremental) via `yfinance`.
* **Feature Engineering:** 20+ technical indicators (RSI, MACD, Bollinger Bands, ATR) and volume z-scores.
* **Macro Integration:** Real-time alignment of external signals (Crude Oil, VIX, US Dollar Index).
* **Data Integrity:** Automated scaling using `RobustScaler` and efficient storage using **Apache Parquet**.
* **Interactive Dashboard:** A Streamlit-based interface to visualize data health and feature correlations.

---

## 🛠️ Project Structure
* `pipeline.py`: The main orchestrator. Handles the flow from raw data to final dataset.
* `yfinance_ingest.py`: Manages data acquisition and incremental updates.
* `feature_engineering.py`: Contains the logic for technical indicators and time-based features.
* `macro_signals.py`: Fetches and aligns non-equity signals (commodities, volatility).
* `data_store.py`: Handles merging, data cleaning, scaling, and Parquet I/O.
* `dashboard.py`: Streamlit application for data exploration.
* `config.py`: Centralized configuration for hyperparameters and API settings.

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/roman-correa/xom-ml-pipeline.git
   cd xom-ml-pipeline
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Variables:**
   Create a `.env` file in the root directory (refer to `config.py` for required keys if adding Alpaca later). For the current `yfinance` version, no API keys are strictly required for data fetching.

---

## 📊 Usage

### 1. Run the Data Pipeline
The pipeline supports three modes:
* **Full Build:** Wipes old data and builds the 5-year dataset from scratch.
    ```bash
    python pipeline.py --mode full
    ```
* **Update:** Fetches only the newest hourly bars and appends them.
    ```bash
    python pipeline.py --mode update
    ```
* **Status:** Displays a statistical summary of the current dataset.
    ```bash
    python pipeline.py --mode status
    ```

### 2. Launch the Dashboard
To visualize the engineered features and price/macro correlations:
```bash
streamlit run dashboard.py
```

---

## 🧠 Data Pipeline Logic

1.  **Ingestion:** Pulls 2 years of 1h bars + 3 years of 1d bars (resampled) to create a robust 5-year history.
2.  **Alignment:** Uses `merge_asof` to ensure macro signals (like Oil prices) are aligned with stock prices without "look-ahead bias."
3.  **Labeling:** Automatically generates labels for 4h, 8h, and 24h forward returns, suitable for both classification and regression tasks.
4.  **Scaling:** Implements `RobustScaler` to handle financial outliers effectively before saving the metadata for inference.

---

## 👤 Author
**Roman Alejandro Correa Larrea**
* *Data Scientist | Electronic Engineer*
* **LinkedIn:** [in/bigcelph](https://linkedin.com/in/bigcelph)
* **Email:** manchitomesrine@gmail.com

---
