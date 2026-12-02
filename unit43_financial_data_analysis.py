# ================================================================
# UNIT 43 - FINANCIAL DATA ANALYSIS MINI PROJECT
# Based on Chapter 9, Samsung Innovation Campus, Steps 1-9.
# Run: python unit43_financial_data_analysis.py
# ================================================================

import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


# ------------------------------ STEP 1 ------------------------------
# Prepare data acquisition and create a stock-data acquisition function.

def get_stock_data(ticker, start, end):
    """Download OHLCV and adjusted-close data for one ticker."""
    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False
    )

    if data.empty:
        raise RuntimeError(
            f"No data was downloaded for {ticker}. "
            "Check your internet connection/ticker and try again later."
        )

    # Flatten yfinance MultiIndex columns, as shown in the chapter.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Remove duplicate columns, reset index, and add ticker label.
    data = data.loc[:, ~data.columns.duplicated()]
    data = data.reset_index()
    data["Ticker"] = ticker
    return data


# Test the function with Disney, as in the chapter.
ticker = "DIS"
start = datetime(2025, 1, 1)
end = datetime.today()

print("\nSTEP 1: Testing stock-data download with Disney (DIS)")
d = get_stock_data(ticker, start, end)
print(d.head())

# Pivot Disney data using only the closing price.
d_pivot = d.pivot(index="Date", columns="Ticker", values="Close")
print("\nDisney closing-price pivot:")
print(d_pivot.head())


# ------------------------------ STEP 2 ------------------------------
# Create data frames for the seven ticker symbols in the chapter:
# SPY, IYW, VT, DBA, TLT, PDBC, IAU.

print("\nSTEP 2: Downloading the seven financial data sets")
tickers = ["SPY", "IYW", "VT", "DBA", "TLT", "PDBC", "IAU"]
ticker_frames = {}

for symbol in tickers:
    # A short pause helps reduce the chance of Yahoo Finance rate limits.
    time.sleep(0.5)
    ticker_frames[symbol] = get_stock_data(symbol, start, end)
    print(f"{symbol}: {len(ticker_frames[symbol])} rows downloaded")

# Inspect one data frame, as in the chapter.
print("\nSPY data-frame information:")
ticker_frames["SPY"].info()

# Pivot each ticker data frame to Date x Ticker using Close.
pivot_frames = {}
for symbol, frame in ticker_frames.items():
    pivot_frames[symbol] = (
        frame.reset_index(drop=True)
             .pivot(index="Date", columns="Ticker", values="Close")
    )

# Combine all seven closing-price data frames side by side.
stock = pd.concat(
    [pivot_frames[symbol] for symbol in tickers],
    axis=1,
    join="outer"
).sort_index()

print("\nCombined closing-price data:")
print(stock.head())

# Save the downloaded/combined data.
stock.to_csv("unit43_stock_closing_prices.csv")


# ------------------------------ STEP 3 ------------------------------
# Visualize closing prices and examine the April 2025 market shock.

print("\nSTEP 3: Plotting closing prices")
plt.style.use("ggplot")
stock.plot(figsize=(20, 10), title="Closing Prices of Selected ETFs")
plt.xlabel("Date")
plt.ylabel("Closing price (USD)")
plt.tight_layout()
plt.savefig("unit43_step3_all_closing_prices.png", dpi=150)
plt.show()

# The chapter examines the period from January to November 2025.
macro_shock = stock.loc["2025-01-01":"2025-11-30"]

macro_shock.plot(
    figsize=(20, 10),
    title="Selected ETF Closing Prices - 2025 Market Period"
)
plt.xlabel("Date")
plt.ylabel("Closing price (USD)")
plt.tight_layout()
plt.savefig("unit43_step3_macro_shock.png", dpi=150)
plt.show()

# Compare assets with different characteristics: SPY, IAU, and TLT.
x = macro_shock.index
s_y = macro_shock[["SPY"]]
i_y = macro_shock[["IAU"]]
t_y = macro_shock[["TLT"]]

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
axs[0].plot(x, s_y)
axs[0].set_title("SPY - S&P 500")
axs[1].plot(x, i_y)
axs[1].set_title("IAU - Gold")
axs[2].plot(x, t_y)
axs[2].set_title("TLT - US Treasury Bonds")

for ax in axs:
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlabel("Date")

fig.suptitle("Comparison of Different Assets During the 2025 Market Period")
plt.tight_layout()
plt.savefig("unit43_step3_asset_comparison.png", dpi=150)
plt.show()


# ------------------------------ STEP 4 ------------------------------
# Visualize trading volume as a bar graph for PDBC.

print("\nSTEP 4: Visualizing PDBC trading volume")
ticker = "PDBC"
df = get_stock_data(ticker, start, end)
print(df.head())

# Keep the Date index and Volume column only.
df = df.set_index("Date")
df = df.drop(
    columns=["Ticker", "High", "Low", "Open", "Close", "Adj Close"],
    errors="ignore"
)
print("\nPDBC volume data:")
print(df.head())

x = df.index
y = df["Volume"]
plt.figure(figsize=(15, 3))
plt.bar(x, y)
plt.title("PDBC Trading Volume")
plt.xlabel("Date")
plt.ylabel("Trading volume")
plt.tight_layout()
plt.savefig("unit43_step4_trading_volume.png", dpi=150)
plt.show()


# ------------------------------ STEP 5 ------------------------------
# Show closing price in the upper grid and volume in the lower grid.

print("\nSTEP 5: Plotting closing price and volume together")
df = get_stock_data("PDBC", start, end).set_index("Date")

fig = plt.figure(figsize=(12, 8))
top_grid = plt.subplot2grid((4, 4), (0, 0), rowspan=3, colspan=4)
bottom_grid = plt.subplot2grid((4, 4), (3, 0), rowspan=1, colspan=4)

top_grid.plot(df.index, df["Close"], label="Close")
top_grid.set_title("PDBC Closing Price")
top_grid.set_ylabel("Closing price")
top_grid.legend()

bottom_grid.plot(df.index, df["Volume"], label="Volume")
bottom_grid.set_title("PDBC Trading Volume")
bottom_grid.set_xlabel("Date")
bottom_grid.set_ylabel("Volume")
bottom_grid.legend()

plt.tight_layout()
plt.savefig("unit43_step5_price_and_volume.png", dpi=150)
plt.show()


# ------------------------------ STEP 6 ------------------------------
# Calculate daily percentage change using Series.shift().
# Formula: ((today's close / previous day's close) - 1) * 100.

print("\nSTEP 6: Calculating daily percentage change for SPY")
spy_daily_pc = (stock["SPY"] / stock["SPY"].shift(1) - 1) * 100
spy_daily_pc.iloc[0] = 0
print(spy_daily_pc.head())

spy_daily_pc.plot(figsize=(12, 5), title="SPY Daily Percentage Change")
plt.xlabel("Date")
plt.ylabel("Daily change (%)")
plt.tight_layout()
plt.savefig("unit43_step6_spy_daily_percentage_change.png", dpi=150)
plt.show()

# Histogram showing the frequency distribution in 50 bins.
plt.figure(figsize=(10, 6))
plt.hist(spy_daily_pc.dropna(), bins=50)
plt.title("Frequency Distribution of SPY Daily Percentage Change")
plt.xlabel("Daily percentage change (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("unit43_step6_spy_daily_histogram.png", dpi=150)
plt.show()


# ------------------------------ STEP 7 ------------------------------
# Calculate daily percentage changes for all tickers and cumulative returns.
# The chapter uses cumsum() for the cumulative daily-return series.

print("\nSTEP 7: Daily percentage changes and cumulative returns")
stock_daily_pc = (stock - stock.shift(1)) / stock.shift(1) * 100
stock_daily_pc = stock_daily_pc.replace([np.inf, -np.inf], np.nan)
stock_daily_pc = stock_daily_pc.fillna(0)

print("\nDaily percentage changes:")
print(stock_daily_pc.head())

stock_d_cr = stock_daily_pc.cumsum()
print("\nCumulative daily percentage changes (chapter's cumsum method):")
print(stock_d_cr.head())

stock_d_cr.plot(figsize=(20, 10), title="Cumulative Daily Percentage Changes")
plt.xlabel("Date")
plt.ylabel("Cumulative change (%)")
plt.tight_layout()
plt.savefig("unit43_step7_cumulative_returns.png", dpi=150)
plt.show()

stock_daily_pc.to_csv("unit43_daily_percentage_changes.csv")
stock_d_cr.to_csv("unit43_cumulative_daily_changes.csv")


# ------------------------------ STEP 8 ------------------------------
# Analyze correlation and visualize it as a heatmap.

print("\nSTEP 8: Correlation analysis")
df_corr = stock_daily_pc.corr()
print(df_corr)

plt.figure(figsize=(10, 10))
plt.imshow(df_corr, cmap="hot", interpolation="none")
plt.colorbar(label="Correlation coefficient")
plt.xticks(range(len(df_corr)), df_corr.columns, rotation=45)
plt.yticks(range(len(df_corr)), df_corr.columns)
plt.title("Correlation Heatmap of Daily Percentage Changes")
plt.tight_layout()
plt.savefig("unit43_step8_correlation_heatmap.png", dpi=150)
plt.show()

# Scatter plot example from the chapter.
plt.figure(figsize=(7, 5))
plt.scatter(df_corr["SPY"], df_corr["VT"])
plt.xlabel("Correlation with SPY")
plt.ylabel("Correlation with VT")
plt.title("Correlation Comparison: SPY and VT")
plt.tight_layout()
plt.savefig("unit43_step8_correlation_scatter.png", dpi=150)
plt.show()


# ------------------------------ STEP 9 ------------------------------
# Calculate rolling standard deviation over a 75-day window.
# This is the volatility measure used in the chapter.

print("\nSTEP 9: Calculating 75-day rolling volatility")
periods = 75
vol = stock_daily_pc.rolling(window=periods).std()
print(vol.tail())

vol.to_csv("unit43_75_day_rolling_volatility.csv")

vol["SPY"].plot(label="SPY")
vol["TLT"].plot(label="TLT")
vol["DBA"].plot(label="DBA")
plt.title("75-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Rolling standard deviation (%)")
plt.legend()
plt.tight_layout()
plt.savefig("unit43_step9_rolling_volatility.png", dpi=150)
plt.show()

print("\nUNIT 43 COMPLETED.")
print("CSV files and graph images have been saved in the current project folder.")