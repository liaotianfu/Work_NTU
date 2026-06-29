# ============================================================
# NASDAQ Prediction Model Comparison
#
# Models:
# 1. Transformer + MLP, Close price
# 2. Transformer + KAN, Close price
# 3. LSTM + KAN, Close price
# 4. Transformer + KAN, Close price + VIX + MACD + MA
#
# Target:
# Predict NASDAQ next-day log return
#
# Output:
# 1. Feature summary
# 2. Prediction results
# 3. Model comparison metrics
# 4. Best model summary
# 5. Publication-quality figures
# ============================================================


# ============================================================
# 0. USER CONFIGURATION AREA
# ============================================================

# ----------------------------
# Output folder setting
# ----------------------------
OUTPUT_DIR = r"C:\Users\good3\Desktop\NTU\0622\output"

# ----------------------------
# Data settings
# ----------------------------
NASDAQ_TICKER = "^IXIC"
VIX_TICKER = "^VIX"

START_DATE = "2015-01-01"
END_DATE = None
# END_DATE = "2025-12-31"

TARGET_COL = "target_next_return"

# ----------------------------
# Model feature settings
# ----------------------------

# Model 1: Transformer + MLP, Close price only
TRANSFORMER_MLP_CLOSE_FEATURES = [
    "nasdaq_close"
]

# Model 2: Transformer + KAN, Close price only
TRANSFORMER_KAN_CLOSE_FEATURES = [
    "nasdaq_close"
]

# Model 3: LSTM + KAN, Close price only
LSTM_KAN_CLOSE_FEATURES = [
    "nasdaq_close"
]

# Model 4: Transformer + KAN, Close price + VIX + MACD + MA
TRANSFORMER_KAN_MULTI_FEATURES = [
    "nasdaq_close",
    "vix_close",
    "macd",
    "macd_signal",
    "macd_hist",
    "ma5_ratio",
    "ma20_ratio",
    "ma60_ratio"
]

# ----------------------------
# Data split settings
# ----------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ----------------------------
# Sequence settings
# ----------------------------
LOOKBACK = 20

# ----------------------------
# Training settings
# ----------------------------
SEED = 42
BATCH_SIZE = 16
EPOCHS = 80
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.0001

# ----------------------------
# Transformer settings
# ----------------------------
TRANSFORMER_D_MODEL = 32
TRANSFORMER_NHEAD = 4
TRANSFORMER_NUM_LAYERS = 2
TRANSFORMER_DIM_FEEDFORWARD = 64
TRANSFORMER_DROPOUT = 0.0011

# ----------------------------
# LSTM settings
# ----------------------------
LSTM_HIDDEN_DIM = 32
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.0011

# ----------------------------
# MLP head settings
# ----------------------------
MLP_HIDDEN_DIM = 32

# ----------------------------
# KAN settings
# ----------------------------
KAN_NUM_BASIS = 8
KAN_HIDDEN_DIM = 32

# ----------------------------
# Early stopping settings
# ----------------------------
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 20
EARLY_STOPPING_MIN_DELTA = 0.0

# ----------------------------
# Output settings
# ----------------------------
SAVE_OUTPUT_FILES = True

FEATURE_SUMMARY_FILE = "feature_summary.csv"
PREDICTION_RESULT_FILE = "nasdaq_prediction_results.csv"
MODEL_METRICS_FILE = "model_comparison_metrics.csv"
BEST_MODEL_SUMMARY_FILE = "best_model_summary.csv"

COMPARISON_PLOT_FILE = "fig_model_performance_comparison.png"
CLOSE_PRICE_PLOT_FILE = "fig_close_price_prediction.png"
TRAINING_LOSS_PLOT_FILE = "fig_training_validation_loss.png"

# ----------------------------
# Publication figure settings
# ----------------------------
FIGURE_DPI = 400
SAVE_FIGURE_FORMATS = ["png", "pdf"]

FIGURE_FONT_FAMILY = "serif"
FIGURE_FONT_SERIF = ["Times New Roman", "Times", "DejaVu Serif"]

FIGURE_TITLE_SIZE = 12
FIGURE_LABEL_SIZE = 11
FIGURE_TICK_SIZE = 10
FIGURE_LEGEND_SIZE = 8

FIGURE_LINE_WIDTH = 1.5
FIGURE_AXIS_LINE_WIDTH = 0.8
FIGURE_GRID_ALPHA = 0.25

# Colorblind-friendly palette
COLOR_ACTUAL = "black"
COLOR_MODEL_1 = "#0072B2"
COLOR_MODEL_2 = "#D55E00"
COLOR_MODEL_3 = "#009E73"
COLOR_MODEL_4 = "#CC79A7"

# ----------------------------
# Runtime settings
# ----------------------------
USE_CUDA_IF_AVAILABLE = True


# ============================================================
# 1. Import packages
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import yfinance as yf


# ============================================================
# 2. Utility functions
# ============================================================

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Output directory:", OUTPUT_DIR)


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


def apply_publication_style():
    plt.rcParams.update({
        "font.family": FIGURE_FONT_FAMILY,
        "font.serif": FIGURE_FONT_SERIF,
        "figure.dpi": FIGURE_DPI,
        "savefig.dpi": FIGURE_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.titlesize": FIGURE_TITLE_SIZE,
        "axes.labelsize": FIGURE_LABEL_SIZE,
        "axes.linewidth": FIGURE_AXIS_LINE_WIDTH,
        "xtick.labelsize": FIGURE_TICK_SIZE,
        "ytick.labelsize": FIGURE_TICK_SIZE,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.fontsize": FIGURE_LEGEND_SIZE,
        "legend.frameon": False,
        "lines.linewidth": FIGURE_LINE_WIDTH,
        "grid.alpha": FIGURE_GRID_ALPHA,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })


def save_publication_figure(fig, base_filename):
    if not SAVE_OUTPUT_FILES:
        return

    filename_without_ext = os.path.splitext(base_filename)[0]

    for fmt in SAVE_FIGURE_FORMATS:
        save_path = output_path(f"{filename_without_ext}.{fmt}")
        fig.savefig(save_path, format=fmt, dpi=FIGURE_DPI, bbox_inches="tight")
        print("Saved figure:", save_path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

if USE_CUDA_IF_AVAILABLE and torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print("Using device:", DEVICE)


# ============================================================
# 3. Download data
# ============================================================

def extract_close(data, new_col_name):
    """
    yfinance may return MultiIndex columns.
    This function extracts one Close Series safely.
    """

    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        close_cols = [
            col for col in data.columns
            if "Close" in col
        ]

        if len(close_cols) == 0:
            raise ValueError("No Close column found in MultiIndex data.")

        close_series = data[close_cols[0]]

    else:
        if "Close" not in data.columns:
            raise ValueError("No Close column found in data.")

        close_series = data["Close"]

    if isinstance(close_series, pd.DataFrame):
        close_series = close_series.iloc[:, 0]

    close_df = close_series.to_frame(name=new_col_name)

    return close_df


def download_market_data():
    print("\n========== Downloading market data ==========")

    nasdaq_raw = yf.download(
        NASDAQ_TICKER,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False
    )

    vix_raw = yf.download(
        VIX_TICKER,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False
    )

    if nasdaq_raw.empty:
        raise ValueError("NASDAQ data is empty. Please check NASDAQ_TICKER or date range.")

    if vix_raw.empty:
        raise ValueError("VIX data is empty. Please check VIX_TICKER or date range.")

    nasdaq = extract_close(nasdaq_raw, "nasdaq_close")
    vix = extract_close(vix_raw, "vix_close")

    df = nasdaq.join(vix, how="inner")
    df = df.dropna()

    print("Raw data shape:", df.shape)
    print("Raw columns:", df.columns.tolist())
    print(df.head())

    return df


# ============================================================
# 4. Feature engineering
# ============================================================

def add_features(df):
    df = df.copy()

    # Ensure columns are Series
    df["nasdaq_close"] = pd.Series(
        np.asarray(df["nasdaq_close"]).reshape(-1),
        index=df.index
    )

    df["vix_close"] = pd.Series(
        np.asarray(df["vix_close"]).reshape(-1),
        index=df.index
    )

    # NASDAQ log return
    df["nasdaq_log_return"] = np.log(
        df["nasdaq_close"] / df["nasdaq_close"].shift(1)
    )

    # VIX log return
    df["vix_log_return"] = np.log(
        df["vix_close"] / df["vix_close"].shift(1)
    )

    # Moving averages
    df["ma5"] = df["nasdaq_close"].rolling(5).mean()
    df["ma20"] = df["nasdaq_close"].rolling(20).mean()
    df["ma60"] = df["nasdaq_close"].rolling(60).mean()

    # Moving average ratios
    df["ma5_ratio"] = df["nasdaq_close"] / df["ma5"] - 1
    df["ma20_ratio"] = df["nasdaq_close"] / df["ma20"] - 1
    df["ma60_ratio"] = df["nasdaq_close"] / df["ma60"] - 1

    # MACD
    ema12 = df["nasdaq_close"].ewm(span=12, adjust=False).mean()
    ema26 = df["nasdaq_close"].ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Target: next-day NASDAQ log return
    df[TARGET_COL] = df["nasdaq_log_return"].shift(-1)

    # Actual next-day close price
    df["actual_next_close"] = df["nasdaq_close"].shift(-1)

    df = df.dropna()

    print("\n========== Feature data ==========")
    print("Feature data shape:", df.shape)
    print(df.head())

    return df


# ============================================================
# 5. Feature summary
# ============================================================

def create_feature_summary():
    feature_summary = pd.DataFrame({
        "Model": [
            "Transformer + MLP Close",
            "Transformer + KAN Close",
            "LSTM + KAN Close",
            "Transformer + KAN Multi"
        ],
        "Input Type": [
            f"Time-series sequence, lookback={LOOKBACK}",
            f"Time-series sequence, lookback={LOOKBACK}",
            f"Time-series sequence, lookback={LOOKBACK}",
            f"Time-series sequence, lookback={LOOKBACK}"
        ],
        "Features Used": [
            ", ".join(TRANSFORMER_MLP_CLOSE_FEATURES),
            ", ".join(TRANSFORMER_KAN_CLOSE_FEATURES),
            ", ".join(LSTM_KAN_CLOSE_FEATURES),
            ", ".join(TRANSFORMER_KAN_MULTI_FEATURES)
        ],
        "Target": [
            "Next-day NASDAQ log return",
            "Next-day NASDAQ log return",
            "Next-day NASDAQ log return",
            "Next-day NASDAQ log return"
        ]
    })

    print("\n========== Feature Summary ==========")
    print(feature_summary)

    if SAVE_OUTPUT_FILES:
        feature_summary.to_csv(output_path(FEATURE_SUMMARY_FILE), index=False)

    return feature_summary


# ============================================================
# 6. Dataset class
# ============================================================

class SequenceDataset(Dataset):
    def __init__(self, data, feature_cols, target_col, lookback):
        self.X = data[feature_cols].values.astype(np.float32)
        self.y = data[target_col].values.astype(np.float32)
        self.dates = data.index
        self.lookback = lookback

    def __len__(self):
        return len(self.X) - self.lookback

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.lookback]
        y_target = self.y[idx + self.lookback]
        date = self.dates[idx + self.lookback]

        return (
            torch.tensor(x_seq, dtype=torch.float32),
            torch.tensor(y_target, dtype=torch.float32),
            str(date)
        )


# ============================================================
# 7. KAN Layer
# ============================================================

class SimpleKANLayer(nn.Module):
    """
    Simplified KAN-style layer:
    Linear projection + Gaussian basis expansion.
    """

    def __init__(self, input_dim, output_dim, num_basis=8):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_basis = num_basis

        centers = torch.linspace(-2, 2, num_basis).repeat(input_dim, 1)

        self.centers = nn.Parameter(
            centers,
            requires_grad=False
        )

        self.log_width = nn.Parameter(
            torch.zeros(input_dim, num_basis)
        )

        self.coefficients = nn.Parameter(
            torch.randn(input_dim, num_basis, output_dim) * 0.05
        )

        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x_expanded = x.unsqueeze(-1)

        width = torch.exp(self.log_width).unsqueeze(0) + 1e-6
        centers = self.centers.unsqueeze(0)

        basis = torch.exp(
            -((x_expanded - centers) ** 2) / (2 * width ** 2)
        )

        kan_output = torch.einsum(
            "bin,ino->bo",
            basis,
            self.coefficients
        )

        linear_output = self.linear(x)

        return kan_output + linear_output


# ============================================================
# 8. Model definitions
# ============================================================

class TransformerMLPModel(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
        mlp_hidden_dim
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.mlp_head = nn.Sequential(
            nn.Linear(d_model, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, 1)
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = self.transformer_encoder(x)

        last_hidden = x[:, -1, :]

        output = self.mlp_head(last_hidden)
        return output.squeeze(-1)


class TransformerKANModel(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
        kan_hidden_dim,
        kan_num_basis
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.kan_head = nn.Sequential(
            SimpleKANLayer(d_model, kan_hidden_dim, num_basis=kan_num_basis),
            nn.ReLU(),
            SimpleKANLayer(kan_hidden_dim, 1, num_basis=kan_num_basis)
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = self.transformer_encoder(x)

        last_hidden = x[:, -1, :]

        output = self.kan_head(last_hidden)
        return output.squeeze(-1)


class LSTMKANModel(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        dropout,
        kan_hidden_dim,
        kan_num_basis
    ):
        super().__init__()

        if num_layers <= 1:
            lstm_dropout = 0.0
        else:
            lstm_dropout = dropout

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True
        )

        self.kan_head = nn.Sequential(
            SimpleKANLayer(hidden_dim, kan_hidden_dim, num_basis=kan_num_basis),
            nn.ReLU(),
            SimpleKANLayer(kan_hidden_dim, 1, num_basis=kan_num_basis)
        )

    def forward(self, x):
        output, _ = self.lstm(x)

        last_hidden = output[:, -1, :]

        output = self.kan_head(last_hidden)
        return output.squeeze(-1)


# ============================================================
# 9. Training functions
# ============================================================

def train_one_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        x, y, _ = batch

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        pred = model(x)
        loss = criterion(pred, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x)

    return total_loss / len(dataloader.dataset)


def evaluate_loss(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x, y, _ = batch

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            pred = model(x)
            loss = criterion(pred, y)

            total_loss += loss.item() * len(x)

    return total_loss / len(dataloader.dataset)


def train_model(model, train_loader, val_loader, model_name):
    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.MSELoss()

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0

    train_losses = []
    val_losses = []

    print(f"\n========== Training {model_name} ==========")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        val_loss = evaluate_loss(
            model,
            val_loader,
            criterion
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        improved = val_loss < best_val_loss - EARLY_STOPPING_MIN_DELTA

        if improved:
            best_val_loss = val_loss
            best_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"{model_name} | "
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Training Loss: {train_loss:.8f} | "
            f"Validation Loss: {val_loss:.8f}"
        )

        if USE_EARLY_STOPPING and patience_counter >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping triggered for {model_name} "
                f"at epoch {epoch}."
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, train_losses, val_losses


def predict_model(model, dataloader):
    model.eval()

    preds = []
    actuals = []
    dates = []

    with torch.no_grad():
        for batch in dataloader:
            x, y, batch_dates = batch

            x = x.to(DEVICE)
            pred = model(x)

            preds.extend(pred.cpu().numpy())
            actuals.extend(y.numpy())
            dates.extend(batch_dates)

    result = pd.DataFrame({
        "Date": pd.to_datetime(dates),
        "Actual_Return": actuals,
        "Predicted_Return": preds
    })

    result = result.sort_values("Date").reset_index(drop=True)

    return result


# ============================================================
# 10. Metrics
# ============================================================

def mean_absolute_percentage_error(y_true, y_pred):
    epsilon = 1e-8
    return np.mean(
        np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))
    ) * 100


def directional_accuracy(y_true, y_pred):
    true_direction = np.sign(y_true)
    pred_direction = np.sign(y_pred)

    return np.mean(true_direction == pred_direction) * 100


def evaluate_return_metrics(y_true, y_pred):
    return {
        "Return MAE": mean_absolute_error(y_true, y_pred),
        "Return RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "Return MAPE (%)": mean_absolute_percentage_error(y_true, y_pred),
        "Return R2": r2_score(y_true, y_pred),
        "Directional Accuracy (%)": directional_accuracy(y_true, y_pred)
    }


def evaluate_close_price_metrics(y_true_close, y_pred_close):
    return {
        "Close MAE": mean_absolute_error(y_true_close, y_pred_close),
        "Close RMSE": np.sqrt(mean_squared_error(y_true_close, y_pred_close)),
        "Close MAPE (%)": mean_absolute_percentage_error(y_true_close, y_pred_close),
        "Close R2": r2_score(y_true_close, y_pred_close)
    }


# ============================================================
# 11. Close price reconstruction
# ============================================================

def add_close_price_predictions(prediction_df, df_full):
    close_ref = df_full[
        [
            "nasdaq_close",
            "actual_next_close"
        ]
    ].copy()

    close_ref = close_ref.reset_index()

    date_col = close_ref.columns[0]
    close_ref = close_ref.rename(columns={date_col: "Date"})
    close_ref["Date"] = pd.to_datetime(close_ref["Date"])

    result = prediction_df.merge(
        close_ref,
        on="Date",
        how="left"
    )

    result = result.rename(
        columns={
            "nasdaq_close": "Current_Close",
            "actual_next_close": "Actual_Next_Close"
        }
    )

    model_return_cols = {
        "Transformer_MLP_Close": "Transformer_MLP_Close_Return",
        "Transformer_KAN_Close": "Transformer_KAN_Close_Return",
        "LSTM_KAN_Close": "LSTM_KAN_Close_Return",
        "Transformer_KAN_Multi": "Transformer_KAN_Multi_Return"
    }

    for model_key, return_col in model_return_cols.items():
        result[f"{model_key}_Predicted_Next_Close"] = (
            result["Current_Close"] * np.exp(result[return_col])
        )

    return result


# ============================================================
# 12. Publication-quality plotting functions
# ============================================================

def plot_model_comparison(prediction_df, metrics_df):
    model_return_cols = {
        "Transformer + MLP Close": "Transformer_MLP_Close_Return",
        "Transformer + KAN Close": "Transformer_KAN_Close_Return",
        "LSTM + KAN Close": "LSTM_KAN_Close_Return",
        "Transformer + KAN Multi": "Transformer_KAN_Multi_Return"
    }

    model_colors = {
        "Transformer + MLP Close": COLOR_MODEL_1,
        "Transformer + KAN Close": COLOR_MODEL_2,
        "LSTM + KAN Close": COLOR_MODEL_3,
        "Transformer + KAN Multi": COLOR_MODEL_4
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.5, 8.5),
        constrained_layout=True
    )

    # (a) Return prediction
    ax = axes[0, 0]

    ax.plot(
        prediction_df["Date"],
        prediction_df["Actual_Return"],
        label="Actual",
        color=COLOR_ACTUAL,
        linewidth=1.8
    )

    for model_name, pred_col in model_return_cols.items():
        ax.plot(
            prediction_df["Date"],
            prediction_df[pred_col],
            label=model_name,
            color=model_colors[model_name],
            linewidth=1.2,
            alpha=0.85
        )

    ax.set_title("(a) Next-Day Log Return Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.grid(True)
    ax.legend(loc="best")

    # (b) Return error metrics
    ax = axes[0, 1]

    x = np.arange(len(metrics_df["Model"]))
    width = 0.35

    ax.bar(
        x - width / 2,
        metrics_df["Return MAE"],
        width,
        label="MAE",
        color="#56B4E9",
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar(
        x + width / 2,
        metrics_df["Return RMSE"],
        width,
        label="RMSE",
        color="#E69F00",
        edgecolor="black",
        linewidth=0.5
    )

    ax.set_title("(b) Return Error Metrics")
    ax.set_xlabel("Model")
    ax.set_ylabel("Error")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], rotation=25, ha="right")
    ax.grid(True, axis="y")
    ax.legend(loc="best")

    # (c) R2 and directional accuracy
    ax = axes[1, 0]

    ax.bar(
        x - width / 2,
        metrics_df["Return R2"],
        width,
        label=r"$R^2$",
        color="#CC79A7",
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar(
        x + width / 2,
        metrics_df["Directional Accuracy (%)"] / 100,
        width,
        label="Directional Accuracy",
        color="#009E73",
        edgecolor="black",
        linewidth=0.5
    )

    ax.set_title(r"(c) $R^2$ and Directional Accuracy")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], rotation=25, ha="right")
    ax.grid(True, axis="y")
    ax.legend(loc="best")

    # (d) Residual distribution
    ax = axes[1, 1]

    for model_name, pred_col in model_return_cols.items():
        residual = prediction_df["Actual_Return"] - prediction_df[pred_col]

        ax.hist(
            residual,
            bins=35,
            density=True,
            alpha=0.32,
            label=model_name,
            color=model_colors[model_name],
            edgecolor="black",
            linewidth=0.3
        )

    ax.axvline(
        0,
        color=COLOR_ACTUAL,
        linestyle="--",
        linewidth=1.0
    )

    ax.set_title("(d) Residual Distribution")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(loc="best")

    save_publication_figure(fig, COMPARISON_PLOT_FILE)
    plt.close(fig)


def plot_close_price_comparison(prediction_df):
    fig, ax = plt.subplots(
        figsize=(13.5, 5.5),
        constrained_layout=True
    )

    ax.plot(
        prediction_df["Date"],
        prediction_df["Actual_Next_Close"],
        label="Actual Close",
        color=COLOR_ACTUAL,
        linewidth=1.9
    )

    ax.plot(
        prediction_df["Date"],
        prediction_df["Transformer_MLP_Close_Predicted_Next_Close"],
        label="Transformer + MLP Close",
        color=COLOR_MODEL_1,
        linewidth=1.3,
        alpha=0.9
    )

    ax.plot(
        prediction_df["Date"],
        prediction_df["Transformer_KAN_Close_Predicted_Next_Close"],
        label="Transformer + KAN Close",
        color=COLOR_MODEL_2,
        linewidth=1.3,
        alpha=0.9
    )

    ax.plot(
        prediction_df["Date"],
        prediction_df["LSTM_KAN_Close_Predicted_Next_Close"],
        label="LSTM + KAN Close",
        color=COLOR_MODEL_3,
        linewidth=1.3,
        alpha=0.9
    )

    ax.plot(
        prediction_df["Date"],
        prediction_df["Transformer_KAN_Multi_Predicted_Next_Close"],
        label="Transformer + KAN Multi",
        color=COLOR_MODEL_4,
        linewidth=1.3,
        alpha=0.9
    )

    ax.set_title("NASDAQ Close Price Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.grid(True)
    ax.legend(loc="best", ncol=2)

    save_publication_figure(fig, CLOSE_PRICE_PLOT_FILE)
    plt.close(fig)


def plot_training_loss(loss_dict):
    fig, ax = plt.subplots(
        figsize=(11.5, 6.0),
        constrained_layout=True
    )

    model_colors = {
        "Transformer + MLP Close": COLOR_MODEL_1,
        "Transformer + KAN Close": COLOR_MODEL_2,
        "LSTM + KAN Close": COLOR_MODEL_3,
        "Transformer + KAN Multi": COLOR_MODEL_4
    }

    for model_name, losses in loss_dict.items():
        ax.plot(
            losses["train"],
            label=f"{model_name} Training",
            color=model_colors[model_name],
            linestyle="-"
        )

        ax.plot(
            losses["val"],
            label=f"{model_name} Validation",
            color=model_colors[model_name],
            linestyle="--"
        )

    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True)
    ax.legend(loc="best", ncol=2)

    save_publication_figure(fig, TRAINING_LOSS_PLOT_FILE)
    plt.close(fig)


# ============================================================
# 13. Data preparation helper
# ============================================================

def prepare_sequence_data(df_train, df_val, df_test, feature_cols):
    scaler = StandardScaler()

    # Important:
    # Fit scaler only on training set to avoid data leakage.
    scaler.fit(df_train[feature_cols])

    train_scaled = df_train.copy()
    val_scaled = df_val.copy()
    test_scaled = df_test.copy()

    train_scaled[feature_cols] = scaler.transform(df_train[feature_cols])
    val_scaled[feature_cols] = scaler.transform(df_val[feature_cols])
    test_scaled[feature_cols] = scaler.transform(df_test[feature_cols])

    train_dataset = SequenceDataset(
        train_scaled,
        feature_cols,
        TARGET_COL,
        LOOKBACK
    )

    val_dataset = SequenceDataset(
        val_scaled,
        feature_cols,
        TARGET_COL,
        LOOKBACK
    )

    test_dataset = SequenceDataset(
        test_scaled,
        feature_cols,
        TARGET_COL,
        LOOKBACK
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader, scaler


# ============================================================
# 14. Main pipeline
# ============================================================

def main():
    ensure_output_dir()
    apply_publication_style()

    ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO

    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0")

    # ----------------------------
    # Download data and add features
    # ----------------------------
    df_raw = download_market_data()
    df = add_features(df_raw)

    # ----------------------------
    # Feature summary
    # ----------------------------
    feature_summary = create_feature_summary()

    # ----------------------------
    # Chronological split
    # ----------------------------
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()

    print("\n========== Data Split ==========")
    print("Train shape:", df_train.shape)
    print("Validation shape:", df_val.shape)
    print("Test shape:", df_test.shape)

    if len(df_train) <= LOOKBACK or len(df_val) <= LOOKBACK or len(df_test) <= LOOKBACK:
        raise ValueError(
            "Dataset is too small for the selected LOOKBACK. "
            "Please reduce LOOKBACK or use a longer date range."
        )

    # ----------------------------
    # Prepare data for each model
    # ----------------------------
    train_mlp_close, val_mlp_close, test_mlp_close, _ = prepare_sequence_data(
        df_train,
        df_val,
        df_test,
        TRANSFORMER_MLP_CLOSE_FEATURES
    )

    train_tkan_close, val_tkan_close, test_tkan_close, _ = prepare_sequence_data(
        df_train,
        df_val,
        df_test,
        TRANSFORMER_KAN_CLOSE_FEATURES
    )

    train_lkan_close, val_lkan_close, test_lkan_close, _ = prepare_sequence_data(
        df_train,
        df_val,
        df_test,
        LSTM_KAN_CLOSE_FEATURES
    )

    train_tkan_multi, val_tkan_multi, test_tkan_multi, _ = prepare_sequence_data(
        df_train,
        df_val,
        df_test,
        TRANSFORMER_KAN_MULTI_FEATURES
    )

    # ----------------------------
    # Model initialization
    # ----------------------------
    transformer_mlp_close = TransformerMLPModel(
        input_dim=len(TRANSFORMER_MLP_CLOSE_FEATURES),
        d_model=TRANSFORMER_D_MODEL,
        nhead=TRANSFORMER_NHEAD,
        num_layers=TRANSFORMER_NUM_LAYERS,
        dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
        dropout=TRANSFORMER_DROPOUT,
        mlp_hidden_dim=MLP_HIDDEN_DIM
    )

    transformer_kan_close = TransformerKANModel(
        input_dim=len(TRANSFORMER_KAN_CLOSE_FEATURES),
        d_model=TRANSFORMER_D_MODEL,
        nhead=TRANSFORMER_NHEAD,
        num_layers=TRANSFORMER_NUM_LAYERS,
        dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
        dropout=TRANSFORMER_DROPOUT,
        kan_hidden_dim=KAN_HIDDEN_DIM,
        kan_num_basis=KAN_NUM_BASIS
    )

    lstm_kan_close = LSTMKANModel(
        input_dim=len(LSTM_KAN_CLOSE_FEATURES),
        hidden_dim=LSTM_HIDDEN_DIM,
        num_layers=LSTM_NUM_LAYERS,
        dropout=LSTM_DROPOUT,
        kan_hidden_dim=KAN_HIDDEN_DIM,
        kan_num_basis=KAN_NUM_BASIS
    )

    transformer_kan_multi = TransformerKANModel(
        input_dim=len(TRANSFORMER_KAN_MULTI_FEATURES),
        d_model=TRANSFORMER_D_MODEL,
        nhead=TRANSFORMER_NHEAD,
        num_layers=TRANSFORMER_NUM_LAYERS,
        dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
        dropout=TRANSFORMER_DROPOUT,
        kan_hidden_dim=KAN_HIDDEN_DIM,
        kan_num_basis=KAN_NUM_BASIS
    )

    # ----------------------------
    # Train models
    # ----------------------------
    transformer_mlp_close, mlp_train_loss, mlp_val_loss = train_model(
        transformer_mlp_close,
        train_mlp_close,
        val_mlp_close,
        "Transformer + MLP Close"
    )

    transformer_kan_close, tkan_close_train_loss, tkan_close_val_loss = train_model(
        transformer_kan_close,
        train_tkan_close,
        val_tkan_close,
        "Transformer + KAN Close"
    )

    lstm_kan_close, lkan_train_loss, lkan_val_loss = train_model(
        lstm_kan_close,
        train_lkan_close,
        val_lkan_close,
        "LSTM + KAN Close"
    )

    transformer_kan_multi, tkan_multi_train_loss, tkan_multi_val_loss = train_model(
        transformer_kan_multi,
        train_tkan_multi,
        val_tkan_multi,
        "Transformer + KAN Multi"
    )

    # ----------------------------
    # Predict on test data
    # ----------------------------
    pred_mlp_close = predict_model(
        transformer_mlp_close,
        test_mlp_close
    ).rename(
        columns={"Predicted_Return": "Transformer_MLP_Close_Return"}
    )

    pred_tkan_close = predict_model(
        transformer_kan_close,
        test_tkan_close
    ).rename(
        columns={"Predicted_Return": "Transformer_KAN_Close_Return"}
    )

    pred_lkan_close = predict_model(
        lstm_kan_close,
        test_lkan_close
    ).rename(
        columns={"Predicted_Return": "LSTM_KAN_Close_Return"}
    )

    pred_tkan_multi = predict_model(
        transformer_kan_multi,
        test_tkan_multi
    ).rename(
        columns={"Predicted_Return": "Transformer_KAN_Multi_Return"}
    )

    # Merge by Date for fair comparison
    prediction_df = pred_mlp_close[
        [
            "Date",
            "Actual_Return",
            "Transformer_MLP_Close_Return"
        ]
    ].merge(
        pred_tkan_close[
            [
                "Date",
                "Transformer_KAN_Close_Return"
            ]
        ],
        on="Date",
        how="inner"
    ).merge(
        pred_lkan_close[
            [
                "Date",
                "LSTM_KAN_Close_Return"
            ]
        ],
        on="Date",
        how="inner"
    ).merge(
        pred_tkan_multi[
            [
                "Date",
                "Transformer_KAN_Multi_Return"
            ]
        ],
        on="Date",
        how="inner"
    )

    # Reconstruct predicted close price
    prediction_df = add_close_price_predictions(
        prediction_df,
        df
    )

    if SAVE_OUTPUT_FILES:
        prediction_df.to_csv(output_path(PREDICTION_RESULT_FILE), index=False)

    print("\n========== Prediction Result Preview ==========")
    print(prediction_df.head())

    # ----------------------------
    # Metrics
    # ----------------------------
    model_return_cols = {
        "Transformer + MLP Close": "Transformer_MLP_Close_Return",
        "Transformer + KAN Close": "Transformer_KAN_Close_Return",
        "LSTM + KAN Close": "LSTM_KAN_Close_Return",
        "Transformer + KAN Multi": "Transformer_KAN_Multi_Return"
    }

    model_close_cols = {
        "Transformer + MLP Close": "Transformer_MLP_Close_Predicted_Next_Close",
        "Transformer + KAN Close": "Transformer_KAN_Close_Predicted_Next_Close",
        "LSTM + KAN Close": "LSTM_KAN_Close_Predicted_Next_Close",
        "Transformer + KAN Multi": "Transformer_KAN_Multi_Predicted_Next_Close"
    }

    metrics_list = []

    for model_name in model_return_cols.keys():
        return_metrics = evaluate_return_metrics(
            prediction_df["Actual_Return"].values,
            prediction_df[model_return_cols[model_name]].values
        )

        close_metrics = evaluate_close_price_metrics(
            prediction_df["Actual_Next_Close"].values,
            prediction_df[model_close_cols[model_name]].values
        )

        combined = {"Model": model_name}
        combined.update(return_metrics)
        combined.update(close_metrics)

        metrics_list.append(combined)

    metrics_df = pd.DataFrame(metrics_list)

    metrics_df = metrics_df[
        [
            "Model",
            "Return MAE",
            "Return RMSE",
            "Return MAPE (%)",
            "Return R2",
            "Directional Accuracy (%)",
            "Close MAE",
            "Close RMSE",
            "Close MAPE (%)",
            "Close R2"
        ]
    ]

    if SAVE_OUTPUT_FILES:
        metrics_df.to_csv(output_path(MODEL_METRICS_FILE), index=False)

    print("\n========== Model Comparison Metrics ==========")
    print(metrics_df)

    # ----------------------------
    # Best model summary
    # ----------------------------
    best_summary = pd.DataFrame({
        "Metric": [
            "Lowest Return MAE",
            "Lowest Return RMSE",
            "Lowest Return MAPE",
            "Highest Return R2",
            "Highest Directional Accuracy",
            "Lowest Close MAE",
            "Lowest Close RMSE",
            "Lowest Close MAPE",
            "Highest Close R2"
        ],
        "Best Model": [
            metrics_df.loc[metrics_df["Return MAE"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Return RMSE"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Return MAPE (%)"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Return R2"].idxmax(), "Model"],
            metrics_df.loc[
                metrics_df["Directional Accuracy (%)"].idxmax(),
                "Model"
            ],
            metrics_df.loc[metrics_df["Close MAE"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Close RMSE"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Close MAPE (%)"].idxmin(), "Model"],
            metrics_df.loc[metrics_df["Close R2"].idxmax(), "Model"]
        ]
    })

    if SAVE_OUTPUT_FILES:
        best_summary.to_csv(output_path(BEST_MODEL_SUMMARY_FILE), index=False)

    print("\n========== Best Model Summary ==========")
    print(best_summary)

    # ----------------------------
    # Plot figures
    # ----------------------------
    plot_model_comparison(
        prediction_df,
        metrics_df
    )

    plot_close_price_comparison(
        prediction_df
    )

    loss_dict = {
        "Transformer + MLP Close": {
            "train": mlp_train_loss,
            "val": mlp_val_loss
        },
        "Transformer + KAN Close": {
            "train": tkan_close_train_loss,
            "val": tkan_close_val_loss
        },
        "LSTM + KAN Close": {
            "train": lkan_train_loss,
            "val": lkan_val_loss
        },
        "Transformer + KAN Multi": {
            "train": tkan_multi_train_loss,
            "val": tkan_multi_val_loss
        }
    }

    plot_training_loss(loss_dict)

    # ----------------------------
    # Final feature usage summary
    # ----------------------------
    print("\n========== Final Feature Usage Summary ==========")

    for _, row in feature_summary.iterrows():
        print("\nModel:", row["Model"])
        print("Input Type:", row["Input Type"])
        print("Features Used:", row["Features Used"])
        print("Target:", row["Target"])

    print("\n========== Output Files ==========")

    if SAVE_OUTPUT_FILES:
        print("1.", output_path(FEATURE_SUMMARY_FILE))
        print("2.", output_path(PREDICTION_RESULT_FILE))
        print("3.", output_path(MODEL_METRICS_FILE))
        print("4.", output_path(BEST_MODEL_SUMMARY_FILE))
        print("5.", output_path("fig_model_performance_comparison.png"))
        print("6.", output_path("fig_model_performance_comparison.pdf"))
        print("7.", output_path("fig_close_price_prediction.png"))
        print("8.", output_path("fig_close_price_prediction.pdf"))
        print("9.", output_path("fig_training_validation_loss.png"))
        print("10.", output_path("fig_training_validation_loss.pdf"))
    else:
        print("SAVE_OUTPUT_FILES = False, no files saved.")

    print("\n========== Done ==========")


# ============================================================
# 15. Run
# ============================================================

if __name__ == "__main__":
    main()
