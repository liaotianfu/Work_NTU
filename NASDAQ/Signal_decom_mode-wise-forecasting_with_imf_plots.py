# ============================================================
# NASDAQ Independent Mode-wise Forecasting + Reconstruction
#
# Models:
# 1. EMD Independent Mode-wise Transformer MLP
# 2. CEEMDAN Independent Mode-wise Transformer MLP
# 3. VMD Independent Mode-wise Transformer MLP
# 4. VMD Independent Hybrid:
#    Low-frequency mode -> N-BEATS-style forecaster
#    High-frequency modes -> independent LSTM forecasters
#
# Main idea:
#   Decomposition window can be longer than model sequence length.
#
# Example:
#   DECOMPOSITION_WINDOW = 60
#   SEQUENCE_LENGTH = 20
#
# Process:
#   Close[t-59 : t] -> decomposition
#   take latest 20 decomposed mode values -> model input
#   each mode has one independent model
#   predicted modes are summed
#   inverse scaling -> predicted next close
# ============================================================

# ============================================================
# 0. USER CONFIGURATION AREA
# ============================================================

OUTPUT_DIR = r"C:\Users\good3\Desktop\NTU\0622\output_independent_modewise"

# Enable or disable CEEMDAN
ENABLE_CEEMDAN_MODEL = False

# Data settings
NASDAQ_TICKER = "^IXIC"
START_DATE = "2015-01-01"
END_DATE = None
# END_DATE = "2025-12-31"

# Decomposition settings
NUM_MODES = 6

# Decomposition uses a longer window
DECOMPOSITION_WINDOW = 60

# Model only uses the latest sequence segment after decomposition
SEQUENCE_LENGTH = 20

CEEMDAN_TRIALS = 10
CEEMDAN_NOISE_WIDTH = 0.05

VMD_ALPHA = 2000
VMD_TAU = 0.0
VMD_DC = 0
VMD_INIT = 1
VMD_TOL = 1e-7

USE_DECOMPOSITION_CACHE = True
REBUILD_DECOMPOSITION_CACHE = False
CACHE_VERSION = "independent_modewise_decompwin_seq_v1"

# Data split settings
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Training settings
SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

# Independent model seeds
SEED_EMD_MODEL = SEED + 101
SEED_CEEMDAN_MODEL = SEED + 202
SEED_VMD_MODEL = SEED + 303
SEED_VMD_HYBRID_MODEL = SEED + 404

SEED_EMD_LOADER = SEED + 1001
SEED_CEEMDAN_LOADER = SEED + 1002
SEED_VMD_LOADER = SEED + 1003
SEED_VMD_HYBRID_LOADER = SEED + 1004

# Transformer MLP settings
TRANSFORMER_D_MODEL = 32
TRANSFORMER_NHEAD = 4
TRANSFORMER_NUM_LAYERS = 2
TRANSFORMER_DIM_FEEDFORWARD = 64
TRANSFORMER_DROPOUT = 0.1
MLP_HIDDEN_DIM = 64

# VMD Hybrid settings
NBEATS_HIDDEN_DIM = 64
NBEATS_REPRESENTATION_DIM = 32
HYBRID_LSTM_HIDDEN_DIM = 32
HYBRID_LSTM_NUM_LAYERS = 1
HYBRID_LSTM_DROPOUT = 0.0

# Early stopping settings
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.0

# Output settings
SAVE_OUTPUT_FILES = True
SHOW_FIGURES = False

FEATURE_SUMMARY_FILE = "feature_summary.csv"
PREDICTION_RESULT_FILE = "nasdaq_independent_modewise_prediction_results.csv"
MODEL_METRICS_FILE = "model_comparison_metrics.csv"
BEST_MODEL_SUMMARY_FILE = "best_model_summary.csv"

COMPARISON_PLOT_FILE = "fig_independent_modewise_model_performance_comparison.png"
CLOSE_PRICE_PLOT_FILE = "fig_independent_modewise_close_price_prediction.png"
TRAINING_LOSS_PLOT_FILE = "fig_independent_modewise_training_validation_loss.png"

# ============================================================
# [NEW] IMF per-mode plot settings
# ============================================================
# 每個 IMF Mode 的預測圖 subfolder（會自動建立）
IMF_PLOT_SUBDIR = "imf_mode_plots"

# 是否儲存每個 IMF Mode 的預測 vs 真實圖
SAVE_IMF_MODE_PLOTS = True

# IMF Mode 圖的格式（可多格式）
IMF_PLOT_FORMATS = ["png"]   # 加 "pdf" 可同時存 PDF

# IMF Mode 圖的 figure 尺寸
IMF_FIGURE_WIDTH = 13.5
IMF_FIGURE_HEIGHT = 4.5

# Publication figure settings
FIGURE_DPI = 600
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

COLOR_ACTUAL = "black"
COLOR_MODEL_1 = "#0072B2"
COLOR_MODEL_2 = "#D55E00"
COLOR_MODEL_3 = "#009E73"
COLOR_MODEL_4 = "#CC79A7"

USE_CUDA_IF_AVAILABLE = True

# ============================================================
# 1. Imports
# ============================================================

import os
import random
import warnings
import numpy as np
import pandas as pd

import matplotlib

if not SHOW_FIGURES:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import yfinance as yf

try:
    from PyEMD import EMD, CEEMDAN
except ImportError:
    EMD = None
    CEEMDAN = None

try:
    from vmdpy import VMD
except ImportError:
    VMD = None

warnings.filterwarnings("ignore")

# ============================================================
# 2. Utility functions
# ============================================================

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Output directory:", OUTPUT_DIR)


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


def imf_plot_dir():
    """Return (and create) the subfolder for per-IMF mode plots."""
    d = os.path.join(OUTPUT_DIR, IMF_PLOT_SUBDIR)
    os.makedirs(d, exist_ok=True)
    return d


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


def finalize_figure(fig):
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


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


def sanitize_tag(value):
    return (
        str(value)
        .replace(":", "")
        .replace("-", "")
        .replace(" ", "_")
        .replace("/", "_")
        .replace(".", "p")
    )


def get_active_model_return_cols():
    cols = {
        "EMD Independent Mode-wise Transformer MLP": "EMD_Independent_Predicted_Return"
    }

    if ENABLE_CEEMDAN_MODEL:
        cols["CEEMDAN Independent Mode-wise Transformer MLP"] = "CEEMDAN_Independent_Predicted_Return"

    cols.update({
        "VMD Independent Mode-wise Transformer MLP": "VMD_Independent_Predicted_Return",
        "VMD Independent Hybrid": "VMD_Hybrid_Independent_Predicted_Return"
    })

    return cols


def get_active_model_pred_close_cols():
    cols = {
        "EMD Independent Mode-wise Transformer MLP": "EMD_Independent_Predicted_Next_Close"
    }

    if ENABLE_CEEMDAN_MODEL:
        cols["CEEMDAN Independent Mode-wise Transformer MLP"] = "CEEMDAN_Independent_Predicted_Next_Close"

    cols.update({
        "VMD Independent Mode-wise Transformer MLP": "VMD_Independent_Predicted_Next_Close",
        "VMD Independent Hybrid": "VMD_Hybrid_Independent_Predicted_Next_Close"
    })

    return cols


def get_active_model_colors():
    colors = {
        "EMD Independent Mode-wise Transformer MLP": COLOR_MODEL_1
    }

    if ENABLE_CEEMDAN_MODEL:
        colors["CEEMDAN Independent Mode-wise Transformer MLP"] = COLOR_MODEL_2
        colors["VMD Independent Mode-wise Transformer MLP"] = COLOR_MODEL_3
        colors["VMD Independent Hybrid"] = COLOR_MODEL_4
    else:
        colors["VMD Independent Mode-wise Transformer MLP"] = COLOR_MODEL_2
        colors["VMD Independent Hybrid"] = COLOR_MODEL_3

    return colors

# ============================================================
# 3. Download data
# ============================================================

def extract_close(data, new_col_name):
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

    return close_series.to_frame(name=new_col_name)


def download_market_data():
    print("\n========== Downloading NASDAQ data ==========")

    nasdaq_raw = yf.download(
        NASDAQ_TICKER,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False
    )

    if nasdaq_raw.empty:
        raise ValueError("NASDAQ data is empty. Please check ticker or date range.")

    nasdaq = extract_close(nasdaq_raw, "nasdaq_close")
    nasdaq = nasdaq.dropna()

    print("Raw data shape:", nasdaq.shape)
    print(nasdaq.head())

    return nasdaq

# ============================================================
# 4. Feature engineering
# ============================================================

def add_features(df):
    df = df.copy()

    df["nasdaq_close"] = pd.Series(
        np.asarray(df["nasdaq_close"]).reshape(-1),
        index=df.index
    )

    df["nasdaq_log_return"] = np.log(
        df["nasdaq_close"] / df["nasdaq_close"].shift(1)
    )

    df["target_next_return"] = df["nasdaq_log_return"].shift(-1)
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
    rows = []

    common_input_type = (
        f"Decomposition window={DECOMPOSITION_WINDOW}, "
        f"model sequence length={SEQUENCE_LENGTH}, "
        f"modes={NUM_MODES}. "
        "Each mode has one independent forecasting model."
    )

    rows.append({
        "Model": "EMD Independent Mode-wise Transformer MLP",
        "Decomposition": "EMD",
        "Input Signal": "NASDAQ close price",
        "Forecasting Type": "Independent mode-wise forecasting and reconstruction",
        "Input Type": common_input_type,
        "Target": "Each decomposed mode is forecasted independently; predicted modes are summed"
    })

    if ENABLE_CEEMDAN_MODEL:
        rows.append({
            "Model": "CEEMDAN Independent Mode-wise Transformer MLP",
            "Decomposition": "CEEMDAN",
            "Input Signal": "NASDAQ close price",
            "Forecasting Type": "Independent mode-wise forecasting and reconstruction",
            "Input Type": common_input_type,
            "Target": "Each decomposed mode is forecasted independently; predicted modes are summed"
        })

    rows.append({
        "Model": "VMD Independent Mode-wise Transformer MLP",
        "Decomposition": "VMD",
        "Input Signal": "NASDAQ close price",
        "Forecasting Type": "Independent mode-wise forecasting and reconstruction",
        "Input Type": common_input_type,
        "Target": "Each decomposed mode is forecasted independently; predicted modes are summed"
    })

    rows.append({
        "Model": "VMD Independent Hybrid",
        "Decomposition": "VMD",
        "Input Signal": "NASDAQ close price",
        "Forecasting Type": "Independent mode-wise forecasting and reconstruction",
        "Input Type": (
            f"Decomposition window={DECOMPOSITION_WINDOW}, "
            f"model sequence length={SEQUENCE_LENGTH}, modes={NUM_MODES}. "
            "Low-frequency mode has one N-BEATS-style model; "
            "each high-frequency mode has one independent LSTM model."
        ),
        "Target": "Each decomposed mode is forecasted independently; predicted modes are summed"
    })

    feature_summary = pd.DataFrame(rows)

    print("\n========== Feature Summary ==========")
    print(feature_summary)

    if SAVE_OUTPUT_FILES:
        feature_summary.to_csv(output_path(FEATURE_SUMMARY_FILE), index=False)

    return feature_summary

# ============================================================
# 6. Decomposition functions
# ============================================================

def pad_or_compress_modes(modes, num_modes):
    modes = np.asarray(modes, dtype=np.float32)

    if modes.ndim == 1:
        modes = modes.reshape(1, -1)

    n_modes, length = modes.shape

    if n_modes >= num_modes:
        selected = modes[:num_modes - 1]
        residual = np.sum(modes[num_modes - 1:], axis=0, keepdims=True)
        final_modes = np.vstack([selected, residual])
    else:
        pad = np.zeros((num_modes - n_modes, length), dtype=np.float32)
        final_modes = np.vstack([modes, pad])

    return final_modes.T.astype(np.float32)


def decompose_emd(signal, num_modes):
    if EMD is None:
        raise ImportError("PyEMD is not installed. Please run: pip install EMD-signal")

    emd = EMD()
    imfs = emd.emd(signal)

    if imfs is None or len(imfs) == 0:
        imfs = np.asarray(signal).reshape(1, -1)

    return pad_or_compress_modes(imfs, num_modes)


def decompose_ceemdan(signal, num_modes):
    if CEEMDAN is None:
        raise ImportError("PyEMD is not installed. Please run: pip install EMD-signal")

    try:
        ceemdan = CEEMDAN(
            trials=CEEMDAN_TRIALS,
            noise_width=CEEMDAN_NOISE_WIDTH,
            parallel=False
        )
    except TypeError:
        ceemdan = CEEMDAN(
            trials=CEEMDAN_TRIALS,
            parallel=False
        )

    if hasattr(ceemdan, "noise_width"):
        ceemdan.noise_width = CEEMDAN_NOISE_WIDTH

    try:
        ceemdan.noise_seed(SEED)
    except Exception:
        pass

    imfs = ceemdan.ceemdan(signal)

    if imfs is None or len(imfs) == 0:
        imfs = np.asarray(signal).reshape(1, -1)

    return pad_or_compress_modes(imfs, num_modes)


def decompose_vmd(signal, num_modes):
    if VMD is None:
        raise ImportError("vmdpy is not installed. Please run: pip install vmdpy")

    signal = np.asarray(signal, dtype=np.float64)

    u, u_hat, omega = VMD(
        signal,
        VMD_ALPHA,
        VMD_TAU,
        num_modes,
        VMD_DC,
        VMD_INIT,
        VMD_TOL
    )

    try:
        final_omega = omega[-1]
        order = np.argsort(final_omega)
        u = u[order]
    except Exception:
        pass

    return u.T.astype(np.float32)


def decompose_signal(signal, method, num_modes):
    signal = np.asarray(signal, dtype=np.float32)

    if method == "EMD":
        return decompose_emd(signal, num_modes)
    elif method == "CEEMDAN":
        return decompose_ceemdan(signal, num_modes)
    elif method == "VMD":
        return decompose_vmd(signal, num_modes)
    else:
        raise ValueError(f"Unsupported decomposition method: {method}")

# ============================================================
# 7. Dataset and cache
# ============================================================

class ModeWiseFullDataset(Dataset):
    def __init__(
        self,
        X_modes,
        y_modes,
        dates,
        current_close,
        actual_next_close,
        actual_return
    ):
        self.X_modes = X_modes.astype(np.float32)
        self.y_modes = y_modes.astype(np.float32)
        self.dates = dates
        self.current_close = current_close.astype(np.float32)
        self.actual_next_close = actual_next_close.astype(np.float32)
        self.actual_return = actual_return.astype(np.float32)

    def __len__(self):
        return len(self.X_modes)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X_modes[idx], dtype=torch.float32),
            torch.tensor(self.y_modes[idx], dtype=torch.float32),
            str(self.dates[idx]),
            torch.tensor(self.current_close[idx], dtype=torch.float32),
            torch.tensor(self.actual_next_close[idx], dtype=torch.float32),
            torch.tensor(self.actual_return[idx], dtype=torch.float32)
        )


class SingleModeDataset(Dataset):
    def __init__(self, full_dataset, mode_index):
        self.full_dataset = full_dataset
        self.mode_index = mode_index

    def __len__(self):
        return len(self.full_dataset)

    def __getitem__(self, idx):
        X_modes, y_modes, date, current_close, actual_next_close, actual_return = self.full_dataset[idx]

        x_single_mode = X_modes[:, self.mode_index].unsqueeze(-1)
        y_single_mode = y_modes[self.mode_index]

        return (
            x_single_mode,
            y_single_mode,
            date,
            current_close,
            actual_next_close,
            actual_return
        )


def get_modewise_cache_name(
    data,
    method,
    split_name,
    decomposition_window,
    sequence_length,
    num_modes
):
    start_tag = sanitize_tag(data.index[0].date())
    end_tag = sanitize_tag(data.index[-1].date())

    if method == "CEEMDAN":
        method_config = f"trials{CEEMDAN_TRIALS}_noise{CEEMDAN_NOISE_WIDTH}"
    elif method == "VMD":
        method_config = f"alpha{VMD_ALPHA}_tau{VMD_TAU}_k{num_modes}_tol{VMD_TOL}"
    else:
        method_config = "default"

    cache_name = (
        f"{CACHE_VERSION}_{method}_{split_name}"
        f"_start{start_tag}_end{end_tag}"
        f"_n{len(data)}"
        f"_decompwin{decomposition_window}"
        f"_seqlen{sequence_length}"
        f"_modes{num_modes}"
        f"_{sanitize_tag(method_config)}.npz"
    )

    return cache_name


def build_modewise_arrays(
    data,
    method,
    split_name,
    decomposition_window,
    sequence_length,
    num_modes
):
    if sequence_length > decomposition_window:
        raise ValueError(
            "SEQUENCE_LENGTH must be less than or equal to DECOMPOSITION_WINDOW."
        )

    cache_name = get_modewise_cache_name(
        data=data,
        method=method,
        split_name=split_name,
        decomposition_window=decomposition_window,
        sequence_length=sequence_length,
        num_modes=num_modes
    )

    cache_file = output_path(cache_name)

    if (
        USE_DECOMPOSITION_CACHE
        and os.path.exists(cache_file)
        and not REBUILD_DECOMPOSITION_CACHE
    ):
        print(f"Loading cached independent mode-wise decomposition: {cache_file}")

        cache = np.load(cache_file, allow_pickle=True)

        return (
            cache["X_modes"],
            cache["y_modes"],
            cache["dates"],
            cache["current_close"],
            cache["actual_next_close"],
            cache["actual_return"]
        )

    print(
        f"\nBuilding {method} independent mode-wise dataset "
        f"for {split_name} set..."
    )
    print(
        f"Decomposition window: {decomposition_window}, "
        f"Sequence length: {sequence_length}"
    )

    scaled_close = data["close_scaled"].values.astype(np.float32)
    scaled_next_close = data["actual_next_close_scaled"].values.astype(np.float32)

    X_list = []
    y_list = []
    date_list = []
    current_close_list = []
    actual_next_close_list = []
    actual_return_list = []

    total_samples = len(data) - decomposition_window + 1

    for idx in range(total_samples):
        end_idx = idx + decomposition_window - 1

        decomposition_input_window = scaled_close[
            idx:idx + decomposition_window
        ]

        # Decompose the longer historical window.
        x_modes_full = decompose_signal(
            decomposition_input_window,
            method=method,
            num_modes=num_modes
        )

        # Model input only uses the latest sequence_length part.
        x_modes = x_modes_full[-sequence_length:, :]

        # Target decomposition uses the next value only as supervised label.
        next_scaled_value = scaled_next_close[end_idx]

        target_signal = np.concatenate(
            [
                decomposition_input_window,
                np.asarray([next_scaled_value], dtype=np.float32)
            ]
        )

        target_modes_full = decompose_signal(
            target_signal,
            method=method,
            num_modes=num_modes
        )

        y_next_modes = target_modes_full[-1, :]

        X_list.append(x_modes)
        y_list.append(y_next_modes)
        date_list.append(str(data.index[end_idx]))
        current_close_list.append(data["nasdaq_close"].iloc[end_idx])
        actual_next_close_list.append(data["actual_next_close"].iloc[end_idx])
        actual_return_list.append(data["target_next_return"].iloc[end_idx])

        if (idx + 1) % 200 == 0 or idx + 1 == total_samples:
            print(
                f"{method} {split_name}: "
                f"{idx + 1}/{total_samples} samples processed"
            )

    X_modes = np.asarray(X_list, dtype=np.float32)
    y_modes = np.asarray(y_list, dtype=np.float32)
    dates = np.asarray(date_list)
    current_close = np.asarray(current_close_list, dtype=np.float32)
    actual_next_close = np.asarray(actual_next_close_list, dtype=np.float32)
    actual_return = np.asarray(actual_return_list, dtype=np.float32)

    if USE_DECOMPOSITION_CACHE:
        np.savez_compressed(
            cache_file,
            X_modes=X_modes,
            y_modes=y_modes,
            dates=dates,
            current_close=current_close,
            actual_next_close=actual_next_close,
            actual_return=actual_return
        )
        print("Saved cache:", cache_file)

    return (
        X_modes,
        y_modes,
        dates,
        current_close,
        actual_next_close,
        actual_return
    )


def make_loader(dataset, batch_size, shuffle, seed):
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )


def prepare_full_modewise_datasets(
    df_train,
    df_val,
    df_test,
    method
):
    X_train, y_train, dates_train, cur_train, next_train, ret_train = build_modewise_arrays(
        df_train,
        method,
        "train",
        DECOMPOSITION_WINDOW,
        SEQUENCE_LENGTH,
        NUM_MODES
    )

    X_val, y_val, dates_val, cur_val, next_val, ret_val = build_modewise_arrays(
        df_val,
        method,
        "val",
        DECOMPOSITION_WINDOW,
        SEQUENCE_LENGTH,
        NUM_MODES
    )

    X_test, y_test, dates_test, cur_test, next_test, ret_test = build_modewise_arrays(
        df_test,
        method,
        "test",
        DECOMPOSITION_WINDOW,
        SEQUENCE_LENGTH,
        NUM_MODES
    )

    train_dataset = ModeWiseFullDataset(
        X_train,
        y_train,
        dates_train,
        cur_train,
        next_train,
        ret_train
    )

    val_dataset = ModeWiseFullDataset(
        X_val,
        y_val,
        dates_val,
        cur_val,
        next_val,
        ret_val
    )

    test_dataset = ModeWiseFullDataset(
        X_test,
        y_test,
        dates_test,
        cur_test,
        next_test,
        ret_test
    )

    return train_dataset, val_dataset, test_dataset

# ============================================================
# 8. Model definitions
# ============================================================

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()

        self.position_embedding = nn.Parameter(
            torch.zeros(1, max_len, d_model)
        )

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.position_embedding[:, :seq_len, :]


class SingleModeTransformerMLP(nn.Module):
    def __init__(
        self,
        sequence_length,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
        mlp_hidden_dim
    ):
        super().__init__()

        self.input_projection = nn.Linear(1, d_model)

        self.position_encoding = LearnablePositionalEncoding(
            max_len=sequence_length,
            d_model=d_model
        )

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
        x = self.position_encoding(x)
        x = self.transformer_encoder(x)

        last_hidden = x[:, -1, :]

        output = self.mlp_head(last_hidden)
        return output.squeeze(-1)


class SingleModeNBeatsForecaster(nn.Module):
    def __init__(self, sequence_length, hidden_dim, representation_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(sequence_length, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, representation_dim),
            nn.ReLU(),
            nn.Linear(representation_dim, 1)
        )

    def forward(self, x):
        x = x.squeeze(-1)
        return self.net(x).squeeze(-1)


class SingleModeLSTMForecaster(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_layers,
        dropout
    ):
        super().__init__()

        if num_layers <= 1:
            final_dropout = 0.0
        else:
            final_dropout = dropout

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=final_dropout,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.head(last_hidden).squeeze(-1)

# ============================================================
# 9. Training functions for single mode
# ============================================================

def train_one_epoch_single_mode(model, dataloader, optimizer):
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        x = batch[0].to(DEVICE)
        y = batch[1].to(DEVICE)

        optimizer.zero_grad()

        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x)

    return total_loss / len(dataloader.dataset)


def evaluate_loss_single_mode(model, dataloader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(DEVICE)
            y = batch[1].to(DEVICE)

            pred = model(x)
            loss = nn.functional.mse_loss(pred, y)

            total_loss += loss.item() * len(x)

    return total_loss / len(dataloader.dataset)


def train_single_mode_model(model, train_loader, val_loader, model_name):
    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0

    train_losses = []
    val_losses = []

    print(f"\n========== Training {model_name} ==========")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch_single_mode(
            model,
            train_loader,
            optimizer
        )

        val_loss = evaluate_loss_single_mode(
            model,
            val_loader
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


def train_independent_transformer_models(
    train_full_dataset,
    val_full_dataset,
    base_model_name,
    seed_base,
    loader_seed_base
):
    models = []
    loss_dict_by_mode = {}

    for mode_idx in range(NUM_MODES):
        set_seed(seed_base + mode_idx)

        train_mode_dataset = SingleModeDataset(
            train_full_dataset,
            mode_idx
        )

        val_mode_dataset = SingleModeDataset(
            val_full_dataset,
            mode_idx
        )

        train_loader = make_loader(
            train_mode_dataset,
            BATCH_SIZE,
            shuffle=True,
            seed=loader_seed_base + mode_idx
        )

        val_loader = make_loader(
            val_mode_dataset,
            BATCH_SIZE,
            shuffle=False,
            seed=loader_seed_base + mode_idx
        )

        model = SingleModeTransformerMLP(
            sequence_length=SEQUENCE_LENGTH,
            d_model=TRANSFORMER_D_MODEL,
            nhead=TRANSFORMER_NHEAD,
            num_layers=TRANSFORMER_NUM_LAYERS,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
            dropout=TRANSFORMER_DROPOUT,
            mlp_hidden_dim=MLP_HIDDEN_DIM
        )

        mode_name = f"{base_model_name} | Mode {mode_idx + 1}"

        model, train_losses, val_losses = train_single_mode_model(
            model,
            train_loader,
            val_loader,
            mode_name
        )

        models.append(model)

        loss_dict_by_mode[f"Mode_{mode_idx + 1}"] = {
            "train": train_losses,
            "val": val_losses
        }

    return models, loss_dict_by_mode


def train_vmd_independent_hybrid_models(
    train_full_dataset,
    val_full_dataset,
    seed_base,
    loader_seed_base
):
    models = []
    loss_dict_by_mode = {}

    for mode_idx in range(NUM_MODES):
        set_seed(seed_base + mode_idx)

        train_mode_dataset = SingleModeDataset(
            train_full_dataset,
            mode_idx
        )

        val_mode_dataset = SingleModeDataset(
            val_full_dataset,
            mode_idx
        )

        train_loader = make_loader(
            train_mode_dataset,
            BATCH_SIZE,
            shuffle=True,
            seed=loader_seed_base + mode_idx
        )

        val_loader = make_loader(
            val_mode_dataset,
            BATCH_SIZE,
            shuffle=False,
            seed=loader_seed_base + mode_idx
        )

        if mode_idx == 0:
            model = SingleModeNBeatsForecaster(
                sequence_length=SEQUENCE_LENGTH,
                hidden_dim=NBEATS_HIDDEN_DIM,
                representation_dim=NBEATS_REPRESENTATION_DIM
            )

            mode_name = "VMD Independent Hybrid | Low-frequency Mode 1 | N-BEATS"
        else:
            model = SingleModeLSTMForecaster(
                hidden_dim=HYBRID_LSTM_HIDDEN_DIM,
                num_layers=HYBRID_LSTM_NUM_LAYERS,
                dropout=HYBRID_LSTM_DROPOUT
            )

            mode_name = f"VMD Independent Hybrid | High-frequency Mode {mode_idx + 1} | LSTM"

        model, train_losses, val_losses = train_single_mode_model(
            model,
            train_loader,
            val_loader,
            mode_name
        )

        models.append(model)

        loss_dict_by_mode[f"Mode_{mode_idx + 1}"] = {
            "train": train_losses,
            "val": val_losses
        }

    return models, loss_dict_by_mode


def predict_independent_models(
    models,
    test_full_dataset,
    close_scaler,
    model_prefix
):
    mode_predictions = []

    for mode_idx, model in enumerate(models):
        model.eval()

        test_mode_dataset = SingleModeDataset(
            test_full_dataset,
            mode_idx
        )

        test_loader = make_loader(
            test_mode_dataset,
            BATCH_SIZE,
            shuffle=False,
            seed=SEED + 9000 + mode_idx
        )

        preds = []

        with torch.no_grad():
            for batch in test_loader:
                x = batch[0].to(DEVICE)
                pred = model(x)
                preds.extend(pred.cpu().numpy())

        mode_predictions.append(np.asarray(preds, dtype=np.float32))

    pred_modes_array = np.vstack(mode_predictions).T

    pred_scaled_next_close = pred_modes_array.sum(axis=1)

    pred_next_close = close_scaler.inverse_transform(
        pred_scaled_next_close.reshape(-1, 1)
    ).reshape(-1)

    current_closes = test_full_dataset.current_close
    actual_next_closes = test_full_dataset.actual_next_close
    actual_returns = test_full_dataset.actual_return
    dates = pd.to_datetime(test_full_dataset.dates)

    pred_next_close_safe = np.maximum(pred_next_close, 1e-8)
    current_close_safe = np.maximum(current_closes, 1e-8)

    pred_return = np.log(pred_next_close_safe / current_close_safe)

    result = pd.DataFrame({
        "Date": dates,
        "Actual_Return": actual_returns,
        "Current_Close": current_closes,
        "Actual_Next_Close": actual_next_closes,
        f"{model_prefix}_Predicted_Next_Close": pred_next_close,
        f"{model_prefix}_Predicted_Return": pred_return
    })

    for mode_idx in range(NUM_MODES):
        result[f"{model_prefix}_Predicted_Mode_{mode_idx + 1}"] = pred_modes_array[:, mode_idx]
        result[f"{model_prefix}_Target_Mode_{mode_idx + 1}"] = test_full_dataset.y_modes[:, mode_idx]

    result = result.sort_values("Date").reset_index(drop=True)

    return result


def aggregate_loss_curves(loss_dict_by_mode):
    train_curves = []
    val_curves = []

    for _, curves in loss_dict_by_mode.items():
        train_curves.append(np.asarray(curves["train"], dtype=np.float32))
        val_curves.append(np.asarray(curves["val"], dtype=np.float32))

    max_train_len = max(len(x) for x in train_curves)
    max_val_len = max(len(x) for x in val_curves)

    train_matrix = np.full((len(train_curves), max_train_len), np.nan)
    val_matrix = np.full((len(val_curves), max_val_len), np.nan)

    for i, curve in enumerate(train_curves):
        train_matrix[i, :len(curve)] = curve

    for i, curve in enumerate(val_curves):
        val_matrix[i, :len(curve)] = curve

    return {
        "train": np.nanmean(train_matrix, axis=0),
        "val": np.nanmean(val_matrix, axis=0)
    }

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
        "Close MAPE (%)": mean_absolute_percentage_error(
            y_true_close,
            y_pred_close
        ),
        "Close R2": r2_score(y_true_close, y_pred_close)
    }

# ============================================================
# 11. Plotting functions
# ============================================================

def plot_model_comparison(prediction_df, metrics_df):
    return_cols = get_active_model_return_cols()
    colors = get_active_model_colors()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.5, 8.5),
        constrained_layout=True
    )

    ax = axes[0, 0]

    ax.plot(
        prediction_df["Date"],
        prediction_df["Actual_Return"],
        label="Actual",
        color=COLOR_ACTUAL,
        linewidth=1.8
    )

    for model_name, col in return_cols.items():
        ax.plot(
            prediction_df["Date"],
            prediction_df[col],
            label=model_name,
            color=colors[model_name],
            linewidth=1.2,
            alpha=0.85
        )

    ax.set_title("(a) Next-Day Return Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.grid(True)
    ax.legend(loc="best")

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

    ax = axes[1, 1]

    for model_name, col in return_cols.items():
        residual = prediction_df["Actual_Return"] - prediction_df[col]

        ax.hist(
            residual,
            bins=35,
            density=True,
            alpha=0.32,
            label=model_name,
            color=colors[model_name],
            edgecolor="black",
            linewidth=0.3
        )

    ax.axvline(
        0,
        color=COLOR_ACTUAL,
        linestyle="--",
        linewidth=1.0
    )

    ax.set_title("(d) Return Residual Distribution")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(loc="best")

    save_publication_figure(fig, COMPARISON_PLOT_FILE)
    finalize_figure(fig)


def plot_close_price_comparison(prediction_df):
    close_cols = get_active_model_pred_close_cols()
    colors = get_active_model_colors()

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

    for model_name, col in close_cols.items():
        ax.plot(
            prediction_df["Date"],
            prediction_df[col],
            label=model_name,
            color=colors[model_name],
            linewidth=1.3,
            alpha=0.9
        )

    ax.set_title("NASDAQ Close Price Prediction by Independent Mode-wise Reconstruction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.grid(True)
    ax.legend(loc="best", ncol=2)

    save_publication_figure(fig, CLOSE_PRICE_PLOT_FILE)
    finalize_figure(fig)


def plot_training_loss(loss_dict):
    colors = get_active_model_colors()

    fig, ax = plt.subplots(
        figsize=(11.5, 6.0),
        constrained_layout=True
    )

    for model_name, losses in loss_dict.items():
        ax.plot(
            losses["train"],
            label=f"{model_name} Training",
            color=colors[model_name],
            linestyle="-"
        )

        ax.plot(
            losses["val"],
            label=f"{model_name} Validation",
            color=colors[model_name],
            linestyle="--"
        )

    ax.set_title("Average Training and Validation Loss Across Independent Mode Models")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True)
    ax.legend(loc="best", ncol=2)

    save_publication_figure(fig, TRAINING_LOSS_PLOT_FILE)
    finalize_figure(fig)


# ============================================================
# [NEW] 11b. Per-IMF Mode Prediction Plots
# ============================================================

def plot_imf_mode_predictions(pred_result, model_prefix, decomp_method):
    """
    針對指定 model_prefix (e.g. "EMD_Independent") 畫出每個 IMF Mode 的
    Predicted vs Target 折線圖，並儲存到 imf_plot_dir()。

    Parameters
    ----------
    pred_result   : pd.DataFrame — predict_independent_models() 的回傳值
    model_prefix  : str          — e.g. "EMD_Independent", "VMD_Independent"
    decomp_method : str          — 用於圖表標題 e.g. "EMD", "VMD"
    """
    if not SAVE_IMF_MODE_PLOTS:
        return

    save_dir = imf_plot_dir()
    dates = pred_result["Date"]

    print(f"\n========== Saving per-IMF mode plots: {decomp_method} ==========")

    for mode_idx in range(NUM_MODES):
        mode_num = mode_idx + 1
        pred_col   = f"{model_prefix}_Predicted_Mode_{mode_num}"
        target_col = f"{model_prefix}_Target_Mode_{mode_num}"

        if pred_col not in pred_result.columns or target_col not in pred_result.columns:
            print(f"  [SKIP] Columns not found: {pred_col}, {target_col}")
            continue

        y_pred   = pred_result[pred_col].values
        y_target = pred_result[target_col].values

        # ---- compute per-mode metrics ----
        mae  = mean_absolute_error(y_target, y_pred)
        rmse = np.sqrt(mean_squared_error(y_target, y_pred))
        r2   = r2_score(y_target, y_pred)

        # ---- plot ----
        fig, axes = plt.subplots(
            1, 2,
            figsize=(IMF_FIGURE_WIDTH, IMF_FIGURE_HEIGHT),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [3, 1]}
        )

        # --- Left: time series ---
        ax = axes[0]
        ax.plot(
            dates, y_target,
            label="Target (Decomposed)",
            color=COLOR_ACTUAL,
            linewidth=1.4
        )
        ax.plot(
            dates, y_pred,
            label="Predicted",
            color=COLOR_MODEL_1,
            linewidth=1.1,
            alpha=0.85,
            linestyle="--"
        )
        ax.set_title(
            f"{decomp_method} Mode {mode_num} — Predicted vs Target\n"
            f"MAE={mae:.6f}  RMSE={rmse:.6f}  R²={r2:.4f}"
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Scaled Mode Value")
        ax.grid(True)
        ax.legend(loc="best")

        # --- Right: scatter ---
        ax2 = axes[1]
        lim_min = min(y_target.min(), y_pred.min())
        lim_max = max(y_target.max(), y_pred.max())
        margin  = (lim_max - lim_min) * 0.05
        ax2.scatter(
            y_target, y_pred,
            s=4, alpha=0.35,
            color=COLOR_MODEL_1
        )
        ax2.plot(
            [lim_min - margin, lim_max + margin],
            [lim_min - margin, lim_max + margin],
            color="red", linewidth=1.0, linestyle="--", label="Ideal"
        )
        ax2.set_xlim(lim_min - margin, lim_max + margin)
        ax2.set_ylim(lim_min - margin, lim_max + margin)
        ax2.set_xlabel("Target")
        ax2.set_ylabel("Predicted")
        ax2.set_title("Scatter")
        ax2.grid(True)
        ax2.legend(loc="best")

        # ---- save ----
        base_name = f"imf_{decomp_method.lower()}_mode_{mode_num:02d}"
        for fmt in IMF_PLOT_FORMATS:
            save_path = os.path.join(save_dir, f"{base_name}.{fmt}")
            fig.savefig(save_path, format=fmt, dpi=FIGURE_DPI, bbox_inches="tight")
            print(f"  Saved: {save_path}")

        finalize_figure(fig)

    print(f"  All {NUM_MODES} mode plots saved to: {save_dir}")


def plot_imf_mode_overlay(pred_result, model_prefix, decomp_method):
    """
    把所有 IMF Mode 的預測 vs Target 畫在同一張多子圖中，方便一眼比較。

    Parameters
    ----------
    pred_result   : pd.DataFrame
    model_prefix  : str
    decomp_method : str
    """
    if not SAVE_IMF_MODE_PLOTS:
        return

    save_dir = imf_plot_dir()
    dates = pred_result["Date"]

    ncols = 2
    nrows = (NUM_MODES + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(IMF_FIGURE_WIDTH, IMF_FIGURE_HEIGHT * nrows * 0.85),
        constrained_layout=True
    )

    axes_flat = axes.flatten() if NUM_MODES > 1 else [axes]

    for mode_idx in range(NUM_MODES):
        mode_num   = mode_idx + 1
        pred_col   = f"{model_prefix}_Predicted_Mode_{mode_num}"
        target_col = f"{model_prefix}_Target_Mode_{mode_num}"

        ax = axes_flat[mode_idx]

        if pred_col not in pred_result.columns or target_col not in pred_result.columns:
            ax.set_visible(False)
            continue

        y_pred   = pred_result[pred_col].values
        y_target = pred_result[target_col].values

        mae  = mean_absolute_error(y_target, y_pred)
        r2   = r2_score(y_target, y_pred)

        ax.plot(dates, y_target, label="Target", color=COLOR_ACTUAL,
                linewidth=1.2)
        ax.plot(dates, y_pred,   label="Predicted", color=COLOR_MODEL_1,
                linewidth=1.0, alpha=0.85, linestyle="--")
        ax.set_title(f"Mode {mode_num}  |  MAE={mae:.5f}  R²={r2:.3f}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Scaled Value")
        ax.grid(True)
        ax.legend(loc="best", fontsize=7)

    # hide unused subplots
    for idx in range(NUM_MODES, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(
        f"{decomp_method} — All IMF Mode Predictions vs Target (Test Set)",
        fontsize=FIGURE_TITLE_SIZE + 1
    )

    base_name = f"imf_{decomp_method.lower()}_all_modes_overlay"
    for fmt in IMF_PLOT_FORMATS:
        save_path = os.path.join(save_dir, f"{base_name}.{fmt}")
        fig.savefig(save_path, format=fmt, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved overlay: {save_path}")

    finalize_figure(fig)


# ============================================================
# 12. Main pipeline
# ============================================================

def main():
    ensure_output_dir()
    apply_publication_style()

    print("Using device:", DEVICE)

    if ENABLE_CEEMDAN_MODEL:
        print("CEEMDAN model: ENABLED")
    else:
        print("CEEMDAN model: DISABLED")

    if SEQUENCE_LENGTH > DECOMPOSITION_WINDOW:
        raise ValueError(
            "SEQUENCE_LENGTH must be less than or equal to DECOMPOSITION_WINDOW."
        )

    ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO

    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0")

    # ----------------------------
    # Data
    # ----------------------------
    df_raw = download_market_data()
    df = add_features(df_raw)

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

    # Avoid cross-split next-day target.
    df_train = df_train.iloc[:-1].copy()
    df_val = df_val.iloc[:-1].copy()

    print("\n========== Data Split ==========")
    print("Train shape:", df_train.shape)
    print("Validation shape:", df_val.shape)
    print("Test shape:", df_test.shape)

    if (
        len(df_train) <= DECOMPOSITION_WINDOW
        or len(df_val) <= DECOMPOSITION_WINDOW
        or len(df_test) <= DECOMPOSITION_WINDOW
    ):
        raise ValueError(
            "Dataset is too small for the selected DECOMPOSITION_WINDOW. "
            "Please reduce DECOMPOSITION_WINDOW or use a longer date range."
        )

    # ----------------------------
    # Scaling
    # Fit scaler only on training close price.
    # Use numpy arrays to avoid sklearn feature-name mismatch.
    # ----------------------------
    close_scaler = StandardScaler()
    close_scaler.fit(df_train[["nasdaq_close"]].to_numpy())

    for split_df in [df_train, df_val, df_test]:
        split_df["close_scaled"] = close_scaler.transform(
            split_df[["nasdaq_close"]].to_numpy()
        ).reshape(-1)

        split_df["actual_next_close_scaled"] = close_scaler.transform(
            split_df[["actual_next_close"]].to_numpy()
        ).reshape(-1)

    # ----------------------------
    # Build full mode-wise datasets
    # ----------------------------
    emd_train_dataset, emd_val_dataset, emd_test_dataset = prepare_full_modewise_datasets(
        df_train,
        df_val,
        df_test,
        method="EMD"
    )

    if ENABLE_CEEMDAN_MODEL:
        ceemdan_train_dataset, ceemdan_val_dataset, ceemdan_test_dataset = prepare_full_modewise_datasets(
            df_train,
            df_val,
            df_test,
            method="CEEMDAN"
        )
    else:
        ceemdan_train_dataset = None
        ceemdan_val_dataset = None
        ceemdan_test_dataset = None

    vmd_train_dataset, vmd_val_dataset, vmd_test_dataset = prepare_full_modewise_datasets(
        df_train,
        df_val,
        df_test,
        method="VMD"
    )

    # Hybrid uses VMD decomposition.
    hybrid_train_dataset = vmd_train_dataset
    hybrid_val_dataset = vmd_val_dataset
    hybrid_test_dataset = vmd_test_dataset

    # ----------------------------
    # Train independent models
    # ----------------------------
    emd_models, emd_mode_losses = train_independent_transformer_models(
        emd_train_dataset,
        emd_val_dataset,
        base_model_name="EMD Independent Transformer MLP",
        seed_base=SEED_EMD_MODEL,
        loader_seed_base=SEED_EMD_LOADER
    )

    if ENABLE_CEEMDAN_MODEL:
        ceemdan_models, ceemdan_mode_losses = train_independent_transformer_models(
            ceemdan_train_dataset,
            ceemdan_val_dataset,
            base_model_name="CEEMDAN Independent Transformer MLP",
            seed_base=SEED_CEEMDAN_MODEL,
            loader_seed_base=SEED_CEEMDAN_LOADER
        )
    else:
        ceemdan_models = None
        ceemdan_mode_losses = None

    vmd_models, vmd_mode_losses = train_independent_transformer_models(
        vmd_train_dataset,
        vmd_val_dataset,
        base_model_name="VMD Independent Transformer MLP",
        seed_base=SEED_VMD_MODEL,
        loader_seed_base=SEED_VMD_LOADER
    )

    vmd_hybrid_models, vmd_hybrid_mode_losses = train_vmd_independent_hybrid_models(
        hybrid_train_dataset,
        hybrid_val_dataset,
        seed_base=SEED_VMD_HYBRID_MODEL,
        loader_seed_base=SEED_VMD_HYBRID_LOADER
    )

    # ----------------------------
    # Prediction
    # ----------------------------
    pred_emd = predict_independent_models(
        emd_models,
        emd_test_dataset,
        close_scaler,
        "EMD_Independent"
    )

    if ENABLE_CEEMDAN_MODEL:
        pred_ceemdan = predict_independent_models(
            ceemdan_models,
            ceemdan_test_dataset,
            close_scaler,
            "CEEMDAN_Independent"
        )
    else:
        pred_ceemdan = None

    pred_vmd = predict_independent_models(
        vmd_models,
        vmd_test_dataset,
        close_scaler,
        "VMD_Independent"
    )

    pred_vmd_hybrid = predict_independent_models(
        vmd_hybrid_models,
        hybrid_test_dataset,
        close_scaler,
        "VMD_Hybrid_Independent"
    )

    prediction_df = pred_emd[
        [
            "Date",
            "Actual_Return",
            "Current_Close",
            "Actual_Next_Close",
            "EMD_Independent_Predicted_Next_Close",
            "EMD_Independent_Predicted_Return"
        ]
    ].copy()

    if ENABLE_CEEMDAN_MODEL:
        prediction_df = prediction_df.merge(
            pred_ceemdan[
                [
                    "Date",
                    "CEEMDAN_Independent_Predicted_Next_Close",
                    "CEEMDAN_Independent_Predicted_Return"
                ]
            ],
            on="Date",
            how="inner"
        )

    prediction_df = prediction_df.merge(
        pred_vmd[
            [
                "Date",
                "VMD_Independent_Predicted_Next_Close",
                "VMD_Independent_Predicted_Return"
            ]
        ],
        on="Date",
        how="inner"
    ).merge(
        pred_vmd_hybrid[
            [
                "Date",
                "VMD_Hybrid_Independent_Predicted_Next_Close",
                "VMD_Hybrid_Independent_Predicted_Return"
            ]
        ],
        on="Date",
        how="inner"
    )

    if SAVE_OUTPUT_FILES:
        prediction_df.to_csv(output_path(PREDICTION_RESULT_FILE), index=False)

    print("\n========== Prediction Result Preview ==========")
    print(prediction_df.head())

    # ----------------------------
    # Metrics
    # ----------------------------
    return_cols = get_active_model_return_cols()
    close_cols = get_active_model_pred_close_cols()

    metrics_list = []

    for model_name in return_cols.keys():
        return_metrics = evaluate_return_metrics(
            prediction_df["Actual_Return"].values,
            prediction_df[return_cols[model_name]].values
        )

        close_metrics = evaluate_close_price_metrics(
            prediction_df["Actual_Next_Close"].values,
            prediction_df[close_cols[model_name]].values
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
    # Global plots
    # ----------------------------
    plot_model_comparison(
        prediction_df,
        metrics_df
    )

    plot_close_price_comparison(
        prediction_df
    )

    loss_dict = {
        "EMD Independent Mode-wise Transformer MLP": aggregate_loss_curves(
            emd_mode_losses
        )
    }

    if ENABLE_CEEMDAN_MODEL:
        loss_dict["CEEMDAN Independent Mode-wise Transformer MLP"] = aggregate_loss_curves(
            ceemdan_mode_losses
        )

    loss_dict.update({
        "VMD Independent Mode-wise Transformer MLP": aggregate_loss_curves(
            vmd_mode_losses
        ),
        "VMD Independent Hybrid": aggregate_loss_curves(
            vmd_hybrid_mode_losses
        )
    })

    plot_training_loss(loss_dict)

    # ----------------------------
    # [NEW] Per-IMF Mode Prediction Plots
    # ----------------------------
    # EMD — individual plots + overlay
    plot_imf_mode_predictions(pred_emd,      "EMD_Independent",          "EMD")
    plot_imf_mode_overlay(    pred_emd,      "EMD_Independent",          "EMD")

    # CEEMDAN (if enabled)
    if ENABLE_CEEMDAN_MODEL and pred_ceemdan is not None:
        plot_imf_mode_predictions(pred_ceemdan, "CEEMDAN_Independent",   "CEEMDAN")
        plot_imf_mode_overlay(    pred_ceemdan, "CEEMDAN_Independent",   "CEEMDAN")

    # VMD Transformer
    plot_imf_mode_predictions(pred_vmd,      "VMD_Independent",          "VMD")
    plot_imf_mode_overlay(    pred_vmd,      "VMD_Independent",          "VMD")

    # VMD Hybrid
    plot_imf_mode_predictions(pred_vmd_hybrid, "VMD_Hybrid_Independent", "VMD_Hybrid")
    plot_imf_mode_overlay(    pred_vmd_hybrid, "VMD_Hybrid_Independent", "VMD_Hybrid")

    # ----------------------------
    # Final summary
    # ----------------------------
    print("\n========== Final Feature Usage Summary ==========")

    for _, row in feature_summary.iterrows():
        print("\nModel:", row["Model"])
        print("Decomposition:", row["Decomposition"])
        print("Input Signal:", row["Input Signal"])
        print("Forecasting Type:", row["Forecasting Type"])
        print("Input Type:", row["Input Type"])
        print("Target:", row["Target"])

    print("\n========== Output Files ==========")

    if SAVE_OUTPUT_FILES:
        print("1.", output_path(FEATURE_SUMMARY_FILE))
        print("2.", output_path(PREDICTION_RESULT_FILE))
        print("3.", output_path(MODEL_METRICS_FILE))
        print("4.", output_path(BEST_MODEL_SUMMARY_FILE))
        print("5.", output_path("fig_independent_modewise_model_performance_comparison.png"))
        print("6.", output_path("fig_independent_modewise_model_performance_comparison.pdf"))
        print("7.", output_path("fig_independent_modewise_close_price_prediction.png"))
        print("8.", output_path("fig_independent_modewise_close_price_prediction.pdf"))
        print("9.", output_path("fig_independent_modewise_training_validation_loss.png"))
        print("10.", output_path("fig_independent_modewise_training_validation_loss.pdf"))
        print(f"\n[NEW] Per-IMF Mode Plots saved in subfolder: {imf_plot_dir()}")
        print("      Each decomposition method generates:")
        print(f"      - {NUM_MODES} individual mode plots (imf_<method>_mode_01.png ~ mode_{NUM_MODES:02d}.png)")
        print(f"      - 1 overlay plot (imf_<method>_all_modes_overlay.png)")
    else:
        print("SAVE_OUTPUT_FILES = False, no files saved.")

    print("\n========== Done ==========")

# ============================================================
# 13. Run
# ============================================================

if __name__ == "__main__":
    main()
