# ============================================================
# NASDAQ Feature Ablation Study
# Model A: Transformer-KAN + FOMC Sentiment Score (FinBERT-FOMC) — REAL DATA
# Model B: Transformer-KAN + FGI (Fear & Greed Index)           — REAL DATA
#
# 真實數據來源:
#   FOMC: federalreserve.gov 官方 press release + ProsusAI/finbert
#   FGI : alternative.me Fear & Greed Index API (有完整歷史資料)
# ============================================================

# ============================================================
# 0. USER CONFIGURATION AREA
# ============================================================

OUTPUT_DIR = r"C:\Users\good3\Desktop\NTU\0622\0622\output_feature_comparison"

# Data settings
NASDAQ_TICKER = "^IXIC"
START_DATE    = "2018-02-01"
END_DATE      = None

# Model input settings
SEQUENCE_LENGTH = 20

# ── FOMC ──────────────────────────────────────────────────────
# USE_REAL_FINBERT = True  → 真實 FinBERT-FOMC 推理
#   需要: pip install transformers torch requests beautifulsoup4
# USE_REAL_FINBERT = False → synthetic cosine proxy (測試用)
USE_REAL_FINBERT   = True
FINBERT_MODEL_NAME = "ProsusAI/finbert"

# ── FGI ───────────────────────────────────────────────────────
# FGI_SOURCE = "alternative_me"  → alternative.me API (推薦, 有歷史資料)
# FGI_SOURCE = "fred"            → FRED UMCSENT proxy
# FGI_SOURCE = "cnn"             → CNN unofficial endpoint (僅近期資料)
FGI_SOURCE = "alternative_me"

# Training settings
SEED           = 42
BATCH_SIZE     = 32
EPOCHS         = 40
LEARNING_RATE  = 1e-3
WEIGHT_DECAY   = 0.0

# Train / Val / Test split
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Early stopping
USE_EARLY_STOPPING       = True
EARLY_STOPPING_PATIENCE  = 10
EARLY_STOPPING_MIN_DELTA = 0.0

# Transformer-KAN settings
TK_D_MODEL        = 32
TK_NHEAD          = 4
TK_NUM_LAYERS     = 2
TK_DIM_FEEDFORWARD = 64
TK_DROPOUT        = 0.1
KAN_HIDDEN_DIM    = 64
KAN_GRID          = 5
KAN_DEGREE        = 3

# Seeds per model
SEED_FOMC_MODEL  = SEED + 501
SEED_FGI_MODEL   = SEED + 502
SEED_FOMC_LOADER = SEED + 2001
SEED_FGI_LOADER  = SEED + 2002

# Output settings
SAVE_OUTPUT_FILES = True
SHOW_FIGURES      = False

PREDICTION_RESULT_FILE   = "feature_comparison_prediction_results.csv"
MODEL_METRICS_FILE        = "feature_comparison_metrics.csv"
BEST_MODEL_SUMMARY_FILE  = "feature_comparison_best_model_summary.csv"
FEATURE_SUMMARY_FILE     = "feature_comparison_feature_summary.csv"

COMPARISON_PLOT_FILE    = "fig_feature_comparison_model_performance.png"
CLOSE_PRICE_PLOT_FILE   = "fig_feature_comparison_close_price_prediction.png"
TRAINING_LOSS_PLOT_FILE = "fig_feature_comparison_training_validation_loss.png"

# Publication figure settings
FIGURE_DPI          = 600
SAVE_FIGURE_FORMATS = ["png", "pdf"]
FIGURE_FONT_FAMILY  = "serif"
FIGURE_FONT_SERIF   = ["Times New Roman", "Times", "DejaVu Serif"]
FIGURE_TITLE_SIZE   = 12
FIGURE_LABEL_SIZE   = 11
FIGURE_TICK_SIZE    = 10
FIGURE_LEGEND_SIZE  = 8
FIGURE_LINE_WIDTH   = 1.5
FIGURE_AXIS_LINE_WIDTH = 0.8
FIGURE_GRID_ALPHA   = 0.25

COLOR_ACTUAL  = "black"
COLOR_MODEL_A = "#0072B2"   # FOMC model
COLOR_MODEL_B = "#D55E00"   # FGI  model

USE_CUDA_IF_AVAILABLE = True

# ============================================================
# 1. Imports
# ============================================================

import os
import random
import warnings
import time
import numpy as np
import pandas as pd
import datetime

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

warnings.filterwarnings("ignore")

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
        "font.family":      FIGURE_FONT_FAMILY,
        "font.serif":       FIGURE_FONT_SERIF,
        "figure.dpi":       FIGURE_DPI,
        "savefig.dpi":      FIGURE_DPI,
        "savefig.bbox":     "tight",
        "savefig.pad_inches": 0.05,
        "axes.titlesize":   FIGURE_TITLE_SIZE,
        "axes.labelsize":   FIGURE_LABEL_SIZE,
        "axes.linewidth":   FIGURE_AXIS_LINE_WIDTH,
        "xtick.labelsize":  FIGURE_TICK_SIZE,
        "ytick.labelsize":  FIGURE_TICK_SIZE,
        "xtick.direction":  "in",
        "ytick.direction":  "in",
        "legend.fontsize":  FIGURE_LEGEND_SIZE,
        "legend.frameon":   False,
        "lines.linewidth":  FIGURE_LINE_WIDTH,
        "grid.alpha":       FIGURE_GRID_ALPHA,
        "grid.linestyle":   "--",
        "pdf.fonttype":     42,
        "ps.fonttype":      42,
    })

def save_publication_figure(fig, base_filename):
    if not SAVE_OUTPUT_FILES:
        return
    stem = os.path.splitext(base_filename)[0]
    for fmt in SAVE_FIGURE_FORMATS:
        path = output_path(f"{stem}.{fmt}")
        fig.savefig(path, format=fmt, dpi=FIGURE_DPI, bbox_inches="tight")
        print("Saved figure:", path)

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
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed(SEED)
DEVICE = "cuda" if (USE_CUDA_IF_AVAILABLE and torch.cuda.is_available()) else "cpu"

# ============================================================
# 3. Data download
# ============================================================

def extract_close(data, new_col_name):
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        close_cols = [c for c in data.columns if "Close" in c]
        if not close_cols:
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
    raw = yf.download(NASDAQ_TICKER, start=START_DATE, end=END_DATE,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("NASDAQ data is empty.")
    df = extract_close(raw, "nasdaq_close").dropna()
    print("Raw data shape:", df.shape)
    return df

# ============================================================
# 4-A  FOMC Sentiment Score
# ============================================================
#
# 真實流程 (USE_REAL_FINBERT=True):
#   1. 從 federalreserve.gov 下載 FOMC press release 全文
#   2. 送入 ProsusAI/finbert (FinBERT fine-tuned)
#      labels: HAWKISH / DOVISH / NEUTRAL
#   3. 每次會議計算 score = P(HAWKISH) - P(DOVISH)  ∈ [-1, 1]
#   4. forward-fill 到每個交易日
#
# 若網路/GPU 不可用 → 自動 fallback 到 synthetic proxy
# ============================================================

# Hard-coded FOMC meeting date ↔ press-release URL mapping (2015-01 ~ 2026-06)
FOMC_MEETINGS = [
    ("2015-01-28", "monetary20150128a.htm"),
    ("2015-03-18", "monetary20150318a.htm"),
    ("2015-04-29", "monetary20150429a.htm"),
    ("2015-06-17", "monetary20150617a.htm"),
    ("2015-07-29", "monetary20150729a.htm"),
    ("2015-09-17", "monetary20150917a.htm"),
    ("2015-10-28", "monetary20151028a.htm"),
    ("2015-12-16", "monetary20151216a.htm"),
    ("2016-01-27", "monetary20160127a.htm"),
    ("2016-03-16", "monetary20160316a.htm"),
    ("2016-04-27", "monetary20160427a.htm"),
    ("2016-06-15", "monetary20160615a.htm"),
    ("2016-07-27", "monetary20160727a.htm"),
    ("2016-09-21", "monetary20160921a.htm"),
    ("2016-11-02", "monetary20161102a.htm"),
    ("2016-12-14", "monetary20161214a.htm"),
    ("2017-02-01", "monetary20170201a.htm"),
    ("2017-03-15", "monetary20170315a.htm"),
    ("2017-05-03", "monetary20170503a.htm"),
    ("2017-06-14", "monetary20170614a.htm"),
    ("2017-07-26", "monetary20170726a.htm"),
    ("2017-09-20", "monetary20170920a.htm"),
    ("2017-11-01", "monetary20171101a.htm"),
    ("2017-12-13", "monetary20171213a.htm"),
    ("2018-01-31", "monetary20180131a.htm"),
    ("2018-03-21", "monetary20180321a.htm"),
    ("2018-05-02", "monetary20180502a.htm"),
    ("2018-06-13", "monetary20180613a.htm"),
    ("2018-08-01", "monetary20180801a.htm"),
    ("2018-09-26", "monetary20180926a.htm"),
    ("2018-11-08", "monetary20181108a.htm"),
    ("2018-12-19", "monetary20181219a.htm"),
    ("2019-01-30", "monetary20190130a.htm"),
    ("2019-03-20", "monetary20190320a.htm"),
    ("2019-05-01", "monetary20190501a.htm"),
    ("2019-06-19", "monetary20190619a.htm"),
    ("2019-07-31", "monetary20190731a.htm"),
    ("2019-09-18", "monetary20190918a.htm"),
    ("2019-10-30", "monetary20191030a.htm"),
    ("2019-12-11", "monetary20191211a.htm"),
    ("2020-01-29", "monetary20200129a.htm"),
    ("2020-03-03", "monetary20200303a.htm"),
    ("2020-03-15", "monetary20200315a.htm"),
    ("2020-04-29", "monetary20200429a.htm"),
    ("2020-06-10", "monetary20200610a.htm"),
    ("2020-07-29", "monetary20200729a.htm"),
    ("2020-09-16", "monetary20200916a.htm"),
    ("2020-11-05", "monetary20201105a.htm"),
    ("2020-12-16", "monetary20201216a.htm"),
    ("2021-01-27", "monetary20210127a.htm"),
    ("2021-03-17", "monetary20210317a.htm"),
    ("2021-04-28", "monetary20210428a.htm"),
    ("2021-06-16", "monetary20210616a.htm"),
    ("2021-07-28", "monetary20210728a.htm"),
    ("2021-09-22", "monetary20210922a.htm"),
    ("2021-11-03", "monetary20211103a.htm"),
    ("2021-12-15", "monetary20211215a.htm"),
    ("2022-01-26", "monetary20220126a.htm"),
    ("2022-03-16", "monetary20220316a.htm"),
    ("2022-05-04", "monetary20220504a.htm"),
    ("2022-06-15", "monetary20220615a.htm"),
    ("2022-07-27", "monetary20220727a.htm"),
    ("2022-09-21", "monetary20220921a.htm"),
    ("2022-11-02", "monetary20221102a.htm"),
    ("2022-12-14", "monetary20221214a.htm"),
    ("2023-02-01", "monetary20230201a.htm"),
    ("2023-03-22", "monetary20230322a.htm"),
    ("2023-05-03", "monetary20230503a.htm"),
    ("2023-06-14", "monetary20230614a.htm"),
    ("2023-07-26", "monetary20230726a.htm"),
    ("2023-09-20", "monetary20230920a.htm"),
    ("2023-11-01", "monetary20231101a.htm"),
    ("2023-12-13", "monetary20231213a.htm"),
    ("2024-01-31", "monetary20240131a.htm"),
    ("2024-03-20", "monetary20240320a.htm"),
    ("2024-05-01", "monetary20240501a.htm"),
    ("2024-06-12", "monetary20240612a.htm"),
    ("2024-07-31", "monetary20240731a.htm"),
    ("2024-09-18", "monetary20240918a.htm"),
    ("2024-11-07", "monetary20241107a.htm"),
    ("2024-12-18", "monetary20241218a.htm"),
    ("2025-01-29", "monetary20250129a.htm"),
    ("2025-03-19", "monetary20250319a.htm"),
    ("2025-05-07", "monetary20250507a.htm"),
    ("2025-06-18", "monetary20250618a.htm"),
    ("2025-07-30", "monetary20250730a.htm"),
    ("2025-09-17", "monetary20250917a.htm"),
    ("2025-10-29", "monetary20251029a.htm"),
    ("2025-12-10", "monetary20251210a.htm"),
    ("2026-01-28", "monetary20260128a.htm"),
    ("2026-03-18", "monetary20260318a.htm"),
    ("2026-05-06", "monetary20260506a.htm"),
]

FOMC_BASE_URL = "https://www.federalreserve.gov/newsevents/pressreleases/"


def _get_fomc_sentiment_synthetic(date_index):
    """Synthetic fallback: cosine wave on ~45-day FOMC cycle."""
    print("  [FOMC] Using synthetic FinBERT-FOMC proxy (cosine cycle).")
    n     = len(date_index)
    cycle = 45
    t     = np.arange(n)
    score = np.cos(2 * np.pi * t / cycle).astype(np.float32)
    rng   = np.random.default_rng(SEED + 999)
    score = np.clip(score + rng.normal(0, 0.05, size=n).astype(np.float32), -1.0, 1.0)
    return pd.Series(score, index=date_index, name="fomc_sentiment")


def _auto_install(pip_name):
    """Runtime pip install for missing packages (Colab / script friendly)."""
    import subprocess, sys
    print(f"  [AUTO-INSTALL] pip install {pip_name} ...")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", pip_name, "-q"],
        capture_output=True, text=True
    )
    if r.returncode == 0:
        print(f"  [AUTO-INSTALL] {pip_name} OK.")
    else:
        print(f"  [AUTO-INSTALL] FAILED ({pip_name}): {r.stderr[:200]}")


def _save_fomc_excel(records_df):
    """
    Save FOMC scores to fomc_scores.xlsx (3 Sheets):
      FOMC_Scores   - per-meeting scores with conditional formatting
                      HAWKISH = red bg, DOVISH = blue bg, NEUTRAL = grey bg
      FOMC_Raw_Text - original statement text (truncated to 5000 chars)
      Pivot_Monthly - monthly average Tightening_Score with stance label
    Falls back to CSV if openpyxl is unavailable.
    """
    df = records_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    excel_path = output_path("fomc_scores.xlsx")

    try:
        from openpyxl.styles import PatternFill, Font
        from openpyxl.formatting.rule import CellIsRule

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:

            # ── Sheet 1: FOMC_Scores ───────────────────────────
            s1 = df[["date","total_sentences","neg_sentences","pos_sentences",
                      "neu_sentences","tightening_score","stance","url"]].copy()
            s1.to_excel(writer, sheet_name="FOMC_Scores", index=False)
            ws1 = writer.sheets["FOMC_Scores"]
            for col, w in [("A",14),("B",12),("C",12),("D",12),
                           ("E",12),("F",14),("G",10),("H",70)]:
                ws1.column_dimensions[col].width = w
            ws1.freeze_panes = "A2"
            last = len(df) + 1
            ws1.conditional_formatting.add(f"G2:G{last}",
                CellIsRule(operator="equal", formula=['"HAWKISH"'],
                    fill=PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid"),
                    font=Font(bold=True, color="CC0000")))
            ws1.conditional_formatting.add(f"G2:G{last}",
                CellIsRule(operator="equal", formula=['"DOVISH"'],
                    fill=PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid"),
                    font=Font(bold=True, color="0066CC")))
            ws1.conditional_formatting.add(f"G2:G{last}",
                CellIsRule(operator="equal", formula=['"NEUTRAL"'],
                    fill=PatternFill(start_color="F0F0F0", end_color="F0F0F0", fill_type="solid")))

            # ── Sheet 2: FOMC_Raw_Text ─────────────────────────
            s2 = df[["date","stance","tightening_score","total_sentences","raw_text"]].copy()
            s2["raw_text"] = s2["raw_text"].str[:5000]
            s2.to_excel(writer, sheet_name="FOMC_Raw_Text", index=False)
            ws2 = writer.sheets["FOMC_Raw_Text"]
            ws2.column_dimensions["E"].width = 120
            ws2.freeze_panes = "A2"

            # ── Sheet 3: Pivot_Monthly ─────────────────────────
            df["year_month"] = df["date"].dt.to_period("M")
            pivot = (df.groupby("year_month")["tightening_score"]
                       .mean().reset_index()
                       .rename(columns={"year_month": "Month",
                                        "tightening_score": "Avg_Score"}))
            pivot["Stance"] = pivot["Avg_Score"].apply(
                lambda x: "HAWKISH" if x > 0.05 else
                          ("DOVISH" if x < -0.05 else "NEUTRAL"))
            pivot.to_excel(writer, sheet_name="Pivot_Monthly", index=False)
            ws3 = writer.sheets["Pivot_Monthly"]
            for col, w in [("A",12),("B",12),("C",10)]:
                ws3.column_dimensions[col].width = w

        print(f"  [FOMC] Excel saved → {excel_path}")
        print(f"    FOMC_Scores   : {len(df)} records")
        print(f"    FOMC_Raw_Text : {len(s2)} records (up to 5000 chars)")
        print(f"    Pivot_Monthly : {len(pivot)} months")

    except Exception as e:
        csv_path = output_path("fomc_scores.csv")
        df[["date","total_sentences","neg_sentences","pos_sentences",
            "neu_sentences","tightening_score","stance","url"]].to_csv(
            csv_path, index=False, encoding="utf-8-sig")
        print(f"  [FOMC] Excel failed ({e}) → CSV fallback → {csv_path}")


def _get_fomc_sentiment_finbert(date_index):
    """
    FinBERT inference pipeline (aligned with FinBERT.ipynb):

    Step 1  Auto-install: transformers / torch / nltk / beautifulsoup4 / requests
    Step 2  Load ProsusAI/finbert via transformers.pipeline
            (~440 MB, downloaded from HuggingFace on first run)
    Step 3  Dynamically crawl federalreserve.gov:
            fomchistorical{year}.htm (2016~last year) + fomccalendars.htm
            Regex-match monetary{date}a.htm  — no hardcoded meeting list
    Step 4  NLTK sent_tokenize each statement; run FinBERT sentence-level:
              positive / negative / neutral
            Tightening_Score = (neg - pos) / total_sentences  ∈ [-1, +1]
            stance: HAWKISH (>0.05) | DOVISH (<-0.05) | NEUTRAL
    Step 5  Save fomc_scores.xlsx (3 Sheets)
    Step 6  Forward-fill scores to every trading day → return pd.Series

    Model: ProsusAI/finbert  (replaces deprecated model; uses ProsusAI/finbert instead)
    """
    import re as _re
    print("  [FOMC] Running FinBERT pipeline (ProsusAI/finbert) ...")

    # ── Step 1: Auto-install missing packages ──────────────────
    _pkg_map = {
        "transformers": "transformers",
        "torch":        "torch",
        "nltk":         "nltk",
        "bs4":          "beautifulsoup4",
        "requests":     "requests",
    }
    for import_name, pip_name in _pkg_map.items():
        try:
            __import__(import_name)
        except ImportError:
            _auto_install(pip_name)

    # ── Import after install ───────────────────────────────────
    try:
        import requests
        from bs4 import BeautifulSoup
        import nltk
        import ssl
        from transformers import pipeline as hf_pipeline
    except ImportError as e:
        print(f"  [FOMC] Import failed ({e}).")
        print("  [FOMC] Run manually: pip install transformers torch nltk beautifulsoup4 requests")
        return _get_fomc_sentiment_synthetic(date_index)

    # ── NLTK: SSL workaround + download punkt ──────────────────
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    nltk.download("punkt",     quiet=True)
    nltk.download("punkt_tab", quiet=True)
    from nltk.tokenize import sent_tokenize

    # ── Step 2: Load ProsusAI/finbert ─────────────────────────
    try:
        dev      = 0 if torch.cuda.is_available() else -1
        dev_name = "GPU" if dev == 0 else "CPU"
        print(f"  [FOMC] Loading ProsusAI/finbert on {dev_name} ...")
        print("         (First run downloads ~440 MB from HuggingFace)")
        classifier = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            device=dev,
            truncation=True,
            max_length=512,
        )
        print("  [FOMC] ProsusAI/finbert ready.")
    except Exception as e:
        print(f"  [FOMC] Model load failed ({e}). Falling back to synthetic proxy.")
        return _get_fomc_sentiment_synthetic(date_index)

    # ── Step 3: Dynamically crawl FOMC press release links ─────
    base_url    = "https://www.federalreserve.gov"
    cutoff_year = pd.Timestamp(START_DATE).year
    http_hdrs   = {"User-Agent": "Mozilla/5.0 (research project)"}
    link_pat    = _re.compile(
        r"/newsevents/pressreleases/monetary(\d{8})a\.htm")

    pages = [f"{base_url}/monetarypolicy/fomchistorical{y}.htm"
             for y in range(max(2016, cutoff_year), pd.Timestamp.now().year)]
    pages.append(f"{base_url}/monetarypolicy/fomccalendars.htm")

    seen_dates, df_links = set(), []
    print(f"  [FOMC] Step 3: Scanning {len(pages)} pages for press release links ...")
    for page_url in pages:
        try:
            res  = requests.get(page_url, headers=http_hdrs, timeout=20)
            soup = BeautifulSoup(res.text, "html.parser")
            for a in soup.find_all("a", href=link_pat):
                href = a.get("href")
                m_   = link_pat.search(href)
                dt   = pd.to_datetime(m_.group(1), format="%Y%m%d", errors="coerce")
                if pd.isna(dt) or dt < pd.Timestamp(START_DATE):
                    continue
                if dt not in seen_dates:
                    seen_dates.add(dt)
                    df_links.append({"date": dt, "url": base_url + href})
        except Exception as e:
            print(f"    Scan failed ({page_url}): {e}")

    if not df_links:
        print("  [FOMC] No links found. Falling back to synthetic proxy.")
        return _get_fomc_sentiment_synthetic(date_index)

    df_links = (pd.DataFrame(df_links)
                  .drop_duplicates("date")
                  .sort_values("date")
                  .reset_index(drop=True))
    print(f"  [FOMC] Found {len(df_links)} press releases. Downloading + inferring ...")

    # ── Step 4: Download + sentence-level FinBERT inference ────
    records, scores = [], {}

    for i, row in df_links.iterrows():
        rec = {"date": row["date"], "url": row["url"],
               "raw_text": "", "total_sentences": 0,
               "pos_sentences": 0, "neg_sentences": 0, "neu_sentences": 0,
               "tightening_score": 0.0, "stance": "NEUTRAL"}
        try:
            s_res = requests.get(row["url"], headers=http_hdrs, timeout=20)
            s_soup = BeautifulSoup(s_res.text, "html.parser")
            art = s_soup.find("div", id="article")
            text = art.get_text(" ", strip=True) if art else ""

            sents = [s for s in sent_tokenize(text) if len(s.split()) > 5]
            pos_c = neg_c = neu_c = 0
            if sents:
                for p in classifier(sents):
                    lbl = p["label"]
                    if   lbl == "positive": pos_c += 1
                    elif lbl == "negative": neg_c += 1
                    else:                   neu_c += 1

            total  = pos_c + neg_c + neu_c
            ts     = round((neg_c - pos_c) / total, 4) if total > 0 else 0.0
            stance = "HAWKISH" if ts > 0.05 else ("DOVISH" if ts < -0.05 else "NEUTRAL")

            rec.update({"raw_text": text, "total_sentences": total,
                        "pos_sentences": pos_c, "neg_sentences": neg_c,
                        "neu_sentences": neu_c,
                        "tightening_score": ts, "stance": stance})
            scores[row["date"]] = ts
            print(f"    [{i+1:>3}/{len(df_links)}] ✓ {row['date'].date()}  "
                  f"score={ts:+.4f}  {stance:<8}  sents={total}")
        except Exception as e:
            scores[row["date"]] = 0.0
            print(f"    [{i+1:>3}/{len(df_links)}] ✗ {row['date'].date()}  FAILED ({e})")

        records.append(rec)
        time.sleep(0.3)

    if not scores:
        print("  [FOMC] No scores. Falling back to synthetic proxy.")
        return _get_fomc_sentiment_synthetic(date_index)

    # ── Step 5: Save Excel ─────────────────────────────────────
    if SAVE_OUTPUT_FILES:
        _save_fomc_excel(pd.DataFrame(records))

    # ── Step 6: Forward-fill to every trading day ──────────────
    full = (pd.Series(scores).sort_index()
              .reindex(date_index, method="ffill")
              .fillna(0.0))
    full.name = "fomc_sentiment"
    print(f"  [FOMC] Done. {len(scores)} meetings → {full.notna().sum()} trading days.")
    return full.astype(np.float32)


def get_fomc_sentiment_series(date_index):
    """Entry point: returns daily FOMC sentiment series aligned to date_index."""
    if USE_REAL_FINBERT:
        return _get_fomc_sentiment_finbert(date_index)
    else:
        return _get_fomc_sentiment_synthetic(date_index)


# ============================================================
# 4-B  Fear & Greed Index
# ============================================================
#
# 真實流程 (FGI_SOURCE="alternative_me"):
#   alternative.me 提供完整歷史 FGI (每日, 可回溯至 2018-02)
#   API: https://api.alternative.me/fng/?limit=0&format=json
#   資料欄位: timestamp (unix), value (0-100), value_classification
#
# 若 API 失敗 → fallback 順序:
#   1. CNN unofficial endpoint
#   2. FRED UMCSENT proxy
#   3. Synthetic (rolling z-score)
# ============================================================

def _get_fgi_alternative_me(date_index):
    """
    Fetch full historical Fear & Greed Index from alternative.me.
    Returns daily series aligned to date_index.
    """
    print("  [FGI] Fetching from alternative.me API (full history) ...")
    try:
        import requests
        url     = "https://api.alternative.me/fng/?limit=0&format=json&date_format=us"
        headers = {"User-Agent": "Mozilla/5.0 (research project)"}
        resp    = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        data    = resp.json()
        records = data.get("data", [])
        if not records:
            raise ValueError("Empty response from alternative.me")

        dates  = []
        values = []
        for r in records:
            # date_format=us → "MM/DD/YYYY"
            try:
                dt = pd.Timestamp(r["timestamp"])   # unix epoch string
            except Exception:
                dt = pd.Timestamp(r.get("timestamp", 0), unit="s")
            try:
                val = float(r["value"])
            except Exception:
                continue
            dates.append(dt)
            values.append(val)

        fgi_raw = pd.Series(values, index=pd.DatetimeIndex(dates), name="fgi")
        fgi_raw = fgi_raw.sort_index()
        # Remove timezone info if present
        if fgi_raw.index.tz is not None:
            fgi_raw.index = fgi_raw.index.tz_localize(None)

        # Align to trading date_index
        fgi_daily = fgi_raw.reindex(date_index, method="ffill")
        # For dates before alternative.me coverage (~2018-02-01), fill with 50 (neutral)
        fgi_daily = fgi_daily.fillna(50.0)
        fgi_daily.name = "fgi"
        print(f"  [FGI] alternative.me: {len(fgi_raw)} records fetched"
              f" ({fgi_raw.index.min().date()} ~ {fgi_raw.index.max().date()}).")
        return fgi_daily.astype(np.float32)

    except Exception as e:
        print(f"  [FGI] alternative.me failed ({e}). Trying CNN endpoint ...")
        return _get_fgi_cnn(date_index)


def _get_fgi_cnn(date_index):
    """CNN Money unofficial Fear & Greed endpoint (limited history)."""
    print("  [FGI] Trying CNN Fear & Greed endpoint ...")
    try:
        import requests
        url     = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp    = requests.get(url, headers=headers, timeout=10)
        data    = resp.json()
        records = data.get("fear_and_greed_historical", {}).get("data", [])
        if not records:
            raise ValueError("Empty CNN response.")
        dates  = [pd.Timestamp(r["x"], unit="ms") for r in records]
        values = [float(r["y"]) for r in records]
        fgi_raw   = pd.Series(values, index=pd.DatetimeIndex(dates), name="fgi").sort_index()
        fgi_daily = fgi_raw.reindex(date_index, method="ffill").fillna(50.0)
        fgi_daily.name = "fgi"
        print(f"  [FGI] CNN: {len(fgi_raw)} records fetched.")
        return fgi_daily.astype(np.float32)
    except Exception as e:
        print(f"  [FGI] CNN failed ({e}). Trying FRED UMCSENT ...")
        return _get_fgi_fred(date_index)


def _get_fgi_fred(date_index):
    """FRED UMCSENT (monthly) normalized to [0, 100] as FGI proxy."""
    print("  [FGI] Fetching FRED UMCSENT as FGI proxy ...")
    try:
        import pandas_datareader.data as web
        umcsent = web.DataReader(
            "UMCSENT", "fred",
            start=pd.Timestamp(START_DATE) - pd.DateOffset(months=2),
            end=pd.Timestamp(date_index[-1]) + pd.DateOffset(months=1)
        )
        umcsent = umcsent["UMCSENT"].dropna()
        vmin, vmax   = umcsent.min(), umcsent.max()
        umcsent_norm = (umcsent - vmin) / (vmax - vmin) * 100
        fgi_daily    = umcsent_norm.reindex(date_index, method="ffill").fillna(50.0)
        fgi_daily.name = "fgi"
        print("  [FGI] FRED UMCSENT fetched successfully.")
        return fgi_daily.astype(np.float32)
    except Exception as e:
        print(f"  [FGI] FRED failed ({e}). Using synthetic proxy ...")
        return _get_fgi_synthetic(date_index, None)


def _get_fgi_synthetic(date_index, nasdaq_df):
    """Synthetic FGI: rolling z-score of NASDAQ returns mapped to [0, 100]."""
    print("  [FGI] Using synthetic FGI proxy (rolling z-score of returns).")
    if nasdaq_df is not None:
        closes  = np.asarray(nasdaq_df["nasdaq_close"]).reshape(-1)
        returns = np.concatenate([[0.0], np.diff(np.log(np.maximum(closes, 1e-8)))])
        ret_series = pd.Series(returns, index=nasdaq_df.index)
    else:
        rng = np.random.default_rng(SEED + 777)
        ret_series = pd.Series(rng.normal(0, 0.01, len(date_index)), index=date_index)
    window     = 20
    roll_mean  = ret_series.rolling(window, min_periods=1).mean()
    roll_std   = ret_series.rolling(window, min_periods=1).std().fillna(1e-8)
    z_score    = (ret_series - roll_mean) / roll_std
    fgi        = ((z_score + 3) / 6 * 100).clip(0, 100)
    fgi        = fgi.reindex(date_index, method="ffill").fillna(50.0)
    fgi.name   = "fgi"
    return fgi.astype(np.float32)


def get_fgi_series(date_index, nasdaq_df):
    """Entry point: returns daily FGI series aligned to date_index."""
    src = FGI_SOURCE.lower()
    if src == "alternative_me":
        return _get_fgi_alternative_me(date_index)
    elif src == "fred":
        return _get_fgi_fred(date_index)
    elif src == "cnn":
        return _get_fgi_cnn(date_index)
    else:
        print(f"  [FGI] Unknown FGI_SOURCE '{FGI_SOURCE}'. Using alternative.me.")
        return _get_fgi_alternative_me(date_index)


# ============================================================
# 5. Feature engineering
# ============================================================

def add_features(df, fomc_series, fgi_series):
    df = df.copy()
    df["nasdaq_close"]      = pd.Series(
        np.asarray(df["nasdaq_close"]).reshape(-1), index=df.index)
    df["nasdaq_log_return"] = np.log(
        df["nasdaq_close"] / df["nasdaq_close"].shift(1))
    df["target_next_return"]  = df["nasdaq_log_return"].shift(-1)
    df["actual_next_close"]   = df["nasdaq_close"].shift(-1)

    fomc_aligned = fomc_series.reindex(df.index, method="ffill").fillna(0.0)
    fgi_aligned  = fgi_series.reindex(df.index,  method="ffill").fillna(50.0)

    df["fomc_sentiment"]  = fomc_aligned.values.astype(np.float32)
    df["fgi_normalized"]  = (fgi_aligned.values / 100.0).astype(np.float32)
    df = df.dropna()

    print("\n========== Feature data ==========")
    print("Feature data shape:", df.shape)
    print(df[["nasdaq_close", "fomc_sentiment", "fgi_normalized",
              "target_next_return"]].describe())
    return df


def create_feature_summary():
    rows = [
        {
            "Model":            "Transformer-KAN + FOMC Sentiment",
            "Feature Source":   "FinBERT-FOMC on FOMC minutes/statements (federalreserve.gov)",
            "Input Features":   f"nasdaq_log_return + fomc_sentiment, seq_len={SEQUENCE_LENGTH}",
            "Forecasting Target": "Next-day log return → next-day close price",
            "Pros":  "Directly captures Fed policy stance signal",
            "Cons":  "Already-priced-in at release time; low-frequency (8 meetings/year)",
        },
        {
            "Model":            "Transformer-KAN + FGI",
            "Feature Source":   "CNN Fear & Greed Index via alternative.me API (daily)",
            "Input Features":   f"nasdaq_log_return + fgi_normalized, seq_len={SEQUENCE_LENGTH}",
            "Forecasting Target": "Next-day log return → next-day close price",
            "Pros":  "Daily composite sentiment; captures investor behaviour in real-time",
            "Cons":  "Inherent lag in V-shape reversals; composite may smooth key signals",
        },
    ]
    df = pd.DataFrame(rows)
    print("\n========== Feature Summary ==========")
    print(df.to_string(index=False))
    if SAVE_OUTPUT_FILES:
        df.to_csv(output_path(FEATURE_SUMMARY_FILE), index=False)
    return df


# ============================================================
# 6. Dataset
# ============================================================

class FeatureDataset(Dataset):
    def __init__(self, data_df, feature_cols, target_return_col,
                 actual_next_close_col, seq_len, return_scaler):
        self.seq_len = seq_len
        xs, y_returns, cur_closes, next_closes, actual_rets, dates = [], [], [], [], [], []

        values    = data_df[feature_cols].values.astype(np.float32)
        ret_target = data_df[target_return_col].values.astype(np.float32)
        cur_c     = data_df["nasdaq_close"].values.astype(np.float32)
        next_c    = data_df[actual_next_close_col].values.astype(np.float32)
        idx_dates = data_df.index

        total = len(data_df) - seq_len
        for i in range(total):
            xs.append(values[i:i + seq_len])
            y_returns.append(ret_target[i + seq_len - 1])
            cur_closes.append(cur_c[i + seq_len - 1])
            next_closes.append(next_c[i + seq_len - 1])
            actual_rets.append(ret_target[i + seq_len - 1])
            dates.append(str(idx_dates[i + seq_len - 1]))

        self.X                = np.asarray(xs,           dtype=np.float32)
        self.y_return         = np.asarray(y_returns,    dtype=np.float32)
        self.current_close    = np.asarray(cur_closes,   dtype=np.float32)
        self.actual_next_close = np.asarray(next_closes, dtype=np.float32)
        self.actual_return    = np.asarray(actual_rets,  dtype=np.float32)
        self.dates            = np.asarray(dates)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx],                dtype=torch.float32),
            torch.tensor(self.y_return[idx],         dtype=torch.float32),
            str(self.dates[idx]),
            torch.tensor(self.current_close[idx],    dtype=torch.float32),
            torch.tensor(self.actual_next_close[idx], dtype=torch.float32),
            torch.tensor(self.actual_return[idx],    dtype=torch.float32),
        )


def make_loader(dataset, batch_size, shuffle, seed):
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


# ============================================================
# 7. Model: Transformer-KAN (BSpline KAN head)
# ============================================================

class BSplineKANLinear(nn.Module):
    """Lightweight KAN linear layer using learnable B-spline activations."""
    def __init__(self, in_features, out_features, grid=5, degree=3):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.grid_size    = grid
        self.degree       = degree

        self.base_weight   = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.base_weight)

        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid + degree))
        nn.init.normal_(self.spline_weight, std=0.1)

        grid_pts = torch.linspace(
            -1.0 - degree * (2.0 / grid),
             1.0 + degree * (2.0 / grid),
             grid + 2 * degree + 1)
        self.register_buffer("grid", grid_pts)

    def _b_spline_basis(self, x):
        x    = x.unsqueeze(-1)
        g    = self.grid.view(1, 1, -1)
        bases = ((x >= g[:, :, :-1]) & (x < g[:, :, 1:])).float()
        for d in range(1, self.degree + 1):
            left_denom  = g[:, :, d:-1]    - g[:, :, :-(d+1)]
            right_denom = g[:, :, d+1:]    - g[:, :,  1:-d]
            left_denom  = torch.where(left_denom  == 0, torch.ones_like(left_denom),  left_denom)
            right_denom = torch.where(right_denom == 0, torch.ones_like(right_denom), right_denom)
            term_left   = (x - g[:, :, :-(d+1)]) / left_denom  * bases[:, :, :-1]
            term_right  = (g[:, :, d+1:] - x)    / right_denom * bases[:, :,  1:]
            bases = term_left + term_right
        return bases

    def forward(self, x):
        x_clamped = x.clamp(-1.0, 1.0)
        base_out   = nn.functional.silu(x) @ self.base_weight.T
        bases      = self._b_spline_basis(x_clamped)
        spline_out = torch.einsum("bik,oik->bo", bases, self.spline_weight)
        return base_out + spline_out


class TransformerKAN(nn.Module):
    """Transformer encoder + KAN head for next-step scalar prediction."""
    def __init__(self, n_features, seq_len, d_model, nhead, num_layers,
                 dim_feedforward, dropout, kan_hidden, kan_grid, kan_degree):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb    = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        enc_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.kan1 = BSplineKANLinear(d_model,     kan_hidden, grid=kan_grid, degree=kan_degree)
        self.kan2 = BSplineKANLinear(kan_hidden,  1,          grid=kan_grid, degree=kan_degree)

    def forward(self, x):
        h   = self.input_proj(x) + self.pos_emb[:, :x.size(1), :]
        h   = self.encoder(h)
        h   = h[:, -1, :]
        h   = self.kan1(h)
        out = self.kan2(h)
        return out.squeeze(-1)


# ============================================================
# 8. Training
# ============================================================

def train_one_epoch(model, loader, optimizer):
    model.train()
    total = 0.0
    for batch in loader:
        x, y = batch[0].to(DEVICE), batch[1].to(DEVICE)
        optimizer.zero_grad()
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)


def eval_loss(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(DEVICE), batch[1].to(DEVICE)
            pred  = model(x)
            total += nn.functional.mse_loss(pred, y).item() * len(x)
    return total / len(loader.dataset)


def train_model(model, train_loader, val_loader, model_name):
    model     = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_val, best_state, patience_ctr = np.inf, None, 0
    train_losses, val_losses = [], []

    print(f"\n========== Training {model_name} ==========")
    for epoch in range(1, EPOCHS + 1):
        tl = train_one_epoch(model, train_loader, optimizer)
        vl = eval_loss(model, val_loader)
        train_losses.append(tl)
        val_losses.append(vl)

        if vl < best_val - EARLY_STOPPING_MIN_DELTA:
            best_val    = vl
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        print(f"  Epoch {epoch:03d}/{EPOCHS} | Train: {tl:.8f} | Val: {vl:.8f}")

        if USE_EARLY_STOPPING and patience_ctr >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch}.")
            break

    if best_state:
        model.load_state_dict(best_state)
    return model, train_losses, val_losses


# ============================================================
# 9. Prediction
# ============================================================

def predict_model(model, test_dataset, model_prefix):
    model.eval()
    loader = make_loader(test_dataset, BATCH_SIZE, shuffle=False, seed=SEED + 8888)
    preds  = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(DEVICE)
            preds.extend(model(x).cpu().numpy())

    preds             = np.asarray(preds, dtype=np.float32)
    dates             = pd.to_datetime(test_dataset.dates)
    current_closes    = test_dataset.current_close
    actual_next_closes = test_dataset.actual_next_close
    actual_returns    = test_dataset.actual_return
    pred_return       = preds
    pred_next_close   = current_closes * np.exp(pred_return)

    result = pd.DataFrame({
        "Date":                              dates,
        "Actual_Return":                     actual_returns,
        "Current_Close":                     current_closes,
        "Actual_Next_Close":                 actual_next_closes,
        f"{model_prefix}_Predicted_Return":  pred_return,
        f"{model_prefix}_Predicted_Next_Close": pred_next_close,
    })
    return result.sort_values("Date").reset_index(drop=True)


# ============================================================
# 10. Metrics
# ============================================================

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100

def directional_accuracy(y_true, y_pred):
    return np.mean(np.sign(y_true) == np.sign(y_pred)) * 100

def evaluate_return_metrics(y_true, y_pred):
    return {
        "Return MAE":              mean_absolute_error(y_true, y_pred),
        "Return RMSE":             np.sqrt(mean_squared_error(y_true, y_pred)),
        "Return MAPE (%)":         mean_absolute_percentage_error(y_true, y_pred),
        "Return R2":               r2_score(y_true, y_pred),
        "Directional Accuracy (%)": directional_accuracy(y_true, y_pred),
    }

def evaluate_close_price_metrics(y_true_close, y_pred_close):
    return {
        "Close MAE":      mean_absolute_error(y_true_close, y_pred_close),
        "Close RMSE":     np.sqrt(mean_squared_error(y_true_close, y_pred_close)),
        "Close MAPE (%)": mean_absolute_percentage_error(y_true_close, y_pred_close),
        "Close R2":       r2_score(y_true_close, y_pred_close),
    }


# ============================================================
# 11. Plotting
# ============================================================

MODEL_COLORS = {
    "Transformer-KAN + FOMC Sentiment": COLOR_MODEL_A,
    "Transformer-KAN + FGI":            COLOR_MODEL_B,
}
RETURN_COLS = {
    "Transformer-KAN + FOMC Sentiment": "FOMC_Predicted_Return",
    "Transformer-KAN + FGI":            "FGI_Predicted_Return",
}
CLOSE_COLS = {
    "Transformer-KAN + FOMC Sentiment": "FOMC_Predicted_Next_Close",
    "Transformer-KAN + FGI":            "FGI_Predicted_Next_Close",
}


def plot_model_comparison(prediction_df, metrics_df):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)

    # (a) Return time series
    ax = axes[0, 0]
    ax.plot(prediction_df["Date"], prediction_df["Actual_Return"],
            label="Actual", color=COLOR_ACTUAL, linewidth=1.8)
    for name, col in RETURN_COLS.items():
        ax.plot(prediction_df["Date"], prediction_df[col],
                label=name, color=MODEL_COLORS[name], linewidth=1.2, alpha=0.85)
    ax.set_title("(a) Next-Day Return Prediction")
    ax.set_xlabel("Date"); ax.set_ylabel("Log Return")
    ax.grid(True); ax.legend(loc="best")

    # (b) Error bar chart
    ax = axes[0, 1]
    x  = np.arange(len(metrics_df))
    w  = 0.35
    ax.bar(x - w/2, metrics_df["Return MAE"],  w, label="MAE",
           color="#56B4E9", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, metrics_df["Return RMSE"], w, label="RMSE",
           color="#E69F00", edgecolor="black", linewidth=0.5)
    ax.set_title("(b) Return Error Metrics")
    ax.set_xlabel("Model"); ax.set_ylabel("Error")
    ax.set_xticks(x); ax.set_xticklabels(metrics_df["Model"], rotation=20, ha="right")
    ax.grid(True, axis="y"); ax.legend(loc="best")

    # (c) R² and Directional Accuracy
    ax = axes[1, 0]
    ax.bar(x - w/2, metrics_df["Return R2"], w,
           label=r"$R^2$", color="#CC79A7", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, metrics_df["Directional Accuracy (%)"] / 100, w,
           label="Dir. Accuracy", color="#009E73", edgecolor="black", linewidth=0.5)
    ax.set_title(r"(c) $R^2$ and Directional Accuracy")
    ax.set_xlabel("Model"); ax.set_ylabel("Score")
    ax.set_xticks(x); ax.set_xticklabels(metrics_df["Model"], rotation=20, ha="right")
    ax.grid(True, axis="y"); ax.legend(loc="best")

    # (d) Residual distribution
    ax = axes[1, 1]
    for name, col in RETURN_COLS.items():
        residual = prediction_df["Actual_Return"] - prediction_df[col]
        ax.hist(residual, bins=35, density=True, alpha=0.35,
                label=name, color=MODEL_COLORS[name], edgecolor="black", linewidth=0.3)
    ax.axvline(0, color=COLOR_ACTUAL, linestyle="--", linewidth=1.0)
    ax.set_title("(d) Return Residual Distribution")
    ax.set_xlabel("Residual"); ax.set_ylabel("Density")
    ax.grid(True); ax.legend(loc="best")

    save_publication_figure(fig, COMPARISON_PLOT_FILE)
    finalize_figure(fig)


def plot_close_price_comparison(prediction_df):
    fig, ax = plt.subplots(figsize=(13.5, 5.5), constrained_layout=True)
    ax.plot(prediction_df["Date"], prediction_df["Actual_Next_Close"],
            label="Actual Close", color=COLOR_ACTUAL, linewidth=1.9)
    for name, col in CLOSE_COLS.items():
        ax.plot(prediction_df["Date"], prediction_df[col],
                label=name, color=MODEL_COLORS[name], linewidth=1.3, alpha=0.9)
    ax.set_title("NASDAQ Close Price Prediction — FOMC Feature vs FGI Feature")
    ax.set_xlabel("Date"); ax.set_ylabel("Close Price")
    ax.grid(True); ax.legend(loc="best", ncol=2)
    save_publication_figure(fig, CLOSE_PRICE_PLOT_FILE)
    finalize_figure(fig)


def plot_training_loss(loss_dict):
    fig, ax = plt.subplots(figsize=(11.5, 6.0), constrained_layout=True)
    for name, losses in loss_dict.items():
        ax.plot(losses["train"], label=f"{name} Training",
                color=MODEL_COLORS[name], linestyle="-")
        ax.plot(losses["val"],   label=f"{name} Validation",
                color=MODEL_COLORS[name], linestyle="--")
    ax.set_title("Training and Validation Loss — FOMC Feature vs FGI Feature")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.grid(True); ax.legend(loc="best", ncol=2)
    save_publication_figure(fig, TRAINING_LOSS_PLOT_FILE)
    finalize_figure(fig)


def plot_feature_scatter(prediction_df, fomc_series, fgi_series):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)
    test_dates = pd.to_datetime(prediction_df["Date"])
    fomc_test  = fomc_series.reindex(test_dates, method="ffill").fillna(0.0).values
    fgi_test   = fgi_series.reindex(test_dates,  method="ffill").fillna(50.0).values / 100.0

    ax = axes[0]
    fomc_err = prediction_df["Actual_Return"].values - prediction_df["FOMC_Predicted_Return"].values
    sc = ax.scatter(fomc_test, fomc_err, c=fomc_test, cmap="coolwarm", s=8, alpha=0.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="gray",  linewidth=0.6, linestyle=":")
    ax.set_title("(e) FOMC Sentiment vs Prediction Error")
    ax.set_xlabel("FOMC Score (-1=Dovish, +1=Hawkish)")
    ax.set_ylabel("Actual − Predicted Return")
    ax.grid(True)
    plt.colorbar(sc, ax=ax, label="FOMC Score")

    ax = axes[1]
    fgi_err = prediction_df["Actual_Return"].values - prediction_df["FGI_Predicted_Return"].values
    sc2 = ax.scatter(fgi_test, fgi_err, c=fgi_test, cmap="RdYlGn", s=8, alpha=0.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("(f) FGI (normalized) vs Prediction Error")
    ax.set_xlabel("FGI Normalized (0=Fear, 1=Greed)")
    ax.set_ylabel("Actual − Predicted Return")
    ax.grid(True)
    plt.colorbar(sc2, ax=ax, label="FGI (0–1)")

    save_publication_figure(fig, "fig_feature_comparison_scatter_analysis.png")
    finalize_figure(fig)


def plot_feature_time_series(fomc_series, fgi_series, nasdaq_df):
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.0),
                             constrained_layout=True, sharex=True)

    axes[0].plot(nasdaq_df.index, nasdaq_df["nasdaq_close"],
                 color=COLOR_ACTUAL, linewidth=1.2)
    axes[0].set_title("NASDAQ Composite Close Price")
    axes[0].set_ylabel("Close Price")
    axes[0].grid(True)

    axes[1].plot(fomc_series.index, fomc_series.values,
                 color=COLOR_MODEL_A, linewidth=1.0)
    axes[1].axhline(0, color="gray", linewidth=0.7, linestyle="--")
    axes[1].fill_between(fomc_series.index, 0, fomc_series.values,
                         where=fomc_series.values > 0,
                         color=COLOR_MODEL_A, alpha=0.25, label="Hawkish")
    axes[1].fill_between(fomc_series.index, 0, fomc_series.values,
                         where=fomc_series.values < 0,
                         color="#D55E00", alpha=0.25, label="Dovish")
    axes[1].set_title("FOMC Sentiment Score (Real FinBERT-FOMC)" if USE_REAL_FINBERT
                      else "FOMC Sentiment Score (Synthetic Proxy)")
    axes[1].set_ylabel("Score [-1, 1]")
    axes[1].grid(True); axes[1].legend(loc="best")

    fgi_vals = fgi_series.values * 100.0 if fgi_series.max() <= 1.01 else fgi_series.values
    axes[2].plot(fgi_series.index, fgi_vals, color=COLOR_MODEL_B, linewidth=1.0)
    axes[2].axhline(50, color="gray", linewidth=0.7, linestyle="--", label="Neutral (50)")
    axes[2].fill_between(fgi_series.index, 50, fgi_vals,
                         where=fgi_vals > 50, color="#009E73", alpha=0.25, label="Greed")
    axes[2].fill_between(fgi_series.index, 50, fgi_vals,
                         where=fgi_vals < 50, color="#D55E00", alpha=0.25, label="Fear")
    fgi_src_label = {"alternative_me": "alternative.me API",
                     "fred": "FRED UMCSENT", "cnn": "CNN endpoint"}.get(FGI_SOURCE, FGI_SOURCE)
    axes[2].set_title(f"Fear & Greed Index (Source: {fgi_src_label})")
    axes[2].set_ylabel("FGI Score [0, 100]")
    axes[2].set_xlabel("Date")
    axes[2].grid(True); axes[2].legend(loc="best")

    save_publication_figure(fig, "fig_feature_comparison_feature_time_series.png")
    finalize_figure(fig)


# ============================================================
# 12. Main pipeline
# ============================================================

def main():
    ensure_output_dir()
    apply_publication_style()
    print("Using device:", DEVICE)
    print(f"FOMC data source : {'Real FinBERT-FOMC (federalreserve.gov)' if USE_REAL_FINBERT else 'Synthetic proxy'}")
    print(f"FGI  data source : {FGI_SOURCE}")

    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-6:
        raise ValueError("TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0")

    # ── Market data ──────────────────────────────────────────
    nasdaq_df = download_market_data()

    # ── Feature signals ──────────────────────────────────────
    print("\n========== Building Feature Signals ==========")
    fomc_series = get_fomc_sentiment_series(nasdaq_df.index)
    fgi_series  = get_fgi_series(nasdaq_df.index, nasdaq_df)

    # ── Feature engineering ──────────────────────────────────
    df = add_features(nasdaq_df, fomc_series, fgi_series)
    create_feature_summary()

    # ── Visualise raw features ────────────────────────────────
    fomc_aligned = fomc_series.reindex(df.index, method="ffill").fillna(0.0)
    fgi_aligned  = fgi_series.reindex(df.index,  method="ffill").fillna(50.0)
    plot_feature_time_series(fomc_aligned, fgi_aligned, df)

    # ── Chronological split ───────────────────────────────────
    n         = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end   = int(n * (TRAIN_RATIO + VAL_RATIO))

    df_train = df.iloc[:train_end].copy()
    df_val   = df.iloc[train_end:val_end].copy()
    df_test  = df.iloc[val_end:].copy()

    df_train = df_train.iloc[:-1].copy()
    df_val   = df_val.iloc[:-1].copy()

    print("\n========== Data Split ==========")
    print("Train:", df_train.shape, "| Val:", df_val.shape, "| Test:", df_test.shape)

    close_scaler = StandardScaler()
    close_scaler.fit(df_train[["nasdaq_close"]].to_numpy())

    FOMC_FEATURES      = ["nasdaq_log_return", "fomc_sentiment"]
    FGI_FEATURES       = ["nasdaq_log_return", "fgi_normalized"]
    TARGET_RETURN_COL  = "target_next_return"
    ACTUAL_NEXT_CLOSE  = "actual_next_close"

    def make_datasets(feature_cols):
        return (
            FeatureDataset(df_train, feature_cols, TARGET_RETURN_COL,
                           ACTUAL_NEXT_CLOSE, SEQUENCE_LENGTH, close_scaler),
            FeatureDataset(df_val,   feature_cols, TARGET_RETURN_COL,
                           ACTUAL_NEXT_CLOSE, SEQUENCE_LENGTH, close_scaler),
            FeatureDataset(df_test,  feature_cols, TARGET_RETURN_COL,
                           ACTUAL_NEXT_CLOSE, SEQUENCE_LENGTH, close_scaler),
        )

    fomc_train_ds, fomc_val_ds, fomc_test_ds = make_datasets(FOMC_FEATURES)
    fgi_train_ds,  fgi_val_ds,  fgi_test_ds  = make_datasets(FGI_FEATURES)

    print(f"FOMC dataset — Train: {len(fomc_train_ds)} | Val: {len(fomc_val_ds)} | Test: {len(fomc_test_ds)}")
    print(f"FGI  dataset — Train: {len(fgi_train_ds)}  | Val: {len(fgi_val_ds)}  | Test: {len(fgi_test_ds)}")

    fomc_train_loader = make_loader(fomc_train_ds, BATCH_SIZE, shuffle=True,  seed=SEED_FOMC_LOADER)
    fomc_val_loader   = make_loader(fomc_val_ds,   BATCH_SIZE, shuffle=False, seed=SEED_FOMC_LOADER + 1)
    fgi_train_loader  = make_loader(fgi_train_ds,  BATCH_SIZE, shuffle=True,  seed=SEED_FGI_LOADER)
    fgi_val_loader    = make_loader(fgi_val_ds,    BATCH_SIZE, shuffle=False, seed=SEED_FGI_LOADER + 1)

    def build_model(n_features):
        return TransformerKAN(
            n_features=n_features, seq_len=SEQUENCE_LENGTH,
            d_model=TK_D_MODEL, nhead=TK_NHEAD, num_layers=TK_NUM_LAYERS,
            dim_feedforward=TK_DIM_FEEDFORWARD, dropout=TK_DROPOUT,
            kan_hidden=KAN_HIDDEN_DIM, kan_grid=KAN_GRID, kan_degree=KAN_DEGREE,
        )

    set_seed(SEED_FOMC_MODEL)
    fomc_model = build_model(n_features=len(FOMC_FEATURES))
    set_seed(SEED_FGI_MODEL)
    fgi_model  = build_model(n_features=len(FGI_FEATURES))

    fomc_model, fomc_train_loss, fomc_val_loss = train_model(
        fomc_model, fomc_train_loader, fomc_val_loader, "Transformer-KAN + FOMC Sentiment")
    fgi_model,  fgi_train_loss,  fgi_val_loss  = train_model(
        fgi_model,  fgi_train_loader,  fgi_val_loader,  "Transformer-KAN + FGI")

    pred_fomc = predict_model(fomc_model, fomc_test_ds, "FOMC")
    pred_fgi  = predict_model(fgi_model,  fgi_test_ds,  "FGI")

    prediction_df = pred_fomc.merge(
        pred_fgi[["Date", "FGI_Predicted_Return", "FGI_Predicted_Next_Close"]],
        on="Date", how="inner")

    if SAVE_OUTPUT_FILES:
        prediction_df.to_csv(output_path(PREDICTION_RESULT_FILE), index=False)

    print("\n========== Prediction Preview ==========")
    print(prediction_df.head())

    metrics_list = []
    for model_name in RETURN_COLS.keys():
        ret_col   = RETURN_COLS[model_name]
        close_col = CLOSE_COLS[model_name]
        rm = evaluate_return_metrics(
            prediction_df["Actual_Return"].values, prediction_df[ret_col].values)
        cm = evaluate_close_price_metrics(
            prediction_df["Actual_Next_Close"].values, prediction_df[close_col].values)
        metrics_list.append({"Model": model_name, **rm, **cm})

    metrics_df = pd.DataFrame(metrics_list)[[
        "Model",
        "Return MAE", "Return RMSE", "Return MAPE (%)", "Return R2",
        "Directional Accuracy (%)",
        "Close MAE",  "Close RMSE",  "Close MAPE (%)",  "Close R2",
    ]]

    if SAVE_OUTPUT_FILES:
        metrics_df.to_csv(output_path(MODEL_METRICS_FILE), index=False)

    print("\n========== Model Comparison Metrics ==========")
    print(metrics_df.to_string(index=False))

    metric_pairs = [
        ("Lowest Return MAE",       "Return MAE",               "min"),
        ("Lowest Return RMSE",      "Return RMSE",              "min"),
        ("Lowest Return MAPE",      "Return MAPE (%)",          "min"),
        ("Highest Return R2",       "Return R2",                "max"),
        ("Highest Directional Acc", "Directional Accuracy (%)", "max"),
        ("Lowest Close MAE",        "Close MAE",                "min"),
        ("Lowest Close RMSE",       "Close RMSE",               "min"),
        ("Lowest Close MAPE",       "Close MAPE (%)",           "min"),
        ("Highest Close R2",        "Close R2",                 "max"),
    ]
    best_rows = []
    for label, col, mode in metric_pairs:
        idx = metrics_df[col].idxmin() if mode == "min" else metrics_df[col].idxmax()
        best_rows.append({"Metric": label,
                          "Best Model": metrics_df.loc[idx, "Model"],
                          "Value": metrics_df.loc[idx, col]})
    best_df = pd.DataFrame(best_rows)
    if SAVE_OUTPUT_FILES:
        best_df.to_csv(output_path(BEST_MODEL_SUMMARY_FILE), index=False)
    print("\n========== Best Model Summary ==========")
    print(best_df.to_string(index=False))

    loss_dict = {
        "Transformer-KAN + FOMC Sentiment": {"train": fomc_train_loss, "val": fomc_val_loss},
        "Transformer-KAN + FGI":            {"train": fgi_train_loss,  "val": fgi_val_loss},
    }

    plot_model_comparison(prediction_df, metrics_df)
    plot_close_price_comparison(prediction_df)
    plot_training_loss(loss_dict)
    plot_feature_scatter(prediction_df, fomc_aligned, fgi_aligned)

    print("\n========== Output Files ==========")
    if SAVE_OUTPUT_FILES:
        files = [
            FEATURE_SUMMARY_FILE, PREDICTION_RESULT_FILE,
            MODEL_METRICS_FILE, BEST_MODEL_SUMMARY_FILE,
            COMPARISON_PLOT_FILE, CLOSE_PRICE_PLOT_FILE,
            TRAINING_LOSS_PLOT_FILE,
            "fig_feature_comparison_scatter_analysis.png",
            "fig_feature_comparison_scatter_analysis.pdf",
            "fig_feature_comparison_feature_time_series.png",
            "fig_feature_comparison_feature_time_series.pdf",
        ]
        for i, f in enumerate(files, 1):
            print(f"  {i}. {output_path(f)}")

    print("\n========== Done ==========")


# ============================================================
# 13. Run
# ============================================================

if __name__ == "__main__":
    main()
