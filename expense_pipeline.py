"""
Smart Personal Expense Analysis and Prediction Pipeline Using Three Neural Networks
نظام ذكي متكامل لتحليل المصاريف الشخصية والتنبؤ بيها باستخدام ثلاث شبكات عصبية

Steps (all in this file):
    1. Load the RAW data           (data/raw/expense_data_1.csv, exactly as downloaded from Kaggle)
    2. Clean it                    -> data/processed/clean_expenses.csv
    3. Model 1 - Classifier (MLP)  : transaction description -> category
    4. Model 2 - Forecaster (LSTM) : spending in the next 7 days, per category
    5. Model 3 - Masked Autoencoder: flags unusually high expenses
    6. Full pipeline on new transactions + summary of results

Run:
    pip install -r requirements.txt
    python expense_pipeline.py                         # uses data/raw/expense_data_1.csv
    python expense_pipeline.py --data other_file.csv   # any file with date/category/description/amount

Outputs: data/processed/ (clean data), outputs/figures/ (plots), outputs/ (results CSVs), models/ (trained models)
"""

import argparse
import os
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to files (works without a screen)
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

# ============================================================================
# CONFIG
# ============================================================================
ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "raw" / "expense_data_1.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

SEED = 42
MIN_CLASS_COUNT = 5        # categories with fewer transactions are merged ("Other" for the classifier)
TOP_K_FORECAST = 5         # categories forecast separately; the rest are summed together
HORIZON = 7                # forecast horizon in days ("next period")
MAX_LOOKBACK = 28          # LSTM input window in days (shrunk automatically for short data)
ANOMALY_PERCENTILE = 97    # transactions above this anomaly-score percentile are flagged
CURRENCY = "INR"


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def save_fig(name):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
    print(f"  [figure] {path.relative_to(ROOT)}")


# ============================================================================
# 1-2. LOAD RAW DATA + CLEANING
# ============================================================================
CANDIDATES = {
    "date":        ["date", "datetime", "transaction date", "time", "day"],
    "category":    ["category", "categories", "expense category"],
    "description": ["note", "description", "title", "details", "narration", "remarks", "memo", "name", "item"],
    # "INR" before "Amount": in My Expenses, "Amount" is in the original currency (one row is in USD),
    # while "INR" is the same amount converted to rupees
    "amount":      ["inr", "amount", "value", "price", "cost", "debit"],
    "type":        ["income/expense", "income_expense", "transaction type", "type", "kind"],
}
INCOME_WORDS = r"salary|income|refund|cashback|interest|allowance|bonus|petty cash"


def _norm(s):
    return re.sub(r"[^a-z0-9/]", "", str(s).lower())


def find_col(df, role):
    normed = {_norm(c): c for c in df.columns}
    for cand in CANDIDATES[role]:                       # exact name first
        if _norm(cand) in normed:
            return normed[_norm(cand)]
    for cand in CANDIDATES[role]:                       # then partial name
        for k, c in normed.items():
            if _norm(cand) in k:
                return c
    return None


def parse_dates(s):
    """Try month-first and day-first; keep the parse with more valid dates and a more chronological order."""
    best, best_score = None, None
    for dayfirst in (False, True):
        d = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
        diffs = d.dropna().diff().dropna()
        mono = max((diffs >= pd.Timedelta(0)).mean(), (diffs <= pd.Timedelta(0)).mean()) if len(diffs) else 0
        score = (d.notna().sum(), mono)
        if best_score is None or score > best_score:
            best, best_score = d, score
    return best


def load_raw(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def clean_data(raw):
    """Turn the raw export into one clean table: date, category, description, amount (expenses only)."""
    report = [("Raw rows", len(raw))]
    print("Raw columns:", list(raw.columns))
    print("Missing values per column (raw):")
    print(raw.isna().sum().to_string())

    cols = {r: find_col(raw, r) for r in CANDIDATES}
    if cols["type"] in (cols["category"], cols["description"]):
        cols["type"] = None
    print("\nColumns used:", cols)
    if not (cols["date"] and cols["category"] and cols["amount"]):
        raise ValueError(f"Could not find date/category/amount columns in {list(raw.columns)}")

    # 1) keep only the useful columns, with standard names
    df = pd.DataFrame({
        "date": parse_dates(raw[cols["date"]]),
        "category": raw[cols["category"]],
        "description": raw[cols["description"]] if cols["description"] else "",
        "amount": pd.to_numeric(raw[cols["amount"]].astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
                                errors="coerce"),
    })
    if cols["type"]:
        df["type"] = raw[cols["type"]].astype(str).str.strip().str.lower()
    dropped = [c for c in raw.columns if c not in cols.values()]
    print("Dropped columns (duplicates / not needed):", dropped)

    # 2) rows with no date or no amount are unusable
    n = len(df)
    df = df.dropna(subset=["date", "amount"])
    report.append(("Removed: missing/invalid date or amount", n - len(df)))

    # 3) text cleanup: trim spaces, unify capitalisation, empty description -> ""
    df["category"] = df["category"].astype(str).str.strip().str.title()
    df["description"] = (df["description"].fillna("").astype(str).str.strip()
                         .str.replace(r"\s+", " ", regex=True))
    report.append(("Rows with empty description (kept, excluded from classifier only)",
                   int((df["description"] == "").sum())))

    # 4) exact duplicate transactions
    n = len(df)
    df = df.drop_duplicates()
    report.append(("Removed: exact duplicates", n - len(df)))

    # 5) keep expenses only (the project is about spending)
    n = len(df)
    if "type" in df and df["type"].str.contains("exp").any():
        df = df[df["type"].str.contains("exp")]
    elif (df["amount"] < 0).mean() > 0.3:              # signed amounts: negative = spending
        df = df[df["amount"] < 0]
    df = df[~df["category"].str.lower().str.contains(INCOME_WORDS)]
    report.append(("Removed: income rows (salary, allowance, money received ...)", n - len(df)))

    # 6) amounts must be positive
    n = len(df)
    df["amount"] = df["amount"].abs()
    df = df[df["amount"] > 0]
    report.append(("Removed: zero amounts", n - len(df)))

    df = df.drop(columns=[c for c in ["type"] if c in df]).sort_values("date").reset_index(drop=True)
    report.append(("Clean expense rows", len(df)))

    print("\nCleaning report:")
    print(pd.DataFrame(report, columns=["step", "rows"]).to_string(index=False))
    print(f"\nPeriod: {df.date.min().date()} -> {df.date.max().date()} "
          f"({(df.date.max() - df.date.min()).days + 1} days), {df.category.nunique()} categories")
    return df


def explore(df):
    print("\nSpending by category:")
    print(df.groupby("category")["amount"].agg(["count", "sum", "mean", "median", "max"])
            .sort_values("sum", ascending=False).round(1).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    df.groupby("category")["amount"].sum().sort_values().plot.barh(ax=ax[0], color="#4C72B0")
    ax[0].set_title(f"Total spending by category ({CURRENCY})")
    df.set_index("date")["amount"].resample("W").sum().plot(ax=ax[1], marker="o", color="#DD8452")
    ax[1].set_title(f"Weekly spending ({CURRENCY})")
    save_fig("01_eda.png")


# ============================================================================
# 3. MODEL 1 - CLASSIFIER: description -> category  (TF-IDF char n-grams + MLP)
# ============================================================================
def build_classifier(n_features, n_classes):
    m = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ], name="expense_classifier")
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


def train_classifier(df):
    clf_df = df[df["description"].str.len() > 0].copy()
    counts = clf_df["category"].value_counts()
    clf_df["label"] = clf_df["category"].where(clf_df["category"].map(counts) >= MIN_CLASS_COUNT, "Other")
    print("Classes:\n" + clf_df["label"].value_counts().to_string())

    le = LabelEncoder()
    y = le.fit_transform(clf_df["label"])
    strat = y if np.bincount(y).min() >= 2 else None
    txt_tr, txt_te, y_tr, y_te = train_test_split(clf_df["description"].str.lower(), y, test_size=0.2,
                                                  stratify=strat, random_state=SEED)
    # character n-grams handle short words and typos ("Kfc", "Rapido", "Panipoori")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, max_features=5000)
    X_tr = vec.fit_transform(txt_tr).toarray().astype("float32")
    X_te = vec.transform(txt_te).toarray().astype("float32")
    print(f"train {X_tr.shape}, test {X_te.shape}")

    model = build_classifier(X_tr.shape[1], len(le.classes_))
    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    hist = model.fit(X_tr, y_tr, validation_split=0.15, epochs=200, batch_size=32, verbose=0,
                     class_weight=dict(zip(np.unique(y_tr), cw)),
                     callbacks=[keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)])
    print("epochs trained:", len(hist.history["loss"]))

    # evaluation vs. classic machine-learning baselines
    pred = model.predict(X_te, verbose=0).argmax(1)
    majority = np.full_like(y_te, np.bincount(y_tr).argmax())
    pred_lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_tr, y_tr).predict(X_te)
    results = pd.DataFrame({
        "Accuracy": [accuracy_score(y_te, p) for p in (majority, pred_lr, pred)],
        "Macro-F1": [f1_score(y_te, p, average="macro") for p in (majority, pred_lr, pred)],
    }, index=["Baseline (majority class)", "Logistic Regression", "Neural Net (MLP)"]).round(3)
    print("\n" + results.to_string())
    present = np.unique(np.concatenate([y_te, pred]))
    print("\n" + classification_report(y_te, pred, labels=present, target_names=le.classes_[present],
                                       zero_division=0))

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="validation")
    ax[0].set_title("Classifier loss"); ax[0].legend()
    cm = confusion_matrix(y_te, pred, labels=present)
    ax[1].imshow(cm, cmap="Blues")
    names = le.classes_[present]
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=60, ha="right")
    ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[1].set_title("Confusion matrix (test)"); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true")
    save_fig("02_classifier.png")

    def predict_category(descriptions):
        X = vec.transform(pd.Series(descriptions).str.lower()).toarray().astype("float32")
        p = model.predict(X, verbose=0)
        return pd.DataFrame({"description": list(descriptions),
                             "predicted_category": le.classes_[p.argmax(1)],
                             "confidence": p.max(1).round(3)})

    print(predict_category(["lunch with friends", "rapido to office", "kfc dinner", "bus ticket"]).to_string())
    return {"model": model, "vectorizer": vec, "label_encoder": le, "results": results,
            "predict": predict_category}


# ============================================================================
# 4. MODEL 2 - FORECASTER (LSTM): spending in the next HORIZON days, per category
# ============================================================================
def build_lstm(lookback, n_feat, n_out):
    m = keras.Sequential([
        layers.Input(shape=(lookback, n_feat)),
        layers.LSTM(32, dropout=0.1, kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(n_out),
    ], name="spending_lstm")
    m.compile(optimizer=keras.optimizers.Adam(2e-3), loss="huber")
    return m


def train_forecaster(df):
    # daily spending per category (top-K categories + the rest summed), days without spending = 0
    top_cats = df.groupby("category")["amount"].sum().nlargest(TOP_K_FORECAST).index.tolist()
    rest = "Rest (other categories)"
    fc_cat = df["category"].where(df["category"].isin(top_cats), rest)
    series_names = top_cats + ([rest] if (fc_cat == rest).any() else [])
    daily = (df.assign(day=df["date"].dt.floor("D"), fc_cat=fc_cat)
               .pivot_table(index="day", columns="fc_cat", values="amount", aggfunc="sum")
               .reindex(pd.date_range(df["date"].min().floor("D"), df["date"].max().floor("D"), freq="D"))
               .reindex(columns=series_names).fillna(0.0))
    T, C = daily.shape
    lookback = int(min(MAX_LOOKBACK, max(7, (T - HORIZON) // 4)))
    print(f"{T} days x {C} series | lookback={lookback} days, horizon={HORIZON} days")

    # inputs: log1p(daily amounts) + day of week (sin/cos); target: log1p(sum of the NEXT HORIZON days)
    log_daily = np.log1p(daily.values)
    dow = daily.index.dayofweek.values
    calendar = np.stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], axis=1)
    future_sum = daily[::-1].rolling(HORIZON).sum()[::-1].shift(-1).values

    idx = np.arange(lookback - 1, T - HORIZON)          # last day of each input window
    n_test = max(1, int(round(len(idx) * 0.2)))
    idx_tr, idx_te = idx[:-n_test], idx[-n_test:]        # chronological split (no shuffling of time)
    print(f"windows: {len(idx)} (train {len(idx_tr)}, test {len(idx_te)})")

    x_scaler = StandardScaler().fit(log_daily[:idx_tr[-1] + 1])   # fitted on the training period only
    y_scaler = StandardScaler().fit(np.log1p(future_sum[idx_tr]))
    feat = np.concatenate([x_scaler.transform(log_daily), calendar], axis=1).astype("float32")

    def windows(ids):
        X = np.stack([feat[i - lookback + 1:i + 1] for i in ids])
        Y = y_scaler.transform(np.log1p(future_sum[ids])).astype("float32")
        return X, Y

    X_tr, Y_tr = windows(idx_tr)
    X_te, _ = windows(idx_te)
    model = build_lstm(lookback, feat.shape[1], C)
    val_n = max(1, int(len(X_tr) * 0.15))
    hist = model.fit(X_tr[:-val_n], Y_tr[:-val_n], validation_data=(X_tr[-val_n:], Y_tr[-val_n:]),
                     epochs=300, batch_size=16, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
    print("epochs trained:", len(hist.history["loss"]))

    def inv(y_scaled):
        return np.clip(np.expm1(y_scaler.inverse_transform(y_scaled)), 0, None)

    true_te = future_sum[idx_te]
    pred_lstm = inv(model.predict(X_te, verbose=0))
    pred_naive = np.stack([daily.values[i - HORIZON + 1:i + 1].sum(0) for i in idx_te])  # = last period
    pred_mean = np.tile(future_sum[idx_tr].mean(0), (len(idx_te), 1))                      # historical mean
    results = pd.DataFrame({
        "MAE total": [mean_absolute_error(true_te.sum(1), p.sum(1)) for p in (pred_naive, pred_mean, pred_lstm)],
        "MAE per category": [mean_absolute_error(true_te, p) for p in (pred_naive, pred_mean, pred_lstm)],
    }, index=["Naive (same as last period)", "Historical mean", "LSTM"]).round(1)
    print(f"\nError in {CURRENCY} for the next {HORIZON} days (test period):\n" + results.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="validation")
    ax[0].set_title("LSTM loss"); ax[0].legend()
    dates_te = daily.index[idx_te]
    ax[1].plot(dates_te, true_te.sum(1), "o-", label="actual")
    ax[1].plot(dates_te, pred_lstm.sum(1), "s--", label="LSTM")
    ax[1].plot(dates_te, pred_mean.sum(1), ":", label="historical mean")
    ax[1].set_title(f"Total spending in the next {HORIZON} days (test period)"); ax[1].legend()
    save_fig("03_lstm.png")

    # forecast for the period right after the data ends
    p = inv(model.predict(feat[-lookback:][None], verbose=0))[0]
    start = daily.index[-1] + pd.Timedelta(days=1)
    forecast = pd.DataFrame({"category": series_names,
                             f"forecast_next_{HORIZON}d": p.round(0),
                             f"historical_avg_{HORIZON}d": future_sum[idx].mean(0).round(0)})
    period = f"{start.date()} -> {(start + pd.Timedelta(days=HORIZON - 1)).date()}"
    print(f"\nForecast for {period} ({CURRENCY}):\n" + forecast.to_string(index=False))
    forecast.set_index("category").plot.bar(figsize=(10, 4), rot=30,
                                            title=f"Next {HORIZON} days: forecast vs. historical average")
    save_fig("04_forecast.png")
    return {"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler, "series": series_names,
            "lookback": lookback, "results": results, "forecast": forecast, "period": period}


# ============================================================================
# 5. MODEL 3 - MASKED (DENOISING) AUTOENCODER: unusually high expenses
# ----------------------------------------------------------------------------
# A plain autoencoder sees the amount in its input and learns to copy it to the output, so a huge
# amount is reconstructed perfectly and never flagged (we tried it: 0-18% detection). Here the
# amount columns are hidden (masked) in half of the training examples, so the network learns to
# predict the NORMAL amount from the context (category, number of transactions that day). At
# scoring time the amount is hidden and the real amount is compared with the expected one.
# Only spending ABOVE the expected amount is flagged (overspending is what matters).
# ============================================================================
MASK_COLS = ["log_amount", "amount_vs_category", "day_total_log"]   # every feature that reveals the amount


class AnomalyDetector:
    def __init__(self, df):
        counts = df["category"].value_counts()
        # rare categories share one group, otherwise a category seen once looks "abnormal" by itself
        self.cats = sorted(counts[counts >= MIN_CLASS_COUNT].index.tolist() + ["Rare"])
        self.stats = None

    def group(self, categories):
        return categories.where(categories.isin(self.cats), "Rare")

    def features(self, data):
        d = data.sort_values("date").copy()
        d["category"] = self.group(d["category"])
        d["log_amt"] = np.log1p(d["amount"])
        if self.stats is None:                          # learned once, on the training data
            g = d.groupby("category")["log_amt"]
            self.stats = {"mean": g.mean(), "std": g.std().fillna(0).clip(lower=0.25),
                          "global_mean": d["log_amt"].mean()}
        mu = d["category"].map(self.stats["mean"]).fillna(self.stats["global_mean"])
        sd = d["category"].map(self.stats["std"]).fillna(1.0)
        day = d["date"].dt.floor("D")
        F = pd.DataFrame(index=d.index)
        F["log_amount"] = d["log_amt"]
        F["amount_vs_category"] = (d["log_amt"] - mu) / sd          # how far from usual for its category
        F["day_total_log"] = np.log1p(d.groupby(day)["amount"].transform("sum"))
        F["day_txn_count"] = d.groupby(day)["amount"].transform("count")
        for c in self.cats:
            F[f"cat_{c}"] = (d["category"] == c).astype(float)
        return F.loc[data.index]

    def transform(self, F):
        X = F.copy()
        X[self.num_cols] = self.scaler.transform(F[self.num_cols])  # one-hot columns stay 0/1
        return X.values.astype("float32")

    def mask(self, X):
        Xm = X.copy()
        Xm[:, self.mask_idx] = 0.0                      # 0 = average value after standard scaling
        return Xm

    def build(self, n):
        inp = layers.Input(shape=(n,))
        x = layers.GaussianNoise(0.05)(inp)
        x = layers.Dense(16, activation="relu")(x)
        z = layers.Dense(4, activation="relu", name="bottleneck")(x)
        x = layers.Dense(16, activation="relu")(z)
        out = layers.Dense(n)(x)
        m = keras.Model(inp, out, name="expense_autoencoder")
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return m

    def fit(self, df):
        F = self.features(df)
        self.names = F.columns.tolist()
        self.num_cols = [c for c in self.names if not c.startswith("cat_")]
        self.mask_idx = [self.names.index(c) for c in MASK_COLS]
        self.amt_i = self.names.index("amount_vs_category")
        self.scaler = StandardScaler().fit(F[self.num_cols])
        X = self.transform(F)
        # training set = full rows + the same rows with the amount hidden; target is always the full row
        X_in, X_out = np.concatenate([X, self.mask(X)]), np.concatenate([X, X])
        perm = np.random.default_rng(SEED).permutation(len(X_in))
        self.model = self.build(X.shape[1])
        hist = self.model.fit(X_in[perm], X_out[perm], validation_split=0.15, epochs=400, batch_size=16,
                              verbose=0, callbacks=[keras.callbacks.EarlyStopping(patience=30,
                                                                                  restore_best_weights=True)])
        print("epochs trained:", len(hist.history["loss"]))
        self.score_df(df, set_threshold=True)
        return self

    def scores(self, X):
        R = self.model.predict(self.mask(X), verbose=0)
        per_feat = np.zeros_like(X)
        per_feat[:, self.mask_idx] = (X[:, self.mask_idx] - R[:, self.mask_idx]) ** 2
        higher = X[:, self.amt_i] > R[:, self.amt_i]  # one-sided: only spending above the expected amount
        per_feat[~higher] = 0
        return per_feat[:, self.mask_idx].mean(1), per_feat

    def score_df(self, data, set_threshold=False):
        s, per_feat = self.scores(self.transform(self.features(data)))
        if set_threshold:
            self.threshold = np.percentile(s, ANOMALY_PERCENTILE)
        reason = np.array([self.names[i] for i in per_feat.argmax(1)])
        return pd.DataFrame({"anomaly_score": s.round(3), "is_anomaly": s > self.threshold,
                             "reason": np.where(s > self.threshold, reason, "")}, index=data.index)


def train_anomaly_detector(df):
    det = AnomalyDetector(df).fit(df)
    flags = det.score_df(df)
    print(f"threshold (p{ANOMALY_PERCENTILE}) = {det.threshold:.3f} -> "
          f"{int(flags.is_anomaly.sum())} of {len(df)} real transactions flagged")
    flagged = df.join(flags)[flags.is_anomaly].sort_values("anomaly_score", ascending=False)
    print(flagged[["date", "category", "description", "amount", "anomaly_score", "reason"]].to_string())

    # evaluation with synthetic anomalies (no real labels exist):
    # give random real transactions an amount 2-5x larger than the biggest ever seen in their category
    rng = np.random.default_rng(SEED)
    n_inj = max(5, len(df) // 20)
    inj_idx = rng.choice(df.index, n_inj, replace=False)
    cat_max = df.groupby(det.group(df["category"]))["amount"].max()
    df_inj = df.copy()
    df_inj.loc[inj_idx, "amount"] = (det.group(df.loc[inj_idx, "category"]).map(cat_max).values
                                     * rng.uniform(2, 5, n_inj))
    s_inj = det.score_df(df_inj)["anomaly_score"]
    detection = (s_inj[inj_idx] > det.threshold).mean()
    false_alarm = (s_inj[~df_inj.index.isin(inj_idx)] > det.threshold).mean()
    print(f"\nInjected anomalies detected: {detection:.0%} | normal transactions flagged: {false_alarm:.1%}")

    sweep = {}
    for mult in (3, 5, 10, 20):                         # how detection depends on how extreme it is
        d2 = df.copy(); d2.loc[inj_idx, "amount"] *= mult
        sweep[f"x{mult}"] = f"{(det.score_df(d2)['anomaly_score'][inj_idx] > det.threshold).mean():.0%}"
    print("Detection when the original amount is multiplied by:", sweep)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    ax[0].hist(flags.anomaly_score + 1e-3, bins=40, color="#4C72B0", alpha=0.8, label="real data")
    ax[0].hist(s_inj[inj_idx] + 1e-3, bins=20, color="#C44E52", alpha=0.7, label="injected anomalies")
    ax[0].axvline(det.threshold, color="k", ls="--", label=f"threshold (p{ANOMALY_PERCENTILE})")
    ax[0].set_xscale("log"); ax[0].set_title("Anomaly score"); ax[0].legend()
    ax[1].scatter(df.date, df.amount, s=12, c="#999999", label="normal")
    ax[1].scatter(flagged.date, flagged.amount, s=50, c="#C44E52", label="flagged")
    ax[1].set_yscale("log"); ax[1].set_title(f"Transactions ({CURRENCY})"); ax[1].legend()
    save_fig("05_anomalies.png")

    df.join(flags).to_csv(OUT_DIR / "expenses_with_anomaly_flags.csv", index=False)
    return {"detector": det, "detection": detection, "false_alarm": false_alarm, "sweep": sweep,
            "n_flagged": int(flags.is_anomaly.sum())}


# ============================================================================
# 6. FULL PIPELINE on new transactions
# ============================================================================
def analyze_transactions(new, history, clf, anom):
    """new: DataFrame with date, description, amount (category optional)."""
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"])
    if "category" not in new:
        new["category"] = np.nan
    missing = new["category"].isna()
    if missing.any():                                    # Model 1 fills missing categories
        pc = clf["predict"](new.loc[missing, "description"].tolist())
        new.loc[missing, "category"] = pc["predicted_category"].values
        new.loc[missing, "category_confidence"] = pc["confidence"].values
    # Model 3 checks each one in the context of the full history (same-day totals etc.)
    combined = pd.concat([history[["date", "category", "description", "amount"]],
                          new[["date", "category", "description", "amount"]]], ignore_index=True)
    res = anom["detector"].score_df(combined).iloc[-len(new):]
    new["anomaly_score"] = res["anomaly_score"].values
    new["alert"] = np.where(res["is_anomaly"].values, "UNUSUAL", "ok")
    new["reason"] = res["reason"].values
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(RAW_DATA), help="raw expenses file (CSV or Excel)")
    args = parser.parse_args()

    for d in (PROCESSED_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    print("TensorFlow", tf.__version__)

    section("1-2. LOAD RAW DATA + CLEANING")
    raw = load_raw(args.data)
    print(f"Loaded {Path(args.data).name}: {raw.shape[0]} rows x {raw.shape[1]} columns")
    df = clean_data(raw)
    df.to_csv(PROCESSED_DIR / "clean_expenses.csv", index=False)
    print(f"Saved clean data -> {(PROCESSED_DIR / 'clean_expenses.csv').relative_to(ROOT)}")
    explore(df)

    section("3. MODEL 1 - CLASSIFIER (description -> category)")
    clf = train_classifier(df)

    section("4. MODEL 2 - LSTM FORECASTER (next period, per category)")
    fc = train_forecaster(df)

    section("5. MODEL 3 - MASKED AUTOENCODER (unusual expenses)")
    anom = train_anomaly_detector(df)

    section("6. FULL PIPELINE ON NEW TRANSACTIONS")
    last = df["date"].max()
    new = pd.DataFrame({
        "date": [last + pd.Timedelta(days=d) for d in (1, 1, 2, 3)],
        "description": ["lunch", "rapido", "dinner at restaurant", "new phone"],
        "amount": [150, 60, 25000, 60000],
    })
    print(analyze_transactions(new, df, clf, anom).to_string())
    print(f"\nSpending forecast for {fc['period']}:\n" + fc["forecast"].to_string(index=False))

    section("SAVE MODELS + SUMMARY")
    clf["model"].save(MODEL_DIR / "expense_classifier.keras")
    fc["model"].save(MODEL_DIR / "spending_lstm.keras")
    anom["detector"].model.save(MODEL_DIR / "expense_autoencoder.keras")
    with open(MODEL_DIR / "preprocessing.pkl", "wb") as f:
        det = anom["detector"]
        pickle.dump({"vectorizer": clf["vectorizer"], "label_encoder": clf["label_encoder"],
                     "lstm_x_scaler": fc["x_scaler"], "lstm_y_scaler": fc["y_scaler"],
                     "lstm_series": fc["series"], "lstm_lookback": fc["lookback"], "horizon": HORIZON,
                     "ae_scaler": det.scaler, "ae_stats": det.stats, "ae_categories": det.cats,
                     "ae_threshold": det.threshold}, f)

    c, r = clf["results"], fc["results"]
    summary = pd.DataFrame([
        ["Classifier (MLP)", "Accuracy / Macro-F1",
         f"{c.loc['Neural Net (MLP)', 'Accuracy']} / {c.loc['Neural Net (MLP)', 'Macro-F1']}",
         f"LogReg {c.loc['Logistic Regression', 'Accuracy']} / {c.loc['Logistic Regression', 'Macro-F1']}; "
         f"majority {c.loc['Baseline (majority class)', 'Accuracy']}"],
        ["Forecaster (LSTM)", f"MAE total next {HORIZON}d ({CURRENCY})", f"{r.loc['LSTM', 'MAE total']}",
         f"Naive {r.loc['Naive (same as last period)', 'MAE total']}; "
         f"Historical mean {r.loc['Historical mean', 'MAE total']}"],
        ["Masked Autoencoder", "Injected anomalies detected / false alarms",
         f"{anom['detection']:.0%} / {anom['false_alarm']:.1%}",
         f"{anom['n_flagged']} real transactions flagged"],
    ], columns=["Model", "Metric", "Result", "Baselines / notes"])
    summary.to_csv(OUT_DIR / "results_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nDone. Models -> {MODEL_DIR.name}/, figures -> outputs/figures/, results -> outputs/")


if __name__ == "__main__":
    main()
