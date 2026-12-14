import os
import sys
import time
import subprocess
import numpy as np
import pandas as pd
import lightgbm as lgb


SEED = 42
np.random.seed(SEED)


def load_data(train_path="data/train.csv", test_path="data/test.csv"):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    month_cols = [c for c in train.columns if c not in ["sku", "unit"]]
    sales_raw = train[month_cols].values.clip(min=0.0)
    skus = train["sku"].values
    units = train["unit"].astype("category").cat.codes.values
    month_num = np.array([int(m.split("-")[1]) for m in month_cols])
    return train, test, month_cols, sales_raw, skus, units, month_num


def build_features(cutoff_idx, month_cols, sales_raw, skus, units, month_num, is_train=True):
    rows = []
    t_range = range(11, cutoff_idx - 2) if is_train else [cutoff_idx]

    hist_market = sales_raw[:, : cutoff_idx + 1].sum(axis=0)
    market_month_avg = np.zeros(13)
    for m_id in range(1, 13):
        mask = month_num[: cutoff_idx + 1] == m_id
        market_month_avg[m_id] = hist_market[mask].mean() if mask.any() else hist_market.mean()
    market_season_idx = market_month_avg / (market_month_avg[1:].mean() + 1e-6)

    for t in t_range:
        s_t = sales_raw[:, t]
        s_t1 = sales_raw[:, t - 1]
        s_t2 = sales_raw[:, t - 2]
        s_t3 = sales_raw[:, t - 3]

        win_3 = sales_raw[:, t - 2 : t + 1]
        win_6 = sales_raw[:, t - 5 : t + 1]
        win_12 = sales_raw[:, t - 11 : t + 1]
        win_prev_yr_3 = sales_raw[:, t - 14 : t - 11] if t >= 14 else win_3

        mean_3 = win_3.mean(axis=1)
        med_3 = np.median(win_3, axis=1)
        std_3 = win_3.std(axis=1)

        mean_6 = win_6.mean(axis=1)
        med_6 = np.median(win_6, axis=1)

        mean_12 = win_12.mean(axis=1)
        med_12 = np.median(win_12, axis=1)
        std_12 = win_12.std(axis=1)
        max_12 = win_12.max(axis=1)

        yoy_ratio_3m = (win_3.sum(axis=1) + 1.0) / (win_prev_yr_3.sum(axis=1) + 1.0)
        momentum_1_12 = (s_t + 1.0) / (mean_12 + 1.0)
        momentum_3_12 = (mean_3 + 1.0) / (mean_12 + 1.0)
        nonzero_12 = (win_12 > 0).mean(axis=1)
        nonzero_3 = (win_3 > 0).mean(axis=1)

        cur_cal_m = month_num[t]
        cur_mkt_idx = market_season_idx[cur_cal_m]

        for h in range(1, 4):
            target_idx = t + h
            lag_12_target = sales_raw[:, target_idx - 12]
            lag_24_target = sales_raw[:, target_idx - 24] if target_idx >= 24 else lag_12_target

            cal_m = ((cur_cal_m - 1 + h) % 12) + 1
            tgt_mkt_idx = market_season_idx[cal_m]
            mkt_season_ratio = tgt_mkt_idx / (cur_mkt_idx + 1e-6)
            deseason_est = s_t * mkt_season_ratio

            df_block = pd.DataFrame({
                "sku": skus,
                "unit": units,
                "horizon": h,
                "cal_month": cal_m,
                "m_sin": np.sin(2 * np.pi * cal_m / 12.0),
                "m_cos": np.cos(2 * np.pi * cal_m / 12.0),
                "tgt_mkt_idx": tgt_mkt_idx,
                "mkt_season_ratio": mkt_season_ratio,
                "lag_12_target": np.log1p(lag_12_target),
                "lag_24_target": np.log1p(lag_24_target),
                "s_t": np.log1p(s_t),
                "s_t1": np.log1p(s_t1),
                "s_t2": np.log1p(s_t2),
                "s_t3": np.log1p(s_t3),
                "mean_3": np.log1p(mean_3),
                "med_3": np.log1p(med_3),
                "std_3": np.log1p(std_3),
                "mean_6": np.log1p(mean_6),
                "med_6": np.log1p(med_6),
                "mean_12": np.log1p(mean_12),
                "med_12": np.log1p(med_12),
                "std_12": np.log1p(std_12),
                "max_12": np.log1p(max_12),
                "yoy_ratio_3m": np.clip(yoy_ratio_3m, 0.1, 10.0),
                "momentum_1_12": np.clip(momentum_1_12, 0.1, 10.0),
                "momentum_3_12": np.clip(momentum_3_12, 0.1, 10.0),
                "nonzero_12": nonzero_12,
                "nonzero_3": nonzero_3,
                "seasonal_trend_est": np.log1p(lag_12_target * np.clip(yoy_ratio_3m, 0.5, 2.0)),
                "deseason_est": np.log1p(deseason_est),
                "weight": 1.0 + 0.5 * np.log1p(mean_12),
            })

            if is_train:
                df_block["target"] = np.log1p(sales_raw[:, target_idx])
            else:
                if target_idx < len(month_cols):
                    df_block["month"] = month_cols[target_idx]
                else:
                    y_base, m_base = map(int, month_cols[t].split("-"))
                    m_new = m_base + h
                    y_new = y_base + (m_new - 1) // 12
                    m_new = ((m_new - 1) % 12) + 1
                    df_block["month"] = f"{y_new:04d}-{m_new:02d}"

            rows.append(df_block)

    return pd.concat(rows, ignore_index=True)


def train_and_predict(train_df, test_df, feature_cols, dead_skus):
    seeds = [42, 100, 2026]
    preds_l1_list = []
    preds_tw_list = []

    for i, sd in enumerate(seeds):
        leaves = 31 if i < 2 else 23

        m_l1 = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=leaves,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=30,
            random_state=sd,
            n_jobs=-1,
            verbose=-1,
        )
        m_l1.fit(
            train_df[feature_cols],
            train_df["target"],
            sample_weight=train_df["weight"],
            categorical_feature=["unit"],
        )
        preds_l1_list.append(np.expm1(m_l1.predict(test_df[feature_cols])).clip(min=0.0))

        m_tw = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.3,
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=leaves,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=30,
            random_state=sd + 10,
            n_jobs=-1,
            verbose=-1,
        )
        m_tw.fit(
            train_df[feature_cols],
            train_df["target"],
            sample_weight=train_df["weight"],
            categorical_feature=["unit"],
        )
        preds_tw_list.append(np.expm1(m_tw.predict(test_df[feature_cols])).clip(min=0.0))

    preds = 0.6 * np.mean(preds_l1_list, axis=0) + 0.4 * np.mean(preds_tw_list, axis=0)
    out = test_df[["sku", "month"]].copy()
    out["prediction"] = preds
    out.loc[out["sku"].isin(dead_skus), "prediction"] = 0.0
    out["id"] = out["sku"].astype(str) + "_" + out["month"]
    return out[["id", "prediction"]]


def run_validation(train, month_cols, sales_raw, skus, units, month_num, feature_cols):
    os.makedirs("preds", exist_ok=True)
    cutoffs = ["2020-11", "2021-02", "2021-05", "2021-08"]
    for cutoff in cutoffs:
        c_idx = month_cols.index(cutoff)
        tr_df = build_features(c_idx, month_cols, sales_raw, skus, units, month_num, is_train=True)
        va_df = build_features(c_idx, month_cols, sales_raw, skus, units, month_num, is_train=False)
        dead_skus = set(train.loc[train[month_cols[c_idx - 5 : c_idx + 1]].clip(lower=0).sum(axis=1) == 0, "sku"])
        val_sub = train_and_predict(tr_df, va_df, feature_cols, dead_skus)
        val_path = f"preds/val_{cutoff}.csv"
        val_sub.to_csv(val_path, index=False)

        cmd = [sys.executable, "evaluate_sku.py", "--train", "data/train.csv", "--submission", val_path, "--cutoff", cutoff]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(f"=== Validation cutoff: {cutoff} ===")
        print(res.stdout.strip())


def main():
    t0 = time.time()
    train, test, month_cols, sales_raw, skus, units, month_num = load_data()

    full_cutoff_idx = len(month_cols) - 1
    train_full = build_features(full_cutoff_idx, month_cols, sales_raw, skus, units, month_num, is_train=True)
    test_features = build_features(full_cutoff_idx, month_cols, sales_raw, skus, units, month_num, is_train=False)

    feature_cols = [c for c in train_full.columns if c not in ["sku", "target", "weight", "month"]]

    if "--validate" in sys.argv:
        run_validation(train, month_cols, sales_raw, skus, units, month_num, feature_cols)

    dead_skus = set(train.loc[train[month_cols[-6:]].clip(lower=0).sum(axis=1) == 0, "sku"])
    pred_df = train_and_predict(train_full, test_features, feature_cols, dead_skus)

    sub = test[["id"]].merge(pred_df, on="id", how="left")
    assert len(sub) == len(test), "Ошибка количества строк"
    assert sub["prediction"].isna().sum() == 0, "Есть пропуски в прогнозе"

    sub.to_csv("submission.csv", index=False)
    print(f"submission.csv успешно сформирован за {time.time() - t0:.1f} сек.")


if __name__ == "__main__":
    main()