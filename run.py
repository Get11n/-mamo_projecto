import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import HORIZON, SEASON, forecast_all

ROOT = Path(__file__).resolve().parent
VALIDATION_CUTOFFS = ("2020-08", "2020-10", "2020-11", "2020-12", "2021-02", "2021-05", "2021-08")
SUBMISSIONS = {"improved": "submission.csv"}


def read_history(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    month_columns = sorted(column for column in frame if re.fullmatch(r"\d{4}-\d{2}", column))
    months = pd.PeriodIndex(month_columns, freq="M")
    if len(months) < SEASON + 4 or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("В train.csv нужна непрерывная месячная история минимум за 16 месяцев.")
    if frame["sku"].isna().any() or frame["sku"].duplicated().any() or frame["unit"].isna().any():
        raise ValueError("В train.csv найдены пропуски в sku/unit или повторяющиеся sku.")

    frame = frame.set_index("sku").sort_index()
    values = frame[month_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("В истории продаж есть пропуски или бесконечные значения.")
    return frame, months, values


def prepare_test(path, history, target_months):
    test = pd.read_csv(path, encoding="utf-8-sig", dtype={"month": str})
    if not {"id", "sku", "unit", "month"}.issubset(test.columns):
        raise ValueError("В test.csv нужны столбцы id, sku, unit и month.")
    sku_positions = history.index.get_indexer(test["sku"])
    month_positions = target_months.astype(str).get_indexer(test["month"])
    expected_ids = test["sku"].astype(str) + "_" + test["month"]
    if (
        len(test) != len(history) * len(target_months)
        or np.any(sku_positions < 0)
        or np.any(month_positions < 0)
        or not test["id"].equals(expected_ids)
        or test["id"].duplicated().any()
        or not test["unit"].equals(test["sku"].map(history["unit"]))
    ):
        raise ValueError("Проверьте test.csv: ожидается одна строка на каждый товар и будущий месяц.")
    return test, sku_positions, month_positions


def summarize(known_sales, actual, prediction):
    errors = np.abs(actual - prediction)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("WAPE не определён, потому что все фактические продажи равны нулю.")
    wape = errors.sum() / denominator

    seasonal_scale = np.abs(known_sales[:, SEASON:] - known_sales[:, :-SEASON]).mean(axis=1)
    eligible = seasonal_scale > 0
    mase = errors[eligible].mean(axis=1) / seasonal_scale[eligible]
    if len(mase) == 0:
        return wape, np.nan, np.nan, 0
    return wape, np.median(mase), (mase < 1).mean(), len(mase)


def validate(history, months, sales, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    units = history["unit"].astype("category")

    for cutoff in VALIDATION_CUTOFFS:
        end = months.get_loc(cutoff) + 1
        future = months[end:end + HORIZON]
        known_sales = sales[:, :end]
        actual = sales[:, end:end + HORIZON]
        predictions = forecast_all(known_sales, months[:end], units, future)

        for model, prediction in predictions.items():
            wape, median_mase, share, count = summarize(known_sales, actual, prediction)
            records.append({
                "cutoff": cutoff,
                "model": model,
                "wape": wape,
                "median_mase": median_mase,
                "share_mase_below_1": share,
                "sku_in_mase": count,
            })

        ids = pd.MultiIndex.from_product([history.index.astype(str), future.astype(str)])
        validation = pd.DataFrame({
            "id": ids.get_level_values(0) + "_" + ids.get_level_values(1),
            "prediction": predictions["improved"].ravel(),
        })
        validation.to_csv(output_dir / f"validation_{cutoff}.csv", index=False)

    metrics = pd.DataFrame(records)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    print(metrics.pivot(index="model", columns="cutoff", values="wape").round(4).to_string())
    print(f"Полные метрики сохранены в {output_dir / 'metrics.csv'}")


def make_submissions(data_dir, output_dir, history, months, sales):
    future = pd.period_range(months[-1] + 1, periods=HORIZON, freq="M")
    test, sku_positions, month_positions = prepare_test(data_dir / "test.csv", history, future)
    units = history["unit"].astype("category")
    predictions = forecast_all(sales, months, units, future)
    output_dir.mkdir(parents=True, exist_ok=True)
    for model, filename in SUBMISSIONS.items():
        values = predictions[model][sku_positions, month_positions]
        if not np.isfinite(values).all():
            raise ValueError(f"Модель {model} вернула некорректные числа.")
        path = output_dir / filename
        pd.DataFrame({"id": test["id"], "prediction": values}).to_csv(path, index=False)
        print(f"{path} — {len(test)} строк прогноза")


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description="Прогноз продаж на три месяца.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate", action="store_true", help="Проверить модели на семи окнах истории.")
    args = parser.parse_args()
    history, months, sales = read_history(args.data_dir / "train.csv")

    if args.validate:
        validate(history, months, sales, args.output_dir or ROOT / "results")
    else:
        make_submissions(args.data_dir, args.output_dir or ROOT, history, months, sales)


if __name__ == "__main__":
    main()
