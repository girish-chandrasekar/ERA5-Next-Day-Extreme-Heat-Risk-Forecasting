"""Create core exploratory visualizations from the engineered daily feature table."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_CANDIDATES = [
#    Path("data/processed/engineer_daily_features.csv"),
    Path("data/processed/daily_city_features.csv"),
]
OUTPUT_DIR = Path("Visualizations")
TRAIN_END_DATE = "2022-12-31"

FIG_1_PREFIX = "daily_max_temperature_over_time"
FIG_2_PATH = OUTPUT_DIR / "t2m_max_distribution_with_p95_threshold.png"
FIG_3_PATH = OUTPUT_DIR / "key_interactions_extreme_heat.png"


def _validate_required_columns(df: pd.DataFrame) -> set[str]:
    required_cols = {"date", "city", "t2m_max", "next_day_t2m_max"}
    return required_cols - set(df.columns)


def load_data() -> pd.DataFrame:
    last_error = ""
    for path in INPUT_CANDIDATES:
        if not path.exists():
            continue

        df = pd.read_csv(path)
        missing = _validate_required_columns(df)
        if missing:
            last_error = f"{path}: missing columns {sorted(missing)}"
            continue

        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values(["city", "date"]).reset_index(drop=True)

    available = [str(p) for p in INPUT_CANDIDATES if p.exists()]
    if not available:
        raise FileNotFoundError(
            "No engineered feature CSV found. Run scripts/engineer_daily_features.py first."
        )
    raise ValueError(
        "Found CSV file(s), but none have required columns "
        "['date', 'city', 't2m_max', 'extreme_heat_next_day'].\n"
        f"Last error: {last_error}"
    )


def get_city_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    if "threshold_t2m_max_p95_train" in df.columns:
        thresholds = (
            df[["city", "threshold_t2m_max_p95_train"]]
            .dropna()
            .drop_duplicates(subset=["city"])
            .rename(columns={"threshold_t2m_max_p95_train": "threshold"})
        )
        if not thresholds.empty:
            return thresholds

    train_mask = df["date"] <= pd.Timestamp(TRAIN_END_DATE)
    thresholds = (
        df.loc[train_mask]
        .groupby("city", as_index=False)["t2m_max"]
        .quantile(0.95)
        .rename(columns={"t2m_max": "threshold"})
    )
    return thresholds


def ensure_extreme_label(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    if "extreme_heat_next_day" in df.columns:
        return df

    out = df.copy()
    threshold_map = dict(zip(thresholds["city"], thresholds["threshold"]))
    out["threshold_plot"] = out["city"].map(threshold_map)
    condition = out["next_day_t2m_max"] >= out["threshold_plot"]
    out["extreme_heat_next_day"] = pd.Series(condition, index=out.index).astype("Int64")
    out.loc[out["next_day_t2m_max"].isna(), "extreme_heat_next_day"] = pd.NA
    return out


def plot_daily_max_over_time(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_paths: list[Path] = []
    cities = sorted(df["city"].dropna().unique())

    for city in cities:
        city_df = df.loc[df["city"] == city].copy()
        if city_df.empty:
            continue

        out_path = out_dir / f"{FIG_1_PREFIX}_{city}.png"
        plt.figure(figsize=(14, 6))
        sns.lineplot(data=city_df, x="date", y="t2m_max", linewidth=1.0, color="#4C72B0")
        plt.title(f"{city}: Daily Maximum Temperature (t2m_max) Over Time")
        plt.xlabel("Date")
        plt.ylabel("Temperature (deg C)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        out_paths.append(out_path)

    return out_paths


def plot_distribution_with_threshold(df: pd.DataFrame, thresholds: pd.DataFrame, out_path: Path) -> None:
    cities = sorted(df["city"].dropna().unique())
    n_cities = len(cities)
    fig, axes = plt.subplots(n_cities, 1, figsize=(12, 4.5 * n_cities), sharex=False)
    if n_cities == 1:
        axes = [axes]

    for ax, city in zip(axes, cities):
        city_df = df.loc[df["city"] == city]
        sns.histplot(city_df["t2m_max"], bins=35, stat="density", alpha=0.35, ax=ax, color="#4C72B0")
        sns.kdeplot(city_df["t2m_max"], ax=ax, color="#1A1A1A", linewidth=1.5)

        threshold_row = thresholds.loc[thresholds["city"] == city]
        if not threshold_row.empty:
            threshold = float(threshold_row.iloc[0]["threshold"])
            ax.axvline(threshold, color="#C0392B", linestyle="--", linewidth=2)
            ax.text(
                threshold,
                ax.get_ylim()[1] * 0.9,
                f"95th pct (train): {threshold:.2f}",
                color="#C0392B",
                ha="left",
                va="top",
            )

        ax.set_title(f"{city}: t2m_max Distribution + Train 95th Percentile")
        ax.set_xlabel("Daily max temperature (deg C)")
        ax.set_ylabel("Density")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_key_interactions(df: pd.DataFrame, out_path: Path) -> None:
    pairs = [
        ("t2m_max", "td2m_mean", "Hot + Humid vs Hot + Dry"),
        ("t2m_max", "soil1_mean", "Dry Soil vs Hot Extremes"),
        ("t2m_max", "wind10_mean", "Wind Speed vs Heat Extremes"),
    ]
    required = {"extreme_heat_next_day"}
    for x_col, y_col, _ in pairs:
        required.add(x_col)
        required.add(y_col)

    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for interaction plots: {missing}")

    plot_df = df.dropna(subset=list(required)).copy()
    plot_df["extreme_heat_next_day"] = plot_df["extreme_heat_next_day"].astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    label_map = {0: "No extreme next day", 1: "Extreme next day"}
    palette = {0: "#6E7781", 1: "#D64541"}

    for idx, (ax, (x_col, y_col, title)) in enumerate(zip(axes, pairs)):
        hb = ax.hexbin(
            plot_df[x_col],
            plot_df[y_col],
            gridsize=35,
            mincnt=1,
            cmap="Blues",
            alpha=0.35,
        )
        fig.colorbar(hb, ax=ax, label="Density")
        sns.scatterplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            hue="extreme_heat_next_day",
            palette=palette,
            alpha=0.55,
            s=12,
            linewidth=0,
            ax=ax,
            legend=(idx == 0),
        )
        ax.set_title(title)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            new_labels = []
            for l in labels:
                try:
                    new_labels.append(label_map.get(int(float(l)), l))
                except (TypeError, ValueError):
                    new_labels.append(l)
            ax.legend(handles=handles, labels=new_labels, title="Label")
        elif ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.suptitle("Key Pair Interactions Colored by extreme_heat_next_day")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    thresholds = get_city_thresholds(df)
    df = ensure_extreme_label(df, thresholds)

    fig_1_paths = plot_daily_max_over_time(df, OUTPUT_DIR)
    plot_distribution_with_threshold(df, thresholds, FIG_2_PATH)
    plot_key_interactions(df, FIG_3_PATH)

    for path in fig_1_paths:
        print(f"Wrote figure: {path}")
    print(f"Wrote figure: {FIG_2_PATH}")
    print(f"Wrote figure: {FIG_3_PATH}")


if __name__ == "__main__":
    main()
