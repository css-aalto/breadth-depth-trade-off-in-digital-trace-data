"""
Case 4 (equal-allocation baseline): unique-entity deterministic arithmetic benchmark.

Deterministic, so there is nothing to permute and a single run is enough.

1. Start from the real, fixed observed record table after session assignment.
   Session membership, record timing, record count, and each session's observed
   total active time are held fixed.
2. Give every record a unique synthetic entity ID (no randomization).
3. Set every record duration to

       observed_total_active_s / record_count_s

   For sessions in which the uniform record duration reaches the breadth
   qualification threshold, every synthetic entity qualifies and therefore
   breadth equals record count exactly. In those sessions,

       depth = total_active / breadth,

   so the log-log specification
       log(depth) ~ log(breadth) + log(total_active)
   has an arithmetic coefficient of -1 on log(breadth), up to floating-point
   precision.

The observed data are analyzed unchanged and provide the comparison baseline
(observed log-log elasticity / -1 = the "fold" reported in Fig. 1).
"""


import gc
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


# =============================================================
# SETTINGS
# =============================================================


#Change path to the  desktop & mobile data


PLATFORMS = {
    "desktop": {
        "data_path": "/scratch/work/mohammm15/New_project/notebook/Anonymized_data/desktop.parquet",
        "entity": "domain",
        "session_gap": 741,
    },
    "mobile_apps": {
        "data_path": "/scratch/work/mohammm15/New_project/notebook/Anonymized_data/mobile.parquet",
        "entity": "app_id",
        "session_gap": 423,
    },
}
OUTPUT_ROOT = "breadth_depth_case_equal_allocation"

# Set per platform by run_platform() below.
DATA_PATH = None
OUTPUT_DIR = None
ENTITY_COL = None
SESSION_GAP_SECONDS = None

PARTICIPANT_COL = "pid"
START_COL = "used_at"
END_COL = "end_time"
DURATION_COL = "active_seconds"

BREADTH_THRESHOLD_SECONDS = 30

DEPTH_DEFINITIONS = ["depth_mean", "depth_median"]


MIN_TOTAL_ACTIVE_SECONDS = 10
MAX_TOTAL_ACTIVE_SECONDS = 14_400
MAX_SESSION_SPAN_SECONDS = 43_200



# =============================================================
# DATA PREPARATION
# =============================================================

def memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024**2


def prepare_data(path: str) -> pd.DataFrame:
    print("Reading parquet...")

    try:
        import pyarrow.parquet as pq

        available = set(pq.ParquetFile(path).schema.names)
        requested = [PARTICIPANT_COL, START_COL, DURATION_COL, ENTITY_COL]

        if END_COL in available:
            requested.append(END_COL)

        missing = set(requested) - available
        if missing:
            raise ValueError(f"Missing required parquet columns: {sorted(missing)}")

        df = pd.read_parquet(path, columns=requested)

    except ImportError:
        df = pd.read_parquet(path)

    initial_n = len(df)

    required = {PARTICIPANT_COL, START_COL, DURATION_COL, ENTITY_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df[START_COL] = pd.to_datetime(df[START_COL], errors="coerce")
    df[DURATION_COL] = pd.to_numeric(
        df[DURATION_COL], errors="coerce", downcast="float"
    )

    if END_COL in df.columns:
        df[END_COL] = pd.to_datetime(df[END_COL], errors="coerce")
    else:
        df[END_COL] = df[START_COL] + pd.to_timedelta(
            df[DURATION_COL], unit="s"
        )

    valid_mask = (
        df[PARTICIPANT_COL].notna()
        & df[START_COL].notna()
        & df[END_COL].notna()
        & df[DURATION_COL].notna()
        & df[ENTITY_COL].notna()
        & (df[DURATION_COL] > 0)
        & (df[END_COL] >= df[START_COL])
    )

    df = df.loc[valid_mask].copy()
    del valid_mask
    gc.collect()

    entity = df[ENTITY_COL].astype("string").str.strip().str.lower()
    valid_entity = ~entity.isin(["", "none", "nan", "null", "<na>"])
    df = df.loc[valid_entity].copy()
    df[ENTITY_COL] = entity.loc[valid_entity]
    del entity, valid_entity
    gc.collect()

    df[PARTICIPANT_COL] = df[PARTICIPANT_COL].astype("category")
    df[ENTITY_COL] = df[ENTITY_COL].astype("category")

    df["_original_row_id"] = np.arange(len(df), dtype=np.int64)

    df.sort_values(
        [PARTICIPANT_COL, START_COL, END_COL, "_original_row_id"],
        kind="mergesort",
        inplace=True,
    )
    df.reset_index(drop=True, inplace=True)

    print(f"Initial records: {initial_n:,}")
    print(f"Valid records:   {len(df):,}")
    print(f"Removed:         {initial_n - len(df):,}")
    print(f"Prepared memory: {memory_mb(df):,.1f} MB")

    return df


# =============================================================
# SESSION CONSTRUCTION
# =============================================================

def assign_sessions_inplace(
    df: pd.DataFrame,
    session_gap_seconds: int,
) -> None:
    latest_end = (
        df.groupby(
            PARTICIPANT_COL,
            sort=False,
            observed=True,
        )[END_COL]
        .cummax()
    )

    previous_latest_end = (
        latest_end
        .groupby(
            df[PARTICIPANT_COL],
            sort=False,
            observed=True,
        )
        .shift(1)
    )

    inactivity_gap = (
        df[START_COL] - previous_latest_end
    ).dt.total_seconds()

    new_session = (
        previous_latest_end.isna()
        | (inactivity_gap > session_gap_seconds)
    )

    df["session_id"] = (
        new_session
        .groupby(
            df[PARTICIPANT_COL],
            sort=False,
            observed=True,
        )
        .cumsum()
        .astype("int32")
    )


# =============================================================
# SESSION METRICS
# =============================================================

def compute_session_metrics_from_records(
    df: pd.DataFrame,
    breadth_threshold_seconds: float,
) -> pd.DataFrame:

    session_group = [PARTICIPANT_COL, "session_id"]
    entity_group = [PARTICIPANT_COL, "session_id", ENTITY_COL]

    work = df.copy()

    # Total active time per entity within each session.
    entity_totals = (
        work.groupby(
            entity_group,
            sort=False,
            observed=True,
        )[DURATION_COL]
        .sum()
        .rename("entity_total_active")
        .reset_index()
    )

    entity_totals["entity_qualifies"] = (
        entity_totals["entity_total_active"]
        >= breadth_threshold_seconds
    )

    # Attach entity qualification status to every record.
    work = work.merge(
        entity_totals[
            entity_group
            + ["entity_total_active", "entity_qualifies"]
        ],
        on=entity_group,
        how="left",
        validate="many_to_one",
    )

    qualifying_records = work.loc[
        work["entity_qualifies"].fillna(False)
    ].copy()

    # Breadth = number of distinct qualifying entities.
    breadth = (
        entity_totals.loc[
            entity_totals["entity_qualifies"],
            entity_group,
        ]
        .groupby(
            session_group,
            sort=False,
            observed=True,
        )[ENTITY_COL]
        .nunique()
        .rename("breadth")
        .reset_index()
    )

    # Depth is based directly on qualifying record durations.
    qualifying_metrics = (
        qualifying_records
        .groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .agg(
            depth_mean=(DURATION_COL, "mean"),
            depth_median=(DURATION_COL, "median"),
            qualifying_record_count=(DURATION_COL, "size"),
            qualifying_active=(DURATION_COL, "sum"),
        )
        .reset_index()
    )

    # General session statistics.
    session_metrics = (
        work.groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .agg(
            total_active=(DURATION_COL, "sum"),
            record_count=(DURATION_COL, "size"),
            session_start=(START_COL, "min"),
            session_end=(END_COL, "max"),
            longest_record=(DURATION_COL, "max"),
            median_record=(DURATION_COL, "median"),
            n_unique_entities_raw=(ENTITY_COL, "nunique"),
        )
        .reset_index()
    )

    session_metrics["session_duration"] = (
        session_metrics["session_end"]
        - session_metrics["session_start"]
    ).dt.total_seconds()

    sessions = (
        session_metrics
        .merge(
            breadth,
            on=session_group,
            how="left",
            validate="one_to_one",
        )
        .merge(
            qualifying_metrics,
            on=session_group,
            how="left",
            validate="one_to_one",
        )
    )

    sessions["breadth"] = (
        sessions["breadth"]
        .fillna(0)
        .astype("int16")
    )

    sessions["qualifying_record_count"] = (
        sessions["qualifying_record_count"]
        .fillna(0)
        .astype("int32")
    )

    sessions["qualifying_active"] = (
        sessions["qualifying_active"]
        .fillna(0)
        .astype("float64")
    )

    sessions = sessions.loc[
        (sessions["total_active"] >= MIN_TOTAL_ACTIVE_SECONDS)
        & (sessions["total_active"] <= MAX_TOTAL_ACTIVE_SECONDS)
        & (sessions["session_duration"] >= 0)
        & (sessions["session_duration"] <= MAX_SESSION_SPAN_SECONDS)
        & (sessions["record_count"] > 0)
    ].copy()

    for depth_col in DEPTH_DEFINITIONS:
        sessions.loc[
            sessions["breadth"].eq(0),
            depth_col,
        ] = np.nan

    del (
        work,
        entity_totals,
        qualifying_records,
        breadth,
        qualifying_metrics,
        session_metrics,
    )
    gc.collect()

    return sessions


# =============================================================
# REGRESSION
# =============================================================

def compute_h1(
    sessions: pd.DataFrame,
    depth_col: str = "depth_mean",
    label: str = "",
    breadth_scale: str = "linear",
) -> dict | None:
    """
    Fit either:

      breadth_scale="linear":
          log(depth) ~ breadth + log(total_active)

      breadth_scale="log":
          log(depth) ~ log(breadth) + log(total_active)

    Case 4 has the exact arithmetic identity
        depth = total_active / breadth
    on sessions where all unique synthetic entities qualify. Therefore its
    log-log coefficient on breadth should be -1 up to numerical precision.
    """

    valid = sessions.loc[
        (sessions["breadth"] > 0)
        & (sessions[depth_col] > 0)
        & (sessions["total_active"] > 0)
        & sessions[PARTICIPANT_COL].notna()
    ].copy()

    if len(valid) < 3:
        print(
            f"{label} [{depth_col}]: "
            "fewer than three valid sessions."
        )
        return None

    if valid["breadth"].nunique() < 2:
        print(
            f"{label} [{depth_col}]: "
            "breadth has no variation."
        )
        return None

    if valid[PARTICIPANT_COL].nunique() < 2:
        print(
            f"{label} [{depth_col}]: "
            "fewer than two participants."
        )
        return None

    valid["log_depth"] = np.log(
        valid[depth_col].astype("float64")
    )
    valid["log_total_active"] = np.log(
        valid["total_active"].astype("float64")
    )

    if breadth_scale == "log":
        valid["log_breadth"] = np.log(
            valid["breadth"].astype("float64")
        )
        formula = (
            "log_depth ~ log_breadth + log_total_active"
        )
        breadth_term = "log_breadth"

    elif breadth_scale == "linear":
        formula = (
            "log_depth ~ breadth + log_total_active"
        )
        breadth_term = "breadth"

    else:
        raise ValueError(
            f"Unknown breadth_scale: {breadth_scale!r}"
        )

    valid.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )
    valid.dropna(
        subset=[
            "log_depth",
            breadth_term,
            "log_total_active",
        ],
        inplace=True,
    )

    if len(valid) < 3:
        print(
            f"{label} [{depth_col}]: "
            "fewer than three valid rows after log transform."
        )
        return None

    rho, rho_p = spearmanr(
        valid["breadth"],
        valid[depth_col],
        nan_policy="omit",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.ols(
            formula,
            data=valid,
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": valid[PARTICIPANT_COL],
                "use_correction": True,
            },
        )

    beta = float(model.params[breadth_term])
    confidence_interval = model.conf_int().loc[breadth_term]

    result = {
        "label": label,
        "depth_definition": depth_col,
        "breadth_scale": breadth_scale,
        "n_sessions": len(sessions),
        "n_valid": len(valid),
        "n_users": valid[PARTICIPANT_COL].nunique(),
        "pct_breadth0": sessions["breadth"].eq(0).mean() * 100,
        "mean_breadth": valid["breadth"].mean(),
        "median_breadth": valid["breadth"].median(),
        "mean_depth": valid[depth_col].mean(),
        "median_depth": valid[depth_col].median(),
        "rho": float(rho),
        "rho_p": float(rho_p),
        "beta_breadth": beta,
        "beta_se": float(model.bse[breadth_term]),
        "beta_p": float(model.pvalues[breadth_term]),
        "beta_ci_lower": float(confidence_interval.iloc[0]),
        "beta_ci_upper": float(confidence_interval.iloc[1]),
        "beta_log_total_active": float(
            model.params["log_total_active"]
        ),
        "r_squared": float(model.rsquared),
    }

    if breadth_scale == "linear":
        result["one_more_entity_depth_change_pct"] = (
            np.exp(beta) - 1
        ) * 100
    else:
        result["breadth_elasticity"] = beta

    del valid, model
    gc.collect()

    return result


def compute_h1_all(
    sessions: pd.DataFrame,
    depth_cols: list[str],
    label: str = "",
    breadth_scale: str = "linear",
) -> dict[str, dict | None]:
    return {
        depth_col: compute_h1(
            sessions,
            depth_col=depth_col,
            label=label,
            breadth_scale=breadth_scale,
        )
        for depth_col in depth_cols
    }


def run_complete_pipeline(
    trace_df: pd.DataFrame,
    label: str,
    depth_cols: list[str] = DEPTH_DEFINITIONS,
):
    removable = [
        c
        for c in ["session_id"]
        if c in trace_df.columns
    ]

    if removable:
        trace_df.drop(
            columns=removable,
            inplace=True,
        )

    trace_df.sort_values(
        [
            PARTICIPANT_COL,
            START_COL,
            END_COL,
            "_original_row_id",
        ],
        kind="mergesort",
        inplace=True,
    )
    trace_df.reset_index(
        drop=True,
        inplace=True,
    )

    assign_sessions_inplace(
        trace_df,
        session_gap_seconds=SESSION_GAP_SECONDS,
    )

    sessions = compute_session_metrics_from_records(
        trace_df,
        breadth_threshold_seconds=BREADTH_THRESHOLD_SECONDS,
    )

    results = compute_h1_all(
        sessions,
        depth_cols=depth_cols,
        label=label,
        breadth_scale="linear",
    )

    return results, sessions, trace_df


# =============================================================
# CASE 4b: UNIQUE-ENTITY DETERMINISTIC ARITHMETIC BENCHMARK
# =============================================================

def generate_case4b_unique_entities(
    observed_records: pd.DataFrame,
) -> pd.DataFrame:

    session_group = [
        PARTICIPANT_COL,
        "session_id",
    ]

    session_info = (
        observed_records
        .groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .agg(
            session_total_active=(
                DURATION_COL,
                "sum",
            ),
            record_count=(
                DURATION_COL,
                "size",
            ),
        )
        .reset_index()
    )

    out = observed_records.copy()

    # Every record becomes its own synthetic entity.
    out[ENTITY_COL] = np.arange(
        len(out),
        dtype=np.int64,
    )

    out = out.merge(
        session_info,
        on=session_group,
        how="left",
        validate="many_to_one",
    )

    out[DURATION_COL] = (
        out["session_total_active"]
        / out["record_count"].clip(lower=1)
    ).astype("float64")

    out.drop(
        columns=[
            "session_total_active",
            "record_count",
        ],
        inplace=True,
    )

    del session_info
    gc.collect()

    return out


# =============================================================
# MAIN
# =============================================================

def run_platform(platform: str) -> list[dict]:
    """Run observed analysis and the Case 4 benchmark for one platform."""
    global DATA_PATH, OUTPUT_DIR, ENTITY_COL, SESSION_GAP_SECONDS

    cfg = PLATFORMS[platform]
    DATA_PATH = cfg["data_path"]
    ENTITY_COL = cfg["entity"]
    SESSION_GAP_SECONDS = cfg["session_gap"]
    OUTPUT_DIR = os.path.join(OUTPUT_ROOT, platform)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "#" * 72)
    print(f"# PLATFORM: {platform}  (entity={ENTITY_COL}, gap={SESSION_GAP_SECONDS}s)")
    print("#" * 72)

    df_null = prepare_data(
        DATA_PATH
    )

    print(
        "\n"
        + "=" * 72
    )
    print(
        "OBSERVED ANALYSIS "
        "(real, unmodified data)"
    )
    print(
        "=" * 72
    )

    (
        observed_results,
        observed_sessions,
        observed_records,
    ) = run_complete_pipeline(
        df_null,
        label="observed",
    )

    for depth_col in DEPTH_DEFINITIONS:

        if observed_results[
            depth_col
        ] is None:
            raise RuntimeError(
                "The observed model "
                "could not be fitted for "
                f"{depth_col}."
            )

        print(
            f"\n--- observed "
            f"[{depth_col}] "
            "(linear breadth) ---"
        )
        print(
            pd.Series(
                observed_results[
                    depth_col
                ]
            ).to_string()
        )

    # Real-data log-log elasticities.
    observed_loglog_results = (
        compute_h1_all(
            observed_sessions,
            DEPTH_DEFINITIONS,
            label="observed_loglog",
            breadth_scale="log",
        )
    )

    print(
        "\n--- observed, log-log "
        "(elasticity) specification ---"
    )

    for depth_col in DEPTH_DEFINITIONS:

        result = (
            observed_loglog_results[
                depth_col
            ]
        )

        if result is not None:
            print(
    f"  [{depth_col}] "
    f"log(breadth) elasticity = {result['beta_breadth']:>9.5f}  "
    f"95% CI [{result['beta_ci_lower']:.5f}, "
    f"{result['beta_ci_upper']:.5f}]  "
    f"(SE = {result['beta_se']:.5f}, "
    f"p = {result['beta_p']:.5g}, "
    f"R^2 = {result['r_squared']:.5f})"
)
        else:
            print(
                f"  [{depth_col}]: "
                "could not be fitted."
            )

    observed_beta_by_def = {
        depth_col: observed_results[depth_col]["beta_breadth"]
        for depth_col in DEPTH_DEFINITIONS
    }

    observed_sessions.to_parquet(
        os.path.join(
            OUTPUT_DIR,
            "observed_sessions.parquet",
        ),
        index=False,
    )

    # ---------------------------------------------------------
    # Case 4b: unique-entity deterministic arithmetic benchmark
    # ---------------------------------------------------------

    print(
        "\n"
        + "=" * 72
    )
    print(
        "CASE 4: UNIQUE-ENTITY "
        "DETERMINISTIC ARITHMETIC "
        "BENCHMARK"
    )
    print(
        "=" * 72
    )

    case4b_records = (
        generate_case4b_unique_entities(
            observed_records
        )
    )

    case4b_sessions = (
        compute_session_metrics_from_records(
            case4b_records,
            BREADTH_THRESHOLD_SECONDS,
        )
    )

    case4b_linear_results = (
        compute_h1_all(
            case4b_sessions,
            DEPTH_DEFINITIONS,
            label=(
                "case4b_unique_ids_linear"
            ),
            breadth_scale="linear",
        )
    )

    case4b_loglog_results = (
        compute_h1_all(
            case4b_sessions,
            DEPTH_DEFINITIONS,
            label=(
                "case4b_unique_ids_loglog"
            ),
            breadth_scale="log",
        )
    )

    print(
        "\n--- Case 4b: "
        "linear-breadth specification ---"
    )

    for depth_col in (
        DEPTH_DEFINITIONS
    ):

        result = (
            case4b_linear_results[
                depth_col
            ]
        )

        if result is not None:
            print(
                f"  [{depth_col}] "
                "breadth coefficient = "
                f"{result['beta_breadth']:>9.5f}"
            )
        else:
            print(
                f"  [{depth_col}]: "
                "could not be fitted."
            )

    print(
        "\n--- Case 4b: "
        "log-log arithmetic check ---"
    )

    for depth_col in (
        DEPTH_DEFINITIONS
    ):

        result = (
            case4b_loglog_results[
                depth_col
            ]
        )

        if result is not None:
            print(
                f"  [{depth_col}] "
                "log(breadth) coefficient = "
                f"{result['beta_breadth']:>9.5f} "
                "(expected -1)"
            )
        else:
            print(
                f"  [{depth_col}]: "
                "could not be fitted."
            )

    # Diagnostic: Case 4b's exact identity applies only where
    # the uniform per-record duration is >= the breadth threshold.
    observed_budget = (
        observed_records
        .groupby(
            [
                PARTICIPANT_COL,
                "session_id",
            ],
            sort=False,
            observed=True,
        )
        .agg(
            total_active=(
                DURATION_COL,
                "sum",
            ),
            record_count=(
                DURATION_COL,
                "size",
            ),
        )
        .reset_index()
    )

    observed_budget[
        "uniform_record_duration"
    ] = (
        observed_budget[
            "total_active"
        ]
        / observed_budget[
            "record_count"
        ].clip(lower=1)
    )

    expected_qualifying_mask = (
        observed_budget[
            "uniform_record_duration"
        ]
        >= BREADTH_THRESHOLD_SECONDS
    )

    print(
        "\nCase 4b: fraction of observed "
        "sessions whose uniform record "
        "duration reaches the breadth "
        "threshold = "
        f"{expected_qualifying_mask.mean():.4f}"
    )

    # Save a compact comparison table with clearly separated model scales.
    comparison_rows = []

    for depth_col in (
        DEPTH_DEFINITIONS
    ):

        obs_loglog = (
            observed_loglog_results[
                depth_col
            ]
        )
        c4b_linear = (
            case4b_linear_results[
                depth_col
            ]
        )
        c4b_loglog = (
            case4b_loglog_results[
                depth_col
            ]
        )

        comparison_rows.append(
            {
                "depth_definition": (
                    depth_col
                ),
                "observed_linear_beta": (
                    observed_beta_by_def[
                        depth_col
                    ]
                ),
                "observed_loglog_elasticity": (
                    np.nan
                    if obs_loglog is None
                    else obs_loglog[
                        "beta_breadth"
                    ]
                ),
                "case4b_linear_beta": (
                    np.nan
                    if c4b_linear is None
                    else c4b_linear[
                        "beta_breadth"
                    ]
                ),
                "case4b_loglog_beta": (
                    np.nan
                    if c4b_loglog is None
                    else c4b_loglog[
                        "beta_breadth"
                    ]
                ),
                "case4b_loglog_benchmark": (
                    -1.0
                ),
                "platform": platform,
                "fold_vs_baseline": (
                    np.nan
                    if obs_loglog is None
                    else -obs_loglog["beta_breadth"]
                ),
            }
        )

    pd.DataFrame(
        comparison_rows
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "case4b_comparison.csv",
        ),
        index=False,
    )

    # Save all log-log results together for direct comparison.
    pd.DataFrame(
        [
            {
                "depth_definition": depth_col,
                "construction": "observed",
                **(
                    {}
                    if observed_loglog_results[
                        depth_col
                    ] is None
                    else observed_loglog_results[
                        depth_col
                    ]
                ),
            }
            for depth_col
            in DEPTH_DEFINITIONS
        ]
        + [
            {
                "depth_definition": depth_col,
                "construction": "case4b_unique_ids",
                **(
                    {}
                    if case4b_loglog_results[
                        depth_col
                    ] is None
                    else case4b_loglog_results[
                        depth_col
                    ]
                ),
            }
            for depth_col
            in DEPTH_DEFINITIONS
        ]
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "loglog_breadth_check.csv",
        ),
        index=False,
    )

    del (
        case4b_records,
        case4b_sessions,
        observed_budget,
    )
    gc.collect()

    print("\nSaved outputs to:", os.path.abspath(OUTPUT_DIR))
    return comparison_rows


def main() -> None:
    rows = []
    for platform in PLATFORMS:
        rows.extend(run_platform(platform))
        gc.collect()

    summary = pd.DataFrame(rows)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    summary.to_csv(os.path.join(OUTPUT_ROOT, "case4b_comparison_all.csv"), index=False)

    print("\n" + "=" * 72)
    print("SUMMARY: observed log-log elasticity vs equal-allocation baseline (-1)")
    print("=" * 72)
    print(summary[["platform", "depth_definition", "observed_loglog_elasticity",
                   "case4b_loglog_beta", "fold_vs_baseline"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()