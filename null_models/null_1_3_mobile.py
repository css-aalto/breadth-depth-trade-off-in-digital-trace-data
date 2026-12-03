"""
Memory-efficient breadth-depth null models using updated definitions.

Definitions
-----------
Session:
    New session when:
        current used_at - previous record end > SESSION_GAP_SECONDS

Episode:
    Consecutive records are merged when:
        1. They belong to the same participant and session.
        2. They have the same entity/domain/app.
        3. The end-to-start gap is between 0 and MERGE_GAP_SECONDS.
    Internal gaps are not added to active duration.

Breadth:
    Number of entities whose total episode active time within the
    session is greater than or equal to BREADTH_THRESHOLD_SECONDS.

Depth (two definitions, both computed over qualifying
episodes only -- i.e. episodes belonging to an entity whose total
active time within the session is >= BREADTH_THRESHOLD_SECONDS):
    depth_mean   : mean(episode_active_seconds for qualifying episodes)
    depth_median : median(episode_active_seconds for qualifying episodes)

Regression (fit separately per depth definition):
    log(depth_X) ~ breadth + log(total_active)

Inference:
    Standard errors are clustered by participant.

Null Case 1:
    Construct observed merged episodes once, then shuffle entity labels
    across those fixed episodes within participant. Session boundaries,
    episode durations, total episode count, and total active time remain
    fixed. Entity allocation changes, so breadth, the qualifying-episode
    set, and both qualifying-episode depth statistics can change.

Null Case 2:
    Preserve entity order, but shuffle active durations and offline
    gaps within participant, then reconstruct timestamps.

Null Case 3:
    Shuffle entity labels, active durations, and offline gaps independently
    within participant, then reconstruct timestamps. This preserves only the
    participant-level marginal distributions and can change session structure.

Efficiency note vs. the single-depth-definition version
---------------------------------------------------------
Session/episode reconstruction (the expensive part, especially for Cases 2
and 3, which rebuild timestamps from scratch) does not depend on which depth
statistic you ultimately care about. So each permutation now builds ONE
session table containing depth_mean and depth_median together,
and compute_h1 is fit twice (cheap) off that same table, instead of
re-running the whole reconstruction twice.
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
#Change path to the  mobile data

DATA_PATH = "/scratch/work/mohammm15/New_project/notebook/Anonymized_data/mobile.parquet"
OUTPUT_DIR = "qualifying_episode_depth_null_models_multidef"

PARTICIPANT_COL = "pid"
START_COL = "used_at"
END_COL = "end_time"
DURATION_COL = "active_seconds"
ENTITY_COL = "app_id"  # Change to "app_id" for app data.

SESSION_GAP_SECONDS = 423
MERGE_GAP_SECONDS = 0
BREADTH_THRESHOLD_SECONDS = 30  # Entity qualifies when total active time is >= 30 seconds.

# The depth definitions to fit (the two used in the main paper). Each is a column name produced by
# compute_session_metrics_from_episodes.
DEPTH_DEFINITIONS = ["depth_mean", "depth_median"]

N_PERMUTATIONS = 50  # Use 999 for final inference.
BASE_SEED = 20260718

MIN_TOTAL_ACTIVE_SECONDS = 10
MAX_TOTAL_ACTIVE_SECONDS = 14_400
MAX_SESSION_SPAN_SECONDS = 43_200

RUN_GUARDRAILS = False

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================
# HELPERS
# =============================================================

def memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024**2


def prepare_data(path: str) -> pd.DataFrame:
    """
    Read and clean the record-level trace.

    If END_COL is absent, it is calculated as:
        used_at + active_seconds
    """
    print("Reading parquet...")

    try:
        import pyarrow.parquet as pq

        available = set(pq.ParquetFile(path).schema.names)
        requested = [
            PARTICIPANT_COL,
            START_COL,
            DURATION_COL,
            ENTITY_COL,
        ]

        if END_COL in available:
            requested.append(END_COL)

        missing = set(requested) - available
        if missing:
            raise ValueError(
                f"Missing required parquet columns: {sorted(missing)}"
            )

        df = pd.read_parquet(path, columns=requested)

    except ImportError:
        df = pd.read_parquet(path)

    initial_n = len(df)

    required = {
        PARTICIPANT_COL,
        START_COL,
        DURATION_COL,
        ENTITY_COL,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df[START_COL] = pd.to_datetime(
        df[START_COL],
        errors="coerce",
    )

    df[DURATION_COL] = pd.to_numeric(
        df[DURATION_COL],
        errors="coerce",
        downcast="float",
    )

    if END_COL in df.columns:
        df[END_COL] = pd.to_datetime(
            df[END_COL],
            errors="coerce",
        )
    else:
        df[END_COL] = (
            df[START_COL]
            + pd.to_timedelta(df[DURATION_COL], unit="s")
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

    valid_entity = ~entity.isin(
        ["", "none", "nan", "null", "<na>"]
    )

    df = df.loc[valid_entity].copy()
    df[ENTITY_COL] = entity.loc[valid_entity]

    del entity, valid_entity
    gc.collect()

    df[PARTICIPANT_COL] = df[PARTICIPANT_COL].astype("category")
    df[ENTITY_COL] = df[ENTITY_COL].astype("category")

    df["_original_row_id"] = np.arange(
        len(df),
        dtype=np.int64,
    )

    df.sort_values(
        [
            PARTICIPANT_COL,
            START_COL,
            END_COL,
            "_original_row_id",
        ],
        kind="mergesort",
        inplace=True,
    )

    df.reset_index(drop=True, inplace=True)

    print(f"Initial records: {initial_n:,}")
    print(f"Valid records:   {len(df):,}")
    print(f"Removed:         {initial_n - len(df):,}")
    print(f"Prepared memory: {memory_mb(df):,.1f} MB")

    return df


def add_offline_durations(df: pd.DataFrame) -> None:
    """
    Add the gap between each record end and the next record start
    within participant.
    """
    next_start = (
        df.groupby(
            PARTICIPANT_COL,
            sort=False,
            observed=True,
        )[START_COL]
        .shift(-1)
    )

    offline_raw = (
        next_start - df[END_COL]
    ).dt.total_seconds()

    has_next = next_start.notna()
    negative = has_next & (offline_raw < 0)

    n_negative = int(negative.sum())
    n_inter_record = int(has_next.sum())
    pct_negative = (
        n_negative / max(n_inter_record, 1) * 100
    )

    print("\nOffline-gap diagnostics")
    print(f"  Inter-record gaps: {n_inter_record:,}")
    print(
        f"  Negative gaps:     {n_negative:,} "
        f"({pct_negative:.4f}%)"
    )

    if pct_negative > 1.0:
        raise ValueError(
            "More than 1% of offline gaps are negative. "
            "Inspect overlapping records before continuing."
        )

    df["_offline_seconds"] = (
        offline_raw.clip(lower=0).astype("float32")
    )
    df.loc[~has_next, "_offline_seconds"] = np.nan

    del next_start, offline_raw, has_next, negative
    gc.collect()


# =============================================================
# SESSION AND EPISODE CONSTRUCTION
# =============================================================

def assign_sessions_inplace(
    df: pd.DataFrame,
    session_gap_seconds: int,
) -> None:
    """
    Assign sessions using inactivity since the latest end time
    reached by any previous record for the participant.
    """

    latest_end = (
        df.groupby(
            PARTICIPANT_COL,
            sort=False,
            observed=True,
        )[END_COL]
        .cummax()
    )

    previous_latest_end = (
        latest_end.groupby(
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
        new_session.groupby(
            df[PARTICIPANT_COL],
            sort=False,
            observed=True,
        )
        .cumsum()
        .astype("int32")
    )

def assign_episodes_inplace(df: pd.DataFrame, merge_gap_seconds: int = 0) -> None:
    """
    Treat every input row as one episode.
    No merging of consecutive same-entity records.
    """
    session_group = [PARTICIPANT_COL, "session_id"]

    df["_episode_number"] = (
        df.groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .cumcount()
        .add(1)
        .astype("int32")
    )


# =============================================================
# SESSION METRICS (mean and median depth)
# =============================================================

def build_episode_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create one row per already-assigned merged episode."""
    episode_group = [
        PARTICIPANT_COL,
        "session_id",
        "_episode_number",
        ENTITY_COL,
    ]

    episodes = (
        df.groupby(
            episode_group,
            sort=False,
            observed=True,
        )
        .agg(
            episode_active_seconds=(DURATION_COL, "sum"),
            episode_start=(START_COL, "min"),
            episode_end=(END_COL, "max"),
            raw_record_count=(DURATION_COL, "size"),
        )
        .reset_index()
    )

    episodes["episode_active_seconds"] = pd.to_numeric(
        episodes["episode_active_seconds"],
        downcast="float",
    )
    episodes["raw_record_count"] = pd.to_numeric(
        episodes["raw_record_count"],
        downcast="integer",
    )

    return episodes


def compute_session_metrics_from_episodes(
    episodes: pd.DataFrame,
    breadth_threshold_seconds: float,
) -> pd.DataFrame:
    """
    Compute breadth, both qualifying-episode depth statistics, and
    session controls.

    An entity qualifies when its total active time across all of its
    episodes in the session is greater than or equal to the threshold.

    Breadth:
        Number of qualifying entities.

    Depth (two variants, both restricted to episodes belonging to
    qualifying entities):
        depth_mean   = mean(qualifying episode durations)
        depth_median = median(qualifying episode durations)
    """
    session_group = [PARTICIPANT_COL, "session_id"]
    entity_group = [
        PARTICIPANT_COL,
        "session_id",
        ENTITY_COL,
    ]

    work = episodes.copy()

    # Total active time for each entity within each session.
    entity_totals = (
        work.groupby(
            entity_group,
            sort=False,
            observed=True,
        )["episode_active_seconds"]
        .sum()
        .rename("entity_total_active")
        .reset_index()
    )

    # >= matches the manuscript definition.
    entity_totals["entity_qualifies"] = (
        entity_totals["entity_total_active"]
        >= breadth_threshold_seconds
    )

    # Attach entity qualification to every episode.
    work = work.merge(
        entity_totals[
            entity_group
            + ["entity_total_active", "entity_qualifies"]
        ],
        on=entity_group,
        how="left",
        validate="many_to_one",
    )

    qualifying_episodes = work.loc[
        work["entity_qualifies"].fillna(False)
    ].copy()

    # Breadth is the number of qualifying entities.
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

    # Three depth statistics computed over episodes belonging to
    # qualifying entities, in one groupby.
    qualifying_metrics = (
        qualifying_episodes.groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .agg(
            depth_mean=("episode_active_seconds", "mean"),
            depth_median=("episode_active_seconds", "median"),
            qualifying_episode_count=(
                "episode_active_seconds",
                "size",
            ),
            qualifying_active=(
                "episode_active_seconds",
                "sum",
            ),
        )
        .reset_index()
    )

    # Controls and diagnostics use all episodes, including episodes
    # belonging to entities that do not reach the threshold.
    session_metrics = (
        work.groupby(
            session_group,
            sort=False,
            observed=True,
        )
        .agg(
            total_active=("episode_active_seconds", "sum"),
            episode_count=("_episode_number", "size"),
            session_start=("episode_start", "min"),
            session_end=("episode_end", "max"),
            longest_episode=("episode_active_seconds", "max"),
            median_episode=("episode_active_seconds", "median"),
            raw_record_count=("raw_record_count", "sum"),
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
        sessions["breadth"].fillna(0).astype("int16")
    )
    sessions["qualifying_episode_count"] = (
        sessions["qualifying_episode_count"]
        .fillna(0)
        .astype("int32")
    )
    sessions["qualifying_active"] = (
        sessions["qualifying_active"]
        .fillna(0)
        .astype("float32")
    )

    sessions = sessions.loc[
        (sessions["total_active"] >= MIN_TOTAL_ACTIVE_SECONDS)
        & (sessions["total_active"] <= MAX_TOTAL_ACTIVE_SECONDS)
        & (sessions["session_duration"] >= 0)
        & (sessions["session_duration"] <= MAX_SESSION_SPAN_SECONDS)
        & (sessions["episode_count"] > 0)
    ].copy()

    # Sessions with no qualifying entity remain in the session table
    # with breadth=0 and all depth definitions missing.
    for depth_col in DEPTH_DEFINITIONS:
        sessions.loc[
            sessions["breadth"].eq(0),
            depth_col,
        ] = np.nan

    del (
        work,
        entity_totals,
        qualifying_episodes,
        breadth,
        qualifying_metrics,
        session_metrics,
    )
    gc.collect()
    return sessions


def compute_session_metrics(
    df: pd.DataFrame,
    breadth_threshold_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build episodes from records, then calculate session metrics."""
    episodes = build_episode_table(df)
    sessions = compute_session_metrics_from_episodes(
        episodes,
        breadth_threshold_seconds=breadth_threshold_seconds,
    )
    return sessions, episodes


# =============================================================
# UPDATED LOG-LOG REGRESSION (parameterized by depth definition)
# =============================================================

def compute_h1(
    sessions: pd.DataFrame,
    depth_col: str = "depth_mean",
    label: str = "",
) -> dict | None:
    """
    Fit:
        log(depth_col) ~ breadth + log(total_active)

    depth_col selects which depth statistic to use (depth_mean,
    or depth_median). Breadth remains in its original count
    scale, so its coefficient is the approximate proportional change in
    the chosen depth statistic associated with one additional qualifying
    entity, holding total active time constant.
    """
    valid = sessions.loc[
        (sessions["breadth"] > 0)
        & (sessions[depth_col] > 0)
        & (sessions["total_active"] > 0)
        & sessions[PARTICIPANT_COL].notna()
    ].copy()

    if len(valid) < 3:
        print(f"{label} [{depth_col}]: fewer than three valid sessions.")
        return None
    if valid["breadth"].nunique() < 2:
        print(f"{label} [{depth_col}]: breadth has no variation.")
        return None
    if valid[PARTICIPANT_COL].nunique() < 2:
        print(f"{label} [{depth_col}]: fewer than two participants.")
        return None

    valid["log_depth"] = np.log(valid[depth_col].astype("float64"))
    valid["log_total_active"] = np.log(
        valid["total_active"].astype("float64")
    )
    valid.replace([np.inf, -np.inf], np.nan, inplace=True)
    valid.dropna(
        subset=["log_depth", "breadth", "log_total_active"],
        inplace=True,
    )

    rho, rho_p = spearmanr(
        valid["breadth"], valid[depth_col], nan_policy="omit"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.ols(
            "log_depth ~ breadth + log_total_active",
            data=valid,
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": valid[PARTICIPANT_COL],
                "use_correction": True,
            },
        )

    beta = float(model.params["breadth"])
    confidence_interval = model.conf_int().loc["breadth"]
    one_more_entity_change_pct = (np.exp(beta) - 1) * 100

    result = {
        "label": label,
        "depth_definition": depth_col,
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
        "beta_se": float(model.bse["breadth"]),
        "beta_p": float(model.pvalues["breadth"]),
        "beta_ci_lower": float(confidence_interval.iloc[0]),
        "beta_ci_upper": float(confidence_interval.iloc[1]),
        "one_more_entity_depth_change_pct": one_more_entity_change_pct,
        "beta_log_total_active": float(model.params["log_total_active"]),
        "r_squared": float(model.rsquared),
    }

    del valid, model
    gc.collect()
    return result


def compute_h1_all(
    sessions: pd.DataFrame,
    depth_cols: list[str],
    label: str = "",
) -> dict[str, dict | None]:
    """
    Fit compute_h1 once per depth definition off the SAME session table.
    This avoids re-simulating/reconstructing sessions per depth definition.
    """
    return {
        depth_col: compute_h1(sessions, depth_col=depth_col, label=label)
        for depth_col in depth_cols
    }


# =============================================================
# COMPLETE PIPELINE
# =============================================================

def run_complete_pipeline(
    trace_df: pd.DataFrame,
    label: str,
    depth_cols: list[str] = DEPTH_DEFINITIONS,
) -> tuple[dict[str, dict | None], pd.DataFrame, pd.DataFrame]:
    """
    Reconstruct sessions and episodes ONCE, calculate all qualifying-episode
    depth statistics, and fit the updated log-log model for each requested
    depth definition.
    """
    removable = [
        col for col in [
            "session_id",
            "_episode_number",
        ]
        if col in trace_df.columns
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
    trace_df.reset_index(drop=True, inplace=True)

    assign_sessions_inplace(
        trace_df,
        session_gap_seconds=SESSION_GAP_SECONDS,
    )

    assign_episodes_inplace(
        trace_df,
        merge_gap_seconds=MERGE_GAP_SECONDS,
    )

    sessions, episodes = compute_session_metrics(
        trace_df,
        breadth_threshold_seconds=BREADTH_THRESHOLD_SECONDS,
    )

    results = compute_h1_all(sessions, depth_cols=depth_cols, label=label)

    return results, sessions, episodes


# =============================================================
# MEMORY-EFFICIENT PERMUTATIONS (unchanged mechanics)
# =============================================================

def grouped_permutation_indices(
    group_codes: np.ndarray,
    rng: np.random.Generator,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """
    Return source indices that permute values within group codes.
    """
    n = len(group_codes)
    source_indices = np.arange(n, dtype=np.int64)

    if eligible is None:
        eligible_positions = source_indices
    else:
        eligible_positions = np.flatnonzero(eligible)

    if len(eligible_positions) == 0:
        return source_indices

    groups = group_codes[eligible_positions]
    random_values = rng.random(len(eligible_positions))

    source_order = np.lexsort(
        (eligible_positions, groups)
    )
    destination_order = np.lexsort(
        (random_values, groups)
    )

    source_indices[
        eligible_positions[destination_order]
    ] = eligible_positions[source_order]

    return source_indices


def base_randomization_copy(
    observed_trace: pd.DataFrame,
) -> pd.DataFrame:
    keep = [
        PARTICIPANT_COL,
        START_COL,
        END_COL,
        DURATION_COL,
        ENTITY_COL,
        "_offline_seconds",
        "_original_row_id",
    ]
    return observed_trace[keep].copy()


def generate_case1(
    observed_episodes: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Shuffle entity labels across fixed merged episodes within participant.

    Preserved exactly:
        participant, session, episode timing, episode duration, episode
        count, total active time, and raw record counts.

    Randomized:
        which entity label is attached to each observed episode.

    Consequently, only entity-level totals, qualifying entities, breadth,
    and both qualifying-episode depth statistics can change.
    """
    out = observed_episodes.copy()

    if not isinstance(out[PARTICIPANT_COL].dtype, pd.CategoricalDtype):
        out[PARTICIPANT_COL] = out[PARTICIPANT_COL].astype("category")
    if not isinstance(out[ENTITY_COL].dtype, pd.CategoricalDtype):
        out[ENTITY_COL] = out[ENTITY_COL].astype("category")

    group_codes = (
        out[PARTICIPANT_COL].cat.codes.to_numpy(copy=False)
    )
    source_indices = grouped_permutation_indices(
        group_codes,
        rng,
    )
    entity_codes = (
        out[ENTITY_COL].cat.codes.to_numpy(copy=True)
    )
    randomized_codes = entity_codes[source_indices]

    out[ENTITY_COL] = pd.Categorical.from_codes(
        randomized_codes,
        categories=observed_episodes[ENTITY_COL].cat.categories,
    )

    del group_codes, source_indices, entity_codes, randomized_codes
    gc.collect()
    return out


def generate_case2(
    observed_trace: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Preserve entity order but shuffle active durations and offline
    gaps within participant, then reconstruct timestamps.
    """
    out = base_randomization_copy(observed_trace)

    group_codes = (
        out[PARTICIPANT_COL]
        .cat.codes
        .to_numpy(copy=False)
    )

    duration_sources = grouped_permutation_indices(
        group_codes,
        rng,
    )

    active_values = out[DURATION_COL].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    out[DURATION_COL] = active_values[
        duration_sources
    ]

    offline_values = out["_offline_seconds"].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    valid_offline = ~np.isnan(offline_values)

    offline_sources = grouped_permutation_indices(
        group_codes,
        rng,
        eligible=valid_offline,
    )

    shuffled_offline = offline_values.copy()
    shuffled_offline[valid_offline] = offline_values[
        offline_sources[valid_offline]
    ]

    out["_offline_seconds"] = shuffled_offline

    anchor = (
        out.groupby(
            PARTICIPANT_COL,
            sort=False,
            observed=True,
        )[START_COL]
        .transform("first")
    )

    step_seconds = (
        out[DURATION_COL].astype("float64")
        + out["_offline_seconds"]
        .fillna(0)
        .astype("float64")
    )

    cumulative = (
        step_seconds.groupby(
            out[PARTICIPANT_COL],
            sort=False,
            observed=True,
        )
        .cumsum()
    )

    start_offset = cumulative - step_seconds

    out[START_COL] = (
        anchor
        + pd.to_timedelta(start_offset, unit="s")
    )

    out[END_COL] = (
        out[START_COL]
        + pd.to_timedelta(
            out[DURATION_COL],
            unit="s",
        )
    )

    del (
        group_codes,
        duration_sources,
        active_values,
        offline_values,
        valid_offline,
        offline_sources,
        shuffled_offline,
        anchor,
        step_seconds,
        cumulative,
        start_offset,
    )
    gc.collect()

    return out


def generate_case3(
    observed_trace: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Shuffle entity labels, active durations, and valid offline gaps
    independently within participant, then reconstruct timestamps.

    Preserved:
        participant membership and each participant's marginal distributions
        of entity labels, active durations, and offline gaps.

    Destroyed:
        entity order, duration-entity pairing, gap position, episode structure,
        session membership, and session duration.
    """
    out = base_randomization_copy(observed_trace)
    group_codes = out[PARTICIPANT_COL].cat.codes.to_numpy(copy=False)

    entity_sources = grouped_permutation_indices(group_codes, rng)
    entity_codes = out[ENTITY_COL].cat.codes.to_numpy(copy=True)
    out[ENTITY_COL] = pd.Categorical.from_codes(
        entity_codes[entity_sources],
        categories=observed_trace[ENTITY_COL].cat.categories,
    )

    duration_sources = grouped_permutation_indices(group_codes, rng)
    active_values = out[DURATION_COL].to_numpy(dtype=np.float32, copy=True)
    out[DURATION_COL] = active_values[duration_sources]

    offline_values = out["_offline_seconds"].to_numpy(
        dtype=np.float32, copy=True
    )
    valid_offline = ~np.isnan(offline_values)
    offline_sources = grouped_permutation_indices(
        group_codes, rng, eligible=valid_offline
    )
    shuffled_offline = offline_values.copy()
    shuffled_offline[valid_offline] = offline_values[
        offline_sources[valid_offline]
    ]
    out["_offline_seconds"] = shuffled_offline

    anchor = out.groupby(
        PARTICIPANT_COL, sort=False, observed=True
    )[START_COL].transform("first")
    step_seconds = (
        out[DURATION_COL].astype("float64")
        + out["_offline_seconds"].fillna(0).astype("float64")
    )
    cumulative = step_seconds.groupby(
        out[PARTICIPANT_COL], sort=False, observed=True
    ).cumsum()
    start_offset = cumulative - step_seconds
    out[START_COL] = anchor + pd.to_timedelta(start_offset, unit="s")
    out[END_COL] = out[START_COL] + pd.to_timedelta(
        out[DURATION_COL], unit="s"
    )

    del (group_codes, entity_sources, entity_codes, duration_sources,
         active_values, offline_values, valid_offline, offline_sources,
         shuffled_offline, anchor, step_seconds, cumulative, start_offset)
    gc.collect()
    return out


# =============================================================
# OPTIONAL GUARDRAILS
# =============================================================

def check_case1(
    observed: pd.DataFrame,
    randomized: pd.DataFrame,
) -> None:
    """Guardrails for fixed-episode Case 1."""
    fixed_cols = [
        PARTICIPANT_COL,
        "session_id",
        "_episode_number",
        "episode_active_seconds",
        "episode_start",
        "episode_end",
        "raw_record_count",
    ]

    checks = {
        "episode_count": len(observed) == len(randomized),
        "fixed_episode_columns": all(
            observed[col].equals(randomized[col])
            for col in fixed_cols
        ),
    }

    observed_codes = observed[ENTITY_COL].cat.codes.to_numpy(copy=False)
    randomized_codes = randomized[ENTITY_COL].cat.codes.to_numpy(copy=False)
    fraction_moved = (observed_codes != randomized_codes).mean()

    observed_counts = (
        observed.groupby(
            [PARTICIPANT_COL, ENTITY_COL],
            observed=True,
            sort=False,
        ).size().sort_index()
    )
    randomized_counts = (
        randomized.groupby(
            [PARTICIPANT_COL, ENTITY_COL],
            observed=True,
            sort=False,
        ).size().sort_index()
    )
    checks["participant_label_counts"] = observed_counts.equals(
        randomized_counts
    )

    print("\nCASE 1 FIXED-EPISODE GUARDRAILS")
    for name, passed in checks.items():
        print(f"  {name:<30}: {passed}")
    print(f"  episode labels moved          : {fraction_moved:.2%}")

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Case 1 guardrails failed: {failed}")


def check_case2(
    observed: pd.DataFrame,
    randomized: pd.DataFrame,
) -> None:
    checks = {
        "row_count": len(observed) == len(randomized),
        "row_order": np.array_equal(
            observed["_original_row_id"].to_numpy(copy=False),
            randomized["_original_row_id"].to_numpy(copy=False),
        ),
        "entity_sequence": np.array_equal(
            observed[ENTITY_COL].cat.codes.to_numpy(copy=False),
            randomized[ENTITY_COL].cat.codes.to_numpy(copy=False),
        ),
        "positive_duration": bool(
            (randomized[DURATION_COL] > 0).all()
        ),
        "nonnegative_offline": bool(
            (
                randomized["_offline_seconds"]
                .dropna()
                >= 0
            ).all()
        ),
        "valid_times": bool(
            (
                randomized[END_COL]
                >= randomized[START_COL]
            ).all()
        ),
    }

    print("\nCASE 2 GUARDRAILS")
    for name, passed in checks.items():
        print(f"  {name:<25}: {passed}")

    failed = [
        name for name, passed in checks.items()
        if not passed
    ]

    if failed:
        raise AssertionError(
            f"Case 2 guardrails failed: {failed}"
        )


def print_permutation_spread(results: list[dict], case_label: str) -> None:
    """Print variation in key outputs accumulated so far."""
    if not results:
        return
    frame = pd.DataFrame(results)
    cols = [
        "mean_breadth",
        "mean_depth",
        "beta_breadth",
        "beta_log_total_active",
    ]
    available = [col for col in cols if col in frame.columns]
    summary = frame[available].agg(["mean", "std", "min", "max"]).T
    print(f"\n{case_label} ACCUMULATED PERMUTATION SPREAD")
    print(summary.round(6).to_string())


# =============================================================
# NULL SUMMARY
# =============================================================

def summarize_null(
    null_df: pd.DataFrame,
    observed_beta: float,
    case_label: str,
) -> dict:
    null_beta = pd.to_numeric(
        null_df.get(
            "beta_breadth",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).dropna().to_numpy()

    if len(null_beta) == 0:
        return {
            "case": case_label,
            "n_permutations": 0,
            "observed_beta": observed_beta,
            "null_mean": np.nan,
            "null_sd": np.nan,
            "null_min": np.nan,
            "null_max": np.nan,
            "z_score": np.nan,
            "p_one_sided_negative": np.nan,
            "p_two_sided": np.nan,
        }

    null_mean = float(null_beta.mean())
    null_sd = (
        float(null_beta.std(ddof=1))
        if len(null_beta) >= 2
        else np.nan
    )

    z_score = (
        (observed_beta - null_mean) / null_sd
        if pd.notna(null_sd) and null_sd > 0
        else np.nan
    )

    p_one_sided_negative = (
        np.sum(null_beta <= observed_beta) + 1
    ) / (len(null_beta) + 1)

    observed_deviation = abs(
        observed_beta - null_mean
    )

    p_two_sided = (
        np.sum(
            abs(null_beta - null_mean)
            >= observed_deviation
        )
        + 1
    ) / (len(null_beta) + 1)

    return {
        "case": case_label,
        "n_permutations": len(null_beta),
        "observed_beta": observed_beta,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "null_min": float(null_beta.min()),
        "null_max": float(null_beta.max()),
        "z_score": z_score,
        "p_one_sided_negative": p_one_sided_negative,
        "p_two_sided": p_two_sided,
    }


# =============================================================
# MAIN
# =============================================================

def main() -> None:
    df_null = prepare_data(DATA_PATH)
    add_offline_durations(df_null)

    print("\n" + "=" * 72)
    print("OBSERVED ANALYSIS")
    print("=" * 72)
    observed_results, observed_sessions, observed_episodes = (
        run_complete_pipeline(df_null, label="observed")
    )
    for depth_col in DEPTH_DEFINITIONS:
        if observed_results[depth_col] is None:
            raise RuntimeError(
                f"The observed model could not be fitted for {depth_col}."
            )
        print(f"\n--- observed [{depth_col}] ---")
        print(pd.Series(observed_results[depth_col]).to_string())

    print("\nOBSERVED DATA STRUCTURE")
    print(f"  merged episodes          : {len(observed_episodes):,}")
    print(f"  retained sessions        : {len(observed_sessions):,}")
    print(f"  mean episode count       : {observed_sessions['episode_count'].mean():.3f}")
    print(f"  mean breadth             : {observed_sessions['breadth'].mean():.3f}")
    for depth_col in DEPTH_DEFINITIONS:
        print(f"  mean {depth_col:<12}    : {observed_sessions[depth_col].mean():.3f}")
    print(f"  mean total active        : {observed_sessions['total_active'].mean():.3f}")

    observed_beta_by_def = {
        depth_col: observed_results[depth_col]["beta_breadth"]
        for depth_col in DEPTH_DEFINITIONS
    }

    observed_sessions.to_parquet(
        os.path.join(OUTPUT_DIR, "observed_sessions.parquet"), index=False
    )
    observed_episodes.to_parquet(
        os.path.join(OUTPUT_DIR, "observed_episodes.parquet"), index=False
    )

    if RUN_GUARDRAILS:
        rng = np.random.default_rng(BASE_SEED)
        c1 = generate_case1(observed_episodes, rng)
        check_case1(observed_episodes, c1)
        del c1
        rng = np.random.default_rng(BASE_SEED + 1)
        c2 = generate_case2(df_null, rng)
        check_case2(df_null, c2)
        del c2
        rng = np.random.default_rng(BASE_SEED + 2)
        c3 = generate_case3(df_null, rng)
        assert len(c3) == len(df_null)
        assert (c3[DURATION_COL] > 0).all()
        assert (c3[END_COL] >= c3[START_COL]).all()
        del c3
        gc.collect()

    # results structure: all_case_results[case_name][depth_col] -> list of dicts
    all_case_results: dict[str, dict[str, list[dict]]] = {
        "case1": {d: [] for d in DEPTH_DEFINITIONS},
        "case2": {d: [] for d in DEPTH_DEFINITIONS},
        "case3": {d: [] for d in DEPTH_DEFINITIONS},
    }

    # ---------------------------------------------------------
    # Case 1: fixed episodes, labels shuffled.
    # One reconstruction per permutation; both depth definitions
    # fit off the same resulting session table.
    # ---------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"CASE 1: FIXED EPISODES, LABELS SHUFFLED, {N_PERMUTATIONS} PERMUTATIONS")
    print("=" * 72)
    for permutation in range(N_PERMUTATIONS):
        seed = BASE_SEED + 10_000 + permutation
        rng = np.random.default_rng(seed)
        randomized_episodes = generate_case1(observed_episodes, rng)
        sessions = compute_session_metrics_from_episodes(
            randomized_episodes, BREADTH_THRESHOLD_SECONDS
        )
        results_by_def = compute_h1_all(
            sessions, DEPTH_DEFINITIONS, label=f"case1_{permutation:04d}"
        )
        line_parts = [f"Case 1 | {permutation + 1:>4}/{N_PERMUTATIONS}"]
        for depth_col in DEPTH_DEFINITIONS:
            result = results_by_def[depth_col]
            if result is not None:
                result.update({
                    "null_case": "case1_fixed_episodes",
                    "permutation": permutation,
                    "seed": seed,
                })
                all_case_results["case1"][depth_col].append(result)
                line_parts.append(
                    f"[{depth_col}] beta={result['beta_breadth']:>9.5f}"
                )
        print(" | ".join(line_parts))
        del sessions, randomized_episodes, results_by_def
        gc.collect()

    for depth_col in DEPTH_DEFINITIONS:
        print_permutation_spread(
            all_case_results["case1"][depth_col], f"CASE 1 [{depth_col}]"
        )

    # ---------------------------------------------------------
    # Cases 2 and 3: rebuild sessions from randomized record-level traces.
    # One reconstruction per permutation (the expensive part); both
    # depth definitions fit off the same resulting session table.
    # ---------------------------------------------------------
    for case_number, generator, seed_offset, case_name in [
        (2, generate_case2, 20_000, "case2_timing_randomized"),
        (3, generate_case3, 30_000, "case3_both_randomized"),
    ]:
        print("\n" + "=" * 72)
        print(f"CASE {case_number}: {N_PERMUTATIONS} PERMUTATIONS")
        print("=" * 72)
        case_key = f"case{case_number}"
        for permutation in range(N_PERMUTATIONS):
            seed = BASE_SEED + seed_offset + permutation
            rng = np.random.default_rng(seed)
            randomized_trace = generator(df_null, rng)
            results_by_def, sessions, episodes = run_complete_pipeline(
                randomized_trace,
                label=f"case{case_number}_{permutation:04d}",
                depth_cols=DEPTH_DEFINITIONS,
            )
            line_parts = [f"Case {case_number} | {permutation + 1:>4}/{N_PERMUTATIONS}"]
            for depth_col in DEPTH_DEFINITIONS:
                result = results_by_def[depth_col]
                if result is not None:
                    result.update({
                        "null_case": case_name,
                        "permutation": permutation,
                        "seed": seed,
                    })
                    all_case_results[case_key][depth_col].append(result)
                    line_parts.append(
                        f"[{depth_col}] beta={result['beta_breadth']:>9.5f}"
                    )
            print(" | ".join(line_parts))
            del sessions, episodes, randomized_trace, results_by_def
            gc.collect()

        for depth_col in DEPTH_DEFINITIONS:
            results = all_case_results[case_key][depth_col]
            pd.DataFrame(results).to_csv(
                os.path.join(
                    OUTPUT_DIR,
                    f"case{case_number}_{depth_col}_permutation_results.csv",
                ),
                index=False,
            )
            print_permutation_spread(
                results, f"CASE {case_number} [{depth_col}]"
            )

    # ---------------------------------------------------------
    # Null summary: one row per (case, depth definition) combination.
    # ---------------------------------------------------------
    case_labels = {
        "case1": "Case 1: fixed episodes, labels randomized",
        "case2": "Case 2: durations and gaps randomized",
        "case3": "Case 3: labels, durations, and gaps randomized",
    }

    summary_rows = []
    for case_key, case_label in case_labels.items():
        for depth_col in DEPTH_DEFINITIONS:
            null_df = pd.DataFrame(all_case_results[case_key][depth_col])
            row = summarize_null(
                null_df,
                observed_beta_by_def[depth_col],
                f"{case_label} [{depth_col}]",
            )
            row["depth_definition"] = depth_col
            row["null_case_key"] = case_key
            summary_rows.append(row)

    null_summary = pd.DataFrame(summary_rows)

    print("\n" + "=" * 72)
    print("NULL-MODEL SUMMARY (ALL CASES x ALL DEPTH DEFINITIONS)")
    print("=" * 72)
    print(null_summary.round(6).to_string(index=False))

    null_summary.to_csv(
        os.path.join(OUTPUT_DIR, "null_summary_all_depth_definitions.csv"),
        index=False,
    )

    print("\nSaved outputs to:")
    print(os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()