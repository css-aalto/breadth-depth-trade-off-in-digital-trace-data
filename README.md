# The breadth–depth trade-off in everyday online attention allocation

Code for the analyses in

> Belal, M., Oliveira, M., Dash, A., & Kulshrestha, J. *The breadth–depth trade-off in everyday online attention allocation.* (manuscript under review; citation and DOI to be added)

The paper asks whether the trade-off between the number of sources visited in a session (**breadth**) and the length of each visit (**depth**) is steeper in everyday online activity than finite time alone would imply. It uses passively collected desktop-browser and mobile-app traces (about 2 million sessions, 1,103 individuals, seven months in 2023) and replicates the main findings on German and French 2019 data.

## Repository contents

| Path | What it does |
|---|---|
| `gmm_threshold.ipynb` | Estimates the inactivity threshold that separates sessions. It fits a two-component Gaussian mixture to log inter-visit gaps and takes the point where the components are equally likely. Run it for mobile and desktop. The thresholds used throughout are **741 s (desktop)** and **423 s (mobile)**. |
| `breadth_depth_tradeoff_main_result.ipynb` | Main analyses and figures (see the section list below). |
| `null_models/equal_allocation_test.py` | Equal-allocation baseline (depth = total active time / breadth, elasticity −1). Runs desktop and mobile in one pass and writes `case4b_comparison_all.csv`. The "fold" in Fig. 1 is the observed log–log elasticity divided by −1. |
| `null_models/null_1_3_desktop.py`, `null_1_3_mobile.py` | Permutation nulls, SI Section S2. Case 1 shuffles entity labels across fixed episodes within participant. Case 2 keeps entity order but shuffles durations and offline gaps. Case 3 shuffles labels, durations and gaps independently. |
| `additional_results_appendix/` | The same pipeline on the German and French 2019 samples (`*_germany.ipynb`, `*_france.ipynb`), SI Section S8. |

### Sections of `breadth_depth_tradeoff_main_result.ipynb`

1. **Main trade-off.** `log(depth) ~ breadth + log(total active time)`, OLS with participant-clustered standard errors, for median depth (primary) and mean depth. The log–log elasticity version supports Fig. 1.
2. **Within-person models.** One regression per participant with at least 30 sessions.
3. **Activity types.** Shares of active time in nine categories, with "other" as the reference.
   - Depth is modelled overall and at fixed breadth. Breadth uses a negative binomial model, with a Poisson fallback.
   - Benjamini–Hochberg FDR correction is applied within platform and outcome.
   - Also produces the quadrant figure and the category-coefficient figure.
4. **Temporal context.** Daytime versus nighttime and day of week versus Monday.
5. **Within-session trajectory.** Each session is split into three equal elapsed-time thirds, with and without activity-composition controls. Also the opening-category interaction models.
6. **Individual differences.** Person-level regressions on sociodemographics.
7. **Cross-platform persistence.** For people observed on both platforms: rank and Pearson correlations, plus standardised regressions of mobile on desktop in raw and adjusted specifications.

## Data

The data are **not included**. The primary data come from a panel of German internet users recruited through Bilendi GmbH. Participants installed tracking software and gave informed consent. The 2019 German and French data come from a publicly available academic dataset. See the manuscript's Methods and Data Availability statement for access conditions.

The notebooks and scripts expect event-level tables, one row per visit, with these columns:

| Column | Meaning |
|---|---|
| `pid` | Participant identifier |
| `used_at` | Visit start time |
| `end_time` | Visit end time (`End_Time` in the desktop null-model script, as in the original file) |
| `active_seconds` | Active foreground time of the visit |
| `domain` (desktop) or `app_id` (mobile) | The source |

The 2019 files use `start_time`, which the appendix notebooks rename to `used_at`. Activity-category assignments are merged in by the category-session cells of the main notebook; the category mapping itself is described in SI Table S6.

Paths are placeholders (`'xx'`, `'xxx'`, or `Anonymized_data/...`). Edit them at the top of each notebook or script before running.

## Running the code

1. Install the requirements (Python 3, tested versions are not pinned yet):
   ```
   pip install numpy pandas pyarrow scipy statsmodels scikit-learn matplotlib jupyter
   ```
2. Estimate the session thresholds with `gmm_threshold.ipynb`, or use the values above.
3. Set the data paths and run `breadth_depth_tradeoff_main_result.ipynb` from top to bottom. Later cells depend on objects created by earlier ones (`df_desktop`, `df_mobile`, the sessionised tables, `category_results`, `person_desktop`, `person_mobile_apps`). Figures are written to `../Figures/`.
4. For the null models, edit `DATA_PATH`, then run `python null_models/null_1_3_desktop.py` (and `_mobile`). `N_PERMUTATIONS` is set to 50 for speed. Use **999** for final inference. Run `python null_models/equal_allocation_test.py` for the baseline.
5. For the 2019 replications, run the two notebooks in `additional_results_appendix/`.

The full 12 million desktop visits and 14.6 million mobile visits are memory-intensive. The scripts process sessions in chunks, but a machine with plenty of RAM is advisable.

## Key definitions

- **Session.** A new session starts when the gap since the latest earlier visit end exceeds the platform threshold.
- **Breadth.** The number of sources with at least 30 s of active time in the session.
- **Depth.** The median (primary) or mean active duration of qualifying visits.
- **Percentage change per source.** 100 × (exp(β) − 1). For activity shares, β is per unit share, so a 10-percentage-point shift is 100 × (exp(0.1 β) − 1).
- **Multiple testing.** BH/FDR within the stated families, with q < 0.05.

## License

MIT. See `LICENSE`.

## Contact

Mohammad Belal, Aalto University (mohammad.belal@aalto.fi)
