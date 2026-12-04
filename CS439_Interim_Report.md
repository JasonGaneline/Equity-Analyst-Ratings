# Do Sell-Side Equity Analyst Ratings Predict or Follow Stock Price Movements?

**CS439 Interim Report by Jason Ganeline and Jonathan Dereka, Fall 2026**

## 1. Project overview

Wall Street sell-side analysts publish buy/hold/sell ratings and price targets meant to project future returns, but it is unclear whether they anticipate price movements or react to moves that have already happened. We test whether upgrades, downgrades, and price-target revisions are more strongly associated with a stock's returns **before** the report (following) or **after** it (predicting), overall and across hyperscalers, AI hardware suppliers, and software companies. The answer matters because retail investors who treat a new upgrade as an independent forecast may be misled if upgrades mostly trail prior gains.

Since the proposal, we have left the research question itself unchanged, but we have refined the design. We settled the universe at 36 tickers (not about 50), we confirmed Yahoo Finance as our sole data source, we defined event day 0 from report timestamps, and we collapsed same-day reports into single stock-day events. We also replaced the earlier assumption of complete +60-day windows with dynamic as-of cutoffs, because recent post-report prices do not yet exist.

Jason owns daily prices, session matching, and returns, and he leads Experiment 2. Jonathan owns analyst reports, deduplication, and label standardization, and he leads Experiment 1. We share data-quality review, figures, and writing.

## 2. Data

**Sources and access:** We pulled analyst actions from Yahoo Finance via the `yfinance` Python library (`Ticker.upgrades_downgrades`), and we pulled daily adjusted closes plus the S&P 500 (SPY) calendar from `Ticker.history(auto_adjust=True)`. Both sources are free and require no API key. We coded Finnhub and Benzinga-via-Massive probes in `verify_analyst_data.py`, but we did not run them because we had no keys. Our access limits include Yahoo history depth and rate limits, daily (not intraday) price granularity in Week 2, and single-source dependence. If Yahoo changes its feed, we will fall back to the archived CSVs in `data_check/`.

**Size and structure:** Our raw Yahoo pull contains 22,568 reports across 36 tickers (9 columns: timestamp, firm, prior/new rating, action, price-target action, prior/new target, and ticker). After we restricted the sample to 2023-01-01 through 2026-10-31 and deduplicated it, our cleaned file holds 12,907 actions. We collapsed directional reports to one row per stock-day, which yields 4,576 event-days. Our price panel holds 36,445 ticker-days (36 tickers plus SPY, 985 trading sessions, 2023-01-03 to 2026-12-04). The unit of observation therefore differs by layer in our data: one report for actions, one stock-day for events, and one ticker-day for prices.

| Layer | Rows | Unit |
|---|---|---|
| Raw Yahoo reports | 22,568 | One analyst report |
| Cleaned actions (2023–2026 window) | 12,907 | One analyst report |
| Directional event-days | 4,576 | One stock on one event day |
| Daily prices | 36,445 | One ticker on one trading day |

**Key variables and targets:** In Experiment 1, we predict the directional label (+1 positive / −1 negative, excluding 0) from pre-report returns. In Experiment 2, we predict the sign of the post-report return (+10/+30/+60 sessions). Our key inputs are pre/post returns, the percentage price-target change (`pt_chg`), pre-window volatility (`vol_pre30`), session bucket (pre-market/intraday/after-close), and business group.

**Data quality issues and handling:** We found price targets with both new and prior values for 88.9% of our actions. The remaining ~11%, which are mostly initiations with no prior target (including 1,327 missing prior ratings), we keep in an audit file and never impute. They can only enter our analysis through a rating change. We excluded direction-0 actions (2,624, 20.3%) from our event sample. Our classes are imbalanced (7,364 bullish versus 2,919 bearish directional actions), which is why we report per-class F1 alongside accuracy.

Our timestamps are complete (0 date-only rows in the window), but 48.2% of our reports are intraday, so we cannot separate same-day cause from forecast with daily prices. Our coverage is also dense (median 2 sessions to the neighboring event), so most of our windows overlap. Finally, our post windows for recent events are incomplete because our price as-of date is 2026-12-04. The last complete event-days in our data are 2026-11-19 (+10), 2026-10-22 (+30), and 2026-09-10 (+60), and we flag incomplete windows rather than fill them.

**Ethics, privacy, and bias:** We handle no personal data, because our data are public, firm-level analyst actions and there is therefore no consent or privacy concern for us. Collection bias is our main concern. Our universe overweights large-cap technology names with heavy Yahoo coverage, we selected it by business type as of January 2023, and it inherits any survivorship or coverage bias in the Yahoo feed. Our results are associational, not causal, and they are not investment advice. Our standardized bullish/neutral/bearish tiers collapse firm-specific rating scales for description only, and we do not treat absolute levels as comparable across firms.

## 3. Exploratory data analysis

**Figure 1 — Sign-adjusted before/after means by group and horizon.**

![Sign-adjusted before/after means by group](data_check/figures/sign_before_after_by_group.png)

In our EDA, sign-adjusted pre-report returns dwarf post-report returns at every horizon. For all groups at 60 days, we measured +24.3% pre versus +2.7% post (n=4,136 events with complete windows), with the strongest pre-move for AI hardware (+32.2%) and the weakest for hyperscalers (+14.3%). Our results descriptively support the lag hypothesis, since analysts appear to follow large prior moves. However, without confidence intervals, we treat this as a pattern to test rather than a finding.

**Figure 2 — Signed cumulative return paths around event day 0.**

![Signed cumulative paths by group](data_check/figures/signed_cumulative_paths_by_group.png)

In our plots, signed paths rise steeply before day 0 and flatten afterward. Software even drifts slightly negative after reports at longer horizons. We take away that most of the directional move happens before the report lands, which is exactly the before/after contrast our formal analysis will quantify.

**Figure 3 — Gap to the nearest neighboring event for the same ticker.**

![Gap to nearest neighboring event](data_check/figures/gap_distribution.png)

We found a median gap of only 2 sessions, 27.4% multi-report days, and just 49 events with no neighbor within ±60 sessions on either side, so overlapping windows are pervasive in our data. The red flag for our plan is that naive event counts would overstate the evidence. We must therefore collapse same-day reports and use horizon-matched clean cuts with ticker-clustered errors in all later inference.

Additional summary statistics frame our sample. Our action mix is dominated by maintains (9,846) and reiterates (1,888), with 748 true upgrades/downgrades (411 up, 337 down). Sessions in our data are 49.4% pre-market, 48.2% intraday, and 2.5% after-close. Both-complete return windows cover 4,528 events at 10 days, 4,407 at 30 days, and 4,136 at 60 days, out of our 4,576 total events.

## 4. Methods (planned and in progress)

**Event-study comparison:** For each stock-day event, we compute sign-adjusted pre- and post-report returns over 10, 30, and 60 trading sessions, with the 30-day window as our primary comparison. We will average the before-minus-after difference overall and by business group, and we will plot cumulative signed returns from −60 to +60 with confidence intervals. We chose this design because it directly matches the follow-versus-predict question. We will cluster standard errors by ticker, and our robustness will use horizon-matched clean-before/clean-after subsets (no neighboring event within the studied window on the relevant side) plus session splits, because strict ±60 isolation yields zero events.

**Machine-learning experiments:** In Experiment 1, we use logistic regression and random forest to predict the directional label (+1/−1) from 10/30/60-day pre-report returns. In Experiment 2, we predict the sign of the post-report return (+10/+30/+60, excluding zero returns) twice: first from pre-report returns alone, and then with the analyst action and percentage target change added. The second comparison tests whether analyst information adds predictive value beyond recent price movements for us. We will also compare both experiments across the three business groups and, for Experiment 2, after quarterly earnings.

**Baselines and metrics:** We benchmark Experiment 1 against a majority-class guess, which always predicts the more common label. Experiment 2's baseline is our price-only model, and we require the analyst-augmented model to beat it on the same later reports. We report accuracy and per-class F1 because bullish events dominate our sample and accuracy alone would reward trivial majority predictions.

**Validation and leakage control:** We train our models on earlier reports and test on later reports (chronological split, no random shuffle), which preserves the time ordering that our research question requires. Our pre-report features use only prices on or before `event_day`, and our post returns are outcomes only. We roll after-close reports to the next session, so day 0 is the first close that could reflect the news. We compute same-day clustering, overlap flags, and completeness flags before any modeling, so no future information enters our features.

## 5. Preliminary results

We have not run any formal significance tests and no ML or baseline scores yet, because those are Weeks 3–4 work for us. Our honest preliminary output is descriptive EDA only. We measured sign-adjusted pre-report means of +5.4% (10-day), +14.0% (30-day), and +24.3% (60-day), versus post-report means of +0.4%, +1.2%, and +2.7%. We found the largest pre-moves for AI hardware and near-zero to slightly negative post-means for software.

These patterns suggest to us that the lag hypothesis is worth testing formally. They also prioritize our next steps: (1) before/after tests with confidence intervals, (2) majority and price-only baselines, (3) analyst-augmented models, and (4) intraday/overlap sensitivity checks. We do not claim any predictive result at this stage.

## 6. Progress against the plan

**Done (Weeks 1–2):** In Week 1, we verified data access with `verify_analyst_data.py` and confirmed that Yahoo suffices for our full ratings-plus-targets design. In Week 2, we completed analyst finalization (`finalize_analyst.py`), the price pipeline (`build_prices.py`), event-return features (`build_returns.py`), overlap flags, EDA (`eda_week2.py`), and documentation (`README.md`). We reran and validated all Week 2 outputs end-to-end.

**In progress:** We are continuing report writing from this interim draft, and we have frozen the Week 2 outputs as our analysis input.

**Not started:** We have not started Weeks 3–4 formal tests, cumulative plots with intervals, both ML experiments with baselines, group/earnings splits, and the final reproducibility and report.

**Changes from the proposal and why:** Our universe has 36 tickers instead of about 50 because of data-check scope. We use Yahoo only instead of Finnhub/Benzinga because free access sufficed for us, as shown by 88.9% dual-target coverage. We use horizon-matched overlap handling instead of strict ±60 isolation because the strict rule yields zero events. We use dynamic as-of cutoffs instead of assumed complete +60 windows because Q1 2027 prices do not exist on 2026-12-04.

## 7. Challenges and risks

- **Yahoo outage or feed change:** If Yahoo goes down or changes its feed, we will work from our archived `data_check/` CSVs with rerunnable scripts. We would use a paid feed only as a last resort.
- **As-of truncation:** Our recent post-30/60 windows are incomplete. We will re-pull prices in late Jan 2027 when late-October +60 windows mature, or we will disclose our truncated sample with its cutoff dates.
- **Sparse price targets:** If target revisions prove too sparse in any subgroup, we will fall back to our upgrade/downgrade-only design (748 true rating changes).
- **Overlap and low clean-sample power:** Only 49 of our events are clean at ±60 one-sided. We will therefore use full-sample inference with ticker-clustered errors plus one-sided clean cuts, and we will report them transparently.
- **Intraday ambiguity:** Nearly half of our reports are intraday, so day 0 cause versus forecast is confounded for us. We will run session-split sensitivity analyses (pre-market versus intraday versus after-close) and emphasize multi-day windows.
- **Timeline risk:** Our Weeks 3–4 analysis time could be squeezed by late data shifts. We protect that time by freezing our Week 2 outputs now, and we will write from this draft in parallel.

## 8. Remaining plan

**Weeks 3–4 (analysis):** In Weeks 3–4, we will run formal before/after tests with confidence intervals and cumulative-return plots. Jonathan will lead Experiment 1 and Jason will lead Experiment 2, and we will both run majority and price-only baselines with chronological evaluation. We will report accuracy/F1 by class, compare business groups and earnings periods, and run overlap/session sensitivity analyses.

**Final week (reproduce and write):** In the final week, we will re-pull prices if the +60 buffer has matured (late Jan 2027 checkpoint). We will reproduce every result end-to-end from raw downloads, finalize figures, and write our final report. Jason will own prices, returns, and Experiment 2. Jonathan will own analyst data, labels, and Experiment 1. We both own tests, figures, and writing. We will confirm exact calendar dates against the course deadline at approval, and the relative week ordering above is our commitment.
