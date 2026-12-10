# Do Sell-Side Equity Analyst Ratings Predict or Follow Stock Price Movements?

**CS439 Introduction to Data Science — Final Project Report**  
**Jason Ganeline and Jonathan Dereka**  
**Fall 2026**

---

## 1. Abstract

Wall Street analysts regularly upgrade stocks, downgrade stocks, and change their price targets. Investors often treat those reports as predictions about where prices will go next. During the recent AI boom, though, we kept noticing something different: upgrades and higher targets often showed up *after* a stock had already risen, and cuts often showed up *after* a stock had already fallen.

This project asks a simple question for 36 AI-related stocks from 2023 through late 2026: **do analyst ratings predict future price moves, or do they mostly follow moves that already happened?**

We collected analyst reports and daily stock prices from Yahoo Finance, then ran three analyses:

1. **Before-vs-after comparison:** for each upgrade/downgrade-style event, compare how much the stock moved in the same direction as the report *before* the report versus *after* it.
2. **Experiment 1:** can recent past returns tell us whether the next analyst action will be positive or negative?
3. **Experiment 2:** does knowing the analyst action help us predict whether the stock goes up or down afterward?

The main finding is clear. Stocks move much more in the report’s direction **before** the report than after it. At our main 30-trading-day window, that gap is about **12.9 percentage points**, and the confidence interval does not include zero. Past returns also predict the next rating fairly well (about **83%** accuracy). But using the rating to predict the next price move barely beats a coin flip (best accuracy about **51%**). Overall, the evidence points more toward **following** than **predicting**.

---

## 2. How We Came Up With Our Project Idea

When Jonathan and I first started brainstorming ideas for our Intro to Data Science project, we knew we wanted to do something related to the stock market. We were both interested in finance and how data science and machine learning could be used to analyze market behavior, but we were not exactly sure what question we wanted to investigate. Initially, we considered more traditional ideas like predicting stock prices using historical data or examining how economic indicators affect stock performance.

As we discussed different possibilities, we started thinking about the recent AI boom and how stocks associated with artificial intelligence had experienced significant price movements. One thing that stood out to us was how Wall Street analysts seemed to respond to those movements. During periods when AI-related stocks were rallying, analysts frequently raised their price targets and maintained positive ratings. However, when some of those stocks began declining, analysts appeared to lower their targets only after prices had already fallen.

This led us to question how useful these analyst recommendations actually were. If analysts continuously raise their price targets as stocks rise and lower them after stocks fall, are they really predicting where prices will go, or are they simply reacting to what has already happened?

That question became the foundation of our project. Rather than building another model that simply tries to predict stock prices, we wanted to investigate whether professional analysts themselves provide information that can help predict future stock performance.

We also realized that the AI industry offered an interesting opportunity to compare different types of companies. We decided to focus on three categories: hyperscalers like Microsoft and Amazon, AI hardware suppliers like NVIDIA and AMD, and software companies like Salesforce and Adobe. We wanted to see whether analysts behaved differently across these groups, especially given how differently they were affected by the growth of AI.

From there, we developed our main research question: **Do sell-side equity analyst ratings predict or follow stock price movements?**

To investigate this, we proposed collecting historical analyst upgrades, downgrades, and price-target revisions alongside stock price data from 2023 through 2026. By comparing stock performance before and after each analyst report, we could evaluate whether recommendations were more closely associated with past performance or future returns. We also planned to use logistic regression and random forests to test whether analyst recommendations actually improve our ability to predict stock movements.

Ultimately, what started as a general interest in applying data science to the stock market turned into a more specific question about the predictive value of Wall Street research. We liked this direction because it allowed us to combine financial markets, statistical analysis, and machine learning while investigating something we had personally noticed during the AI boom.

---

## 3. What We Set Out to Learn

### 3.1 Research questions

1. **Main question:** When an analyst upgrades, downgrades, or changes a price target, is the stock’s move more closely tied to what happened *before* the report or *after* it?
2. **Group comparison:** Does that pattern look different for hyperscalers, AI hardware companies, and software companies?
3. **Machine-learning checks:**
   - Can recent stock performance predict whether the next analyst action is positive or negative?
   - Does adding the analyst action help predict whether the stock rises or falls afterward?

### 3.2 What we expected

- Stocks would already have moved in the report’s direction **before** the report more than after it (ratings follow prices).
- That “late” pattern would be strongest for AI hardware names and weakest for hyperscalers.
- Past returns would help predict the next rating.
- Ratings would only weakly help predict future up/down moves.

Why this matters: if ratings mostly confirm what the market already did, then treating every upgrade as a fresh forecast can be misleading.

---

## 4. How the Project Unfolded

**1. Proposal.** We started with a broad interest in AI stocks, then narrowed it to a before-versus-after design. We first considered about 50 companies and ended with **36** that had cleaner coverage across our three groups. We chose look-back and look-ahead windows of **10, 30, and 60 trading days**, with 30 days as the main window.

**2. Responding to Wenyi’s feedback.** After our proposal was approved, Wenyi flagged two practical risks: (1) we needed to prove we could get enough historical analyst actions—including timestamps and target revisions—without hitting a paid-data wall, with a workable fallback based on upgrades/downgrades; and (2) we needed to handle overlapping event windows and multiple reports on the same stock/day so a few clustered events would not overstate the evidence.

We checked this immediately using free Yahoo Finance data and replied with concrete coverage numbers: roughly **12,900** cleaned actions in our window, about **750** true upgrades/downgrades, about **89%** of cleaned rows with both new and prior price targets (so target revisions were usable), and usable timestamps. That confirmed we could proceed without buying data. Our fallback was exactly the upgrades/downgrades-plus-target-revision path Yahoo already provided, rather than relying on a paid terminal feed.

For the clustering concern, we proposed collapsing every set of reports on the same stock and trading session into **one stock–day event**, while still keeping counts of positive vs negative reports and a **mixed** flag when both appear on the same day. That way, one day’s return is not counted once for every broker that wrote that day. Wenyi confirmed that the dataset size and coverage sounded sufficient and that this same-day collapsing plan addressed the main concern, and told us we were good to proceed.

In the final analysis we went one step further on the overlap issue Wenyi raised: beyond same-day collapsing, we used stock-level clustered confidence intervals (so repeated events on NVIDIA, for example, do not pretend to be fully independent) and also re-ran the before-vs-after comparison on cleaner subsets with less crowding in the before or after window. Those steps reduced the risk that dense event clusters would exaggerate the result.

**3. Getting usable data.** We pulled analyst actions and daily prices from Yahoo Finance. A lot of early work was practical cleanup: inconsistent rating labels, missing price targets, report timing (before the open, during the day, or after the close), and matching each report to the correct trading day. We also saved a frozen copy of the cleaned CSVs in `datasets/` so graders can rerun everything offline with no API keys.

**4. Exploring the data.** We looked at coverage by group, how often multiple reports land on the same day, and how close events are to each other. Two issues stood out: popular stocks get reports very often (so windows overlap), and late events do not always have a full 30- or 60-day future window because prices end on December 4, 2026.

**5. Final analysis.** We ran the before-vs-after study with statistical tests, then Experiment 1 and Experiment 2. Everything is wrapped in one command, `python run_analysis.py`, which rebuilds the tables and figures from the frozen data.

---

## 5. Data: What We Used and How We Cleaned It

### 5.1 Sources

| Source | What it gave us | Time range |
|---|---|---|
| Yahoo Finance analyst history | Firm name, upgrade/downgrade action, old/new rating, price targets, timestamps | Reports from **Jan 1, 2023 to Oct 31, 2026** |
| Yahoo Finance daily prices | Adjusted closing prices for 36 stocks plus SPY | Prices through **Dec 4, 2026** |

The graded analysis only needs the frozen files in `datasets/`. Live Yahoo downloads are optional and only needed if someone wants to rebuild those files from scratch.

### 5.2 Companies we studied

- **Hyperscalers (4):** MSFT, GOOGL, AMZN, META  
- **AI hardware (16):** NVDA, AMD, AVGO, MU, MRVL, TSM, AMAT, LRCX, KLAC, QCOM, INTC, ANET, SMCI, DELL, VRT, CSCO  
- **Software (16):** CRM, NOW, ADBE, SNOW, WDAY, INTU, DDOG, MDB, TEAM, HUBS, ZS, CRWD, PANW, OKTA, PLTR, ORCL  

We use SPY as a market reference and as the shared trading calendar.

### 5.3 Turning raw reports into events

Yahoo’s raw history had **22,568** rows. After keeping only our study window and cleaning fields, **12,907** actions remained.

We then labeled each report as positive, negative, or neither:

1. If it was an upgrade or downgrade, that decides the direction.
2. If not, we use whether the price target went up or down.
3. If neither is clear, we call it non-directional.

About **2,624** reports (20.3%) were non-directional. We kept them for checking, but left them out of the main analysis.

Next we assigned each report to a trading day. Reports before the open or during the day count for that same day. Reports after the close count for the next trading day. If several brokers commented on the same stock on the same day, we combined them into **one stock-day event**—the approach we described to Wenyi so one day’s return would not be counted once per broker. For each of those days we stored how many positive and negative reports there were, a mixed flag when both appeared, the median price-target change, and the overall net direction. That left us with **4,576** directional event days.

### 5.4 Measuring price moves around each event

Around every event, we measured how much the stock moved over the previous 10, 30, and 60 trading days, and over the next 10, 30, and 60 trading days.

One important detail: we **flip the sign for downgrades**. That way, a positive number always means “the stock moved in the same direction as the analyst action.” For an upgrade, a rising stock counts as positive. For a downgrade, a falling stock also counts as positive. This lets us ask one clean question: did the market already move *with* the report before it came out?

A few data-quality checks:

- Both old and new price targets were available for **88.9%** of cleaned reports.
- About half the reports arrived before the open (**49.4%**), about half during the day (**48.2%**), and only **2.5%** after the close.
- **27.4%** of event days had more than one report; **6.0%** had mixed positive and negative reports.
- The median gap between neighboring events for the same stock was only **2 trading days**, so overlap is common.

If an event did not have enough price history before it or enough future prices after it, we dropped that event from that specific window instead of guessing missing values.

---

## 6. What We Saw in Exploration

Exploration was meant to guide the final methods, not to claim final proof.

Software companies produced the most reports and event days, then AI hardware, then hyperscalers. It was also common to see more than one report on the same stock on the same day.

Even before formal tests, the before-vs-after pattern was already visible:

| Window | Average move *before* (same direction as report) | Average move *after* |
|---|---:|---:|
| 10 trading days | 5.4% | 0.4% |
| 30 trading days | 14.0% | 1.2% |
| 60 trading days | 24.3% | 2.7% |

In plain terms: by the time the report shows up, a lot of the move has already happened. Because events are packed close together, we also knew we could not treat every event as fully independent. That is why the final study uses stock-level clustered confidence intervals and also rechecks the result on “cleaner” subsets with less overlap.

![Before vs after returns by window length](../results/figures/event_study_before_after.png)

*Figure 1. Average same-direction stock moves before versus after analyst events at 10, 30, and 60 trading days.*

![Cumulative paths around the event](../results/figures/signed_cumulative_paths_ci.png)

*Figure 2. Average cumulative same-direction path from 60 days before the event to 60 days after, by company group, with confidence bands.*

More exploratory charts (report counts per day, gaps between events, and group paths) are in `data_check/figures/`.

---

## 7. Methods: What We Did and Why

We used three pieces that answer the same big question from different angles.

### 7.1 Before-vs-after study (do ratings follow or lead?)

For each event and each window length, we compute:

**difference = (same-direction move before the report) − (same-direction move after the report)**

If that difference is positive on average, the stock moved more *with* the report before it came out than afterward. That supports the “ratings follow prices” story.

We focus on the **30-day** window, and also report 10- and 60-day results. To judge uncertainty, we use 95% confidence intervals that account for repeated events within the same stock. We also redo the comparison:

- separately for hyperscalers, hardware, and software
- on cleaner samples where neighboring events do not crowd the before or after window as much

### 7.2 Experiment 1 — Can past prices predict the rating?

Here the question is: if we only look at how the stock performed recently, can we guess whether the next analyst day will be positive or negative?

- **What we predict:** positive action vs negative action
- **What we use as inputs:** returns over the past 10, 30, and 60 trading days
- **How we split the data:** by time, not randomly. We train on earlier events (before Dec 5, 2025) and test on later ones (2,988 train events; 1,283 test events). This is closer to how a real forecast would work.
- **Models we compare:**
  - a simple baseline that always guesses the more common class
  - logistic regression (a linear model)
  - random forest (a more flexible tree-based model)
- **How we score them:** overall accuracy, plus how well they do on both positive and negative actions

If past prices strongly predict the rating, that is more evidence that analysts are reacting to what already happened.

### 7.3 Experiment 2 — Do ratings help predict future up/down moves?

Now we flip the question: after the report, does the stock go up or down?

- **What we predict:** whether the future return is positive or negative over the next 10, 30, or 60 days
- **Two versions of the model:**
  - **Price-only:** recent past returns
  - **Price + analyst info:** the same past returns, plus whether the analyst action was positive/negative and how much the price target changed
- **Split:** again by time, with an extra safeguard so a training example’s future window does not spill into the test period
- **Same model families and metrics** as Experiment 1

If the analyst information is truly forward-looking, the second version should clearly beat the price-only version.

We included logistic regression because it is easy to interpret, and random forests because they can pick up more complicated patterns. The majority baseline tells us whether either model is doing better than a lazy guess.

---

## 8. Results

### 8.1 Before-vs-after study

**Main result (30 trading days):** across **4,335** events in **36** stocks, the average same-direction move was **14.0% before** the report and only **1.2% after** it. The gap is **12.9 percentage points**. The 95% confidence interval is about **11.0% to 14.7%**, so the gap is not a fluke.

| Window | Number of events | Avg before | Avg after | Gap (before − after) | 95% CI for the gap |
|---|---:|---:|---:|---:|---|
| 10 days | 4,449 | 5.4% | 0.4% | 5.0% | 4.3% to 5.7% |
| 30 days | 4,335 | 14.0% | 1.2% | 12.9% | 11.0% to 14.7% |
| 60 days | 4,069 | 24.3% | 2.7% | 21.6% | 18.4% to 24.8% |

The longer the window, the larger the “already happened before the report” gap. That fits a story where analysts revise after sustained moves, not where they consistently get ahead of them.

**By company group (30 days):**

| Group | Events | Gap | 95% CI |
|---|---:|---:|---|
| AI hardware | 1,699 | 14.3% | 11.7% to 16.9% |
| Software | 2,010 | 13.5% | 10.9% to 16.2% |
| Hyperscaler | 626 | 6.8% | 6.0% to 7.7% |

All three groups show a positive gap. Hardware has the largest gap and hyperscalers the smallest, which matches what we expected, though software is nearly as strong as hardware.

**Sanity check on cleaner samples:** when we keep only events with less crowding in the before or after window, the gap shrinks but stays positive (about **5.9%** and **7.8%** at 30 days). Sample sizes get much smaller because these stocks are reported on so often, but the direction of the result does not flip.

### 8.2 Experiment 1 — Predicting the next rating from past prices

| Model | Accuracy | How well it finds positive actions | How well it finds negative actions | Average of both |
|---|---:|---:|---:|---:|
| Always-guess-majority baseline | 69.7% | strong on positives only | 0 (never guesses negative) | 0.411 |
| Logistic regression | 82.2% | 0.864 | 0.743 | 0.803 |
| Random forest | **83.1%** | **0.873** | **0.747** | **0.810** |

Both real models beat the lazy baseline by a wide margin. The random forest is especially useful because it does well on both upgrades and downgrades, not just the more common positive class.

Broken out by group, random-forest accuracy stays high: software **84.7%**, AI hardware **83.4%**, hyperscalers **76.4%**.

**Plain-English takeaway:** if a stock has already been rising or falling, we can often guess what kind of analyst report comes next. That is what you would expect if ratings are chasing the market.

### 8.3 Experiment 2 — Predicting future up/down moves

Here is the key random-forest comparison:

| Window | Inputs used | Accuracy | Average score across up/down | Test size |
|---|---|---:|---:|---:|
| 10 days | Past prices only | 48.2% | 0.482 | 1,305 |
| 10 days | Past prices + analyst info | 48.4% | 0.484 | 1,305 |
| 30 days | Past prices only | 47.2% | 0.472 | 1,299 |
| 30 days | Past prices + analyst info | **50.9%** | **0.507** | 1,299 |
| 60 days | Past prices only | 51.8% | 0.505 | 1,243 |
| 60 days | Past prices + analyst info | 52.0% | 0.506 | 1,243 |

Future up and down moves are roughly balanced in the test data, so this is not a weirdly one-sided classification problem. It is just a hard one. At 10 days, even always guessing “up” (about **51.4%**) beats the learned models. Analyst information helps the most at 30 days, raising random-forest accuracy by about **3.7 points**, but the result is still close to a coin flip. Logistic regression does not change that conclusion.

**Plain-English takeaway:** once we already know recent prices, knowing the analyst upgrade/downgrade and target change does not give us a reliable edge on where the stock goes next.

---

## 9. Putting It All Together

The three pieces point the same way:

1. **Before-vs-after study:** most of the same-direction move happens *before* the report.
2. **Experiment 1:** those past moves help predict what the report will say.
3. **Experiment 2:** the report does not help much in predicting the next move.

That does **not** mean analysts are useless. They may still summarize company news, affect short-term attention, or matter more around earnings or for thinly covered stocks. Our claim is more specific: for these AI-related names in 2023–2026, the strongest pattern is that ratings **confirm moves that already happened**, not that they reliably forecast the next direction.

The group differences also make sense. Hyperscalers are huge, heavily followed companies, so news may get into the price faster and leave a smaller “late rating” gap. Hardware names went through sharper AI-cycle swings, and target changes often looked like they were catching up. Software falls in between, but still shows a large before-vs-after gap.

---

## 10. Limitations That Remain

Wenyi’s two main concerns—data access and clustered/overlapping events—were the ones we addressed most directly. Even after those fixes, several limitations remain, and they matter for how strongly the results should be read.

**What we resolved well enough to proceed**
- We confirmed free Yahoo coverage was large enough for the project (~12,900 cleaned actions; ~89% with both prior and new price targets; usable timestamps), so we did not need paid data.
- We collapsed multiple same-day reports into one stock–day event, used stock-level clustered intervals, and checked cleaner low-overlap subsets so dense clusters would not automatically inflate the evidence.

**What still limits the study**

- **Yahoo is still not a complete Wall Street terminal.** Free data let us run the project, but some reports may be missing, delayed, or less detailed than Bloomberg/FactSet coverage. That can tilt the sample toward more visible firms and more visible actions.
- **Same-day collapsing helps, but it also loses detail.** Combining brokers into one stock–day event stops us from double-counting one day’s return. It also hides which broker spoke first, how large each broker’s move was within the day, and whether an early report led later ones.
- **Overlap across nearby days is reduced, not eliminated.** Even after collapsing same-day reports, the median gap between neighboring events for the same stock is only about **2 trading days**. Our 10/30/60-day windows still overlap a lot. Clustered confidence intervals and clean-window checks make the inference more honest, but they cannot turn a densely reported stock into a set of fully independent experiments. The clean subsets also get much smaller, so those robustness checks are reassuring in direction but weaker in sample size.
- **Mixed-direction days are simplified.** About **6%** of event days have both positive and negative reports. We keep a mixed flag and a net direction, but that net label can oversimplify a noisy day.
- **The price sample is cut off.** Prices end on Dec 4, 2026, so the newest events do not always have a full +30 or +60 day future window. We drop incomplete windows instead of filling them in, which is safer, but it means later events are underrepresented at longer horizons.
- **Our positive/negative labeling rule is a choice.** Rating upgrades/downgrades override price-target changes. A different rule—for example treating every target raise as positive even when the rating text is ambiguous—could change some labels and therefore some Experiment 1 / Experiment 2 inputs.
- **Scope is narrow.** These results are for 36 AI-related stocks during a specific boom-and-volatility period. They may not hold for banks, energy, small caps, or quieter market regimes.
- **No full trading test.** Experiment 2 is already close to a coin flip, which argues against a simple “buy upgrades / sell downgrades” rule. Still, we did not simulate trades with spreads, market impact, or timing delays, so we are not making a portfolio-performance claim.

In short: we handled the proposal-stage risks Wenyi raised carefully enough to keep the project on solid free data and to reduce double-counting from clustered reports. The remaining limitations mostly concern incomplete vendor coverage, leftover overlap across nearby days, labeling choices, and how far the findings generalize.

---

## 11. How to Reproduce the Results

Everything needed for grading is offline:

```bash
pip install -r requirements.txt
python run_analysis.py
```

You can also open `run_analysis.ipynb` and Run All. That entrypoint checks the frozen files in `datasets/`, then runs the before-vs-after study, Experiment 1, and Experiment 2. It writes tables and figures into `results/` and records PASS/FAIL status. Required packages are listed in `requirements.txt`. Optional scripts under `scripts/` show how we originally built the frozen data, but graders do not need them. A full run marks all three analysis steps as **PASS**.

---

## 12. Individual Contributions

**Jason Ganeline** led collecting and checking daily prices, building the return features, and Experiment 2 (predicting whether the stock goes up or down after the report). He also shared work on the before-vs-after study, figures, the report, and the video.

**Jonathan Dereka** led collecting and cleaning analyst reports, standardizing labels, and Experiment 1 (predicting whether the next action is positive or negative from past returns). He also shared work on the before-vs-after study, figures, the report, and the video.

**Together** we designed the research question, explored the data, handled overlap and missing-window issues, wrote the final report, packaged the reproducible code, and prepared the presentation. Both of us understand the full project, not only our lead pieces. See also `report/CONTRIBUTION_STATEMENT.md`.

---

## 13. Use of AI

We used AI tools (mainly Cursor coding assistants) to move faster, but we stayed responsible for the research design, the interpretation, and the final claims.

**Brainstorming.** After we noticed analyst targets seeming to chase AI-stock rallies, we used AI chats to stress-test whether a follow-versus-predict project was a good fit for CS439, to sharpen the research questions, and to compare a few alternative designs.

**Understanding the data and methods.** AI helped us make sense of Yahoo’s messy raw history: old records outside 2023–2026, inconsistent rating wording, missing targets, report timing, same-day report bunches, and overlapping windows. We used those explanations to choose cleaning rules and statistical checks, not as automatic answers. AI also helped us draft and revise an email to the instructor explaining our data-access approach.

**Coding help.** We used AI while writing and debugging Python for data cleaning, price/return construction, exploration plots, the before-vs-after study, the two machine-learning experiments, and the offline runner. We reviewed suggested code, tested it against our frozen outputs, and changed it when needed.

**Writing help.** AI helped organize the report, turn result files into clearer tables and explanations, and draft this Use of AI section. Section 2 is our own project-origin story. Every number in this report comes from our pipeline and matches the files in `results/`.

**What AI did not do.** AI did not invent our core question for us, decide the company groups without our review, or decide whether the conclusions were justified. We treated AI as a helper for speed and clarity, not as the authority on the findings.

---

## 14. Conclusion

We started with a simple observation from the AI boom: Wall Street targets often seemed to move *after* prices. We then built a reproducible analysis for 36 AI-related stocks. Same-direction moves are much larger before analyst reports than after them; past returns predict the next rating well; and the rating itself does little to predict the next up/down move. In this setting, analyst ratings look much more like **followers of the market** than reliable predictors of what comes next.

Future work could bring in earnings dates, broker reputation, shorter intraday windows, or other market periods. For this project, the main answer is already clear: **analyst ratings primarily follow stock price movements rather than predict them.**

---

## 15. References and Data Acknowledgments

1. Yahoo Finance / `yfinance` — analyst upgrade/downgrade history and daily adjusted closing prices used to build the frozen files in `datasets/`.
2. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research, 2011 — logistic regression and random forest tools.
3. MacKinlay, A. Craig. “Event Studies in Economics and Finance.” *Journal of Economic Literature*, 1997 — classic before/after event-study framing.
4. CS439 Fall 2026 course materials, including the proposal guidelines, interim report guidelines, and final evaluation rubric.

**Data availability.** Analysis inputs are in `datasets/`. Tables and figures can be regenerated into `results/` with `python run_analysis.py`.
