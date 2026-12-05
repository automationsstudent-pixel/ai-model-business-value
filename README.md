# Which AI Model Is Worth Paying For?

**Comparing AI models by business value: quality, reliability, speed and cost (December 2026)**

There's a new "best AI model" every few weeks. For a business, the useful question isn't which model is the smartest. It's which one is worth paying for, for the work the team actually does.

This project compares 51 current AI models for four types of business users, using two independent data sources: benchmark tests and real user votes.

![Only 8 of 50 models give the best quality for their price](outputs/figures/2_value_frontier_scatter.png)

## Key findings

- **Only 8 of 50 models are on the "best value" line.** Every other model is beaten by one that is both cheaper and better. The sweet spot is about $1-4 per task. Going from $4 to $26.54 per task buys only 3 more points of quality.
- **The #1 model with users isn't the best value for anyone.** Gemini 4 Carbon leads the LMArena leaderboard, but it isn't in the top 5 for any of the four user types. It's expensive, slow and has the least evidence behind its rating.
- **The top models are getting closer together.** The gap between the #1 and #10 model dropped from about 70 to 25 rating points since 2024. Paying extra for "the best" buys less and less.
- **The leader changes about once a month.** The #1 model changed 26 times in 27 months, so it's worth building systems that can switch models easily.
- **Benchmarks and users only partly agree** (r = 0.65 for finance, 0.74 for healthcare), so I used both.
- **The picks hold up outside English.** Ratings from non-English users follow the overall ratings almost exactly (r = 0.996). Every model scores a bit lower, and Gemini 4 Argon loses less than most. That matters for Israeli businesses working in Hebrew, but it's a check across all non-English languages, not a Hebrew test.

## Recommendations by type of user

| User type | Best value | Budget option |
|---|---|---|
| **Finance & FinTech** | Gemini 4 Argon and Muse Spark 1.3 (tied) | GLM-5.3-Flash, open weights, about 1/12 of Argon's cost per task |
| **Healthcare** | Gemini 4 Argon | GLM-5.3-Flash, open weights, can run on your own servers |
| **Software team** | Shortlist to test: MiMo-V2.6-Pro, Gemini 4 Neon, Gemini 4 Argon | MiMo-V2.6-Pro (cheapest, but least proven) |
| **General business** (simple, high-volume) | Gemini 3.1 Flash-Lite | Same model ($0.21 per task, about 6 seconds per answer) |

The scores are relative within each user type, and gaps of about 2 points are ties. See the notebook for the full tables and the sensitivity check.

![Top 5 models per user type](outputs/figures/7_top5_per_persona_barh.png)

## Method

1. **Data:** Artificial Analysis (benchmarks, prices, speed, cost per task) and LMArena (ratings from blind user votes, by category, with full history since 2024). I matched model names between the two sources by hand: 51 models.
2. **Cleaning:** treated $0 prices as missing, didn't fill in missing benchmarks (a missing score means "not tested"), flagged outliers with the IQR method, and grouped licences into proprietary and open weights.
3. **Analysis:** descriptive statistics, comparisons by company and licence, correlations, and trends by month, quarter and year.
4. **Value score:** quality (a benchmark plus user votes in the same field), reliability (how proven the rating is), speed (total response time) and cost (cost per task), each scaled 0-1 and weighted per user type. Finance and healthcare give reliability more weight, because mistakes there are expensive.
5. **Sensitivity check:** every weight moved ±0.1 to see if the winner changes.
6. **Language check:** LMArena's non-English ratings compared with overall ratings.

Tools: Python, pandas, NumPy, SQLite, Matplotlib, Seaborn.

## Project structure

```
AI_Model_Business_Value.ipynb   the analysis (fully executed)
scripts/fetch_data.py           downloads the raw data (needs a free Artificial Analysis API key)
data/raw/                       data snapshot from 5 Dec 2026
data/reference/                 model name matching and user-type weights
data/processed/                 cleaned model table and recommendations
outputs/figures/                charts
```

## How to run it

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then open `AI_Model_Business_Value.ipynb` and run all cells. It only reads the files in `data/`, so it needs no internet or API key.

To download fresh data, add your own key to a `.env` file (see `.env.example`) and run `.\.venv\Scripts\python.exe scripts\fetch_data.py`.

## Limitations

The data is a snapshot from December 2026. Cost and speed come from benchmark tasks, not a real workload. Reliability is a proxy (how certain the user rating is), not uptime. The weights are my own judgment. The language check isn't Hebrew-specific. The notebook discusses these in more detail.

## Data sources

- **[Artificial Analysis](https://artificialanalysis.ai/)**: model benchmarks, pricing and performance data (free API). Attribution is required by their terms.
- **[LMArena](https://lmarena.ai/)**: leaderboard dataset [`lmarena-ai/leaderboard-dataset`](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) on Hugging Face.

## About me

**Sharon Spektor**, Systems Analyst in FinTech, with a background in nursing and health informatics.
[LinkedIn](https://www.linkedin.com/in/shar-spektor)
