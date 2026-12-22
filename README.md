# From Judge to Jury: experiments

Code, data and raw model outputs for the paper *From Judge to Jury: How Many Independent Judges Is a Panel of Verifier
Agents Worth?* (Aaron Shen and Alfred Shen, WMAC 2027, [OpenReview](https://openreview.net/forum?id=9SCb90QCEk)).

The errors of LLM judges are correlated, so a panel of judges contains less evidence than its size suggests. This
repository measures that redundancy for twelve LLM judges on the 620 response pairs of JudgeBench. It contains:

- **the simulation suite**, which tests the pooling rules on synthetic judges with a known correlation;
- **the judge harness**, which queries the judges through Amazon Bedrock;
- **all raw judge outputs** (22,112 records), so that the analysis runs without any model call;
- **the analysis code**, with its stored results.

The paper sources are not included.

## Main quantities

For `k` judges whose log-likelihood ratios have mean within-label correlation `rho`, the effective jury size is

```
N_eff = k / (1 + (k - 1) * rho)                       Eq. (1)
pooled log-odds = prior log-odds + (N_eff / k) * sum  Eq. (2)
```

"Eq. (n)" in code comments and logs refers to the paper. Eq. (4) is the accuracy that `N_eff` predicts for the pooled
verdict, and Eq. (5) adds a soft cap to Eq. (2).

For the main panel of eight judges from eight vendors, `rho` = 0.45 and `N_eff` = 1.91 (95% interval 1.77 to 2.10).
Results on held-out questions (a tie counts as half correct; list price in USD per 1,000 verdicts):

| Rule | Name in the results | Accuracy (%) | NLL | Price |
|---|---|---|---|---|
| GPT-6.1 Sol alone | `fixed_single` | 94.0 | 0.180 | 12.31 |
| Judge selected by accuracy | `best_acc_single` | 93.6 | 0.185 | 13.21 |
| Judge selected by NLL | `best_single` | 93.5 | 0.165 | 19.59 |
| Panel, naive sum | `naive_sum` | 92.4 | 0.496 | 82.94 |
| Panel, sum scaled by `N_eff / k` | `ess` | 92.4 | 0.179 | 82.94 |
| Panel, fitted scale | `sum_ml` | 92.4 | 0.177 | 82.94 |
| Panel, learned weights | `stacking` | 94.3 | 0.151 | 82.94 |

## Layout

```
requirements.txt
experiments/
  sim/sim_suite.py              simulation suite -> sim_results.json
  judgebench/
    run_panel.py                judge harness: prompts, model identifiers, retries, repair pass
    answers.py                  parser of the stated probability, extraction of final answers
    analyze_panel.py            analysis -> judgebench_results.json, judgebench_scores.npz
    make_figures.py             correlation, accuracy and NLL figures
    pilot_summary.py            summary of a folder of raw outputs
    prices.json                 list prices (November 2026) and model versions
  data/judgebench/              JudgeBench, both splits (gpt: 350 pairs, claude: 270 pairs)
  results/
    raw/                        raw outputs, one JSONL file per judge
    pilot/                      runs that no reported result uses (see below)
    logs/                       console output of the judge runs, the analysis and the simulation
    judgebench_results.json     every statistic of the analysis
    judgebench_scores.npz       score matrix, votes, labels, pair and question ids
    sim_results.json            every statistic of the simulation
    temperature_support.json    temperature setting used for each judge
```

## Setup

The results were produced with Python 3.12.

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`boto3` is needed only for new judge calls, `matplotlib` only for the figures.

## Reproduce the results

These commands need no network access and no credentials. Each takes about a minute or less on a recent laptop. They
write to `out/`, so the stored results stay as they are.

```sh
mkdir -p out && cd experiments
python -I sim/sim_suite.py ../out
python -I judgebench/analyze_panel.py --data data/judgebench --raw results/raw --out ../out
python -I judgebench/make_figures.py ../out ../out/figures
```

Seeds are fixed. With the pinned versions, `sim_results.json` came out identical to the stored file, and
`judgebench_results.json` agreed with it except for round-off in 3 of about 25,000 numbers (at most 2e-16).

## Run the judges again

**This costs money:** about 22,000 calls, or about 90 USD at list prices. It needs AWS credentials with access to the
models on Amazon Bedrock. `boto3` finds them in the usual places; do not put them in this repository.

```sh
cd experiments/judgebench
MODELS=gpt-6.1-sol,claude-sonnet-5.5,kimi-k2.5,glm-5,deepseek-v3.2,mistral-large-3,qwen3-next-80b,nova-2-lite,claude-haiku-4.5,gpt-oss-120b,glm-4.7,gemma-3-27b
python -I run_panel.py --data ../data/judgebench --out ../../out/raw --workers 16 --models $MODELS
python -I run_panel.py --data ../data/judgebench --out ../../out/raw --workers 16 --models $MODELS --repair
```

- `--limit N` runs a fixed random subset of N pairs.
- A run can be stopped and resumed: calls already in the output folder are skipped.
- `--repair` asks once more, with a larger output budget, where a call returned no usable output.
- The first eight models form the main panel, the last four the older group. To add a judge, add it to `MODELS` in
  `run_panel.py`, to `prices.json`, and to `MAIN` or `SECOND` in `analyze_panel.py`.
- New runs will not match the stored outputs exactly, because hosted models change and some reject a temperature setting.

## Raw records

Each judge sees every pair in both orders (`critic`). It also answers each of the 547 non-coding questions without
seeing the responses (`solve`), which gives 1,787 calls per judge. The files hold more lines than that because repair
calls are appended. The analysis uses the last record for each pair, task and order.

| Field | Meaning |
|---|---|
| `model`, `pair_id` | judge, and JudgeBench pair |
| `task`, `order` | `critic` with order `AB` or `BA`, or `solve` |
| `prompt`, `ts` | prompt version, Unix time |
| `text`, `stop` | the reply and why it ended |
| `p1` | stated probability (percent) that Response 1 is correct, as parsed during the run |
| `in_tok`, `out_tok`, `cache_read`, `cache_write` | tokens billed |
| `reasoning_chars`, `latency` | length of the returned reasoning, seconds |
| `attempt`, `repair`, `first_text` | 1 = first call, 2 = short retry, 3 = repair; end of the reply that caused a retry |

- **Parser.** The analysis parses `text` again and does not use the stored `p1`. A stricter parser, written after the
  runs, changes 17 of 14,880 judgments; they now count as missing.
- **Labels.** The JudgeBench labels are used as released. Some are strict about the answer format.
- **Pilots.** `pilot/v1_short_analysis_12pairs` used a prompt that limited the analysis to 200 words, which was
  discarded. `pilot/v2_40pairs` used the final prompt. In `pilot/v2_40pairs_frontier_incomplete_usage` the token counts
  are incomplete. Some pilot records contain only an API error.
- **Excluded model.** One further model was tried and dropped because too many of its calls returned no answer. Its
  records are not included.

## License

The code and the material created for this study are released under the [MIT License](LICENSE).

- **JudgeBench** ([dataset](https://huggingface.co/datasets/ScalerLab/JudgeBench),
  [paper](https://arxiv.org/abs/2410.12784)) is the work of its authors and is redistributed here under its MIT license.
- **The model outputs** in `experiments/results/` are AI-generated and are not covered by the MIT license. The terms of
  the model providers apply to them. They must not be used to train models that compete with those providers.
