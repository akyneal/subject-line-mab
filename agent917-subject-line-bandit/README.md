# Agent917 · Subject-Line Bandit

> **There is no best subject line — there is a best *policy*.**

Anyone can call an API and get a clever subject line.  The engineering is
the harness that decides *which* line to send, *to whom*, and *when to
stop sending it*.

This notebook demonstrates a **contextual bandit** (Thompson sampling)
that learns the optimal email subject-line strategy for each
audience × condition-program context in a DTC healthcare brand.

## Thesis

A static A/B test picks the single best line *on average*.  A contextual
bandit picks the best line *per context* — and learns autonomously,
week over week, without manual test design.  The gap is material:

| Policy | Avg open rate | vs Oracle |
|--------|:---:|:---:|
| Uniform (10-arm A/B) | 22.3% | 76.5% |
| Static winner (Benefit-led) | 24.2% | 82.8% |
| **Self-learning (Guarded TS)** | **26.4%** | **90.6%** |
| Self-learning (last 5 weeks) | 28.8% | 99.8% |
| Oracle (upper bound) | 29.2% | 100% |

The guardrail suppresses the Urgency arm (complaint rate 0.6% vs 0.2%
threshold) — its send-share drops to **0%** within weeks.

## Simulated-Data Disclaimer

Every data point is synthetic.  No real patient data, no real email
metrics, no live API calls.  This is a **methodology demonstration** —
the same code plugs into a production ESP + data warehouse with minimal
changes.

## Skills Demonstrated

1. **LLM engineering** — Prompt design for generation + screening;
   rule-based compliance harness; mock LLM-as-judge pipeline.
2. **Data science** — Ground-truth calibration; analytical verification
   before simulation; policy comparison with proper baselines.
3. **Machine learning** — Beta–Bernoulli Thompson sampling; contextual
   bandits; complaint-rate guardrails; exploration-exploitation.

## Quickstart

```bash
pip install -r requirements.txt
jupytext --to notebook --execute subject_line_bandit.py -o subject_line_bandit.ipynb
```

The notebook runs fully **offline** in under 30 seconds.  No API keys
required.  Deterministic (seed 917).

## Repo Structure

```
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── subject_line_bandit.py      # Hero notebook (jupytext py:percent)
├── subject_line_bandit.ipynb   # Executed notebook
├── prompts/
│   ├── generate_variants.md    # LLM generation prompt + JSON schema
│   └── judge_variant.md        # LLM-as-judge screening prompt
├── data/
│   └── variants.json           # 12 cached candidates (2 fail screening)
└── figures/
    ├── 01_learning_curve.png
    ├── 02_open_rate_bars.png
    ├── 03_context_heatmap.png
    └── 04_guardrail_panel.png
```

## Per-Context Policy Table

| Context | Best strategy | Open rate |
|---------|--------------|:---------:|
| Prospect × Weight mgmt | Benefit-led | 31% |
| Prospect × Mental health | Empathetic | 24% |
| Prospect × Dermatology | Curiosity | 29% |
| Active × Weight mgmt | Progress | 35% |
| Active × Mental health | Reassurance | 27% |
| Active × Dermatology | Personalized | 33% |
| Lapsing × Weight mgmt | Win-back | 22% |
| Lapsing × Mental health | Gentle-nudge | 19% |
| Lapsing × Dermatology | Social-proof | 26% |

## Production Path

- **Metric migration**: MPP makes open rate a contaminated metric →
  optimize for click-through or activation.
- **Human-in-the-loop**: Compliance officer approves final creative.
- **Eligibility first**: Consent/opt-out/program rules precede the bandit.
- **Warm-start**: New programs inherit priors from similar existing ones.
- **Non-stationarity**: Discounted TS or sliding-window posteriors.
