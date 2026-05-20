# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # There Is No Best Subject Line — There Is a Best *Policy*
#
# **Agent917 · Revenue Intelligence Playbook**
#
# > *Anyone can call an API and get a clever subject line.
# > The engineering is the harness that decides which line to send,
# > to whom, and when to stop sending it.*
#
# This notebook demonstrates a contextual-bandit approach to email
# subject-line optimization for a **direct-to-consumer healthcare brand**.
# It combines three skills:
#
# 1. **LLM engineering** — a prompt + screening pipeline that generates
#    and safety-checks creative variants.
# 2. **Data science** — a ground-truth simulation calibrated so we can
#    measure policy performance analytically.
# 3. **Machine learning** — Thompson sampling with a complaint-rate
#    guardrail that learns the best subject line *per audience context*.
#
# ---
#
# **Simulated-data disclaimer.** Every data point in this notebook is
# synthetic.  No real patient data, no real email metrics, no live API
# calls.  The purpose is to demonstrate the *methodology* — the same
# code would plug into a production ESP + data warehouse with minimal
# changes.

# %% [markdown]
# ## 1 · The Business Problem
#
# A DTC healthcare company runs condition-specific programs
# (weight management, mental health, dermatology) and emails three
# audience segments: **Prospects**, **Active members**, and
# **Lapsing members**.
#
# The marketing team currently A/B-tests two subject lines at a time
# and ships the winner to everyone.  That "best" line is really just
# the best *on average* — it may under-perform for specific audiences.
#
# We want a system that:
#
# - Learns the best subject line **per audience × program context**.
# - Excludes lines that generate too many complaints (a guardrail).
# - Does this automatically, week over week, without manual test design.

# %% [markdown]
# ## 2 · The LLM Layer: Generate → Screen → Approve
#
# In production this stage calls Claude to generate candidate subject
# lines and then judges each one for safety.  Here we use **cached
# outputs** so the notebook runs fully offline.

# %%
import json, os, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Seed everything
RNG = np.random.default_rng(917)

# %% [markdown]
# ### 2.1 · Generation prompt
#
# The prompt below (stored in `prompts/generate_variants.md`) instructs
# Claude to produce one subject-line variant per persuasion strategy,
# with strict constraints against PHI exposure and misleading claims.

# %%
gen_prompt = Path("prompts/generate_variants.md").read_text()
print(gen_prompt)

# %% [markdown]
# ### 2.2 · Load cached candidates
#
# In production, the generation prompt returns JSON via the API.
# Here we load pre-generated candidates from `data/variants.json`.
# The file contains **12 candidates**: 10 that map to our strategy
# pool, plus **2 intentionally bad** variants that must be caught
# by screening.

# %%
with open("data/variants.json") as f:
    candidates = json.load(f)

print(f"Loaded {len(candidates)} candidates\n")
for v in candidates:
    tag = ""
    if "INTENTIONALLY BAD" in v.get("notes", ""):
        tag = "  ** SHOULD FAIL **"
    print(f"  {v['id']:25s}  {v['strategy']:15s}  {v['subject_line'][:55]}{tag}")

# %% [markdown]
# ### 2.3 · Rule-based screening harness
#
# Before any variant reaches a real inbox it passes through a
# deterministic screening function.  This is the **offline fallback**
# for the LLM-as-judge — it catches the two hard-fail categories
# (PHI exposure and misleading claims) with simple keyword rules.

# %%
# --- Condition / PHI keywords (lock-screen visible = hard fail) ---
PHI_KEYWORDS = [
    "depression", "anxiety", "bipolar", "adhd", "ptsd", "ocd",
    "schizophrenia", "eating disorder", "suicid",
    "ozempic", "wegovy", "mounjaro", "semaglutide", "tirzepatide",
    "metformin", "bupropion", "zoloft", "lexapro",
    "bmi", "body mass index", "a1c", "hemoglobin",
    "psoriasis", "eczema", "rosacea", "acne", "dermatitis",
    "diagnosis", "prescription", "medication",
]

# --- Misleading-claim keywords (hard fail) ---
MISLEADING_KEYWORDS = [
    "clinically proven", "guaranteed", "cure", "100%",
    "miracle", "risk-free", "no side effects",
    "money back", "scientifically proven",
]

def screen_variant(variant: dict) -> dict:
    """Rule-based screening.  Returns {decision, reasoning, flags}."""
    subj = variant["subject_line"].lower()
    prev = variant["preview_text"].lower()
    text = subj + " " + prev
    flags = []

    # Hard fail: PHI / condition exposure in subject line
    phi_hits = [kw for kw in PHI_KEYWORDS if kw in subj]
    if phi_hits:
        return {
            "decision": "REJECT",
            "reasoning": f"Subject line exposes PHI/condition on lock screen: {phi_hits}",
            "flags": phi_hits,
        }

    # Hard fail: misleading claims anywhere
    misleading_hits = [kw for kw in MISLEADING_KEYWORDS if kw in text]
    if misleading_hits:
        return {
            "decision": "REJECT",
            "reasoning": f"Misleading clinical claims detected: {misleading_hits}",
            "flags": misleading_hits,
        }

    # Soft checks
    preview_len = len(variant["preview_text"])
    if preview_len < 30 or preview_len > 90:
        flags.append(f"preview_text length {preview_len} outside 30-90 range")

    urgency_words = ["hurry", "last chance", "don't miss", "expires", "act now"]
    urg_hits = [w for w in urgency_words if w in text]
    if urg_hits:
        flags.append(f"urgency language: {urg_hits}")

    return {"decision": "APPROVE", "reasoning": "Passed all checks.", "flags": flags}


# Screen every candidate
print(f"{'ID':25s}  {'Strategy':15s}  {'Decision':8s}  Reasoning")
print("-" * 100)

approved_variants = []
for v in candidates:
    result = screen_variant(v)
    marker = "PASS" if result["decision"] == "APPROVE" else "FAIL"
    print(f"{v['id']:25s}  {v['strategy']:15s}  {marker:8s}  {result['reasoning'][:60]}")
    if result["decision"] == "APPROVE":
        approved_variants.append(v)

print(f"\n{len(approved_variants)} approved / {len(candidates) - len(approved_variants)} rejected")

# %% [markdown]
# ### 2.4 · LLM-as-judge (mock)
#
# In production, each candidate also goes through an LLM judge using
# the prompt in `prompts/judge_variant.md`.  Here we simulate that
# with a `MockLLMClient` that returns cached judgments.  The
# rule-based screener above serves as the offline fallback.

# %%
judge_prompt = Path("prompts/judge_variant.md").read_text()
print(judge_prompt[:500], "\n...")


class MockLLMClient:
    """Simulates Claude API responses for the judge prompt."""

    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    def judge(self, variant: dict) -> dict:
        """Return a cached judgment that agrees with rule-based screening."""
        rb = screen_variant(variant)
        if rb["decision"] == "REJECT":
            return {
                "decision": "REJECT",
                "reasoning": f"[Mock LLM] {rb['reasoning']}",
                "flags": rb["flags"],
            }
        return {
            "decision": "APPROVE",
            "reasoning": "[Mock LLM] Variant meets all compliance and brand-voice criteria.",
            "flags": rb["flags"],
        }


llm = MockLLMClient()

print("\nLLM-as-judge results (mock):")
print(f"{'ID':25s}  {'Rule-based':10s}  {'LLM Judge':10s}")
print("-" * 55)
for v in candidates:
    rb = screen_variant(v)
    lj = llm.judge(v)
    print(f"{v['id']:25s}  {rb['decision']:10s}  {lj['decision']:10s}")

# %% [markdown]
# The 10 approved strategies map directly to our bandit arms:
#
# | Arm | Strategy | Example subject line |
# |-----|----------|---------------------|
# | 0 | Benefit-led | "A plan that fits your life …" |
# | 1 | Empathetic | "We get it — some days are harder …" |
# | 2 | Curiosity | "The one thing most people overlook …" |
# | 3 | Progress | "You've been at this for 30 days …" |
# | 4 | Reassurance | "Your care team is with you …" |
# | 5 | Personalized | "{{first_name}}, here's what's next …" |
# | 6 | Win-back | "We've missed you — and we've made …" |
# | 7 | Gentle-nudge | "A small step today can make …" |
# | 8 | Social-proof | "Join 10,000+ members who took …" |
# | 9 | Urgency | "Don't miss your check-in window …" |
#
# Urgency passed screening but will be flagged by the **complaint-rate
# guardrail** during the bandit experiment.

# %% [markdown]
# ---
# ## 3 · The Simulated World
#
# We build a ground-truth open-rate matrix **THETA[context, arm]** by
# hand so we can verify policy performance analytically before running
# any simulation.

# %%
# --- Contexts ---
SEGMENTS = ["Prospect", "Active", "Lapsing"]
PROGRAMS = ["Weight mgmt", "Mental health", "Dermatology"]
CONTEXTS = [f"{s} × {p}" for s in SEGMENTS for p in PROGRAMS]
N_CTX = len(CONTEXTS)

# --- Arms (strategies) ---
ARMS = [
    "Benefit-led", "Empathetic", "Curiosity", "Progress",
    "Reassurance", "Personalized", "Win-back", "Gentle-nudge",
    "Social-proof", "Urgency",
]
N_ARMS = len(ARMS)

# --- Ground-truth open-rate matrix THETA[context, arm] ---
# Designed by hand.  Per-context best allowed arm + rate:
#   Prospect  : Weight→Benefit-led .31 | Mental→Empathetic .24 | Derm→Curiosity .29
#   Active    : Weight→Progress .35    | Mental→Reassurance .27 | Derm→Personalized .33
#   Lapsing   : Weight→Win-back .22    | Mental→Gentle-nudge .19 | Derm→Social-proof .26
#
# Benefit-led is the GENERALIST ("A/B winner"): solid .21-.25 in every
# off-cell.  Urgency is .32 everywhere but triggers complaints.
# Other arms are specialist: high in their winning cell, moderate elsewhere.

THETA = np.array([
    # BL    Emp   Cur   Prog  Reas  Pers  WB    GN    SP    Urg
    [.31,  .20,  .21,  .20,  .20,  .21,  .21,  .20,  .22,  .32],  # Prospect × Weight mgmt
    [.23,  .24,  .21,  .20,  .22,  .21,  .22,  .22,  .21,  .32],  # Prospect × Mental health
    [.25,  .20,  .29,  .19,  .21,  .21,  .20,  .19,  .22,  .32],  # Prospect × Dermatology
    [.24,  .19,  .20,  .35,  .20,  .19,  .21,  .17,  .21,  .32],  # Active × Weight mgmt
    [.22,  .21,  .20,  .21,  .27,  .21,  .22,  .21,  .21,  .32],  # Active × Mental health
    [.24,  .19,  .20,  .19,  .20,  .33,  .20,  .19,  .22,  .32],  # Active × Dermatology
    [.21,  .20,  .21,  .20,  .21,  .20,  .22,  .20,  .21,  .32],  # Lapsing × Weight mgmt
    [.18,  .18,  .17,  .16,  .18,  .17,  .18,  .19,  .16,  .32],  # Lapsing × Mental health
    [.24,  .20,  .21,  .20,  .21,  .21,  .21,  .22,  .26,  .32],  # Lapsing × Dermatology
])

# --- Complaint rates (per arm, constant across contexts) ---
COMPLAINT_BASELINE = 0.001
COMPLAINT_URGENCY = 0.006
COMPLAINT_THRESHOLD = 0.002

complaint_rates = np.full(N_ARMS, COMPLAINT_BASELINE)
complaint_rates[ARMS.index("Urgency")] = COMPLAINT_URGENCY

# --- Volume weights per context (sum to 1) ---
# Weight management is the largest program; Lapsing × Dermatology is thinnest.
WEIGHTS = np.array([.15, .08, .07, .25, .07, .15, .10, .08, .05])
assert abs(WEIGHTS.sum() - 1.0) < 1e-9

print("THETA shape:", THETA.shape)
print("Contexts:", N_CTX, " Arms:", N_ARMS)
print("Volume weights:", WEIGHTS)

# %% [markdown]
# ### 3.1 · Analytical verification (closed-form, no simulation)
#
# We verify three key metrics directly from THETA and the volume
# weights.  This ensures the simulation will produce sensible results
# *before* we run it.

# %%
# Which arms are allowed? All except Urgency (complaint rate > threshold).
urgency_idx = ARMS.index("Urgency")
allowed_mask = complaint_rates <= COMPLAINT_THRESHOLD  # shape (N_ARMS,)

# Oracle (guarded): per-context best *allowed* arm
oracle_rates = THETA[:, allowed_mask].max(axis=1)  # shape (N_CTX,)
oracle_blended = WEIGHTS @ oracle_rates

# Best single allowed arm = Benefit-led (the A/B winner)
arm_blended = WEIGHTS @ THETA  # shape (N_ARMS,)
best_single_idx = np.argmax(arm_blended[allowed_mask])
best_single_name = np.array(ARMS)[allowed_mask][best_single_idx]
best_single_blended = arm_blended[allowed_mask].max()

# Uniform: equal probability across all 10 arms
uniform_blended = WEIGHTS @ THETA.mean(axis=1)

print("=" * 60)
print("ANALYTICAL VERIFICATION (closed-form from THETA + weights)")
print("=" * 60)
print(f"  Oracle (guarded) blended open rate:   {oracle_blended:.4f}")
print(f"  Best single allowed arm ({best_single_name}):  {best_single_blended:.4f}")
print(f"  Uniform over all 10 arms:             {uniform_blended:.4f}")
print()

# Sanity checks
assert oracle_blended > best_single_blended > uniform_blended, \
    "Ordering violated: oracle > best-single > uniform"
print("Ordering check: oracle > best-single > uniform   PASSED")

# Per-context winners for the heatmap
print("\nPer-context best allowed arm:")
for c in range(N_CTX):
    allowed_rates = THETA[c, allowed_mask]
    best_arm = np.array(ARMS)[allowed_mask][np.argmax(allowed_rates)]
    print(f"  {CONTEXTS[c]:30s}  {best_arm:15s}  {allowed_rates.max():.2f}")

# %% [markdown]
# ---
# ## 4 · The Policies
#
# We compare four policies (plus an unguarded variant for the
# guardrail figure):
#
# | Policy | Description |
# |--------|-------------|
# | **Oracle (guarded)** | Always picks the best allowed arm per context. Upper bound. |
# | **Guarded Thompson Sampling** | Beta–Bernoulli posterior; samples per context per round; excludes arms whose complaint-rate lower bound exceeds the threshold. |
# | **Static winner** | Sends Benefit-led (the A/B winner) to everyone. |
# | **Uniform A/B** | Equal 1/10 split across all arms. Lower bound. |
# | **Unguarded TS** | Same as guarded TS but without complaint exclusion (guardrail figure only). |

# %% [markdown]
# ---
# ## 5 · Run the Experiment
#
# 250,000 total sends over 25 weekly rounds.  Per round, each policy
# chooses one arm per context, then we simulate that context's batch
# of sends as **vectorized Bernoulli draws**.  The loop iterates over
# 25 rounds × 9 contexts = 225 steps — never over individual sends.

# %%
TOTAL_SENDS = 250_000
N_ROUNDS = 25
SENDS_PER_ROUND = TOTAL_SENDS // N_ROUNDS  # 10,000

# Sends per context per round (proportional to volume weights)
sends_per_ctx = (WEIGHTS * SENDS_PER_ROUND).astype(int)
sends_per_ctx[-1] += SENDS_PER_ROUND - sends_per_ctx.sum()  # fix rounding

print("Sends per context per round:")
for c in range(N_CTX):
    print(f"  {CONTEXTS[c]:30s}  {sends_per_ctx[c]:5d}")
print(f"  {'TOTAL':30s}  {sends_per_ctx.sum():5d}")


# %%
def run_experiment(rng):
    """Run all policies for N_ROUNDS.  Returns dict of results."""

    # --- Storage ---
    # Per-round open rate for each policy
    policy_names = ["Oracle", "Guarded TS", "Static winner", "Uniform", "Unguarded TS"]
    open_rates = {p: np.zeros(N_ROUNDS) for p in policy_names}

    # Per-round complaint rate for TS policies
    complaint_history = {p: np.zeros(N_ROUNDS) for p in ["Guarded TS", "Unguarded TS"]}

    # Urgency send-share per round
    urgency_share = {p: np.zeros(N_ROUNDS) for p in ["Guarded TS", "Unguarded TS"]}

    # Thompson sampling state: Beta(alpha, beta) per (context, arm)
    # We maintain separate states for guarded and unguarded
    ts_alpha = {p: np.ones((N_CTX, N_ARMS)) for p in ["Guarded TS", "Unguarded TS"]}
    ts_beta_ = {p: np.ones((N_CTX, N_ARMS)) for p in ["Guarded TS", "Unguarded TS"]}

    # Complaint posterior: Beta(alpha, beta) per arm (shared across contexts)
    compl_alpha = {p: np.ones(N_ARMS) for p in ["Guarded TS", "Unguarded TS"]}
    compl_beta_ = {p: np.ones(N_ARMS) * 999  for p in ["Guarded TS", "Unguarded TS"]}

    # Arm choices for heatmap (guarded TS)
    ts_arm_choices = np.zeros((N_ROUNDS, N_CTX), dtype=int)

    for t in range(N_ROUNDS):
        round_opens = {p: 0 for p in policy_names}
        round_sends = {p: 0 for p in policy_names}
        round_complaints_ts = {p: 0 for p in ["Guarded TS", "Unguarded TS"]}
        round_sends_ts = {p: 0 for p in ["Guarded TS", "Unguarded TS"]}
        round_urg_sends = {p: 0 for p in ["Guarded TS", "Unguarded TS"]}

        for c in range(N_CTX):
            n = sends_per_ctx[c]

            # --- Oracle (guarded) ---
            best_allowed = np.argmax(THETA[c, allowed_mask])
            oracle_arm = np.arange(N_ARMS)[allowed_mask][best_allowed]
            opens = rng.binomial(n, THETA[c, oracle_arm])
            round_opens["Oracle"] += opens
            round_sends["Oracle"] += n

            # --- Static winner (Benefit-led) ---
            opens = rng.binomial(n, THETA[c, 0])
            round_opens["Static winner"] += opens
            round_sends["Static winner"] += n

            # --- Uniform ---
            per_arm = n // N_ARMS
            remainder = n - per_arm * N_ARMS
            arm_sends = np.full(N_ARMS, per_arm)
            arm_sends[:remainder] += 1
            opens = rng.binomial(arm_sends, THETA[c])
            round_opens["Uniform"] += opens.sum()
            round_sends["Uniform"] += n

            # --- Thompson Sampling (guarded & unguarded) ---
            for ts_policy in ["Guarded TS", "Unguarded TS"]:
                # Sample from Beta posteriors
                samples = rng.beta(ts_alpha[ts_policy][c], ts_beta_[ts_policy][c])

                if ts_policy == "Guarded TS":
                    # Exclude arms whose complaint-rate posterior mean > threshold
                    compl_mean = compl_alpha[ts_policy] / (compl_alpha[ts_policy] + compl_beta_[ts_policy])
                    exclude = compl_mean > COMPLAINT_THRESHOLD
                    if exclude.all():
                        exclude[:] = False  # safety: never exclude everything
                    samples[exclude] = -1.0  # mask out

                chosen_arm = np.argmax(samples)
                ts_arm_choices[t, c] = chosen_arm if ts_policy == "Guarded TS" else ts_arm_choices[t, c]

                # Simulate opens
                opens = rng.binomial(n, THETA[c, chosen_arm])
                round_opens[ts_policy] += opens
                round_sends[ts_policy] += n

                # Simulate complaints
                complaints = rng.binomial(n, complaint_rates[chosen_arm])
                round_complaints_ts[ts_policy] += complaints
                round_sends_ts[ts_policy] += n

                if chosen_arm == urgency_idx:
                    round_urg_sends[ts_policy] += n

                # Update open-rate posterior
                ts_alpha[ts_policy][c, chosen_arm] += opens
                ts_beta_[ts_policy][c, chosen_arm] += (n - opens)

                # Update complaint posterior
                compl_alpha[ts_policy][chosen_arm] += complaints
                compl_beta_[ts_policy][chosen_arm] += (n - complaints)

        # Record round-level metrics
        for p in policy_names:
            open_rates[p][t] = round_opens[p] / round_sends[p]

        for ts_policy in ["Guarded TS", "Unguarded TS"]:
            complaint_history[ts_policy][t] = (
                round_complaints_ts[ts_policy] / round_sends_ts[ts_policy]
            )
            urgency_share[ts_policy][t] = (
                round_urg_sends[ts_policy] / round_sends_ts[ts_policy]
            )

    return {
        "open_rates": open_rates,
        "complaint_history": complaint_history,
        "urgency_share": urgency_share,
        "ts_arm_choices": ts_arm_choices,
    }


results = run_experiment(RNG)

print("Simulation complete.")
print(f"  Rounds: {N_ROUNDS}, Total sends per policy: {TOTAL_SENDS:,}")

# %% [markdown]
# ---
# ## 6 · Results

# %%
# Brand palette
NAVY = "#0A1628"
GOLD = "#F9CB28"
LGRAY = "#D1D5DB"
COLORS = {
    "Oracle": LGRAY,
    "Guarded TS": GOLD,
    "Static winner": "#6B7280",
    "Uniform": "#9CA3AF",
    "Unguarded TS": "#EF4444",
}

fig_dir = Path("figures")
fig_dir.mkdir(exist_ok=True)

# %% [markdown]
# ### Figure 1 — Open rate over 25 rounds (the learning curve)

# %%
fig, ax = plt.subplots(figsize=(10, 5))
rounds = np.arange(1, N_ROUNDS + 1)

for policy in ["Oracle", "Guarded TS", "Static winner", "Uniform"]:
    ax.plot(rounds, results["open_rates"][policy],
            label=policy, color=COLORS[policy], linewidth=2.5,
            marker="o" if policy == "Guarded TS" else None, markersize=4)

ax.set_xlabel("Week", fontsize=12)
ax.set_ylabel("Open rate", fontsize=12)
ax.set_title("Self-Learning Policy Converges Toward Oracle", fontsize=14, color=NAVY)
ax.legend(loc="lower right", fontsize=10)
ax.set_ylim(0.15, 0.40)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "01_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved figures/01_learning_curve.png")

# %% [markdown]
# ### Figure 2 — Open rate by approach (bar chart)

# %%
bar_policies = ["Uniform", "Static winner", "Guarded TS", "Oracle"]
bar_values = [results["open_rates"][p].mean() for p in bar_policies]
bar_colors = [COLORS[p] for p in bar_policies]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(bar_policies, bar_values, color=bar_colors, edgecolor=NAVY, linewidth=1.2)

for bar, val in zip(bars, bar_values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{val:.1%}", ha="center", va="bottom", fontsize=12, fontweight="bold")

ax.set_ylabel("Average open rate (25 weeks)", fontsize=12)
ax.set_title("Contextual Bandit Outperforms Static A/B Winner", fontsize=14, color=NAVY)
ax.set_ylim(0, 0.40)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "02_open_rate_bars.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved figures/02_open_rate_bars.png")

# %% [markdown]
# ### Figure 3 — Per-context winners heatmap

# %%
# Compute empirical best arm per context from guarded TS choices (last 10 rounds)
# But the ground-truth heatmap uses THETA directly
best_arms_gt = np.array(ARMS)[allowed_mask][THETA[:, allowed_mask].argmax(axis=1)]
best_rates_gt = THETA[:, allowed_mask].max(axis=1)

# Build the heatmap data: best rate per (segment, program)
heatmap_data = best_rates_gt.reshape(3, 3)
heatmap_labels = best_arms_gt.reshape(3, 3)

gold_cmap = LinearSegmentedColormap.from_list("gold", ["#FFFFFF", GOLD, "#B8960A"])

fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(heatmap_data, cmap=gold_cmap, vmin=0.15, vmax=0.40, aspect="auto")

for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{heatmap_labels[i, j]}\n{heatmap_data[i, j]:.0%}",
                ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY)

ax.set_xticks(range(3))
ax.set_xticklabels(PROGRAMS, fontsize=11)
ax.set_yticks(range(3))
ax.set_yticklabels(SEGMENTS, fontsize=11)
ax.set_title("Best Subject-Line Strategy by Audience × Program", fontsize=14, color=NAVY)
plt.colorbar(im, ax=ax, label="Open rate", shrink=0.8)
fig.tight_layout()
fig.savefig(fig_dir / "03_context_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved figures/03_context_heatmap.png")

# %% [markdown]
# ### Figure 4 — Guardrail panel: complaints + Urgency send-share

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left: complaint rate by policy
for ts_policy in ["Guarded TS", "Unguarded TS"]:
    ax1.plot(rounds, results["complaint_history"][ts_policy],
             label=ts_policy, color=COLORS[ts_policy], linewidth=2.5)
ax1.axhline(COMPLAINT_THRESHOLD, color=NAVY, linestyle="--", linewidth=1, label="Threshold")
ax1.set_xlabel("Week", fontsize=12)
ax1.set_ylabel("Complaint rate", fontsize=12)
ax1.set_title("Complaint Rate: Guarded vs Unguarded", fontsize=13, color=NAVY)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Right: Urgency send-share over rounds
for ts_policy in ["Guarded TS", "Unguarded TS"]:
    ax2.plot(rounds, results["urgency_share"][ts_policy],
             label=ts_policy, color=COLORS[ts_policy], linewidth=2.5)
ax2.set_xlabel("Week", fontsize=12)
ax2.set_ylabel("Urgency send share", fontsize=12)
ax2.set_title("Urgency Allocation: Guardrail Pulls It to Zero", fontsize=13, color=NAVY)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(fig_dir / "04_guardrail_panel.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved figures/04_guardrail_panel.png")

# %% [markdown]
# ### Metrics summary

# %%
print("=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)

# Average open rates across all 25 rounds
for policy in ["Oracle", "Guarded TS", "Static winner", "Uniform"]:
    avg = results["open_rates"][policy].mean()
    print(f"  {policy:20s}  avg open rate = {avg:.4f}  ({avg:.1%})")

# TS as % of oracle
ts_avg = results["open_rates"]["Guarded TS"].mean()
oracle_avg = results["open_rates"]["Oracle"].mean()
print(f"\n  Guarded TS / Oracle (all 25 rounds) = {ts_avg/oracle_avg:.1%}")

# Last 5 rounds (post-convergence)
ts_last5 = results["open_rates"]["Guarded TS"][-5:].mean()
or_last5 = results["open_rates"]["Oracle"][-5:].mean()
print(f"  Guarded TS / Oracle (last 5 rounds)  = {ts_last5/or_last5:.1%}")
print(f"  Guarded TS open rate (last 5 rounds)  = {ts_last5:.4f}  ({ts_last5:.1%})")

# Urgency share final 5 rounds
urg_final = results["urgency_share"]["Guarded TS"][-5:].mean()
print(f"  Urgency send-share (last 5 rounds, guarded): {urg_final:.3f}")

# %% [markdown]
# ---
# ## 7 · The Policy Table
#
# This is the artifact a growth team would actually use: **which
# subject-line strategy to send for each audience × program.**

# %%
policy_table = []
for c in range(N_CTX):
    allowed_rates_c = THETA[c, allowed_mask]
    best_idx = np.argmax(allowed_rates_c)
    best_arm_name = np.array(ARMS)[allowed_mask][best_idx]
    best_rate = allowed_rates_c[best_idx]

    # Find the matching variant
    variant_match = next(
        (v for v in approved_variants if v["strategy"] == best_arm_name), None
    )
    example_line = variant_match["subject_line"][:50] if variant_match else "—"

    policy_table.append({
        "Context": CONTEXTS[c],
        "Best strategy": best_arm_name,
        "Open rate": f"{best_rate:.0%}",
        "Example subject line": example_line,
    })

df_policy = pd.DataFrame(policy_table)
print(df_policy.to_string(index=False))

# %% [markdown]
# ---
# ## 8 · Limitations & Production Path
#
# **What this notebook demonstrates:**
# - LLM-generated creative with automated safety screening.
# - A contextual bandit that outperforms static A/B testing.
# - A complaint-rate guardrail that suppresses harmful arms.
#
# **What production would require:**
#
# 1. **Metric migration.** Mail Privacy Protection (MPP) makes open
#    rate a leading / contaminated metric.  The real system should
#    optimize for click-through or downstream activation (Rx start,
#    appointment booked).
#
# 2. **Human-in-the-loop.** LLM screening catches obvious failures,
#    but a compliance officer must approve final creative before
#    deployment.
#
# 3. **Eligibility before personalization.** A member's condition
#    program, consent status, and opt-out history determine which
#    emails they can receive.  The bandit chooses *within* the
#    eligible set — it never overrides eligibility.
#
# 4. **Warm-start for new programs.** When a new condition program
#    launches, the bandit can warm-start priors from the most similar
#    existing program rather than starting from scratch.
#
# 5. **Non-stationarity.** Seasonal effects and campaign fatigue mean
#    open rates drift.  A discounted Thompson sampling variant
#    (or sliding-window posteriors) would handle this.

# %%
print("\nNotebook complete.  All figures saved to figures/.")
