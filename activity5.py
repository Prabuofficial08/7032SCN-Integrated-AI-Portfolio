"""
7032SCN – AI Systems and Human Factors
Activity 5: Generative AI Model Implementation and Real-World Application
Domain:  Food Waste Reduction in University Cafeterias
Model:   google/flan-t5-base  (instruction-following seq2seq Transformer)
Dataset: Kaggle Food Demand Forecasting

Compatibility: transformers >= 5.12.1, Python 3.10, Windows
Note: the pipeline task 'text2text-generation' was removed in transformers 5.x.
      This implementation uses AutoModelForSeq2SeqLM + AutoTokenizer directly,
      which is the correct and stable approach for T5-family models.

Confirmed dataset column names (inspected before writing):
  train.csv  : id, week, center_id, meal_id, checkout_price, base_price,
               emailer_for_promotion, homepage_featured, num_orders
  meal_info  : meal_id, category, cuisine
  centres    : center_id, city_code, region_code, center_type, op_area
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────────────

MODEL_NAME     = "google/flan-t5-base"
MAX_NEW_TOKENS = 120
NUM_BEAMS      = 4
NUM_SCENARIOS  = 6

FOOD_KEYWORDS = [
    "prepare", "reduce", "stock", "inventory", "waste", "meal", "portion",
    "order", "staff", "fresh", "demand", "supply", "plan", "quantity",
    "cafeteria", "food", "serve", "daily", "procurement", "sustainability",
]

DATA_PATHS = {
    "train":  "data/train.csv",
    "meals":  "data/meal_info.csv",
    "centre": "data/fulfilment_center_info.csv",
}
# ── Dataset Loading ────────────────────────────────────────────────────────────
def load_datasets():
    print("=" * 65)
    print("Loading Dataset")
    print("=" * 65)

    missing = [p for p in DATA_PATHS.values() if not os.path.exists(p)]
    if missing:
        print("ERROR: The following files were not found:")
        for p in missing:
            print(f"  {p}")
        print("Create a 'data/' folder next to this script and place the three")
        print("Kaggle CSV files inside it.")
        sys.exit(1)

    train  = pd.read_csv(DATA_PATHS["train"])
    meals  = pd.read_csv(DATA_PATHS["meals"])
    centre = pd.read_csv(DATA_PATHS["centre"])

    print(f"  train.csv                  : {len(train):,} rows, {train.shape[1]} columns")
    print(f"  meal_info.csv              : {len(meals):,} rows")
    print(f"  fulfilment_center_info.csv : {len(centre):,} rows")
    return train, meals, centre


def merge_and_preprocess(train, meals, centre):
    print("\n" + "=" * 65)
    print("Preprocessing")
    print("=" * 65)

    df = (train
          .merge(meals,  on="meal_id",   how="left")
          .merge(centre, on="center_id", how="left"))

    before   = len(df)
    required = ["num_orders", "category", "cuisine", "center_type", "op_area", "base_price"]
    df.dropna(subset=required, inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"  Rows after merge     : {before:,}")
    print(f"  Rows after dropna    : {len(df):,}")
    print(f"  Weeks covered        : week {int(df['week'].min())} to week {int(df['week'].max())}")
    print(f"  Meal categories      : {df['category'].nunique()}")
    print(f"  Cuisines             : {df['cuisine'].nunique()}")
    print(f"  Fulfilment centres   : {df['center_id'].nunique()}")
    print(f"  Promotional rows     : {int(df['emailer_for_promotion'].sum()):,}")
    return df


# ── Scenario Selection ─────────────────────────────────────────────────────────

def select_diverse_scenarios(df, n=NUM_SCENARIOS):
    """
    Select n rows that span different meal categories and cuisines.
    Rows with the highest historical order volumes are prioritised so
    the statistics embedded in each prompt are meaningful.
    """
    df_sorted = df.sort_values("num_orders", ascending=False)
    seen_cats, seen_cuisines, chosen = set(), set(), []

    for _, row in df_sorted.iterrows():
        if len(chosen) >= n:
            break
        if row["category"] not in seen_cats or row["cuisine"] not in seen_cuisines:
            chosen.append(row)
            seen_cats.add(row["category"])
            seen_cuisines.add(row["cuisine"])

    if len(chosen) < n:
        existing = {r.name for r in chosen}
        top_up = df_sorted[~df_sorted.index.isin(existing)].head(n - len(chosen))
        for _, row in top_up.iterrows():
            chosen.append(row)

    return chosen


# ── Prompt Engineering ─────────────────────────────────────────────────────────

def aggregate_history(df, meal_id, center_id):
    """Compute historical order statistics for a meal-centre pair."""
    subset    = df[(df["meal_id"] == meal_id) & (df["center_id"] == center_id)]
    avg       = int(subset["num_orders"].mean())
    peak      = int(subset["num_orders"].max())
    weeks     = int(subset["week"].nunique())
    promo     = subset[subset["emailer_for_promotion"] == 1]
    promo_avg = int(promo["num_orders"].mean()) if len(promo) > 0 else avg
    return avg, peak, promo_avg, weeks


def build_prompt(df, row):
    """
    Build a structured instruction prompt for FLAN-T5.
    FLAN-T5 is an encoder-decoder model fine-tuned on instruction-following tasks.
    Framing the input as a clear instruction ("Based on the following data, ...
    Provide recommendations covering:") consistently produces focused,
    domain-relevant responses with no hallucinated URLs or advertisements.
    """
    avg, peak, promo_avg, weeks = aggregate_history(df, row["meal_id"], row["center_id"])

    category = row["category"]
    cuisine  = row["cuisine"]
    centre   = row["center_type"]
    week     = int(row["week"])
    price    = float(row["base_price"])
    op_area  = float(row["op_area"])
    promoted = bool(row["emailer_for_promotion"])
    featured = bool(row["homepage_featured"])

    context = (
        f"A university cafeteria ({centre}, operational area {op_area:.1f} sq km) "
        f"is planning food preparation for week {week}. "
        f"The meal is a {cuisine} {category.lower()} item priced at GBP {price:.2f}. "
        f"Historical data spans {weeks} weeks: average {avg} orders per week, "
        f"peak demand {peak} orders. "
        f"During email promotions orders rise to an average of {promo_avg} per week. "
    )
    if promoted:
        context += "This week the meal is under an active email promotion. "
    if featured:
        context += "The meal is also featured on the homepage this week. "

    instruction = (
        "Based on the cafeteria data above, provide concise operational recommendations "
        "covering: food preparation quantity, inventory management, waste reduction, "
        "staffing allocation, and procurement. "
        "Respond professionally as an experienced cafeteria operations manager. "
        "Do not include URLs, phone numbers, or external company names."
    )

    return context + instruction


# ── Model Loading ──────────────────────────────────────────────────────────────

def load_model():
    """
    Load FLAN-T5 using AutoModelForSeq2SeqLM + AutoTokenizer directly.

    The pipeline task 'text2text-generation' no longer exists in
    transformers 5.x, so we use the underlying classes instead.
    This approach is fully stable and gives identical results.
    """
    print("\n" + "=" * 65)
    print("Loading Generative AI Model")
    print("=" * 65)
    print(f"  Model : {MODEL_NAME}")
    print("  Downloading weights on first run (approx 900 MB)...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    print(f"  Device         : {device.upper()}")
    print(f"  Max new tokens : {MAX_NEW_TOKENS}")
    print(f"  Decoding       : beam search (num_beams={NUM_BEAMS})")
    return tokenizer, model, device


# ── Recommendation Generation ──────────────────────────────────────────────────

def generate_recommendation(tokenizer, model, device, prompt):
    """Tokenise prompt, run beam-search generation, return decoded string."""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            early_stopping=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def generate_all(tokenizer, model, device, scenarios, df):
    print("\n" + "=" * 65)
    print("Generating Recommendations")
    print("=" * 65)

    records = []
    for i, row in enumerate(scenarios, 1):
        prompt               = build_prompt(df, row)
        label                = f"{row['category']} / {row['cuisine']} (Wk {int(row['week'])})"
        avg, _, _, _         = aggregate_history(df, row["meal_id"], row["center_id"])

        print(f"\n[Scenario {i}/{NUM_SCENARIOS}]  {label}")
        print(f"  Prompt ({len(prompt.split())} words): {prompt[:95]}...")

        t0       = time.time()
        response = generate_recommendation(tokenizer, model, device, prompt)
        elapsed  = time.time() - t0

        print(f"  Response ({len(response.split())} words, {elapsed:.2f}s): {response[:115]}...")

        records.append({
            "label":           label,
            "category":        row["category"],
            "cuisine":         row["cuisine"],
            "centre_type":     row["center_type"],
            "week":            int(row["week"]),
            "avg_orders":      avg,
            "prompt":          prompt,
            "response":        response,
            "prompt_words":    len(prompt.split()),
            "response_words":  len(response.split()),
            "generation_time": elapsed,
        })

    return records


# ── Evaluation ─────────────────────────────────────────────────────────────────

def lexical_diversity(text):
    """Type-token ratio: proportion of unique words in the response."""
    tokens = text.lower().split()
    return round(len(set(tokens)) / len(tokens), 3) if tokens else 0.0


def keyword_coverage(text):
    """Fraction of FOOD_KEYWORDS that appear anywhere in the response."""
    words = set(text.lower().split())
    hits  = sum(1 for kw in FOOD_KEYWORDS if kw in words)
    return round(hits / len(FOOD_KEYWORDS), 3)


def pairwise_uniqueness(records):
    """
    Average Jaccard distance across all response pairs.
    1.0 = every response is completely different; 0.0 = all identical.
    """
    responses    = [r["response"] for r in records]
    total, pairs = 0.0, 0
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            a, b  = set(responses[i].lower().split()), set(responses[j].lower().split())
            union = a | b
            if union:
                total += 1 - len(a & b) / len(union)
                pairs += 1
    return round(total / pairs, 3) if pairs else 0.0


def evaluate(records):
    print("\n" + "=" * 65)
    print("Evaluation Results")
    print("=" * 65)

    for r in records:
        r["lexical_diversity"] = lexical_diversity(r["response"])
        r["keyword_coverage"]  = keyword_coverage(r["response"])

    uniqueness = pairwise_uniqueness(records)

    header = f"  {'Scenario':<36} {'Time':>6}  {'Words':>5}  {'LexDiv':>6}  {'KwCov':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in records:
        print(
            f"  {r['label']:<36} {r['generation_time']:>5.2f}s "
            f"{r['response_words']:>6}  {r['lexical_diversity']:>6.3f}  "
            f"{r['keyword_coverage']:>6.3f}"
        )

    times = [r["generation_time"] for r in records]
    words = [r["response_words"]  for r in records]
    divs  = [r["lexical_diversity"] for r in records]
    covs  = [r["keyword_coverage"]  for r in records]

    print("\n" + "=" * 65)
    print("Performance Summary")
    print("=" * 65)
    print(f"  Scenarios tested         : {len(records)}")
    print(f"  Model                    : {MODEL_NAME}")
    print(f"  Avg generation time      : {np.mean(times):.2f}s")
    print(f"  Avg response length      : {np.mean(words):.1f} words")
    print(f"  Avg lexical diversity    : {np.mean(divs):.3f}  (1.0 = all unique tokens)")
    print(f"  Avg keyword coverage     : {np.mean(covs):.3f}  (food-domain vocab hit rate)")
    print(f"  Response uniqueness      : {uniqueness:.3f}  (avg pairwise Jaccard distance)")
    print("=" * 65)

    return records, uniqueness


# ── Full Output Display ────────────────────────────────────────────────────────

def print_full_outputs(records):
    print("\n" + "=" * 65)
    print("Full Generated Recommendations")
    print("=" * 65)
    for i, r in enumerate(records, 1):
        print(f"\n[{i}]  {r['label']}")
        print(f"     Centre type   : {r['centre_type']}")
        print(f"     Avg orders    : {r['avg_orders']} / week")
        print(f"     Prompt        : {r['prompt'][:140]}...")
        print(f"     Recommendation: {r['response']}")


# ── Visualisations ─────────────────────────────────────────────────────────────

def _short(label, n=22):
    return label if len(label) <= n else label[:n - 1] + "..."


def plot_generation_times(records):
    labels = [_short(r["label"]) for r in records]
    times  = [r["generation_time"] for r in records]
    colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(records)))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, times, color=colors, edgecolor="white", width=0.55)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.2f}s", ha="center", va="bottom", fontsize=9)

    ax.set_title("FLAN-T5 Recommendation Generation Time per Cafeteria Scenario",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Scenario (Meal Category / Cuisine)", fontsize=11)
    ax.set_ylabel("Generation Time (seconds)", fontsize=11)
    ax.set_ylim(0, max(times) * 1.3)
    ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    plt.savefig("Graph1.png", dpi=150)
    plt.close()
    print("  Saved: Graph1.png")


def plot_prompt_vs_response(records):
    labels         = [_short(r["label"]) for r in records]
    prompt_words   = [r["prompt_words"]   for r in records]
    response_words = [r["response_words"] for r in records]
    x, width       = np.arange(len(labels)), 0.38

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, prompt_words,   width=width,
           label="Prompt length",   color="#55A868", edgecolor="white")
    ax.bar(x + width / 2, response_words, width=width,
           label="Response length", color="#C44E52", edgecolor="white")

    ax.set_title("Prompt Length vs Generated Recommendation Length",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Scenario", fontsize=11)
    ax.set_ylabel("Word Count", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("Graph2.png", dpi=150)
    plt.close()
    print("  Saved: Graph2.png")


def plot_quality_metrics(records):
    labels   = [_short(r["label"]) for r in records]
    lex_div  = [r["lexical_diversity"] for r in records]
    kw_cov   = [r["keyword_coverage"]  for r in records]
    x, width = np.arange(len(labels)), 0.38

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, lex_div, width=width,
           label="Lexical Diversity", color="#4C72B0", edgecolor="white")
    ax.bar(x + width / 2, kw_cov,  width=width,
           label="Keyword Coverage",  color="#DD8452", edgecolor="white")

    ax.set_title("Output Quality: Lexical Diversity and Food-Domain Keyword Coverage",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Scenario", fontsize=11)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("Graph3.png", dpi=150)
    plt.close()
    print("  Saved: Graph3.png")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    train, meals, centre = load_datasets()
    df = merge_and_preprocess(train, meals, centre)

    print("\n" + "=" * 65)
    print("Dataset Summary")
    print("=" * 65)
    print(f"  Top categories : {', '.join(df['category'].value_counts().head(4).index.tolist())}")
    print(f"  Top cuisines   : {', '.join(df['cuisine'].value_counts().head(4).index.tolist())}")
    print(f"  Centre types   : {', '.join(df['center_type'].unique().tolist())}")

    print("\n" + "=" * 65)
    print("Selecting Diverse Scenarios from Dataset")
    print("=" * 65)
    scenarios = select_diverse_scenarios(df, n=NUM_SCENARIOS)
    for i, row in enumerate(scenarios, 1):
        print(f"  Scenario {i}: {row['category']} / {row['cuisine']} "
              f"(Centre: {row['center_type']}, Week: {int(row['week'])})")

    tokenizer, model, device = load_model()
    records = generate_all(tokenizer, model, device, scenarios, df)

    print_full_outputs(records)
    records, _ = evaluate(records)

    print("\n" + "=" * 65)
    print("Generating Graphs")
    print("=" * 65)
    plot_generation_times(records)
    plot_prompt_vs_response(records)
    plot_quality_metrics(records)

    print("\n" + "=" * 65)
    print("Activity 5 Complete")
    print("=" * 65)
    print("  Graphs   : Graph1.png  Graph2.png  Graph3.png")
    print(f"  Model    : {MODEL_NAME}")
    print("  Dataset  : Kaggle Food Demand Forecasting")
    print("=" * 65)


if __name__ == "__main__":
    main()