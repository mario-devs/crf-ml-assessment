# Cluster patients by fatigue trajectory and plot the results.
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from crf.questionnaire import load_responses, load_questions
from crf.scoring import score_responses
from crf.fitbit import build_feature_table


FITBIT_COLS = [
    "active_min", "waking_sedentary_min", "sleep_hours",
    "sleep_efficiency", "nap_count", "nap_minutes",
    "hrv_rmssd", "resting_hr", "mean_hr", "daily_calories",
]


def load_dataset():
    questions = load_questions()
    responses = load_responses()
    scores    = score_responses(responses, questions)
    return build_feature_table(scores)


def normalize_fitbit(df):
    # Normalization so all the features are on the same scale.
    columns   = [c for c in FITBIT_COLS if c in df.columns]
    scaled = StandardScaler().fit_transform(df[columns].fillna(df[columns].mean()))
    return pd.DataFrame(scaled, index=df.index, columns=columns)


def pivot_trajectories(df):
    # Reshape to one row per patient with weekly scores as columns.
    survivors = df[df["group"] == "survivor"]
    pivot = (survivors
             .pivot_table(index="nummer", columns="week", values="overall")
             .rename(columns=lambda w: f"week_{int(w)}"))
    # Remove patients that are missing more than 2 weeks.
    pivot = pivot[pivot.isna().sum(axis=1) <= 2]
    # Fill all the remaining gaps with that patient's own average.
    pivot = pivot.apply(lambda row: row.fillna(row.mean()), axis=1)
    return pivot


def cluster(pivot, k):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    return kmeans.fit_predict(pivot.values)


def print_summary(pivot, labels, k):
    pivot = pivot.copy()
    pivot["cluster"] = labels
    weeks = [c for c in pivot.columns if c.startswith("week_")]

    print(f"\n k={k} ")
    for c in range(k):
        group = pivot[pivot["cluster"] == c]
        means = group[weeks].mean()
        print(f"\nCluster {c}  ({len(group)} patients)")
        print("  week means: " + "  ".join(f"w{w+1}={means.iloc[w]:.2f}" for w in range(len(weeks))))
        print(f"  avg fatigue: {means.mean():.2f}")


def plot_trajectories(pivot, labels, k, title, path):
    colors = ["tab:red", "tab:blue", "tab:green"]
    weeks  = [c for c in pivot.columns if c.startswith("week_")]
    x      = list(range(1, len(weeks) + 1))

    pivot = pivot.copy()
    pivot["cluster"] = labels

    fig, ax = plt.subplots(figsize=(9, 5))

    for c in range(k):
        group = pivot[pivot["cluster"] == c]
        for _, row in group[weeks].iterrows():
            ax.plot(x, row.values, color=colors[c], alpha=0.25, linewidth=1)
        # Mean trajectory per cluster drawn bold.
        mean_line = group[weeks].mean()
        ax.plot(x, mean_line.values, color=colors[c], linewidth=2.5,
                label=f"Cluster {c} (n={len(group)}, avg={mean_line.mean():.1f})")

    ax.set_xlabel("Week")
    ax.set_ylabel("Overall fatigue (0-10)")
    ax.set_title(title)
    
    ax.set_xticks(x)
    ax.set_ylim(0, 10)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def main():
    dataset = load_dataset()

    print(" Normalized Fitbit features (first 3 rows) ")
    norm = normalize_fitbit(dataset[dataset["group"] == "survivor"])
    print(norm.head(3).round(2).to_string())

    pivot = pivot_trajectories(dataset)
    print(f"\nPatients with full trajectories: {len(pivot)}")

    for k in (2, 3):
        labels = cluster(pivot, k)
        print_summary(pivot, labels, k)
        plot_trajectories(pivot, labels, k,
                          title=f"Fatigue trajectories (k={k})",
                          path=f"docs/trajectories_k{k}.png")


if __name__ == "__main__":
    main()
