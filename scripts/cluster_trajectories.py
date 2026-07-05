# Cluster patients by fatigue trajectory and plot the results.
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import kruskal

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


def plot_cluster_validation(pivot, path, k_range=range(2, 7)):
    # Elbow (inertia) and silhouette plots to justify choice of k.
    ks, inertias, silhouettes = [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(pivot.values)
        ks.append(k)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(pivot.values, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Cluster validation — justification for k=3", fontsize=12)

    ax1.plot(ks, inertias, marker="o", color="steelblue")
    ax1.axvline(3, color="red", linestyle="--", label="k=3 selected")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow Method")
    ax1.legend()

    ax2.plot(ks, silhouettes, marker="o", color="steelblue")
    ax2.axvline(3, color="red", linestyle="--", label="k=3 selected")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette score")
    ax2.set_title("Silhouette Score")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_fitbit_by_cluster(dataset, pivot, labels, path):
    pivot = pivot.copy()
    pivot["cluster"] = labels

    survivors = dataset[dataset["group"] == "survivor"].copy()
    survivors = survivors[survivors["nummer"].isin(pivot.index)]
    survivors["cluster"] = survivors["nummer"].map(pivot["cluster"])

    # Order: Severe (0), Mild (1), Moderate (2)
    cluster_names = {0: "Severe (n=8)", 1: "Mild (n=12)", 2: "Moderate (n=18)"}
    row_order     = [0, 1, 2]
    row_colors    = ["#c0392b", "#2980b9", "#27ae60"]

    display_names = {
        "active_min":           "Active\nmin/day",
        "waking_sedentary_min": "Sedentary\nmin/day",
        "sleep_hours":          "Sleep\nhours",
        "sleep_efficiency":     "Sleep\nefficiency %",
        "hrv_rmssd":            "HRV\nRMSSD (ms)",
        "resting_hr":           "Resting\nHR (bpm)",
        "mean_hr":              "Mean\nHR (bpm)",
        "daily_calories":       "Calories\n/day",
    }
    cols = list(display_names.keys())
    survivors = survivors.dropna(subset=["cluster"] + cols)

    means = survivors.groupby("cluster")[cols].mean().round(1)
    means = means.loc[row_order]

    # Kruskal-Wallis p-value per feature across the 3 clusters.
    pvals = []
    for col in cols:
        groups = [survivors[survivors["cluster"] == c][col].dropna().values
                  for c in row_order]
        if all(len(g) > 1 for g in groups):
            _, p = kruskal(*groups)
            pvals.append(f"p={p:.3f}" + (" *" if p < 0.05 else ""))
        else:
            pvals.append("n/a")

    # 3 cluster rows + 1 p-value row.
    cell_text  = [list(means.loc[c].astype(str)) for c in row_order]
    cell_text.append(pvals)
    row_labels = [cluster_names[c] for c in row_order] + ["Kruskal–Wallis"]
    col_labels = list(display_names.values())

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis("off")
    t = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 2.2)

    # Header row.
    for j in range(len(col_labels)):
        t[0, j].set_facecolor("#1a3a5c")
        t[0, j].set_text_props(color="white", fontweight="bold")

    # Cluster row labels.
    for i, color in enumerate(row_colors):
        t[i + 1, -1].set_facecolor(color)
        t[i + 1, -1].set_text_props(color="white", fontweight="bold")

    # p-value row: green background for significant, light grey for row label.
    pval_row = len(row_order) + 1
    t[pval_row, -1].set_facecolor("#e8e8e8")
    t[pval_row, -1].set_text_props(fontweight="bold")
    for j, pv in enumerate(pvals):
        t[pval_row, j].set_facecolor("#d4edda" if "*" in pv else "#f8f8f8")
        t[pval_row, j].set_text_props(fontweight="bold" if "*" in pv else "normal")

    plt.title("Mean Fitbit features per fatigue trajectory cluster", pad=20, fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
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

    plot_cluster_validation(pivot, "docs/cluster_validation.png")

    labels3 = cluster(pivot, 3)
    plot_fitbit_by_cluster(dataset, pivot, labels3, "docs/fitbit_by_cluster.png")


if __name__ == "__main__":
    main()
