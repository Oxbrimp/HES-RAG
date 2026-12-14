from pathlib import Path

import pandas as pd 
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt 







def generate_hes_figures(metrics_path, output_dir):
    """
    Generate HES-RAG retrieval figures from saved metrics.

    Does not repeat retrieval or supervised training.
    """


    matplotlib.use("Agg")



    metrics = pd.read_csv(metrics_path)

    labels = {
        "hybrid_rrf": "Hybrid RRF",
        "hes_ret": "HES-Ret",
        "hes_lex": "HES-Lex",
        "hes": "HES-Full"
    }

    # -----------------------------------------------------
    # Figure 1: Recall@k curves
    # -----------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4),
        sharey=True
    )

    for ax, metric, title in zip(
        axes,
        ["any", "both"],
        [
            "At least one gold paragraph",
            "All gold paragraphs"
        ]
    ):

        for method in metrics["method"].unique():

            subset = metrics[
                metrics["method"] == method
            ].sort_values("k")

            ax.plot(
                subset["k"],
                subset[metric],
                marker="o",
                label=labels.get(method, method)
            )

        ax.set_xscale("log")

        ax.set_xticks(
            sorted(metrics["k"].unique())
        )

        ax.set_xticklabels(
            [
                str(k)
                for k in sorted(metrics["k"].unique())
            ]
        )

        ax.set_xlabel("k (retrieved paragraphs)")

        ax.set_title(title)

        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Recall@k")

    axes[0].legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        output_dir / "hes_recall_curves.png",
        dpi=200
    )

    fig.savefig(
        output_dir / "hes_recall_curves.pdf"
    )

    plt.close(fig)

    # -----------------------------------------------------
    # Figure 2: Both-gold Recall@5 comparison
    # -----------------------------------------------------

    recall_5 = metrics[
        metrics["k"] == 5
    ]

    fig, ax = plt.subplots(figsize=(7, 4))

    method_names = [
        labels.get(method, method)
        for method in recall_5["method"]
    ]

    ax.bar(
        method_names,
        recall_5["both"]
    )

    ax.set_ylabel("Both-gold Recall@5")

    ax.set_title(
        "Hybrid RRF vs HES-RAG Variants"
    )

    ax.set_ylim(0, 1)

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "hes_recall_at_5.png",
        dpi=200
    )

    fig.savefig(
        output_dir / "hes_recall_at_5.pdf"
    )

    plt.close(fig)

    print("HES-RAG figures generated successfully.")



def generate_recall_table(metrics_path, output_dir):
    """
    Generate raw Recall@k results for the HES-RAG variants.

    Uses existing evaluation metrics.
    No retrieval or supervised training required.
    """

    metrics = pd.read_csv(metrics_path)

    # -----------------------------------------------------
    # Select the retrieval depths for comparison
    # -----------------------------------------------------

    ks = [2, 5, 10]

    methods = [
        "hybrid_rrf",
        "hes_ret",
        "hes_lex",
        "hes"
    ]

    # -----------------------------------------------------
    # Select Both-gold Recall@k
    # -----------------------------------------------------

    selected = metrics[
        metrics["k"].isin(ks)
        & metrics["method"].isin(methods)
    ].copy()

    # Convert recall into percentages.
    selected["both_percent"] = selected["both"] * 100

    # -----------------------------------------------------
    # Organise Recall@k results into a table
    # -----------------------------------------------------

    recall_table = selected.pivot(
        index="method",
        columns="k",
        values="both_percent"
    )

    # Preserve the original method ordering.
    recall_table = recall_table.reindex(methods)

    # Select the requested retrieval depths.
    recall_table = recall_table[ks]

    # Rename columns for readability.
    recall_table.columns = [
        "Recall@2",
        "Recall@5",
        "Recall@10"
    ]

    recall_table = recall_table.round(2)

    # -----------------------------------------------------
    # Save raw Recall@k results
    # -----------------------------------------------------

    recall_table.to_csv(
        output_dir / "hes_recall_k_results.csv"
    )

    print("\nHES-RAG Recall@k Results:\n")

    print(recall_table.to_string())

    return recall_table




## ABLATION RESULTS
def generate_ablation_analysis(metrics_path, output_dir):
    """
    Compare HES-RAG variants using existing retrieval metrics.

    No retrieval, model training or API calls required.
    """

    metrics = pd.read_csv(metrics_path)


    required_methods = {
        "hybrid_rrf",
        "hes_ret",
        "hes_lex",
        "hes"
    }

    available_methods = set(metrics["method"].unique())

    missing_methods = required_methods - available_methods

    if missing_methods:
        raise ValueError(
            f"Missing HES variants: {sorted(missing_methods)}"
        )

    if 5 not in metrics["k"].values:
        raise ValueError(
            "Recall@5 results are missing from hes_metrics.csv"
        )

    # -----------------------------------------------------
    # Select Recall@5
    # -----------------------------------------------------

    recall_5 = metrics[
        metrics["k"] == 5
    ].copy()

    # Display names for the report.
    labels = {
        "hybrid_rrf": "Hybrid RRF",
        "hes_ret": "HES-Ret",
        "hes_lex": "HES-Lex",
        "hes": "HES-Full"
    }

    recall_5["variant"] = recall_5["method"].map(labels)

    # -----------------------------------------------------
    # Calculate improvements over the RRF baseline
    # -----------------------------------------------------

    baseline = recall_5.loc[
        recall_5["method"] == "hybrid_rrf",
        "both"
    ].iloc[0]

    recall_5["delta_rrf_pp"] = (
        recall_5["both"] - baseline
    ) * 100

    # Convert recall values into percentages.
    recall_5["any_percent"] = recall_5["any"] * 100
    recall_5["both_percent"] = recall_5["both"] * 100

    # -----------------------------------------------------
    # Save the ablation table
    # -----------------------------------------------------

    columns = [
        "variant",
        "any_percent",
        "both_percent",
        "delta_rrf_pp"
    ]

    ablation_table = recall_5[columns].copy()

    ablation_table = ablation_table.round(2)

    ablation_table.to_csv(
        output_dir / "hes_ablation_results.csv",
        index=False
    )

    print("\nHES-RAG Ablation Results:\n")

    print(
        ablation_table.to_string(index=False)
    )

    # -----------------------------------------------------
    # Calculate incremental feature contributions
    # -----------------------------------------------------

    scores = recall_5.set_index("method")["both"]

    comparisons = [
        ("Supervised reranking", "hes_ret", "hybrid_rrf"),
        ("Lexical features", "hes_lex", "hes_ret"),
        ("Bridge features", "hes", "hes_lex")
    ]

    contributions = []

    for feature_group, new_method, previous_method in comparisons:

        improvement = (
            scores[new_method] - scores[previous_method]
        ) * 100

        contributions.append({
            "feature_group": feature_group,
            "comparison": f"{new_method} vs {previous_method}",
            "delta_recall5_pp": round(improvement, 2)
        })

    contribution_table = pd.DataFrame(contributions)

    contribution_table.to_csv(
        output_dir / "hes_feature_contributions.csv",
        index=False
    )

    print("\nIncremental Feature Contributions:\n")

    print(
        contribution_table.to_string(index=False)
    )

    return ablation_table, contribution_table



if __name__ == "__main__":

    output_dir = Path("hes_rag_evaluation")


    generate_hes_figures(
        output_dir / "hes_metrics.csv",
        output_dir
    )

    generate_ablation_analysis(
        output_dir / "hes_metrics.csv",
        output_dir
    )

    generate_recall_table(
        output_dir / "hes_metrics.csv",
        output_dir
    )