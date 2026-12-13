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

    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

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



if __name__ == "__main__":

    output_dir = Path("hes_rag_evaluation")

    generate_hes_figures(
        output_dir / "hes_metrics.csv",
        output_dir
    )
