"""Compare the author's independent accuracy grades with the recorded judge."""

import argparse

import pandas as pd

from src.reporting import table, write


def main():
    """Compare eight author-supplied scores in case order against the stored judge scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scores",
        nargs=8,
        type=int,
        choices=range(1, 6),
        help="Accuracy scores for support answer cases 1 to 8, in order",
    )
    args = parser.parse_args()
    cases = pd.read_csv("experiments/support_answers.csv").head(8)
    assert cases["case"].tolist() == list(range(1, 9))
    scores = cases[["case", "judge_accuracy"]].assign(author_accuracy=args.scores)
    scores["absolute_difference"] = (scores.judge_accuracy - scores.author_accuracy).abs()
    difference = scores.absolute_difference.mean()
    within_one = (scores.absolute_difference <= 1).mean()
    write(
        "reports/partD_author_review.md",
        "# Independent accuracy review",
        table(scores),
        f"Mean absolute difference {difference:.3f}. Share within one point {within_one:.1%}.",
    )
    print(
        f"Eight author ratings: mean absolute difference {difference:.3f}; within one point {within_one:.1%}"
    )


if __name__ == "__main__":
    main()
