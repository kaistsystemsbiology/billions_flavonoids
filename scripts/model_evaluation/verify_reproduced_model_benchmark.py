from pathlib import Path
import argparse

import pandas as pd
from pandas.testing import assert_frame_equal


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference",
        default=(
            "results/model_evaluation/"
            "model_benchmark_11_targets.csv"
        ),
    )

    parser.add_argument(
        "--reproduced",
        default=(
            "results/reproduction_check/model_evaluation/"
            "model_benchmark_11_targets.csv"
        ),
    )

    args = parser.parse_args()

    reference_path = Path(args.reference)
    reproduced_path = Path(args.reproduced)

    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    if not reproduced_path.is_file():
        raise FileNotFoundError(reproduced_path)

    reference = pd.read_csv(reference_path)
    reproduced = pd.read_csv(reproduced_path)

    if reference.columns.tolist() != reproduced.columns.tolist():
        raise AssertionError(
            "Benchmark columns differ.\n"
            f"Reference: {reference.columns.tolist()}\n"
            f"Reproduced: {reproduced.columns.tolist()}"
        )

    keys = ["target", "model"]

    if not reference[keys].equals(reproduced[keys]):
        raise AssertionError(
            "Benchmark target/model row order differs."
        )

    assert_frame_equal(
        reference,
        reproduced,
        check_dtype=False,
        check_exact=True,
    )

    print(
        "PASS: the fresh Chemprop predictions and fresh baseline "
        "metrics exactly reproduce the sole canonical benchmark."
    )


if __name__ == "__main__":
    main()
