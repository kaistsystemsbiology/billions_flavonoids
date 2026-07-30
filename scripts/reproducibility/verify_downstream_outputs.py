from pathlib import Path
import argparse

import pandas as pd
from pandas.testing import assert_frame_equal


def compare(
    canonical_path: Path,
    reproduced_path: Path,
    keys,
    atol: float,
):
    canonical = pd.read_csv(canonical_path)
    reproduced = pd.read_csv(reproduced_path)

    if keys:
        canonical = (
            canonical
            .sort_values(keys, kind="mergesort")
            .reset_index(drop=True)
        )
        reproduced = (
            reproduced
            .sort_values(keys, kind="mergesort")
            .reset_index(drop=True)
        )

    assert_frame_equal(
        canonical,
        reproduced,
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=atol,
    )

    print(
        f"PASS  {reproduced_path.name}: "
        f"{len(reproduced)} rows"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--canonical-root",
        default="results",
    )
    parser.add_argument(
        "--reproduced-root",
        default="results/reproduction_check",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-12,
    )
    args = parser.parse_args()

    canonical = Path(args.canonical_root)
    reproduced = Path(args.reproduced_root)

    compare(
        canonical
        / "model_predictions"
        / "flavonoid_library_1146_seedwise_predictions.csv",
        reproduced
        / "model_predictions"
        / "flavonoid_library_1146_seedwise_predictions.csv",
        ["compound_id"],
        args.atol,
    )

    compare(
        canonical
        / "model_evaluation"
        / "applicability_domain_11_targets.csv",
        reproduced
        / "model_evaluation"
        / "applicability_domain_11_targets.csv",
        ["target_name", "compound_id"],
        args.atol,
    )

    compare(
        canonical
        / "prioritisation"
        / "flavonoid_library_1146_prioritisation_table.csv",
        reproduced
        / "prioritisation"
        / "flavonoid_library_1146_prioritisation_table.csv",
        ["target_name", "compound_id"],
        args.atol,
    )

    print(
        "\nPASS: checkpoint inference, applicability-domain "
        "scores and prioritisation match the canonical outputs."
    )


if __name__ == "__main__":
    main()
