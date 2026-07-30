from pathlib import Path
import argparse

import pandas as pd
from pandas.testing import assert_frame_equal


FILES = [
    "fig5a_workflow_counts.csv",
    "fig5b_class_balance_benchmark.csv",
    "fig5c_similarity_stratified.csv",
    "fig5d_bindingdb_external_validation.csv",
    "fig5e_nomination_tiers.csv",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--canonical-dir",
        default="results/figure_source_data",
    )
    parser.add_argument(
        "--reproduced-dir",
        default="results/figure_source_data_reproduced",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-12,
    )
    args = parser.parse_args()

    canonical_dir = Path(args.canonical_dir)
    reproduced_dir = Path(args.reproduced_dir)

    for filename in FILES:
        canonical_path = canonical_dir / filename
        reproduced_path = reproduced_dir / filename

        if not canonical_path.is_file():
            raise FileNotFoundError(canonical_path)

        if not reproduced_path.is_file():
            raise FileNotFoundError(reproduced_path)

        canonical = pd.read_csv(canonical_path)
        reproduced = pd.read_csv(reproduced_path)

        assert_frame_equal(
            canonical,
            reproduced,
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=args.atol,
        )

        print(
            f"PASS  {filename}: "
            f"{len(canonical)} rows × "
            f"{len(canonical.columns)} columns"
        )

    print(
        "\nPASS: all reproduced Fig. 5 source tables "
        "match the deposited canonical tables."
    )


if __name__ == "__main__":
    main()
