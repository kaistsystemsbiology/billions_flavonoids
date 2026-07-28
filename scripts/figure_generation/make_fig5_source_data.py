from pathlib import Path
import argparse

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill


SOURCE_TABLES = [
    ("Fig. 5b", "fig5b_class_balance_benchmark.csv", 11, 11),
    ("Fig. 5c", "fig5c_similarity_stratified.csv", 4, 4),
    ("Fig. 5d", "fig5d_bindingdb_external_validation.csv", 10, 11),
    ("Fig. 5e", "fig5e_nomination_tiers.csv", 5, 16),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        default="results/figure_source_data",
    )
    parser.add_argument(
        "--output",
        default=(
            "results/figure_source_data/"
            "Zhou and Lin et al-Source data_Figure 5.generated.xlsx"
        ),
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    frames = {}

    for sheet, filename, expected_rows, expected_columns in SOURCE_TABLES:
        path = source_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        if len(df) != expected_rows:
            raise ValueError(
                f"{filename}: expected {expected_rows} rows, "
                f"found {len(df)}"
            )

        if len(df.columns) != expected_columns:
            raise ValueError(
                f"{filename}: expected {expected_columns} columns, "
                f"found {len(df.columns)}"
            )

        frames[sheet] = df

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet, _, _, _ in SOURCE_TABLES:
            frames[sheet].to_excel(
                writer,
                sheet_name=sheet,
                index=False,
            )

    workbook = load_workbook(output)

    font = Font(name="DengXian", size=11, bold=False)
    fill = PatternFill(fill_type=None)
    border = Border()
    alignment = Alignment(
        horizontal="general",
        vertical="bottom",
        wrap_text=False,
    )

    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            for cell in row:
                cell.font = font
                cell.fill = fill
                cell.border = border
                cell.alignment = alignment

        for cells in worksheet.columns:
            width = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in cells
            )
            worksheet.column_dimensions[
                cells[0].column_letter
            ].width = min(max(width + 2, 10), 40)

    workbook.save(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
