"""Build the utilization-constrained table directly from the financial ledger."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "investment/results/utilization_portfolios.csv").open(encoding="utf-8-sig", newline="") as file:
        results = {r["scenario"]: r for r in csv.DictReader(file) if r["budget_tl"] == "9000000"}
    keys = (("cautious_existing_reference_national", "National DC proxy"),
            ("cautious_existing_reference_uk_hpc", "UK high-power proxy"),
            ("cautious_existing_reference_stress25", "Cautious inventory"),
            ("cautious_existing_reference_stress30", "Cautious inventory"),
            ("registry_upper_reference_stress30", "Upper inventory"),
            ("registry_upper_exclude_route_endpoints_stress30", "Upper, endpoints out"),
            ("cautious_existing_reference_uncapped", "Cautious, optimistic"))
    lines = []
    for key, label in keys:
        row = results[key]
        limit = f"{float(row['cap_pct']):.1f}" + r"\%" if not key.endswith("_uncapped") else "None"
        lines.append(f"{label} & {limit} & {row['sites']} & {int(row['capex_tl']) / 1e6:.2f} & "
                     f"{int(row['npv_tl']) / 1e6:+.2f} " + r"\\")
    (ROOT / "paper_investment_rows.tex").write_text("\n".join(lines + [r"\bottomrule", ""]), encoding="utf-8")


if __name__ == "__main__":
    main()
