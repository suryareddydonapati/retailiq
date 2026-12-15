"""Create RetailIQ's canonical daily series from the official UCI workbook."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.uci_online_retail_ii import prepare_online_retail_ii


def main() -> None:
    workbook = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/online_retail_II.xlsx"
    frame, quality = prepare_online_retail_ii(workbook)
    output_dir = ROOT / "data/real_world"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "online_retail_ii_daily.csv", index=False)
    (output_dir / "online_retail_ii_quality.json").write_text(
        json.dumps(quality, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
