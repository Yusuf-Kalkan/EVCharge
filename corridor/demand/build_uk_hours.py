"""Aggregate published UK rapid charging CSV into the frozen hourly analogue."""
import argparse
import csv
from collections import Counter
from datetime import date
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_file", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "inputs" / "uk_rapid_hour_counts.csv")
    args = parser.parse_args()
    counts = Counter()
    event_ids = set()
    with args.raw_file.open(encoding="latin-1", newline="") as source:
        for row in csv.DictReader(source):
            key = row["ChargingEvent"]
            if key in event_ids:
                raise ValueError(f"Duplicate event ID {key}")
            event_ids.add(key)
            weekend = date.fromisoformat(row["StartDate"]).weekday() >= 5
            hour = int(row["StartTime"].split(":")[0])
            if hour not in range(24):
                raise ValueError(f"Invalid hour {hour}")
            counts[weekend, hour] += 1
    assert len(event_ids) == 108746
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("day_type", "hour", "sessions"))
        writer.writerows((("weekend" if weekend else "weekday"), hour, counts[weekend,hour])
                         for weekend in (False, True) for hour in range(24))

if __name__ == "__main__":
    main()
