import argparse
import json
from pathlib import Path


def load_json(path: str | Path) -> dict:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare IDS experiment reports.")
    parser.add_argument("--spider-report", required=True)
    parser.add_argument("--citadel-report", required=True)
    parser.add_argument("--output", default="benchmarks/comparison_reports/comparison.json")
    args = parser.parse_args()

    spider = load_json(args.spider_report)
    citadel = load_json(args.citadel_report)

    comparison = {
        "spider": spider,
        "citadel": citadel,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(f"Saved benchmark comparison to {output}")


if __name__ == "__main__":
    main()

