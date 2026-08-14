"""CLI to search extracted risks across every previously analyzed company.

Reads from outputs/risk_history.db, populated automatically each time
`agent.py` completes Step 4 (the diff) for a ticker.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from db import DB_PATH, search_risks

CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search the local risk history across all previously analyzed companies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python search.py \"supply chain\"\n"
            "  python search.py \"AI regulation\" --verdict added\n"
            "  python search.py \"cybersecurity\" --year 2024 --verdict materially_changed\n"
        ),
    )
    parser.add_argument("keyword", help="Keyword to search for in risk labels/summaries")
    parser.add_argument(
        "--verdict",
        choices=["added", "removed", "materially_changed", "unchanged"],
        default=None,
        help="Restrict to risks with this diff verdict",
    )
    parser.add_argument("--year", default=None, help="Restrict to a filing year, e.g. 2024")
    args = parser.parse_args()

    if not DB_PATH.exists():
        print(
            f"{DIM}No risk history yet at {DB_PATH}.{RESET}\n"
            f"Run {CYAN}python agent.py <TICKER>{RESET} for a few companies first."
        )
        return

    results = search_risks(args.keyword, verdict=args.verdict, year=args.year)

    if not results:
        print(f"No matches for {args.keyword!r}.")
        return

    print(f"{BOLD}{len(results)} match(es) for {args.keyword!r}:{RESET}\n")
    for r in results:
        verdict = r["verdict"] or "n/a"
        print(f"{CYAN}[{r['ticker']}]{RESET} {r['company_name']} — FY{r['filing_year']} — {BOLD}{verdict}{RESET}")
        print(f"  {r['label']}")
        if r["summary"]:
            print(f"  {DIM}{r['summary']}{RESET}")
        print()


if __name__ == "__main__":
    main()
