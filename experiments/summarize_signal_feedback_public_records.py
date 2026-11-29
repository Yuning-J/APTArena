"""Recount the public-record inputs to the descriptive attribute-share variant."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timezone
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import quantiles


DOCS = Path(__file__).resolve().parents[1] / "docs" / "signal_feedback"
SOURCE_MANIFEST = DOCS / "EMPIRICAL_SHARES_INPUTS.tsv"
COUNTS_FILE = DOCS / "results" / "empirical_shares_input_counts.json"
FIRST_DAY = date(2021, 4, 14)
LAST_DAY = date(2026, 10, 26)
SNAPSHOT_DAY = "2026-10-27"
KEV_FILE = "known_exploited_vulnerabilities.csv"


def utc_timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def network_attack_vector(metrics):
    """Return the selected CVSS v3 attack-vector flag, or None if absent."""
    # min() keeps the first candidate for an exact tie, preserving feed order.
    candidates = []
    for version in ("31", "30"):
        for metric in metrics.get(f"cvssMetricV{version}", ()):
            vector = metric["cvssData"]["vectorString"]
            if vector:
                candidates.append((metric.get("type") != "Primary", version != "31", vector))
    if not candidates:
        return None
    selected = min(candidates, key=lambda choice: choice[:2])
    return "AV:N" in selected[2].split("/")


def automatable_assessment(metrics):
    """Return the latest valid Automatable decision recorded by NVD, if present."""
    decisions = []
    for metric in metrics.get("ssvcV203", ()):
        assessment = metric["ssvcData"]
        values = [
            str(value).casefold()
            for option in assessment.get("options", ())
            for name, value in option.items()
            if name.casefold() == "automatable"
        ]
        if len(values) == 1 and values[0] in ("yes", "no"):
            assessed_at = utc_timestamp(assessment["timestamp"]) if assessment.get("timestamp") else None
            decisions.append((assessed_at, values[0] == "yes"))
    if not decisions:
        return None
    earliest = datetime.min.replace(tzinfo=timezone.utc)
    return max(decisions, key=lambda choice: choice[0] or earliest)[1]


def verified_sources(directory):
    """Check the frozen digests before using any source in the listed order."""
    with SOURCE_MANIFEST.open(newline="", encoding="utf-8") as manifest:
        entries = list(csv.DictReader(manifest, delimiter="\t"))
    for entry in entries:
        path = directory / entry["file"]
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if digest != entry["file_sha256"]:
            raise ValueError(f"Source SHA-256 differs from manifest: {path.name}")
    return [directory / entry["file"] for entry in entries if entry["file"] != KEV_FILE]


def snapshot_cohort(feeds):
    """Keep the latest NVD record per CVE before applying date and status filters."""
    latest = {}
    for feed in feeds:
        with gzip.open(feed, "rt", encoding="utf-8") as source:
            page = json.load(source)
        if page["version"] != "2.0" or len(page["vulnerabilities"]) != page["totalResults"]:
            raise ValueError(f"Incomplete or unsupported NVD feed: {feed.name}")
        for item in page["vulnerabilities"]:
            cve = item["cve"]
            identifier = cve["id"]
            modified = utc_timestamp(cve["lastModified"])
            previous = latest.get(identifier)
            if previous is not None and modified < previous[0]:
                continue
            published = utc_timestamp(cve["published"]).date()
            fields = None
            if FIRST_DAY <= published <= LAST_DAY and cve["vulnStatus"] != "Rejected":
                metrics = cve.get("metrics", {})
                fields = (published, network_attack_vector(metrics), automatable_assessment(metrics))
            latest[identifier] = (modified, fields)
        del page
    return {identifier: fields for identifier, (_, fields) in latest.items() if fields is not None}


def kev_listings(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        listings = {}
        for entry in csv.DictReader(source):
            identifier = entry["cveID"]
            if identifier in listings:
                raise ValueError(f"Duplicate KEV identifier: {identifier}")
            listings[identifier] = date.fromisoformat(entry["dateAdded"])
    return listings


def aggregate_inputs(cohort, listings):
    """Export counts and a lag histogram without releasing CVE-level rows."""
    by_month = defaultdict(Counter)
    listing_lags = Counter()
    for identifier, (published, network, automatable) in cohort.items():
        counts = by_month[published.isoformat()[:7]]
        counts["cves"] += 1
        counts["with_cvss_v3"] += network is not None
        counts["network"] += network is True
        counts["with_ssvc_automatable"] += automatable is not None
        counts["automatable"] += automatable is True
        listing = listings.get(identifier)
        if listing is not None and listing <= LAST_DAY:
            counts["kev"] += 1
            listing_lags[(listing - published).days] += 1
    return {
        "snapshot_date": SNAPSHOT_DAY,
        "first_publication_date": FIRST_DAY.isoformat(),
        "last_publication_and_kev_date": LAST_DAY.isoformat(),
        "publication_month_counts": {month: dict(counts) for month, counts in by_month.items()},
        "kev_listing_lag_histogram_days": {str(days): count for days, count in listing_lags.items()},
    }


def summarize(aggregates):
    totals = Counter()
    for counts in aggregates["publication_month_counts"].values():
        totals.update(counts)
    lags = Counter({int(days): count for days, count in aggregates["kev_listing_lag_histogram_days"].items()})
    if lags.total() != totals["kev"]:
        raise ValueError("KEV lag histogram and cohort counts disagree")
    return {
        "counts": dict(totals),
        "network_share": totals["network"] / totals["with_cvss_v3"],
        "automatable_share": totals["automatable"] / totals["with_ssvc_automatable"],
        "kev_share": totals["kev"] / totals["cves"],
        "kev_listing_lag_quartiles_days": quantiles(list(lags.elements()), method="inclusive"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="recount and check the original NVD and KEV files")
    arguments = parser.parse_args()
    archived = json.loads(COUNTS_FILE.read_text(encoding="utf-8"))
    if arguments.source_dir is not None:
        feeds = verified_sources(arguments.source_dir)
        cohort = snapshot_cohort(feeds)
        observed = aggregate_inputs(cohort, kev_listings(arguments.source_dir / KEV_FILE))
        if observed != archived:
            raise SystemExit("Recount does not match the bundled input counts")
    print(json.dumps(summarize(archived), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
