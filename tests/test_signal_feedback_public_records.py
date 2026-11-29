"""Regression checks for the public-record cohort and assessment selection."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.summarize_signal_feedback_public_records import (
    COUNTS_FILE, automatable_assessment, network_attack_vector, snapshot_cohort, summarize,
)


def vector(metric_type, attack_vector):
    return {"type": metric_type, "cvssData": {"vectorString": f"AV:{attack_vector}/AC:L"}}


def assessment(day, value, source):
    return {"source": source, "ssvcData": {"timestamp": day, "options": [{"Automatable": value}]}}


class PublicRecordInputTest(unittest.TestCase):
    def test_cvss_prefers_primary_then_version_then_feed_order(self):
        self.assertTrue(network_attack_vector({
            "cvssMetricV31": [vector("Secondary", "L")],
            "cvssMetricV30": [vector("Primary", "N")],
        }))
        self.assertFalse(network_attack_vector({
            "cvssMetricV31": [vector("Primary", "L"), vector("Primary", "N")],
            "cvssMetricV30": [vector("Primary", "N")],
        }))
        self.assertIsNone(network_attack_vector({}))

    def test_ssvc_uses_latest_valid_assessment_across_sources(self):
        self.assertTrue(automatable_assessment({"ssvcV203": [
            assessment("2026-08-01T00:00:00Z", "no", "first"),
            assessment("2026-08-02T00:00:00Z", "Yes", "other"),
            assessment("2026-08-02T00:00:00Z", "no", "first"),
            assessment("2026-08-03T00:00:00Z", "unknown", "first"),
        ]}))
        self.assertIsNone(automatable_assessment({}))

    def test_modified_feed_resolves_tie_before_rejection_filter(self):
        record = {
            "id": "CVE-2026-1000",
            "published": "2026-10-26T23:59:59Z",
            "lastModified": "2026-10-27T00:00:00Z",
            "vulnStatus": "Analyzed",
        }
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("year.json.gz", "modified.json.gz")]
            for path, status in zip(paths, ("Analyzed", "Rejected"), strict=True):
                cve = dict(record, vulnStatus=status)
                with gzip.open(path, "wt", encoding="utf-8") as feed:
                    json.dump({"version": "2.0", "totalResults": 1, "vulnerabilities": [{"cve": cve}]}, feed)
            self.assertIn(record["id"], snapshot_cohort(paths[:1]))
            self.assertEqual({}, snapshot_cohort(paths))

    def test_bundled_counts_match_manuscript(self):
        totals = summarize(json.loads(COUNTS_FILE.read_text(encoding="utf-8")))
        self.assertEqual({
            "cves": 244134,
            "with_cvss_v3": 232217,
            "network": 172112,
            "with_ssvc_automatable": 199667,
            "automatable": 46430,
            "kev": 1007,
        }, totals["counts"])
        self.assertEqual([1, 15, 117], totals["kev_listing_lag_quartiles_days"])
        self.assertEqual(0.74, round(totals["network_share"], 2))
        self.assertEqual(0.23, round(totals["automatable_share"], 2))
