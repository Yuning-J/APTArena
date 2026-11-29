"""Build the manuscript's supplementary artifact as one zip file from the files tracked in git.

The bundle holds the signal-feedback package, its runners, tests, specifications and archived
summaries, a README, a requirements file and a manifest of SHA-256 digests. It is built only
from a clean checkout, so its contents are exactly those of one revision.

Run from the repository root:

    python -m experiments.build_signal_feedback_artifact --output /path/to/artifact.zip
"""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIRECTORY = "supplementary-artifact"
TRACKED_PATTERNS = (
    "LICENSE",
    "signal_feedback",
    "experiments/*signal_feedback*",
    "tests/test_signal_feedback_*",
    "docs/signal_feedback/ARTIFACT_README.md",
    "docs/signal_feedback/SPEC.md",
    "docs/signal_feedback/SCORE_QUALITY_SPEC.md",
    "docs/signal_feedback/POLICY_BOUNDARY_SPEC.md",
    "docs/signal_feedback/RESPONSE_FLIP_SPEC.md",
    "docs/signal_feedback/EXPLOIT_PREDICTION_SPEC.md",
    "docs/signal_feedback/EMPIRICAL_SHARES_INPUTS.tsv",
    "docs/signal_feedback/results",
)
README_SOURCE = "docs/signal_feedback/ARTIFACT_README.md"
REQUIREMENTS = "numpy==2.5.5\nmatplotlib==3.11.2\n"
# Every archive member carries this timestamp so that one revision always gives the same bytes.
MEMBER_TIMESTAMP = (2026, 1, 1, 0, 0, 0)


def git_output(*arguments):
    completed = subprocess.run(
        ("git", *arguments), cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True,
    )
    return completed.stdout


def tracked_paths():
    """Repository-relative paths of the tracked files the bundle contains, sorted."""
    listed = git_output("ls-files", "-z", "--", *TRACKED_PATTERNS)
    paths = []
    for path in listed.split("\0"):
        if path and path != README_SOURCE:
            paths.append(path)
    return sorted(paths)


def bundle_members(paths):
    """(member name, content) of every file in the bundle, the manifest last."""
    members = [("README.md", (REPOSITORY_ROOT / README_SOURCE).read_bytes()), ("requirements.txt", REQUIREMENTS.encode())]
    for path in paths:
        members.append((path, (REPOSITORY_ROOT / path).read_bytes()))

    manifest_lines = [f"# built from revision {git_output('rev-parse', 'HEAD').strip()}"]
    for name, content in members:
        manifest_lines.append(f"{hashlib.sha256(content).hexdigest()}  {name}")
    members.append(("MANIFEST.sha256", ("\n".join(manifest_lines) + "\n").encode()))
    return members


def write_bundle(members, output):
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, content in members:
            member = zipfile.ZipInfo(f"{BUNDLE_DIRECTORY}/{name}", date_time=MEMBER_TIMESTAMP)
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o644 << 16
            bundle.writestr(member, content)


def main():
    parser = argparse.ArgumentParser(description="Build the supplementary artifact from the tracked files.")
    parser.add_argument("--output", type=Path, required=True, help="path for the zip file")
    arguments = parser.parse_args()

    uncommitted = git_output("status", "--porcelain", "--", *TRACKED_PATTERNS)
    if uncommitted:
        raise SystemExit("commit or remove these changes before building the artifact:\n" + uncommitted)

    members = bundle_members(tracked_paths())
    write_bundle(members, arguments.output)
    print(f"{arguments.output}: {len(members)} files, sha256 {hashlib.sha256(arguments.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
