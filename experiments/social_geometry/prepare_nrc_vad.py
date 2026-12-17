"""Prepare local NRC VAD Lexicon v2.1 trait ratings (not redistributed with this repository).

The NRC Valence, Arousal, and Dominance (VAD) Lexicon v2.1 (Mohammad, 2018) prohibits
third-party redistribution. Obtain ``NRC-VAD-Lexicon-v2.1.tsv`` directly from the official
lexicon homepage:

    https://saifmohammad.com/WebPages/nrc-vad.html

Then run this script to match the 164 traits present in the 170-trait inventory and write
the local (gitignored) file ``data/benchmarks/social_geometry/nrc_vad_traits.csv``::

    python -m experiments.social_geometry.prepare_nrc_vad \\
        --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from orepe import BENCHMARKS_DIR, load_traits

NRC_VAD_URL = "https://saifmohammad.com/WebPages/nrc-vad.html"
DEFAULT_OUTPUT = BENCHMARKS_DIR / "social_geometry/nrc_vad_traits.csv"
EXPECTED_MATCH_COUNT = 164


def prepare_nrc_vad_csv(nrc_tsv: Path, output_csv: Path = DEFAULT_OUTPUT) -> int:
    """Extract matched valence/arousal/dominance entries from an official NRC VAD v2.1 TSV."""
    if not nrc_tsv.is_file():
        raise FileNotFoundError(
            f"NRC VAD TSV not found at {nrc_tsv}. Obtain NRC-VAD-Lexicon-v2.1.tsv from {NRC_VAD_URL}."
        )

    traits = [row["trait"] for row in load_traits()]
    lexicon: dict[str, tuple[float, float, float]] = {}
    with nrc_tsv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 4:
            raise ValueError(f"Unexpected NRC VAD TSV header in {nrc_tsv}: {header!r}")
        for row in reader:
            if len(row) < 4:
                continue
            term = row[0].strip()
            lexicon[term] = (float(row[1]), float(row[2]), float(row[3]))

    matched = [(t, *lexicon[t]) for t in traits if t in lexicon]
    if len(matched) != EXPECTED_MATCH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MATCH_COUNT} matched traits in NRC VAD v2.1, found {len(matched)}. "
            "Check that you supplied NRC-VAD-Lexicon-v2.1.tsv."
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trait", "valence", "arousal", "dominance"])
        for trait, val, aro, dom in matched:
            writer.writerow([trait, f"{val:.6f}", f"{aro:.6f}", f"{dom:.6f}"])
    return len(matched)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract local NRC VAD v2.1 trait subset (do not commit output)."
    )
    parser.add_argument(
        "--nrc-tsv",
        type=Path,
        required=True,
        help=f"Path to user-obtained NRC-VAD-Lexicon-v2.1.tsv ({NRC_VAD_URL}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (gitignored; default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()
    n = prepare_nrc_vad_csv(args.nrc_tsv, args.output)
    print(
        f"Wrote {n}/170 matched NRC VAD v2.1 trait ratings to {args.output}.\n"
        f"Attribution: Saif M. Mohammad (2018), NRC VAD Lexicon v2.1 ({NRC_VAD_URL})."
    )


if __name__ == "__main__":
    main()
