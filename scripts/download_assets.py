#!/usr/bin/env python3
"""Download pre-extracted direction banks and the 204k synthetic trait-story dataset.

By default, assets are placed under ``release_assets/`` (gitignored except for
``README.md`` and ``checksums.sha256``) so library loaders
(``TraitDirectionBank.from_release_assets``) discover them automatically.

Integrity model
---------------
Verification always checks downloaded files against the **Git-tracked repository
manifest** (``release_assets/checksums.sha256``) and enforces the exact expected
complete file inventory, direction-bank schema (model key, method, 170 traits,
``L-1`` layers, pre-normalization norms), and retained-story manifest schema for the
selected subset.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from orepe.bank import VALID_METHODS, TraitDirectionBank
from orepe.config import RELEASE_ASSETS_DIR, REPO_ROOT, load_models, load_trait_names
from orepe.extract import load_retained_story_ids

DEFAULT_HF_REPO_ID = os.environ.get(
    "OREPE_HF_REPO",
    "OpenMOSS-Team/Social-Representations-ORepE",
)
# Default HuggingFace release tag; for strict immutability, pin a 40-char commit SHA via
# OREPE_HF_REVISION or --revision <commit-sha> (downloads are always verified against checksums.sha256).
DEFAULT_HF_REVISION = os.environ.get("OREPE_HF_REVISION", "v1.0.0")
TRUSTED_MANIFEST_PATH = REPO_ROOT / "release_assets" / "checksums.sha256"

ALLOW_PATTERNS = {
    "all": ["directions/**", "datasets/social_trait_stories/**"],
    "directions": ["directions/**"],
    "stories": ["datasets/social_trait_stories/**"],
    "qwen3.5-27b": ["directions/qwen3.5-27b/**"],
    "mistral-small-3.2-24b": ["directions/mistral-small-3.2-24b/**"],
    "llama-3.3-70b": ["directions/llama-3.3-70b/**"],
}


def expected_inventory(subset: str) -> set[str]:
    """Return the exact complete set of expected relative file paths for ``subset``."""
    models = sorted(load_models().keys())
    traits = load_trait_names()

    def _model_files(model_key: str) -> set[str]:
        return {
            f"directions/{model_key}/{m}.npz" for m in VALID_METHODS
        } | {
            f"directions/{model_key}/metadata.json",
            f"directions/{model_key}/retained_story_ids.json",
        }

    story_files = {
        "datasets/social_trait_stories/topics.json",
        "datasets/social_trait_stories/traits.json",
        *(f"datasets/social_trait_stories/traits/{t}.jsonl" for t in traits),
    }

    if subset == "all":
        out = set(story_files)
        for mk in models:
            out |= _model_files(mk)
        return out
    if subset == "directions":
        out: set[str] = set()
        for mk in models:
            out |= _model_files(mk)
        return out
    if subset == "stories":
        return story_files
    if subset in models:
        return _model_files(subset)
    raise ValueError(f"Unknown subset {subset!r}; expected one of {sorted(ALLOW_PATTERNS)}.")


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` in 4 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(
    target_dir: Path,
    *,
    subset: str = "all",
    manifest_path: Path | None = None,
) -> int:
    """Verify downloaded files against a trusted ``checksums.sha256`` manifest.

    Enforces:
      1. Complete file inventory matching ``expected_inventory(subset)`` (rejects truncated
         or tampered manifests missing expected entries).
      2. Exact SHA-256 digest match for every file in the inventory.
      3. Full direction-bank schema validation (model key, method, 170 traits, ``L-1``
         layers, positive finite pre-normalization norms) for every ``.npz`` file.
      4. Retained-story manifest validation (model key and unique ID count) for every
         ``retained_story_ids.json``.
    """
    expected_files = expected_inventory(subset)
    manifest = manifest_path if manifest_path is not None else TRUSTED_MANIFEST_PATH
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Trusted checksum manifest not found at {manifest}. "
            "Pass --manifest to specify an explicit trusted checksums.sha256 file."
        )

    manifest_entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "  " not in line:
            raise ValueError(f"Malformed checksum line {line_no} in {manifest}: {line!r}")
        expected_hash, rel_path = line.split("  ", 1)
        if rel_path in manifest_entries:
            raise ValueError(f"Duplicate manifest entry for {rel_path!r} in {manifest}.")
        manifest_entries[rel_path] = expected_hash

    missing_in_manifest = sorted(expected_files - set(manifest_entries.keys()))
    if missing_in_manifest:
        raise ValueError(
            f"Checksum manifest {manifest} is incomplete for subset={subset!r}: "
            f"missing {len(missing_in_manifest)} expected entries (e.g., {missing_in_manifest[:5]})."
        )

    canonical_traits = load_trait_names()
    verified = 0
    for rel_path in sorted(expected_files):
        expected_hash = manifest_entries[rel_path]
        fpath = target_dir / rel_path
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected asset missing: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {expected_hash}, got {actual}."
            )
        if fpath.suffix == ".npz":
            parts = Path(rel_path).parts
            if len(parts) != 3 or parts[0] != "directions":
                raise ValueError(f"Unexpected .npz asset location: {rel_path!r}")
            model_key = parts[1]
            method = fpath.stem
            bank = TraitDirectionBank.load(fpath)
            bank.validate_compatibility(
                expected_model_key=model_key,
                expected_method=method,
                required_traits=canonical_traits,
                require_complete_layers=True,
                require_norms=True,
            )
        elif fpath.name == "retained_story_ids.json":
            model_key = Path(rel_path).parts[1]
            load_retained_story_ids(fpath, expected_model_key=model_key)
        verified += 1

    return verified


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ORepE direction banks and synthetic story dataset from HuggingFace."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_HF_REPO_ID,
        help=f"HuggingFace dataset repository ID (default: {DEFAULT_HF_REPO_ID}).",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_HF_REVISION,
        help=(
            f"HuggingFace revision tag or pinned 40-char commit SHA (default: {DEFAULT_HF_REVISION}; "
            "verified against checksums.sha256)."
        ),
    )
    parser.add_argument(
        "--subset",
        choices=list(ALLOW_PATTERNS.keys()),
        default="all",
        help="Subset of assets to download (default: all).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=RELEASE_ASSETS_DIR,
        help=f"Local destination directory (default: {RELEASE_ASSETS_DIR}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Trusted SHA-256 manifest (default: Git-tracked {TRUSTED_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading and verify existing local files against the trusted manifest.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 verification after download.",
    )
    args = parser.parse_args()

    if not args.verify_only:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface-hub is required to download assets: pip install huggingface-hub"
            ) from exc

        args.target_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Downloading subset={args.subset!r} from {args.repo_id!r} "
            f"(revision={args.revision!r}) to {args.target_dir} ..."
        )
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            local_dir=str(args.target_dir),
            allow_patterns=ALLOW_PATTERNS[args.subset],
            ignore_patterns=["checksums.sha256"],
        )
        print("Download complete.")

    if not args.skip_verify:
        n = verify_checksums(args.target_dir, subset=args.subset, manifest_path=args.manifest)
        print(
            f"Verified SHA-256 integrity, complete inventory, and schemas for {n} files "
            f"(subset={args.subset!r})."
        )


if __name__ == "__main__":
    main()
