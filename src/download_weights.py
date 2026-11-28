#!/usr/bin/env python3
"""
Model Weight Downloader and Integrity Verifier.

Downloads fine-tuned model checkpoints from GitHub Releases (or alternative mirrors/local directories),
validates their SHA-256 checksums against models/manifest.json, and handles resumable downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ModelDistributionError(Exception):
    """Base exception for model distribution and integrity errors."""
    pass


class ChecksumMismatchError(ModelDistributionError):
    """Raised when downloaded file SHA-256 does not match manifest."""
    pass


class ManifestNotFoundError(ModelDistributionError):
    """Raised when models/manifest.json cannot be located."""
    pass


def find_repo_root(start_path: Optional[Path] = None) -> Path:
    """Find repository root containing models/manifest.json or .git."""
    curr = (start_path or Path(__file__).resolve().parent).resolve()
    for _ in range(5):
        if (curr / "models" / "manifest.json").exists() or (curr / ".git").exists():
            return curr
        if curr.parent == curr:
            break
        curr = curr.parent
    return Path.cwd()


def load_manifest(manifest_path: Optional[Path] = None, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load model distribution manifest."""
    root = repo_root or find_repo_root()
    path = manifest_path or (root / "models" / "manifest.json")
    if not path.exists():
        raise ManifestNotFoundError(f"Manifest not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hexdigest for a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest().lower()


def format_bytes(size_bytes: int) -> str:
    """Format bytes into human-readable string (KB, MB, GB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def _file_matches_spec(
    target: Path,
    rel_path: str,
    expected_size: Optional[int],
    expected_sha256: str,
    quick: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Validate file size and SHA-256, allowing CRLF/LF invariance for JSON metadata files."""
    actual_size = target.stat().st_size
    exp_sha = (expected_sha256 or "").lower()
    is_json_text = target.suffix.lower() == ".json"

    if expected_size is not None and actual_size == expected_size:
        if quick or not exp_sha:
            return True, None
        actual_sha = compute_sha256(target)
        if actual_sha == exp_sha:
            return True, None

    if is_json_text and exp_sha:
        raw = target.read_bytes()
        lf_bytes = raw.replace(b"\r\n", b"\n")
        crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
        for candidate in (lf_bytes, crlf_bytes):
            if (expected_size is None or len(candidate) == expected_size) and (
                hashlib.sha256(candidate).hexdigest().lower() == exp_sha
            ):
                return True, None

    if expected_size is not None and actual_size != expected_size:
        return (
            False,
            f"Size mismatch for {rel_path}: expected {expected_size} bytes ({format_bytes(expected_size)}), "
            f"got {actual_size} bytes ({format_bytes(actual_size)})",
        )

    actual_sha256 = compute_sha256(target)
    return (
        False,
        f"SHA-256 mismatch for {rel_path}:\n"
        f"  Expected: {exp_sha}\n"
        f"  Got:      {actual_sha256}",
    )


def verify_checkpoint(
    variant: str,
    manifest: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    quick: bool = False
) -> Tuple[bool, List[str]]:
    """
    Verify integrity of model checkpoint files for the given variant.

    Args:
        variant: 'fp32' or 'int8'
        manifest: Loaded manifest dictionary (loads default if None)
        repo_root: Root path of repository
        quick: If True, only checks existence and byte size without full SHA-256 hash.

    Returns:
        (is_valid, errors_list)
    """
    root = repo_root or find_repo_root()
    mf = manifest or load_manifest(repo_root=root)
    variants = mf.get("variants", {})
    if variant not in variants:
        return False, [f"Unknown variant '{variant}'. Available: {list(variants.keys())}"]

    var_cfg = variants[variant]
    errors: List[str] = []

    for file_spec in var_cfg.get("files", []):
        rel_path = file_spec["relative_path"]
        target = root / rel_path
        expected_size = file_spec.get("size_bytes")
        expected_sha256 = file_spec.get("sha256", "").lower()

        if not target.exists():
            errors.append(f"Missing file: {rel_path}")
            continue

        matched, err_msg = _file_matches_spec(
            target=target,
            rel_path=rel_path,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            quick=quick,
        )
        if not matched and err_msg:
            errors.append(err_msg)

    return (len(errors) == 0), errors


def download_file(
    url: str,
    dest_path: Path,
    expected_sha256: str,
    expected_size: Optional[int] = None,
    resume: bool = True,
    quiet: bool = False,
    local_source: Optional[Path] = None
) -> None:
    """
    Download a file with resume support and SHA-256 verification.
    If local_source is provided and exists, copies from local_source instead of HTTP.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    # Local source fallback / copy
    if local_source and local_source.exists():
        if not quiet:
            print(f"[copy] Copying from local source: {local_source.name} -> {dest_path.name}")
        import shutil
        shutil.copy2(local_source, tmp_path)
        actual_sha256 = compute_sha256(tmp_path)
        if expected_sha256 and actual_sha256 != expected_sha256.lower():
            if tmp_path.exists():
                tmp_path.unlink()
            raise ChecksumMismatchError(
                f"SHA-256 mismatch from local source {local_source}:\n"
                f"  Expected: {expected_sha256}\n  Got:      {actual_sha256}"
            )
        os.replace(tmp_path, dest_path)
        if not quiet:
            print(f"[ok] Verified and placed: {dest_path.name}")
        return

    # HTTP / HTTPS download
    headers = {"User-Agent": "MalaysianNER-ModelDownloader/1.0"}
    existing_bytes = 0

    if resume and tmp_path.exists():
        existing_bytes = tmp_path.stat().st_size
        if expected_size and existing_bytes >= expected_size:
            # Maybe already downloaded to .tmp, verify SHA-256
            if not quiet:
                print(f"[resume] Verifying existing partial file: {tmp_path.name}...")
            actual_sha256 = compute_sha256(tmp_path)
            if actual_sha256 == expected_sha256.lower():
                os.replace(tmp_path, dest_path)
                if not quiet:
                    print(f"[ok] Existing tmp file verified and placed: {dest_path.name}")
                return
            else:
                existing_bytes = 0
                tmp_path.unlink()
        elif existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    total_size = expected_size or 0

    try:
        resp = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # Range Not Satisfiable
            if tmp_path.exists():
                tmp_path.unlink()
            existing_bytes = 0
            headers.pop("Range", None)
            req = urllib.request.Request(url, headers=headers)
            resp = urllib.request.urlopen(req, timeout=30)
        elif e.code == 404:
            raise ModelDistributionError(
                f"HTTP 404 Not Found at release URL: {url}\n"
                f"Ensure GitHub Release 'v1.0.0' has been published with '{dest_path.name}' attached, "
                f"or restore from a local copy using: python src/download_weights.py --source-dir <path>"
            ) from e
        else:
            raise

    # Handle range responses
    is_resumed = (resp.getcode() == 206)
    if not is_resumed:
        existing_bytes = 0
        content_len = resp.headers.get("Content-Length")
        if content_len:
            total_size = int(content_len)
    else:
        content_len = resp.headers.get("Content-Length")
        if content_len and not total_size:
            total_size = existing_bytes + int(content_len)

    mode = "ab" if is_resumed else "wb"
    downloaded_bytes = existing_bytes
    start_time = time.time()
    last_print = start_time

    chunk_size = 256 * 1024  # 256 KB

    try:
        with open(tmp_path, mode) as out_f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded_bytes += len(chunk)

                now = time.time()
                if not quiet and (now - last_print >= 0.5 or (total_size and downloaded_bytes >= total_size)):
                    elapsed = max(now - start_time, 0.001)
                    speed = (downloaded_bytes - existing_bytes) / elapsed
                    speed_str = f"{format_bytes(int(speed))}/s"
                    if total_size:
                        pct = (downloaded_bytes / total_size) * 100
                        print(
                            f"\r[download] {dest_path.name}: {format_bytes(downloaded_bytes)} / {format_bytes(total_size)} "
                            f"({pct:5.1f}%) - {speed_str}    ",
                            end="",
                            flush=True
                        )
                    else:
                        print(
                            f"\r[download] {dest_path.name}: {format_bytes(downloaded_bytes)} - {speed_str}    ",
                            end="",
                            flush=True
                        )
                    last_print = now

        if not quiet:
            print()  # newline after progress

    except Exception:
        # Keep partial file for resumption if some bytes were written
        raise

    # Verify SHA-256
    if not quiet:
        print(f"[verify] Calculating SHA-256 checksum for {dest_path.name}...")

    actual_sha256 = compute_sha256(tmp_path)
    if expected_sha256 and actual_sha256 != expected_sha256.lower():
        if tmp_path.exists():
            tmp_path.unlink()
        raise ChecksumMismatchError(
            f"Checksum verification failed for {dest_path.name}!\n"
            f"  Expected: {expected_sha256}\n"
            f"  Actual:   {actual_sha256}\n"
            f"Downloaded temporary file has been removed for security."
        )

    # Atomic move
    os.replace(tmp_path, dest_path)
    if not quiet:
        print(f"[success] Verified and installed: {dest_path.name} ({format_bytes(downloaded_bytes)})\n")


def download_variant(
    variant: str,
    manifest: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    force: bool = False,
    source_url: Optional[str] = None,
    source_dir: Optional[Path] = None,
    quiet: bool = False
) -> bool:
    """
    Download and verify all assets for a given variant ('fp32' or 'int8').
    """
    root = repo_root or find_repo_root()
    mf = manifest or load_manifest(repo_root=root)
    variants = mf.get("variants", {})

    if variant not in variants:
        print(f"Error: Unknown variant '{variant}'. Choices: {list(variants.keys())}", file=sys.stderr)
        return False

    var_cfg = variants[variant]
    name = var_cfg.get("name", variant)
    desc = var_cfg.get("description", "")

    if not quiet:
        print(f"============================================================")
        print(f"Target Variant: {variant.upper()} ({name})")
        print(f"Description:    {desc}")
        print(f"Target Dir:     {var_cfg.get('target_directory')}")
        print(f"============================================================")

    # Check if already present and verified
    if not force:
        is_valid, errors = verify_checkpoint(variant, manifest=mf, repo_root=root, quick=False)
        if is_valid:
            if not quiet:
                print(f"[ok] Checkpoint '{variant}' is already installed and verified! Nothing to download.")
                print(f"     Use --force to re-download.")
            return True
        else:
            if not quiet:
                print(f"[notice] Verification failed for existing checkpoint files; proceeding to download:")
                for err in errors:
                    print(f"  - {err}")

    # Process all required files
    for file_spec in var_cfg.get("files", []):
        filename = file_spec["filename"]
        rel_path = file_spec["relative_path"]
        expected_size = file_spec.get("size_bytes")
        expected_sha256 = file_spec.get("sha256")
        dest_path = root / rel_path

        # Check if individual file is already valid
        if not force and dest_path.exists():
            matched, _ = _file_matches_spec(dest_path, rel_path, expected_size, expected_sha256, quick=False)
            if matched:
                if not quiet:
                    print(f"[skip] {dest_path.name} is already present and matches SHA-256.")
                continue

        # Determine download URL or local source
        local_src_file: Optional[Path] = None
        if source_dir:
            src_dir_path = Path(source_dir)
            # Try same relative path first, then flat filename
            candidate1 = src_dir_path / rel_path
            candidate2 = src_dir_path / filename
            if candidate1.exists():
                local_src_file = candidate1
            elif candidate2.exists():
                local_src_file = candidate2

        url = file_spec["download_url"]
        if source_url:
            base = source_url.rstrip("/")
            url = f"{base}/{filename}"

        try:
            download_file(
                url=url,
                dest_path=dest_path,
                expected_sha256=expected_sha256,
                expected_size=expected_size,
                quiet=quiet,
                local_source=local_src_file
            )
        except Exception as e:
            print(f"\n[error] Failed to retrieve {filename}: {e}", file=sys.stderr)
            return False

    # Final overall verification
    is_valid, errors = verify_checkpoint(variant, manifest=mf, repo_root=root, quick=False)
    if is_valid:
        if not quiet:
            print(f"[DONE] Variant '{variant}' successfully installed and verified in {var_cfg.get('target_directory')}.")
        return True
    else:
        print(f"\n[error] Post-download verification failed for variant '{variant}':", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Malaysian PII NER Model Weight Downloader and Integrity Verifier"
    )
    parser.add_argument(
        "--variant",
        choices=["fp32", "int8", "all"],
        default="fp32",
        help="Model variant to download/verify (default: fp32)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing local files against manifest without downloading"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist and pass verification"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to manifest.json (default: models/manifest.json)"
    )
    parser.add_argument(
        "--source-url",
        type=str,
        default=None,
        help="Custom base URL for release assets (override GitHub release URL)"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Local directory to copy weights from (useful for offline setup or testing)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress download progress output"
    )

    args = parser.parse_args()
    root = find_repo_root()

    try:
        manifest = load_manifest(args.manifest, repo_root=root)
    except Exception as e:
        print(f"Error loading manifest: {e}", file=sys.stderr)
        return 1

    variants_to_process = ["fp32", "int8"] if args.variant == "all" else [args.variant]

    if args.verify:
        all_passed = True
        print("============================================================")
        print("Model Integrity Verification")
        print("============================================================")
        for var in variants_to_process:
            print(f"\nChecking [{var.upper()}] in {manifest['variants'][var]['target_directory']}...")
            passed, errors = verify_checkpoint(var, manifest=manifest, repo_root=root, quick=False)
            if passed:
                print(f"  [PASS] All files present with valid SHA-256 checksums.")
            else:
                print(f"  [FAIL] Issues detected:")
                for err in errors:
                    print(f"    - {err}")
                all_passed = False
        print("\n============================================================")
        if all_passed:
            print("Status: ALL CHECKPOINTS VALID")
            return 0
        else:
            print("Status: VERIFICATION FAILED - Run without --verify to download missing/corrupt weights.")
            return 1

    # Perform downloads
    success = True
    for var in variants_to_process:
        ok = download_variant(
            variant=var,
            manifest=manifest,
            repo_root=root,
            force=args.force,
            source_url=args.source_url,
            source_dir=args.source_dir,
            quiet=args.quiet
        )
        if not ok:
            success = False

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
