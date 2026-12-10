"""Standalone audio filename cleaner and renamer."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.table import Table

from spotify_tagger.matcher import clean_filename_stem
from spotify_tagger.tagger import SUPPORTED_EXTENSIONS

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RenameOutcome:
    """Result of cleaning/renaming a single audio file."""

    source: Path
    target: Path | None
    status: str
    note: str = ""


def _sanitize_filename_stem(stem: str) -> str:
    """Remove filesystem-illegal characters and trailing dots/spaces."""
    sanitized = _INVALID_FILENAME_CHARS_RE.sub(" ", stem)
    sanitized = _WHITESPACE_RE.sub(" ", sanitized).strip(" .-")
    return sanitized


def _discover_files(folder: Path, recursive: bool = False) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: str(p).casefold())


def _is_taken(candidate: Path, source: Path, reserved: set[str]) -> bool:
    key = str(candidate).casefold()
    if key in reserved:
        return True
    # Allow case-only renames of the same file (e.g. Windows NTFS).
    if candidate.name.casefold() == source.name.casefold() and candidate.parent == source.parent:
        return False
    return candidate.exists()


def resolve_clean_path(
    path: Path,
    reserved: set[str] | None = None,
) -> Path | None:
    """Compute a clean, collision-free target Path for an audio file without modifying disk."""
    cleaned = _sanitize_filename_stem(clean_filename_stem(path.stem))
    if not cleaned:
        return None

    used = reserved if reserved is not None else set()
    candidate = path.with_name(f"{cleaned}{path.suffix}")

    if candidate.name == path.name:
        return path

    if not _is_taken(candidate, path, used):
        return candidate

    counter = 2
    while True:
        numbered = path.with_name(f"{cleaned} ({counter}){path.suffix}")
        if numbered.name == path.name or not _is_taken(numbered, path, used):
            return numbered
        counter += 1


def rename_audio_file(
    path: Path,
    dry_run: bool = False,
    reserved: set[str] | None = None,
) -> RenameOutcome:
    """Rename a single MP3/Opus file to its cleaned filename."""
    used = reserved if reserved is not None else set()
    target = resolve_clean_path(path, reserved=used)

    if target is None:
        used.add(str(path).casefold())
        return RenameOutcome(
            source=path,
            target=None,
            status="Skipped (Empty)",
            note="Cleaned filename would be empty",
        )

    if target.name == path.name:
        used.add(str(path).casefold())
        return RenameOutcome(source=path, target=path, status="Unchanged")

    if dry_run:
        used.add(str(target).casefold())
        return RenameOutcome(source=path, target=target, status="Dry-Run")

    try:
        path.rename(target)
    except OSError as exc:
        used.add(str(path).casefold())
        return RenameOutcome(source=path, target=target, status="Error", note=str(exc))

    used.add(str(target).casefold())
    return RenameOutcome(source=path, target=target, status="Renamed")


def rename_audio_files(
    folder: Path | str,
    recursive: bool = False,
    dry_run: bool = False,
) -> list[RenameOutcome]:
    """Rename all MP3 and Opus files in a folder to clean filenames without tagging."""
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"'{folder}' is not an existing directory.")

    files = _discover_files(root, recursive=recursive)
    reserved: set[str] = set()
    outcomes: list[RenameOutcome] = []
    for file_path in files:
        outcomes.append(rename_audio_file(file_path, dry_run=dry_run, reserved=reserved))
    return outcomes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clean-filenames",
        description="Clean and rename MP3 and Opus filenames without running metadata tagging.",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder containing .mp3 and/or .opus files.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Scan subdirectories recursively.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview filename changes without renaming files.",
    )
    return parser


def run(argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """Execute the standalone filename-cleaning CLI."""
    console = console or Console()
    parser = build_parser()
    args = parser.parse_args(argv)

    folder: Path = args.folder.expanduser().resolve()
    try:
        outcomes = rename_audio_files(folder, recursive=args.recursive, dry_run=args.dry_run)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 2

    if not outcomes:
        console.print(f"[yellow]No .mp3 or .opus files found in {folder}.[/yellow]")
        return 0

    title = "Filename Cleanup Summary (Dry Run)" if args.dry_run else "Filename Cleanup Summary"
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Original")
    table.add_column("New Name")
    table.add_column("Status")

    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
        orig_rel = str(outcome.source.relative_to(folder))
        if outcome.target and outcome.target != outcome.source:
            new_rel = str(outcome.target.relative_to(folder))
        elif outcome.note:
            new_rel = outcome.note
        else:
            new_rel = "-"
        table.add_row(orig_rel, new_rel, outcome.status)

    console.print(table)
    summary_parts = [f"{status}: {count}" for status, count in sorted(counts.items())]
    console.print(f"[bold]Totals ({len(outcomes)} files):[/bold] " + " | ".join(summary_parts))
    return 1 if any(o.status == "Error" for o in outcomes) else 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
