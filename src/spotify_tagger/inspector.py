"""Utility functions for inspecting audio file collections."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.table import Table

from spotify_tagger.tagger import SUPPORTED_EXTENSIONS, TaggerError, inspect_file


def find_missing_cover_art(
    folder: Path | str,
    recursive: bool = False,
) -> list[Path]:
    """Return a list of .mp3 and .opus files that have no embedded cover art.

    Args:
        folder: Directory to scan.
        recursive: If True, scan subdirectories recursively.

    Returns:
        Sorted list of Path objects for files missing cover art.
    """
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"'{folder}' is not an existing directory.")

    iterator = root.rglob("*") if recursive else root.iterdir()
    audio_files = sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: str(p).casefold(),
    )

    missing: list[Path] = []
    for path in audio_files:
        try:
            meta, _ = inspect_file(path)
        except TaggerError:
            missing.append(path)
            continue
        if not meta.has_cover:
            missing.append(path)
    return missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="find-missing-art",
        description="List MP3 and Opus files that have no embedded cover art.",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder to scan.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Scan subdirectories recursively.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Print bare file paths (one per line) instead of a Rich table.",
    )
    return parser


def run(argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    console = console or Console()
    parser = build_parser()
    args = parser.parse_args(argv)

    folder: Path = args.folder.expanduser().resolve()
    try:
        missing = find_missing_cover_art(folder, recursive=args.recursive)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 2

    if not missing:
        console.print("[green]✓ All audio files have embedded cover art.[/green]")
        return 0

    if args.plain:
        for path in missing:
            console.print(str(path))
        return 0

    table = Table(
        title=f"Files Missing Cover Art ({len(missing)} found)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("File")
    table.add_column("Type", justify="center")

    for idx, path in enumerate(missing, start=1):
        try:
            rel = str(path.relative_to(folder))
        except ValueError:
            rel = str(path)
        table.add_row(str(idx), rel, path.suffix.upper())

    console.print(table)
    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
