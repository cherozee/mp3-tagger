"""Command-line interface for spotify-tagger."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table

from spotify_tagger.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_SEARCH_LIMIT,
    ConfigError,
    load_config,
)
from spotify_tagger.matcher import (
    LocalTrackHints,
    RankedCandidate,
    build_hints,
    score_candidate,
    search_and_rank,
)
from spotify_tagger.providers import (
    AutoProvider,
    DeezerProvider,
    ITunesProvider,
    MetadataProvider,
    MusicBrainzProvider,
    SpotifyProviderAdapter,
    YouTubeMusicProvider,
    YouTubeVideoProvider,
)
from spotify_tagger.renamer import rename_audio_file
from spotify_tagger.spotify_client import SpotifyAPIError, SpotifyClient, SpotifyTrack
from spotify_tagger.tagger import (
    SUPPORTED_EXTENSIONS,
    TaggerError,
    apply_metadata,
    inspect_file,
    metadata_from_spotify,
)


@dataclass
class FileOutcome:
    """Processing result for a single audio file."""

    path: Path
    status: str
    matched_label: str = ""
    fields_added: list[str] | None = None
    note: str = ""


def _format_duration(ms: int | None) -> str:
    if not ms or ms <= 0:
        return "-"
    total_sec = round(ms / 1000)
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes}:{seconds:02d}"


def discover_audio_files(folder: Path, recursive: bool = False) -> list[Path]:
    """Find supported .mp3 and .opus files in folder."""
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: str(p).casefold())


def _prompt_candidate_choice(
    console: Console,
    client: MetadataProvider,
    file_path: Path,
    hints: LocalTrackHints,
    initial_candidates: list[RankedCandidate],
    search_limit: int,
) -> SpotifyTrack | None:
    """Interactively display catalog candidates and allow selection, skip, or custom query."""
    candidates = initial_candidates

    while True:
        console.print()
        console.print(
            f"[bold yellow]Uncertain match[/bold yellow] for [cyan]{file_path.name}[/cyan] "
            f"(hint: artist={hints.artist or '?'} | title={hints.title or '?'} | "
            f"len={_format_duration(hints.duration_ms)})"
        )

        if candidates:
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("#", justify="right", style="bold")
            table.add_column("Title")
            table.add_column("Artist")
            table.add_column("Album")
            table.add_column("Year", justify="center")
            table.add_column("Len", justify="right")
            table.add_column("Match", justify="right")
            table.add_column("Source", style="dim")

            for idx, cand in enumerate(candidates, start=1):
                tr = cand.track
                table.add_row(
                    str(idx),
                    tr.title,
                    tr.artist_display,
                    tr.album,
                    tr.release_year or "-",
                    _format_duration(tr.duration_ms),
                    f"{cand.score * 100:.0f}%",
                    tr.source,
                )
            console.print(table)
            valid_choices = [str(i) for i in range(1, len(candidates) + 1)] + ["s", "q"]
            prompt_hint = f"Select [1-{len(candidates)}], [q] custom search, or [s] skip"
        else:
            console.print("[dim]No catalog candidates found for current query.[/dim]")
            valid_choices = ["s", "q"]
            prompt_hint = "Enter [q] custom search or [s] skip"

        choice = Prompt.ask(
            prompt_hint,
            choices=valid_choices,
            default="s",
            console=console,
        ).strip().lower()

        if choice == "s":
            return None

        if choice == "q":
            custom_query = Prompt.ask("Custom search query", console=console).strip()
            if not custom_query:
                continue
            raw_tracks = client.search_tracks(custom_query, limit=search_limit)
            candidates = sorted(
                (RankedCandidate(track=t, score=score_candidate(hints, t)) for t in raw_tracks),
                key=lambda c: c.score,
                reverse=True,
            )
            continue

        selected_idx = int(choice) - 1
        return candidates[selected_idx].track


def _print_summary(console: Console, folder: Path, outcomes: list[FileOutcome], dry_run: bool) -> None:
    console.print()
    title = "Tagging Summary (Dry Run)" if dry_run else "Tagging Summary"
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("File")
    table.add_column("Status")
    table.add_column("Matched Track")
    table.add_column("Fields Added / Note")

    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
        rel_name = str(outcome.path.relative_to(folder))
        details_parts: list[str] = []
        if outcome.fields_added:
            details_parts.append(", ".join(outcome.fields_added))
        if outcome.note:
            details_parts.append(outcome.note)
        details = " | ".join(details_parts)
        table.add_row(rel_name, outcome.status, outcome.matched_label or "-", details or "-")

    console.print(table)
    summary_parts = [f"{status}: {count}" for status, count in sorted(counts.items())]
    console.print(f"[bold]Totals ({len(outcomes)} files):[/bold] " + " | ".join(summary_parts))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotify-tagger",
        description="Fetch missing metadata and cover art for MP3 and Opus files.",
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Folder containing .mp3 and/or .opus files.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "deezer", "itunes", "ytmusic", "youtube", "musicbrainz", "spotify"],
        default="auto",
        help=(
            "Metadata source: 'auto' cascades Deezer -> iTunes -> YT Music -> "
            "MusicBrainz -> YouTube (no account needed, default)."
        ),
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
        help="Preview matches and tags to add without modifying files.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Auto-match confidence threshold between 0.0 and 1.0 (default: {DEFAULT_CONFIDENCE_THRESHOLD}).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--auto",
        action="store_true",
        help="Non-interactive mode: skip uncertain matches without prompting.",
    )
    mode_group.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Always prompt to confirm every track match.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tags and cover art instead of filling only missing fields.",
    )
    parser.add_argument(
        "--rename",
        action="store_true",
        help="Also rename audio files on disk using the filename cleaner.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file containing SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET.",
    )
    return parser


def _create_provider(
    source: str,
    threshold: float,
    env_file: Path | None,
) -> tuple[MetadataProvider, float, int]:
    """Instantiate the selected metadata provider and return (provider, threshold, limit)."""
    if not 0.0 <= threshold <= 1.0:
        raise ConfigError(f"Confidence threshold must be between 0.0 and 1.0, got {threshold}.")

    if source == "spotify":
        config = load_config(env_path=env_file, threshold=threshold)
        spotify = SpotifyClient(
            client_id=config.client_id,
            client_secret=config.client_secret,
            timeout=config.request_timeout,
        )
        return SpotifyProviderAdapter(spotify), config.confidence_threshold, config.search_limit

    if source == "deezer":
        return DeezerProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT

    if source == "itunes":
        return ITunesProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT

    if source == "ytmusic":
        return YouTubeMusicProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT

    if source == "youtube":
        return YouTubeVideoProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT

    if source == "musicbrainz":
        return MusicBrainzProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT

    return AutoProvider(timeout=DEFAULT_REQUEST_TIMEOUT), threshold, DEFAULT_SEARCH_LIMIT


def run(argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """Execute the CLI workflow and return a process exit code."""
    console = console or Console()
    parser = build_parser()
    args = parser.parse_args(argv)

    folder: Path = args.folder.expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        console.print(f"[bold red]Error:[/bold red] '{args.folder}' is not an existing directory.")
        return 2

    try:
        provider, threshold, search_limit = _create_provider(
            source=args.source,
            threshold=args.threshold,
            env_file=args.env_file,
        )
    except ConfigError as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        return 2

    files = discover_audio_files(folder, recursive=args.recursive)
    if not files:
        console.print(f"[yellow]No .mp3 or .opus files found in {folder}.[/yellow]")
        return 0

    outcomes: list[FileOutcome] = []
    reserved_names: set[str] = set()
    mode_label = "DRY RUN" if args.dry_run else "LIVE"
    console.print(
        f"[bold]Scanning {len(files)} file(s)[/bold] in [cyan]{folder}[/cyan] "
        f"({mode_label}, source={provider.name}, threshold={threshold:.2f})"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
        transient=True,
    ) as progress:
        task_id = progress.add_task("Processing tracks...", total=len(files))

        for path in files:
            rename_note = ""
            if args.rename:
                rename_res = rename_audio_file(path, dry_run=args.dry_run, reserved=reserved_names)
                if rename_res.status == "Renamed" and rename_res.target is not None:
                    path = rename_res.target
                    rename_note = f"renamed -> {path.name}"
                elif rename_res.status == "Dry-Run" and rename_res.target is not None:
                    rename_note = f"would rename -> {rename_res.target.name}"

            progress.update(task_id, description=f"Inspecting {path.name}")
            try:
                existing, duration_ms = inspect_file(path)
            except TaggerError as exc:
                outcomes.append(FileOutcome(path=path, status="Error", note=str(exc)))
                progress.advance(task_id)
                continue

            if not args.overwrite and existing.is_complete():
                outcomes.append(
                    FileOutcome(
                        path=path,
                        status="Skipped (Complete)",
                        note=rename_note or "All core tags & cover present",
                    )
                )
                progress.advance(task_id)
                continue

            hints = build_hints(
                path=path,
                tagged_title=existing.title,
                tagged_artist=", ".join(existing.artists) if existing.artists else None,
                tagged_album=existing.album,
                duration_ms=duration_ms,
            )

            try:
                candidates = search_and_rank(
                    provider,
                    hints,
                    limit=search_limit,
                    fallback_threshold=threshold,
                )
            except SpotifyAPIError as exc:
                outcomes.append(FileOutcome(path=path, status="Error", note=str(exc)))
                progress.advance(task_id)
                continue

            selected: SpotifyTrack | None = None
            top = candidates[0] if candidates else None

            if top and not args.interactive and top.score >= threshold:
                selected = top.track
            elif not top and not args.interactive:
                outcomes.append(
                    FileOutcome(path=path, status="Skipped (No Match)", note="No results found")
                )
                progress.advance(task_id)
                continue
            elif args.auto:
                outcomes.append(
                    FileOutcome(
                        path=path,
                        status="Skipped (Auto)",
                        note=f"Best match {top.score * 100:.0f}% < threshold",
                    )
                )
                progress.advance(task_id)
                continue
            else:
                progress.stop()
                selected = _prompt_candidate_choice(
                    console=console,
                    client=provider,
                    file_path=path,
                    hints=hints,
                    initial_candidates=candidates,
                    search_limit=search_limit,
                )
                progress.start()
                if selected is None:
                    outcomes.append(
                        FileOutcome(path=path, status="Skipped (User)", note="Skipped interactively")
                    )
                    progress.advance(task_id)
                    continue

            selected, fetched_genres = provider.enrich_track(selected)
            genres = fetched_genres if (args.overwrite or not existing.genres) else []
            cover = (
                provider.download_cover_art(selected.cover_url)
                if (args.overwrite or not existing.has_cover)
                else None
            )

            incoming = metadata_from_spotify(selected, genres=genres, cover=cover)
            try:
                changed = apply_metadata(
                    path,
                    incoming,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            except TaggerError as exc:
                outcomes.append(FileOutcome(path=path, status="Error", note=str(exc)))
                progress.advance(task_id)
                continue

            matched_label = f"{selected.artist_display} - {selected.title}"
            if not changed:
                outcomes.append(
                    FileOutcome(
                        path=path,
                        status="No Changes",
                        matched_label=matched_label,
                        note="No new fields available to fill",
                    )
                )
            else:
                status = "Dry-Run" if args.dry_run else "Updated"
                outcomes.append(
                    FileOutcome(
                        path=path,
                        status=status,
                        matched_label=matched_label,
                        fields_added=changed,
                        note=rename_note,
                    )
                )

            progress.advance(task_id)

    _print_summary(console, folder, outcomes, dry_run=args.dry_run)
    has_errors = any(o.status == "Error" for o in outcomes)
    return 1 if has_errors else 0


def main() -> None:
    sys.exit(run())
