"""Integration tests for CLI workflow using mocked metadata providers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from spotify_tagger.cli import run
from spotify_tagger.spotify_client import SpotifyTrack
from spotify_tagger.tagger import inspect_file


def _fake_track(title: str, artist: str, source: str = "deezer") -> SpotifyTrack:
    return SpotifyTrack(
        track_id=f"id-{title}",
        title=title,
        artists=[artist],
        album="Random Access Memories",
        album_artists=[artist],
        release_date="2013-05-17",
        track_number=8,
        total_tracks=13,
        disc_number=1,
        total_discs=None,
        duration_ms=500,
        isrc="USQX91300108",
        cover_url="https://img/cover.jpg",
        primary_artist_id="art-1",
        spotify_url="https://example.com/track/1",
        source=source,
    )


class _FakeAutoProvider:
    name = "auto"
    supports_fielded_search = True

    def __init__(self, *args, **kwargs) -> None:
        pass

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        if "Instant Crush" in query:
            return [_fake_track("Instant Crush", "Daft Punk")]
        return [_fake_track("Get Lucky", "Daft Punk")]

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        return track, ["electronic"]

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        return b"\xff\xd8\xff\xe0cover", "image/jpeg"


def test_cli_default_auto_source_updates_without_spotify_creds(
    tmp_path: Path, sample_mp3: Path, sample_opus: Path, monkeypatch
) -> None:
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    monkeypatch.delenv("SPOTIFY_CLIENT_SECRET", raising=False)

    console = Console(record=True, width=120)
    with patch("spotify_tagger.cli.AutoProvider", _FakeAutoProvider):
        exit_code = run([str(tmp_path), "--auto"], console=console)

    assert exit_code == 0

    mp3_meta, _ = inspect_file(sample_mp3)
    opus_meta, _ = inspect_file(sample_opus)
    assert mp3_meta.title == "Get Lucky"
    assert mp3_meta.has_cover
    assert opus_meta.title == "Instant Crush"
    assert opus_meta.has_cover

    # Running a second time should skip both complete files.
    console2 = Console(record=True, width=120)
    with patch("spotify_tagger.cli.AutoProvider", _FakeAutoProvider):
        exit_code_2 = run([str(tmp_path), "--auto"], console=console2)

    assert exit_code_2 == 0
    assert "Skipped (Complete)" in console2.export_text()


def test_cli_spotify_source_uses_spotify_client(
    tmp_path: Path, sample_mp3: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-secret")

    class FakeSpotifyClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
            return [_fake_track("Get Lucky", "Daft Punk", source="spotify")]

        def get_artist_genres(self, artist_id: str | None) -> list[str]:
            return ["electronic"]

        def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
            return b"\xff\xd8\xff\xe0cover", "image/jpeg"

    console = Console(record=True, width=120)
    with patch("spotify_tagger.cli.SpotifyClient", FakeSpotifyClient):
        exit_code = run([str(tmp_path), "--source", "spotify", "--auto"], console=console)

    assert exit_code == 0
    mp3_meta, _ = inspect_file(sample_mp3)
    assert mp3_meta.title == "Get Lucky"
    assert mp3_meta.has_cover


def test_cli_skips_no_match_without_prompting_and_uses_65_threshold(
    tmp_path: Path, sample_mp3: Path
) -> None:
    class NoResultProvider:
        name = "auto"
        supports_fielded_search = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
            return []

        def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
            return track, []

        def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
            return None

    console = Console(record=True, width=120)
    with (
        patch("spotify_tagger.cli.AutoProvider", NoResultProvider),
        patch("spotify_tagger.cli.Prompt.ask", side_effect=AssertionError("Should not prompt!")),
    ):
        exit_code = run([str(tmp_path)], console=console)

    assert exit_code == 0
    output = console.export_text()
    assert "threshold=0.65" in output
    assert "Skipped (No Match)" in output
