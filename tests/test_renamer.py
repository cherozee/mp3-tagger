"""Tests for standalone audio filename cleaning and renaming."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from spotify_tagger import rename_audio_files
from spotify_tagger.renamer import run as run_renamer
from conftest import make_minimal_mp3_bytes, make_minimal_opus_bytes


def test_rename_audio_files_cleans_mp3_and_opus(tmp_path: Path) -> None:
    dirty_mp3 = tmp_path / "01 - Daft_Punk - Get_Lucky (Official Video) [HD].mp3"
    dirty_opus = tmp_path / "찬양 뮤직비디오 Cover-qO2JdlAzVKM.opus"
    clean_mp3 = tmp_path / "Already Clean.mp3"
    ignored_txt = tmp_path / "notes [keep_me].txt"

    dirty_mp3.write_bytes(make_minimal_mp3_bytes())
    dirty_opus.write_bytes(make_minimal_opus_bytes())
    clean_mp3.write_bytes(make_minimal_mp3_bytes())
    ignored_txt.write_text("ignore", encoding="utf-8")

    outcomes = rename_audio_files(tmp_path)
    statuses = {o.source.name: o.status for o in outcomes}

    assert statuses[dirty_mp3.name] == "Renamed"
    assert statuses[dirty_opus.name] == "Renamed"
    assert statuses[clean_mp3.name] == "Unchanged"
    assert ignored_txt.name not in statuses

    assert (tmp_path / "Daft Punk - Get Lucky.mp3").exists()
    assert (tmp_path / "찬양 Cover.opus").exists()
    assert clean_mp3.exists()
    assert ignored_txt.exists()
    assert not dirty_mp3.exists()
    assert not dirty_opus.exists()


def test_rename_audio_files_handles_collisions_and_dry_run(tmp_path: Path) -> None:
    f1 = tmp_path / "01 - Midnight City [Official Video].mp3"
    f2 = tmp_path / "02 - Midnight City (Lyrics).mp3"
    f1.write_bytes(make_minimal_mp3_bytes())
    f2.write_bytes(make_minimal_mp3_bytes())

    dry_outcomes = rename_audio_files(tmp_path, dry_run=True)
    assert [o.target.name for o in dry_outcomes if o.target] == [
        "Midnight City.mp3",
        "Midnight City (2).mp3",
    ]
    assert f1.exists() and f2.exists()

    live_outcomes = rename_audio_files(tmp_path, dry_run=False)
    assert [o.status for o in live_outcomes] == ["Renamed", "Renamed"]
    assert (tmp_path / "Midnight City.mp3").exists()
    assert (tmp_path / "Midnight City (2).mp3").exists()


def test_rename_audio_files_skips_when_cleaned_stem_empty(tmp_path: Path) -> None:
    empty_after_clean = tmp_path / "[dQw4w9WgXcQ].mp3"
    empty_after_clean.write_bytes(make_minimal_mp3_bytes())

    outcomes = rename_audio_files(tmp_path)
    assert len(outcomes) == 1
    assert outcomes[0].status == "Skipped (Empty)"
    assert empty_after_clean.exists()


def test_clean_filenames_cli_recursive(tmp_path: Path) -> None:
    sub = tmp_path / "Sub"
    sub.mkdir()
    track = sub / "03. Song_Name-a1b2_c3d4e5.opus"
    track.write_bytes(make_minimal_opus_bytes())

    console = Console(record=True, width=120)
    exit_code = run_renamer([str(tmp_path), "--recursive"], console=console)

    assert exit_code == 0
    assert (sub / "Song Name.opus").exists()
    assert "Renamed" in console.export_text()
