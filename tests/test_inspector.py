"""Tests for find_missing_cover_art inspector utility."""

from pathlib import Path

from mutagen.id3 import APIC, ID3
from rich.console import Console

from spotify_tagger import find_missing_cover_art
from spotify_tagger.inspector import run as run_inspector
from conftest import make_minimal_mp3_bytes, make_minimal_opus_bytes


def test_find_missing_cover_art_detects_missing_and_ignores_present(tmp_path: Path) -> None:
    mp3_no_art = tmp_path / "no_art.mp3"
    mp3_has_art = tmp_path / "has_art.mp3"
    opus_no_art = tmp_path / "no_art.opus"
    not_audio = tmp_path / "notes.txt"

    mp3_no_art.write_bytes(make_minimal_mp3_bytes())
    opus_no_art.write_bytes(make_minimal_opus_bytes())
    mp3_has_art.write_bytes(make_minimal_mp3_bytes())
    not_audio.write_text("ignored", encoding="utf-8")

    tags = ID3()
    tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=b"\xff\xd8\xff\xe0cover"))
    tags.save(mp3_has_art, v2_version=3)

    missing = find_missing_cover_art(tmp_path)

    assert mp3_no_art in missing
    assert opus_no_art in missing
    assert mp3_has_art not in missing
    assert not_audio not in missing


def test_find_missing_cover_art_recursive(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "deep.mp3").write_bytes(make_minimal_mp3_bytes())

    missing_non_recursive = find_missing_cover_art(tmp_path, recursive=False)
    missing_recursive = find_missing_cover_art(tmp_path, recursive=True)

    assert all(p.parent == tmp_path for p in missing_non_recursive)
    assert any(p.parent == sub for p in missing_recursive)


def test_find_missing_cover_art_cli_table_output(tmp_path: Path) -> None:
    (tmp_path / "track.mp3").write_bytes(make_minimal_mp3_bytes())

    console = Console(record=True, width=120)
    exit_code = run_inspector([str(tmp_path)], console=console)

    assert exit_code == 0
    output = console.export_text()
    assert "track.mp3" in output
    assert ".MP3" in output


def test_find_missing_cover_art_cli_all_present(tmp_path: Path) -> None:
    mp3 = tmp_path / "complete.mp3"
    mp3.write_bytes(make_minimal_mp3_bytes())
    tags = ID3()
    tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=b"\xff\xd8\xff\xe0cover"))
    tags.save(mp3, v2_version=3)

    console = Console(record=True, width=120)
    exit_code = run_inspector([str(tmp_path)], console=console)

    assert exit_code == 0
    assert "✓" in console.export_text()


def test_find_missing_cover_art_cli_plain_output(tmp_path: Path) -> None:
    (tmp_path / "plain.mp3").write_bytes(make_minimal_mp3_bytes())

    console = Console(record=True, width=120)
    exit_code = run_inspector([str(tmp_path), "--plain"], console=console)

    assert exit_code == 0
    assert "plain.mp3" in console.export_text()
