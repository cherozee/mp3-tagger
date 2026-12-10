"""Tests for MP3 (ID3) and Opus (VorbisComment) tag reading and writing."""

from pathlib import Path

from mutagen.id3 import APIC, ID3, TIT2, TPE1
from mutagen.oggopus import OggOpus

from spotify_tagger.tagger import TrackMetadata, apply_metadata, inspect_file


def _sample_incoming() -> TrackMetadata:
    return TrackMetadata(
        title="Get Lucky",
        artists=["Daft Punk", "Pharrell Williams"],
        album="Random Access Memories",
        album_artists=["Daft Punk"],
        release_date="2013-05-17",
        track_number=8,
        total_tracks=13,
        disc_number=1,
        genres=["electronic", "french house"],
        isrc="USQX91300108",
        cover_art=b"\xff\xd8\xff\xe0fake-jpeg-bytes",
        cover_mime="image/jpeg",
    )


def test_mp3_fill_missing_writes_all_fields_when_empty(sample_mp3: Path) -> None:
    incoming = _sample_incoming()
    changed = apply_metadata(sample_mp3, incoming, overwrite=False, dry_run=False)

    assert set(changed) == {
        "title",
        "artist",
        "album",
        "album_artist",
        "release_date",
        "track_number",
        "disc_number",
        "genre",
        "isrc",
        "cover_art",
    }

    meta, duration_ms = inspect_file(sample_mp3)
    assert duration_ms is not None and duration_ms > 0
    assert meta.title == "Get Lucky"
    assert meta.artists == ["Daft Punk, Pharrell Williams"]
    assert meta.album == "Random Access Memories"
    assert meta.album_artists == ["Daft Punk"]
    assert meta.release_date == "2013-05-17"
    assert meta.track_number == 8
    assert meta.total_tracks == 13
    assert meta.disc_number == 1
    assert meta.isrc == "USQX91300108"
    assert meta.cover_art == b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    assert meta.cover_mime == "image/jpeg"
    assert meta.is_complete()


def test_mp3_preserves_existing_tags_and_cover_in_fill_missing_mode(sample_mp3: Path) -> None:
    existing_cover = b"\x89PNG\r\n\x1a\nexisting-png"
    tags = ID3()
    tags["TIT2"] = TIT2(encoding=3, text="Custom Title")
    tags["TPE1"] = TPE1(encoding=3, text="Custom Artist")
    tags.add(APIC(encoding=3, mime="image/png", type=3, desc="Existing", data=existing_cover))
    tags.save(sample_mp3, v2_version=3)

    changed = apply_metadata(sample_mp3, _sample_incoming(), overwrite=False, dry_run=False)

    assert "title" not in changed
    assert "artist" not in changed
    assert "cover_art" not in changed
    assert "album" in changed

    meta, _ = inspect_file(sample_mp3)
    assert meta.title == "Custom Title"
    assert meta.artists == ["Custom Artist"]
    assert meta.cover_art == existing_cover
    assert meta.album == "Random Access Memories"


def test_mp3_overwrite_replaces_existing_tags(sample_mp3: Path) -> None:
    tags = ID3()
    tags["TIT2"] = TIT2(encoding=3, text="Old Title")
    tags.save(sample_mp3, v2_version=3)

    changed = apply_metadata(sample_mp3, _sample_incoming(), overwrite=True, dry_run=False)
    assert "title" in changed

    meta, _ = inspect_file(sample_mp3)
    assert meta.title == "Get Lucky"


def test_mp3_dry_run_does_not_modify_file(sample_mp3: Path) -> None:
    before = sample_mp3.read_bytes()
    changed = apply_metadata(sample_mp3, _sample_incoming(), overwrite=False, dry_run=True)

    assert "title" in changed
    assert sample_mp3.read_bytes() == before


def test_opus_fill_missing_writes_tags_and_picture_block(sample_opus: Path) -> None:
    changed = apply_metadata(sample_opus, _sample_incoming(), overwrite=False, dry_run=False)

    assert "cover_art" in changed
    assert "artist" in changed

    meta, _ = inspect_file(sample_opus)
    assert meta.title == "Get Lucky"
    assert meta.artists == ["Daft Punk", "Pharrell Williams"]
    assert meta.album == "Random Access Memories"
    assert meta.album_artists == ["Daft Punk"]
    assert meta.release_date == "2013-05-17"
    assert meta.track_number == 8
    assert meta.total_tracks == 13
    assert meta.disc_number == 1
    assert meta.genres == ["electronic", "french house"]
    assert meta.isrc == "USQX91300108"
    assert meta.cover_art == b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    assert meta.cover_mime == "image/jpeg"
    assert meta.is_complete()


def test_opus_preserves_existing_tags(sample_opus: Path) -> None:
    audio = OggOpus(sample_opus)
    audio["title"] = ["Existing Opus Title"]
    audio["artist"] = ["Existing Artist"]
    audio.save()

    changed = apply_metadata(sample_opus, _sample_incoming(), overwrite=False, dry_run=False)
    assert "title" not in changed
    assert "artist" not in changed
    assert "album" in changed
    assert "cover_art" in changed

    meta, _ = inspect_file(sample_opus)
    assert meta.title == "Existing Opus Title"
    assert meta.artists == ["Existing Artist"]
    assert meta.album == "Random Access Memories"
