"""Audio metadata inspection and tagging for MP3, FLAC, M4A/AAC, and Opus."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
from pathlib import Path

from mutagen.flac import FLAC, Picture
from mutagen.id3 import (
    APIC,
    ID3,
    ID3NoHeaderError,
    TALB,
    TCON,
    TDRC,
    TIT2,
    TPE1,
    TPE2,
    TPOS,
    TRCK,
    TSRC,
)
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4, MP4Cover
from mutagen.oggopus import OggOpus

from spotify_tagger.spotify_client import SpotifyTrack

SUPPORTED_EXTENSIONS = {".mp3", ".flac", ".m4a", ".aac", ".opus"}


class TaggerError(RuntimeError):
    """Raised when an audio file cannot be read or written."""


@dataclass
class TrackMetadata:
    """Format-agnostic representation of audio tags and cover art."""

    title: str | None = None
    artists: list[str] = field(default_factory=list)
    album: str | None = None
    album_artists: list[str] = field(default_factory=list)
    release_date: str | None = None
    track_number: int | None = None
    total_tracks: int | None = None
    disc_number: int | None = None
    genres: list[str] = field(default_factory=list)
    isrc: str | None = None
    cover_art: bytes | None = None
    cover_mime: str | None = None

    @property
    def has_cover(self) -> bool:
        return bool(self.cover_art)

    def missing_core_fields(self) -> list[str]:
        """Return names of core metadata fields that are missing or empty."""
        missing: list[str] = []
        if not self.title:
            missing.append("title")
        if not self.artists:
            missing.append("artist")
        if not self.album:
            missing.append("album")
        if not self.album_artists:
            missing.append("album_artist")
        if not self.release_date:
            missing.append("release_date")
        if self.track_number is None:
            missing.append("track_number")
        if self.disc_number is None:
            missing.append("disc_number")
        if not self.isrc:
            missing.append("isrc")
        if not self.has_cover:
            missing.append("cover_art")
        return missing

    def is_complete(self) -> bool:
        """True when all core Spotify-sourced fields and cover art are already present."""
        return len(self.missing_core_fields()) == 0


def metadata_from_spotify(
    track: SpotifyTrack,
    genres: list[str] | None = None,
    cover: tuple[bytes, str] | None = None,
) -> TrackMetadata:
    """Build TrackMetadata from a SpotifyTrack and optional fetched assets."""
    return TrackMetadata(
        title=track.title or None,
        artists=list(track.artists),
        album=track.album or None,
        album_artists=list(track.album_artists),
        release_date=track.release_date or None,
        track_number=track.track_number,
        total_tracks=track.total_tracks,
        disc_number=track.disc_number,
        genres=list(genres or []),
        isrc=track.isrc or None,
        cover_art=cover[0] if cover else None,
        cover_mime=cover[1] if cover else None,
    )


def _parse_int_pair(raw: str | None) -> tuple[int | None, int | None]:
    """Parse '3/12' or '3' into (num, total)."""
    if not raw:
        return None, None
    parts = raw.strip().split("/", 1)
    try:
        num = int(parts[0].strip())
    except ValueError:
        return None, None
    total = None
    if len(parts) == 2:
        try:
            total = int(parts[1].strip())
        except ValueError:
            total = None
    return num, total


def _parse_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _split_artists(values: list[str]) -> list[str]:
    """Split Vorbis or ID3 artist strings into clean non-empty names."""
    result: list[str] = []
    for val in values:
        cleaned = val.strip()
        if cleaned:
            result.append(cleaned)
    return result


def _read_id3_text(tags: ID3, frame_id: str) -> str | None:
    frames = tags.getall(frame_id)
    for frame in frames:
        for item in getattr(frame, "text", []) or []:
            text = str(item).strip()
            if text:
                return text
    return None


def _read_id3_text_list(tags: ID3, frame_id: str) -> list[str]:
    values: list[str] = []
    for frame in tags.getall(frame_id):
        for item in getattr(frame, "text", []) or []:
            text = str(item).strip()
            if text:
                values.append(text)
    return values


def _inspect_mp3(path: Path) -> tuple[TrackMetadata, int | None]:
    audio = MP3(path)
    duration_ms = int(audio.info.length * 1000) if audio.info and audio.info.length else None
    tags = audio.tags
    if tags is None:
        return TrackMetadata(), duration_ms

    release_date = _read_id3_text(tags, "TDRC") or _read_id3_text(tags, "TYER")
    track_num, total_tracks = _parse_int_pair(_read_id3_text(tags, "TRCK"))
    disc_num, _ = _parse_int_pair(_read_id3_text(tags, "TPOS"))

    apics = tags.getall("APIC")
    cover_art = apics[0].data if apics and getattr(apics[0], "data", None) else None
    cover_mime = apics[0].mime if apics and cover_art else None

    meta = TrackMetadata(
        title=_read_id3_text(tags, "TIT2"),
        artists=_split_artists(_read_id3_text_list(tags, "TPE1")),
        album=_read_id3_text(tags, "TALB"),
        album_artists=_split_artists(_read_id3_text_list(tags, "TPE2")),
        release_date=release_date,
        track_number=track_num,
        total_tracks=total_tracks,
        disc_number=disc_num,
        genres=_split_artists(_read_id3_text_list(tags, "TCON")),
        isrc=_read_id3_text(tags, "TSRC"),
        cover_art=cover_art,
        cover_mime=cover_mime,
    )
    return meta, duration_ms


def _read_vorbis_first(tags: dict, key: str) -> str | None:
    values = tags.get(key) or []
    for val in values:
        text = str(val).strip()
        if text:
            return text
    return None


def _read_vorbis_list(tags: dict, key: str) -> list[str]:
    return [str(v).strip() for v in (tags.get(key) or []) if str(v).strip()]


def _inspect_opus(path: Path) -> tuple[TrackMetadata, int | None]:
    audio = OggOpus(path)
    duration_ms = int(audio.info.length * 1000) if audio.info and audio.info.length else None
    tags = audio.tags
    if tags is None:
        return TrackMetadata(), duration_ms

    track_num, total_from_pair = _parse_int_pair(_read_vorbis_first(tags, "tracknumber"))
    total_tracks = (
        _parse_int(_read_vorbis_first(tags, "totaltracks"))
        or _parse_int(_read_vorbis_first(tags, "tracktotal"))
        or total_from_pair
    )
    disc_num, _ = _parse_int_pair(_read_vorbis_first(tags, "discnumber"))

    cover_art: bytes | None = None
    cover_mime: str | None = None
    raw_pics = tags.get("metadata_block_picture") or []
    for encoded in raw_pics:
        try:
            pic = Picture(base64.b64decode(encoded))
            if pic.data:
                cover_art = pic.data
                cover_mime = pic.mime or None
                break
        except (ValueError, binascii.Error, Exception):
            continue

    meta = TrackMetadata(
        title=_read_vorbis_first(tags, "title"),
        artists=_read_vorbis_list(tags, "artist"),
        album=_read_vorbis_first(tags, "album"),
        album_artists=_read_vorbis_list(tags, "albumartist"),
        release_date=_read_vorbis_first(tags, "date"),
        track_number=track_num,
        total_tracks=total_tracks,
        disc_number=disc_num,
        genres=_read_vorbis_list(tags, "genre"),
        isrc=_read_vorbis_first(tags, "isrc"),
        cover_art=cover_art,
        cover_mime=cover_mime,
    )
    return meta, duration_ms


def _inspect_flac(path: Path) -> tuple[TrackMetadata, int | None]:
    audio = FLAC(path)
    duration_ms = int(audio.info.length * 1000) if audio.info and audio.info.length else None
    tags = audio.tags  # VorbisComment-style dict

    track_num, total_from_pair = _parse_int_pair(_read_vorbis_first(tags or {}, "tracknumber"))
    total_tracks = (
        _parse_int(_read_vorbis_first(tags or {}, "totaltracks"))
        or _parse_int(_read_vorbis_first(tags or {}, "tracktotal"))
        or total_from_pair
    )
    disc_num, _ = _parse_int_pair(_read_vorbis_first(tags or {}, "discnumber"))

    cover_art: bytes | None = None
    cover_mime: str | None = None
    for pic in audio.pictures:
        if pic.type == 3 and pic.data:  # type 3 = front cover
            cover_art = pic.data
            cover_mime = pic.mime or None
            break
    if cover_art is None:
        for pic in audio.pictures:
            if pic.data:
                cover_art = pic.data
                cover_mime = pic.mime or None
                break

    meta = TrackMetadata(
        title=_read_vorbis_first(tags or {}, "title"),
        artists=_read_vorbis_list(tags or {}, "artist"),
        album=_read_vorbis_first(tags or {}, "album"),
        album_artists=_read_vorbis_list(tags or {}, "albumartist"),
        release_date=_read_vorbis_first(tags or {}, "date"),
        track_number=track_num,
        total_tracks=total_tracks,
        disc_number=disc_num,
        genres=_read_vorbis_list(tags or {}, "genre"),
        isrc=_read_vorbis_first(tags or {}, "isrc"),
        cover_art=cover_art,
        cover_mime=cover_mime,
    )
    return meta, duration_ms


# MP4/M4A/AAC tag keys (iTunes atom names)
_M4A_TITLE = "\xa9nam"
_M4A_ARTIST = "\xa9ART"
_M4A_ALBUM = "\xa9alb"
_M4A_ALBUM_ARTIST = "aART"
_M4A_DATE = "\xa9day"
_M4A_GENRE = "\xa9gen"
_M4A_ISRC = "----:com.apple.iTunes:ISRC"
_M4A_TRACK = "trkn"   # list of (num, total) tuples
_M4A_DISC = "disk"    # list of (num, total) tuples
_M4A_COVER = "covr"


def _m4a_first_str(audio: MP4, key: str) -> str | None:
    vals = audio.tags.get(key) if audio.tags else None
    if not vals:
        return None
    raw = vals[0]
    # ISRC atoms are MP4FreeForm bytes
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8").strip() or None
        except UnicodeDecodeError:
            return None
    text = str(raw).strip()
    return text or None


def _m4a_str_list(audio: MP4, key: str) -> list[str]:
    vals = audio.tags.get(key) if audio.tags else None
    if not vals:
        return []
    result: list[str] = []
    for raw in vals:
        if isinstance(raw, bytes):
            try:
                text = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue
        else:
            text = str(raw).strip()
        if text:
            result.append(text)
    return result


def _inspect_m4a(path: Path) -> tuple[TrackMetadata, int | None]:
    audio = MP4(path)
    duration_ms = int(audio.info.length * 1000) if audio.info and audio.info.length else None

    track_num: int | None = None
    total_tracks: int | None = None
    disc_num: int | None = None
    if audio.tags:
        trkn = audio.tags.get(_M4A_TRACK)
        if trkn:
            pair = trkn[0]
            track_num = pair[0] if pair[0] else None
            total_tracks = pair[1] if len(pair) > 1 and pair[1] else None
        disk = audio.tags.get(_M4A_DISC)
        if disk:
            pair = disk[0]
            disc_num = pair[0] if pair[0] else None

    cover_art: bytes | None = None
    cover_mime: str | None = None
    if audio.tags:
        covers = audio.tags.get(_M4A_COVER)
        if covers:
            raw_cover = covers[0]
            cover_art = bytes(raw_cover)
            # MP4Cover imageformat: 13=JPEG, 14=PNG
            fmt = getattr(raw_cover, "imageformat", MP4Cover.FORMAT_JPEG)
            cover_mime = "image/jpeg" if fmt == MP4Cover.FORMAT_JPEG else "image/png"

    meta = TrackMetadata(
        title=_m4a_first_str(audio, _M4A_TITLE),
        artists=_m4a_str_list(audio, _M4A_ARTIST),
        album=_m4a_first_str(audio, _M4A_ALBUM),
        album_artists=_m4a_str_list(audio, _M4A_ALBUM_ARTIST),
        release_date=_m4a_first_str(audio, _M4A_DATE),
        track_number=track_num,
        total_tracks=total_tracks,
        disc_number=disc_num,
        genres=_m4a_str_list(audio, _M4A_GENRE),
        isrc=_m4a_first_str(audio, _M4A_ISRC),
        cover_art=cover_art,
        cover_mime=cover_mime,
    )
    return meta, duration_ms


def inspect_file(path: Path) -> tuple[TrackMetadata, int | None]:
    """Read existing tags and duration (ms) from an MP3, FLAC, M4A/AAC, or Opus file."""
    ext = path.suffix.lower()
    try:
        if ext == ".mp3":
            return _inspect_mp3(path)
        if ext == ".flac":
            return _inspect_flac(path)
        if ext in {".m4a", ".aac"}:
            return _inspect_m4a(path)
        if ext == ".opus":
            return _inspect_opus(path)
    except Exception as exc:
        raise TaggerError(f"Failed to read '{path.name}': {exc}") from exc
    raise TaggerError(f"Unsupported file format: {path.suffix}")


def _apply_mp3(
    path: Path,
    incoming: TrackMetadata,
    overwrite: bool,
    dry_run: bool,
) -> list[str]:
    try:
        tags = ID3(path)
    except ID3NoHeaderError:
        tags = ID3()

    changed: list[str] = []

    def can_write_text(frame_id: str, fallback_id: str | None = None) -> bool:
        if overwrite:
            return True
        if _read_id3_text(tags, frame_id):
            return False
        if fallback_id and _read_id3_text(tags, fallback_id):
            return False
        return True

    if incoming.title and can_write_text("TIT2"):
        tags["TIT2"] = TIT2(encoding=3, text=incoming.title)
        changed.append("title")

    if incoming.artists and can_write_text("TPE1"):
        tags["TPE1"] = TPE1(encoding=3, text=", ".join(incoming.artists))
        changed.append("artist")

    if incoming.album and can_write_text("TALB"):
        tags["TALB"] = TALB(encoding=3, text=incoming.album)
        changed.append("album")

    if incoming.album_artists and can_write_text("TPE2"):
        tags["TPE2"] = TPE2(encoding=3, text=", ".join(incoming.album_artists))
        changed.append("album_artist")

    if incoming.release_date and can_write_text("TDRC", fallback_id="TYER"):
        tags.delall("TYER")
        tags["TDRC"] = TDRC(encoding=3, text=incoming.release_date)
        changed.append("release_date")

    if incoming.track_number is not None and can_write_text("TRCK"):
        trck_val = (
            f"{incoming.track_number}/{incoming.total_tracks}"
            if incoming.total_tracks
            else str(incoming.track_number)
        )
        tags["TRCK"] = TRCK(encoding=3, text=trck_val)
        changed.append("track_number")

    if incoming.disc_number is not None and can_write_text("TPOS"):
        tags["TPOS"] = TPOS(encoding=3, text=str(incoming.disc_number))
        changed.append("disc_number")

    if incoming.genres and can_write_text("TCON"):
        tags["TCON"] = TCON(encoding=3, text=", ".join(incoming.genres[:3]))
        changed.append("genre")

    if incoming.isrc and can_write_text("TSRC"):
        tags["TSRC"] = TSRC(encoding=3, text=incoming.isrc)
        changed.append("isrc")

    has_apic = bool(tags.getall("APIC"))
    if incoming.cover_art and (overwrite or not has_apic):
        tags.delall("APIC")
        tags.add(
            APIC(
                encoding=3,
                mime=incoming.cover_mime or "image/jpeg",
                type=3,
                desc="Cover",
                data=incoming.cover_art,
            )
        )
        changed.append("cover_art")

    if changed and not dry_run:
        tags.save(path, v2_version=3)

    return changed


def _apply_opus(
    path: Path,
    incoming: TrackMetadata,
    overwrite: bool,
    dry_run: bool,
) -> list[str]:
    audio = OggOpus(path)
    if audio.tags is None:
        audio.add_tags()
    assert audio.tags is not None

    changed: list[str] = []

    def can_write(key: str, alt_keys: tuple[str, ...] = ()) -> bool:
        if overwrite:
            return True
        if _read_vorbis_list(audio.tags, key):
            return False
        for alt in alt_keys:
            if _read_vorbis_list(audio.tags, alt):
                return False
        return True

    if incoming.title and can_write("title"):
        audio.tags["title"] = [incoming.title]
        changed.append("title")

    if incoming.artists and can_write("artist"):
        audio.tags["artist"] = list(incoming.artists)
        changed.append("artist")

    if incoming.album and can_write("album"):
        audio.tags["album"] = [incoming.album]
        changed.append("album")

    if incoming.album_artists and can_write("albumartist"):
        audio.tags["albumartist"] = list(incoming.album_artists)
        changed.append("album_artist")

    if incoming.release_date and can_write("date"):
        audio.tags["date"] = [incoming.release_date]
        changed.append("release_date")

    if incoming.track_number is not None and can_write("tracknumber"):
        audio.tags["tracknumber"] = [str(incoming.track_number)]
        changed.append("track_number")

    if incoming.total_tracks is not None and can_write("totaltracks", alt_keys=("tracktotal",)):
        audio.tags["totaltracks"] = [str(incoming.total_tracks)]
        changed.append("total_tracks")

    if incoming.disc_number is not None and can_write("discnumber"):
        audio.tags["discnumber"] = [str(incoming.disc_number)]
        changed.append("disc_number")

    if incoming.genres and can_write("genre"):
        audio.tags["genre"] = list(incoming.genres[:3])
        changed.append("genre")

    if incoming.isrc and can_write("isrc"):
        audio.tags["isrc"] = [incoming.isrc]
        changed.append("isrc")

    has_picture = bool(_read_vorbis_list(audio.tags, "metadata_block_picture"))
    if incoming.cover_art and (overwrite or not has_picture):
        pic = Picture()
        pic.type = 3
        pic.mime = incoming.cover_mime or "image/jpeg"
        pic.desc = "Cover"
        pic.data = incoming.cover_art
        encoded = base64.b64encode(pic.write()).decode("ascii")
        audio.tags["metadata_block_picture"] = [encoded]
        changed.append("cover_art")

    if changed and not dry_run:
        audio.save()

    return changed


def _apply_flac(
    path: Path,
    incoming: TrackMetadata,
    overwrite: bool,
    dry_run: bool,
) -> list[str]:
    audio = FLAC(path)
    if audio.tags is None:
        audio.add_tags()
    assert audio.tags is not None

    changed: list[str] = []

    def can_write(key: str, alt_keys: tuple[str, ...] = ()) -> bool:
        if overwrite:
            return True
        if _read_vorbis_list(audio.tags, key):
            return False
        for alt in alt_keys:
            if _read_vorbis_list(audio.tags, alt):
                return False
        return True

    if incoming.title and can_write("title"):
        audio.tags["title"] = [incoming.title]
        changed.append("title")
    if incoming.artists and can_write("artist"):
        audio.tags["artist"] = list(incoming.artists)
        changed.append("artist")
    if incoming.album and can_write("album"):
        audio.tags["album"] = [incoming.album]
        changed.append("album")
    if incoming.album_artists and can_write("albumartist"):
        audio.tags["albumartist"] = list(incoming.album_artists)
        changed.append("album_artist")
    if incoming.release_date and can_write("date"):
        audio.tags["date"] = [incoming.release_date]
        changed.append("release_date")
    if incoming.track_number is not None and can_write("tracknumber"):
        audio.tags["tracknumber"] = [str(incoming.track_number)]
        changed.append("track_number")
    if incoming.total_tracks is not None and can_write("totaltracks", alt_keys=("tracktotal",)):
        audio.tags["totaltracks"] = [str(incoming.total_tracks)]
        changed.append("total_tracks")
    if incoming.disc_number is not None and can_write("discnumber"):
        audio.tags["discnumber"] = [str(incoming.disc_number)]
        changed.append("disc_number")
    if incoming.genres and can_write("genre"):
        audio.tags["genre"] = list(incoming.genres[:3])
        changed.append("genre")
    if incoming.isrc and can_write("isrc"):
        audio.tags["isrc"] = [incoming.isrc]
        changed.append("isrc")

    has_picture = bool(audio.pictures)
    if incoming.cover_art and (overwrite or not has_picture):
        if overwrite:
            audio.clear_pictures()
        pic = Picture()
        pic.type = 3
        pic.mime = incoming.cover_mime or "image/jpeg"
        pic.desc = "Cover"
        pic.data = incoming.cover_art
        audio.add_picture(pic)
        changed.append("cover_art")

    if changed and not dry_run:
        audio.save()

    return changed


def _apply_m4a(
    path: Path,
    incoming: TrackMetadata,
    overwrite: bool,
    dry_run: bool,
) -> list[str]:
    from mutagen.mp4 import MP4FreeForm  # local import keeps top-level clean

    audio = MP4(path)
    if audio.tags is None:
        audio.add_tags()
    assert audio.tags is not None

    changed: list[str] = []

    def has_tag(key: str) -> bool:
        return bool(audio.tags.get(key))

    def can_write(key: str) -> bool:
        return overwrite or not has_tag(key)

    if incoming.title and can_write(_M4A_TITLE):
        audio.tags[_M4A_TITLE] = [incoming.title]
        changed.append("title")
    if incoming.artists and can_write(_M4A_ARTIST):
        audio.tags[_M4A_ARTIST] = [", ".join(incoming.artists)]
        changed.append("artist")
    if incoming.album and can_write(_M4A_ALBUM):
        audio.tags[_M4A_ALBUM] = [incoming.album]
        changed.append("album")
    if incoming.album_artists and can_write(_M4A_ALBUM_ARTIST):
        audio.tags[_M4A_ALBUM_ARTIST] = [", ".join(incoming.album_artists)]
        changed.append("album_artist")
    if incoming.release_date and can_write(_M4A_DATE):
        audio.tags[_M4A_DATE] = [incoming.release_date]
        changed.append("release_date")
    if incoming.track_number is not None and can_write(_M4A_TRACK):
        total = incoming.total_tracks or 0
        audio.tags[_M4A_TRACK] = [(incoming.track_number, total)]
        changed.append("track_number")
    if incoming.disc_number is not None and can_write(_M4A_DISC):
        audio.tags[_M4A_DISC] = [(incoming.disc_number, 0)]
        changed.append("disc_number")
    if incoming.genres and can_write(_M4A_GENRE):
        audio.tags[_M4A_GENRE] = [", ".join(incoming.genres[:3])]
        changed.append("genre")
    if incoming.isrc and can_write(_M4A_ISRC):
        audio.tags[_M4A_ISRC] = [MP4FreeForm(incoming.isrc.encode("utf-8"))]
        changed.append("isrc")

    if incoming.cover_art and can_write(_M4A_COVER):
        fmt = (
            MP4Cover.FORMAT_PNG
            if (incoming.cover_mime or "").lower() in {"image/png", "png"}
            else MP4Cover.FORMAT_JPEG
        )
        audio.tags[_M4A_COVER] = [MP4Cover(incoming.cover_art, imageformat=fmt)]
        changed.append("cover_art")

    if changed and not dry_run:
        audio.save()

    return changed


def apply_metadata(
    path: Path,
    incoming: TrackMetadata,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """Write missing (or all, if overwrite=True) tags and cover art to an MP3, FLAC, M4A/AAC, or Opus file."""
    ext = path.suffix.lower()
    try:
        if ext == ".mp3":
            return _apply_mp3(path, incoming, overwrite=overwrite, dry_run=dry_run)
        if ext == ".flac":
            return _apply_flac(path, incoming, overwrite=overwrite, dry_run=dry_run)
        if ext in {".m4a", ".aac"}:
            return _apply_m4a(path, incoming, overwrite=overwrite, dry_run=dry_run)
        if ext == ".opus":
            return _apply_opus(path, incoming, overwrite=overwrite, dry_run=dry_run)
    except Exception as exc:
        raise TaggerError(f"Failed to write '{path.name}': {exc}") from exc
    raise TaggerError(f"Unsupported file format: {path.suffix}")
