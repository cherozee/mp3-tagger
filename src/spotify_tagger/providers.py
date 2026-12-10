"""Account-free and Spotify metadata catalog providers."""

from __future__ import annotations

import re
import time
from typing import Any, Protocol

import requests

from spotify_tagger.spotify_client import (
    SpotifyAPIError,
    SpotifyClient,
    SpotifyTrack,
    _detect_image_mime,
)

DEEZER_API_BASE = "https://api.deezer.com"
ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
MUSICBRAINZ_API_BASE = "https://musicbrainz.org/ws/2"
COVER_ART_ARCHIVE_BASE = "https://coverartarchive.org"
APP_USER_AGENT = "SpotifyTagger/0.1.0 (https://github.com/local/spotify-tagger)"

_FIELD_PREFIX_RE = re.compile(r'\b(?:track|artist|album):\s*"([^"]*)"', re.IGNORECASE)
_GOOGLE_THUMB_SIZE_RE = re.compile(r"=w\d+-h\d+[^&?]*$")


class MetadataProvider(Protocol):
    """Common interface implemented by all music metadata providers."""

    name: str
    supports_fielded_search: bool

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        ...

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        ...

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        ...


def _strip_fielded_query(query: str) -> str:
    return _FIELD_PREFIX_RE.sub(r"\1", query).replace('"', "").strip()


def _parse_duration_ms(item: dict[str, Any]) -> int | None:
    if item.get("duration_seconds") is not None:
        try:
            return int(item["duration_seconds"]) * 1000
        except (TypeError, ValueError):
            pass

    raw = str(item.get("duration") or "").strip()
    if not raw or ":" not in raw:
        return None
    parts = raw.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return (nums[0] * 60 + nums[1]) * 1000
    if len(nums) == 3:
        return (nums[0] * 3600 + nums[1] * 60 + nums[2]) * 1000
    return None


def _best_thumbnail_url(thumbnails: list[dict[str, Any]] | None, square_size: int = 600) -> str | None:
    if not thumbnails:
        return None
    best = max(
        thumbnails,
        key=lambda t: (t.get("width") or 0) * (t.get("height") or 0),
        default=None,
    )
    url = best.get("url") if best else None
    if not url:
        return None
    if "lh3.googleusercontent.com" in url:
        return _GOOGLE_THUMB_SIZE_RE.sub(f"=w{square_size}-h{square_size}-l90-rj", url)
    return url


class _BaseHTTPProvider:
    """Shared HTTP session, retry, and cover art caching helper."""

    name: str = "base"
    supports_fielded_search: bool = False

    def __init__(
        self,
        timeout: float = 15.0,
        max_retries: int = 2,
        session: requests.Session | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._session = session or requests.Session()
        self._default_headers = dict(headers or {})
        self._cover_cache: dict[str, tuple[bytes, str]] = {}

    def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        req_headers = {**self._default_headers, **(headers or {})}
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = self._session.get(
                    url,
                    params=params,
                    headers=req_headers or None,
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt < self._max_retries:
                    time.sleep(min(2**attempt, 4))
                    continue
                raise SpotifyAPIError(f"{self.name} request failed: {exc}") from exc

            if response.status_code in {429, 503} and attempt < self._max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue

            if 500 <= response.status_code < 600 and attempt < self._max_retries:
                time.sleep(min(2**attempt, 4))
                continue

            if response.status_code != 200:
                raise SpotifyAPIError(
                    f"{self.name} API error ({response.status_code}): {response.text}"
                )

            return response.json()

        raise SpotifyAPIError(f"{self.name} request exhausted retries: {last_error}")

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        if not cover_url:
            return None
        if cover_url in self._cover_cache:
            return self._cover_cache[cover_url]

        try:
            response = self._session.get(
                cover_url,
                headers=self._default_headers or None,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except requests.RequestException:
            return None

        data = response.content
        if not data:
            return None

        mime = _detect_image_mime(data, response.headers.get("Content-Type"))
        result = (data, mime)
        self._cover_cache[cover_url] = result
        return result


class DeezerProvider(_BaseHTTPProvider):
    """Public Deezer catalog provider (no account or API key required)."""

    name = "deezer"
    supports_fielded_search = True

    def __init__(
        self,
        timeout: float = 15.0,
        max_retries: int = 2,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(timeout=timeout, max_retries=max_retries, session=session)
        self._album_cache: dict[str, dict[str, Any]] = {}

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        cleaned = query.strip()
        if not cleaned:
            return []

        payload = self._get_json(f"{DEEZER_API_BASE}/search", params={"q": cleaned, "limit": limit})
        if "error" in payload:
            err = payload["error"]
            if err.get("code") == 4:
                time.sleep(1.5)
                payload = self._get_json(
                    f"{DEEZER_API_BASE}/search", params={"q": cleaned, "limit": limit}
                )
            if "error" in payload:
                msg = payload["error"].get("message", str(payload["error"]))
                raise SpotifyAPIError(f"Deezer search failed: {msg}")

        results: list[SpotifyTrack] = []
        for item in payload.get("data") or []:
            artist_obj = item.get("artist") or {}
            album_obj = item.get("album") or {}
            artist_name = artist_obj.get("name") or ""
            cover_url = (
                album_obj.get("cover_xl")
                or album_obj.get("cover_big")
                or album_obj.get("cover_medium")
            )
            duration_sec = item.get("duration")
            results.append(
                SpotifyTrack(
                    track_id=str(item.get("id", "")),
                    title=item.get("title", ""),
                    artists=[artist_name] if artist_name else [],
                    album=album_obj.get("title", ""),
                    album_artists=[artist_name] if artist_name else [],
                    release_date="",
                    track_number=None,
                    total_tracks=None,
                    disc_number=None,
                    total_discs=None,
                    duration_ms=int(duration_sec) * 1000 if duration_sec else None,
                    isrc=None,
                    cover_url=cover_url,
                    primary_artist_id=str(artist_obj.get("id")) if artist_obj.get("id") else None,
                    spotify_url=item.get("link"),
                    album_id=str(album_obj.get("id")) if album_obj.get("id") else None,
                    source="deezer",
                )
            )
        return results

    def _get_album(self, album_id: str | None) -> dict[str, Any]:
        if not album_id:
            return {}
        if album_id in self._album_cache:
            return self._album_cache[album_id]
        try:
            data = self._get_json(f"{DEEZER_API_BASE}/album/{album_id}")
        except SpotifyAPIError:
            data = {}
        if "error" in data:
            data = {}
        self._album_cache[album_id] = data
        return data

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        """Fetch full track and album metadata (ISRC, track/disc numbers, date, genres)."""
        track_data: dict[str, Any] = {}
        if track.track_id:
            try:
                raw = self._get_json(f"{DEEZER_API_BASE}/track/{track.track_id}")
                if "error" not in raw:
                    track_data = raw
            except SpotifyAPIError:
                track_data = {}

        album_data = self._get_album(track.album_id)

        contributors = [
            c["name"]
            for c in (track_data.get("contributors") or [])
            if isinstance(c, dict) and c.get("name")
        ]
        artists = contributors or list(track.artists)

        album_artist_name = ((album_data.get("artist") or {}).get("name") or "").strip()
        album_artists = [album_artist_name] if album_artist_name else list(track.album_artists)

        release_date = (
            track_data.get("release_date")
            or album_data.get("release_date")
            or track.release_date
        )
        genres = [
            g["name"]
            for g in ((album_data.get("genres") or {}).get("data") or [])
            if isinstance(g, dict) and g.get("name")
        ]

        enriched = SpotifyTrack(
            track_id=track.track_id,
            title=track_data.get("title") or track.title,
            artists=artists,
            album=(album_data.get("title") or track.album),
            album_artists=album_artists,
            release_date=release_date,
            track_number=track_data.get("track_position") or track.track_number,
            total_tracks=album_data.get("nb_tracks") or track.total_tracks,
            disc_number=track_data.get("disk_number") or track.disc_number,
            total_discs=track.total_discs,
            duration_ms=track.duration_ms,
            isrc=track_data.get("isrc") or track.isrc,
            cover_url=track.cover_url,
            primary_artist_id=track.primary_artist_id,
            spotify_url=track.spotify_url,
            album_id=track.album_id,
            genres=tuple(genres),
            source="deezer",
        )
        return enriched, genres


class ITunesProvider(_BaseHTTPProvider):
    """Public iTunes Search API provider (no account or API key required)."""

    name = "itunes"
    supports_fielded_search = False

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        cleaned = _strip_fielded_query(query)
        if not cleaned:
            return []

        payload = self._get_json(
            ITUNES_SEARCH_URL,
            params={"term": cleaned, "media": "music", "entity": "song", "limit": limit},
        )
        results: list[SpotifyTrack] = []
        for item in payload.get("results") or []:
            artwork = item.get("artworkUrl100") or ""
            cover_url = artwork.replace("100x100bb", "600x600bb") if artwork else None
            artist_name = (item.get("artistName") or "").strip()
            genre = (item.get("primaryGenreName") or "").strip()
            release_raw = item.get("releaseDate") or ""
            release_date = release_raw[:10] if release_raw else ""

            results.append(
                SpotifyTrack(
                    track_id=str(item.get("trackId", "")),
                    title=item.get("trackName", ""),
                    artists=[artist_name] if artist_name else [],
                    album=item.get("collectionName", ""),
                    album_artists=[artist_name] if artist_name else [],
                    release_date=release_date,
                    track_number=item.get("trackNumber"),
                    total_tracks=item.get("trackCount"),
                    disc_number=item.get("discNumber"),
                    total_discs=item.get("discCount"),
                    duration_ms=item.get("trackTimeMillis"),
                    isrc=None,
                    cover_url=cover_url,
                    primary_artist_id=str(item.get("artistId")) if item.get("artistId") else None,
                    spotify_url=item.get("trackViewUrl"),
                    genres=(genre,) if genre else (),
                    source="itunes",
                )
            )
        return results

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        return track, list(track.genres)


class _BaseYTMusicProvider(_BaseHTTPProvider):
    """Shared lazy ytmusicapi wrapper for YouTube Music and YouTube Video providers."""

    supports_fielded_search = False

    def __init__(
        self,
        ytmusic: Any | None = None,
        timeout: float = 15.0,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(timeout=timeout, session=session)
        self._ytmusic = ytmusic

    def _yt(self) -> Any:
        if self._ytmusic is None:
            from ytmusicapi import YTMusic

            self._ytmusic = YTMusic()
        return self._ytmusic


class YouTubeMusicProvider(_BaseYTMusicProvider):
    """Unauthenticated YouTube Music catalog provider (no account required)."""

    name = "ytmusic"

    def __init__(
        self,
        ytmusic: Any | None = None,
        timeout: float = 15.0,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(ytmusic=ytmusic, timeout=timeout, session=session)
        self._album_cache: dict[str, dict[str, Any]] = {}

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        cleaned = _strip_fielded_query(query)
        if not cleaned:
            return []

        try:
            raw_items = self._yt().search(cleaned, filter="songs", limit=limit)
        except Exception as exc:
            raise SpotifyAPIError(f"YouTube Music search failed: {exc}") from exc

        results: list[SpotifyTrack] = []
        for item in raw_items or []:
            video_id = item.get("videoId") or ""
            if not video_id:
                continue
            artists = [a["name"] for a in (item.get("artists") or []) if a.get("name")]
            album_obj = item.get("album") or {}
            cover_url = _best_thumbnail_url(item.get("thumbnails"), square_size=600)
            results.append(
                SpotifyTrack(
                    track_id=video_id,
                    title=item.get("title", ""),
                    artists=artists,
                    album=album_obj.get("name", ""),
                    album_artists=list(artists),
                    release_date="",
                    track_number=None,
                    total_tracks=None,
                    disc_number=None,
                    total_discs=None,
                    duration_ms=_parse_duration_ms(item),
                    isrc=None,
                    cover_url=cover_url,
                    primary_artist_id=(
                        (item.get("artists") or [{}])[0].get("id") if item.get("artists") else None
                    ),
                    spotify_url=f"https://music.youtube.com/watch?v={video_id}",
                    album_id=album_obj.get("id"),
                    source="ytmusic",
                )
            )
        return results

    def _get_album(self, album_id: str | None) -> dict[str, Any]:
        if not album_id:
            return {}
        if album_id in self._album_cache:
            return self._album_cache[album_id]
        try:
            data = self._yt().get_album(album_id) or {}
        except Exception:
            data = {}
        self._album_cache[album_id] = data
        return data

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        album_data = self._get_album(track.album_id)
        if not album_data:
            return track, list(track.genres)

        album_artists = [
            a["name"] for a in (album_data.get("artists") or []) if isinstance(a, dict) and a.get("name")
        ] or list(track.album_artists)

        track_number = track.track_number
        for idx, album_track in enumerate(album_data.get("tracks") or [], start=1):
            if album_track.get("videoId") == track.track_id:
                track_number = idx
                break

        release_date = str(album_data.get("year") or track.release_date or "")
        total_tracks = album_data.get("trackCount") or track.total_tracks
        cover_url = track.cover_url or _best_thumbnail_url(album_data.get("thumbnails"), square_size=600)

        enriched = SpotifyTrack(
            track_id=track.track_id,
            title=track.title,
            artists=track.artists,
            album=album_data.get("title") or track.album,
            album_artists=album_artists,
            release_date=release_date,
            track_number=track_number,
            total_tracks=total_tracks,
            disc_number=track.disc_number,
            total_discs=track.total_discs,
            duration_ms=track.duration_ms,
            isrc=track.isrc,
            cover_url=cover_url,
            primary_artist_id=track.primary_artist_id,
            spotify_url=track.spotify_url,
            album_id=track.album_id,
            genres=track.genres,
            source="ytmusic",
        )
        return enriched, list(enriched.genres)


class YouTubeVideoProvider(_BaseYTMusicProvider):
    """Unauthenticated YouTube Video & Video-ID provider for covers and YouTube-only uploads."""

    name = "youtube"

    def lookup_by_youtube_id(self, video_id: str) -> SpotifyTrack | None:
        """Fetch metadata for an exact YouTube video ID extracted from a filename."""
        cleaned_id = video_id.strip()
        if not cleaned_id:
            return None
        try:
            payload = self._yt().get_song(cleaned_id) or {}
        except Exception:
            return None

        vd = payload.get("videoDetails") or {}
        title = (vd.get("title") or "").strip()
        if not title:
            return None

        author = (vd.get("author") or "").strip()
        artists = [author] if author else []
        length_sec = vd.get("lengthSeconds")
        try:
            duration_ms = int(length_sec) * 1000 if length_sec else None
        except (TypeError, ValueError):
            duration_ms = None

        thumbnails = (vd.get("thumbnail") or {}).get("thumbnails") or []
        cover_url = _best_thumbnail_url(thumbnails)

        return SpotifyTrack(
            track_id=vd.get("videoId") or cleaned_id,
            title=title,
            artists=artists,
            album="",
            album_artists=list(artists),
            release_date="",
            track_number=None,
            total_tracks=None,
            disc_number=None,
            total_discs=None,
            duration_ms=duration_ms,
            isrc=None,
            cover_url=cover_url,
            primary_artist_id=vd.get("channelId"),
            spotify_url=f"https://www.youtube.com/watch?v={cleaned_id}",
            source="youtube",
        )

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        cleaned = _strip_fielded_query(query)
        if not cleaned:
            return []

        try:
            raw_items = self._yt().search(cleaned, filter="videos", limit=limit)
        except Exception as exc:
            raise SpotifyAPIError(f"YouTube video search failed: {exc}") from exc

        results: list[SpotifyTrack] = []
        for item in raw_items or []:
            video_id = item.get("videoId") or ""
            if not video_id:
                continue
            artists = [a["name"] for a in (item.get("artists") or []) if a.get("name")]
            cover_url = _best_thumbnail_url(item.get("thumbnails"))
            results.append(
                SpotifyTrack(
                    track_id=video_id,
                    title=item.get("title", ""),
                    artists=artists,
                    album="",
                    album_artists=list(artists),
                    release_date="",
                    track_number=None,
                    total_tracks=None,
                    disc_number=None,
                    total_discs=None,
                    duration_ms=_parse_duration_ms(item),
                    isrc=None,
                    cover_url=cover_url,
                    primary_artist_id=(
                        (item.get("artists") or [{}])[0].get("id") if item.get("artists") else None
                    ),
                    spotify_url=f"https://www.youtube.com/watch?v={video_id}",
                    source="youtube",
                )
            )
        return results

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        return track, list(track.genres)


def _extract_mb_artists(credits: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for credit in credits or []:
        if not isinstance(credit, dict):
            continue
        name = (credit.get("name") or (credit.get("artist") or {}).get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _to_musicbrainz_query(query: str) -> str:
    """Translate 'track:"..." artist:"..."' into MusicBrainz Lucene syntax."""
    matches = _FIELD_PREFIX_RE.findall(query)
    if not matches:
        return query.strip()

    parts: list[str] = []
    for field, value in re.findall(r'\b(track|artist|album):\s*"([^"]*)"', query, re.IGNORECASE):
        mb_field = {"track": "recording", "artist": "artist", "album": "release"}.get(
            field.lower(), field.lower()
        )
        cleaned_val = value.replace('"', "").strip()
        if cleaned_val:
            parts.append(f'{mb_field}:"{cleaned_val}"')
    return " AND ".join(parts) if parts else query.strip()


class MusicBrainzProvider(_BaseHTTPProvider):
    """Public MusicBrainz + Cover Art Archive provider (no account required)."""

    name = "musicbrainz"
    supports_fielded_search = True

    def __init__(
        self,
        timeout: float = 15.0,
        max_retries: int = 2,
        session: requests.Session | None = None,
        min_interval: float = 1.1,
    ) -> None:
        super().__init__(
            timeout=timeout,
            max_retries=max_retries,
            session=session,
            headers={"User-Agent": APP_USER_AGENT},
        )
        self._min_interval = min_interval
        self._last_request_at: float = 0.0

    def _respect_rate_limit(self) -> None:
        if self._min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if self._last_request_at > 0 and elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_at = time.monotonic()

    @staticmethod
    def _pick_release(releases: list[dict[str, Any]]) -> dict[str, Any]:
        if not releases:
            return {}

        def rank(rel: dict[str, Any]) -> tuple[int, int, int]:
            caa = rel.get("cover-art-archive") or {}
            has_front = int(bool(caa.get("front") or caa.get("artwork")))
            is_official = int(str(rel.get("status") or "").casefold() == "official")
            has_date = int(bool(rel.get("date")))
            return (has_front, is_official, has_date)

        return max(releases, key=rank)

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        mb_query = _to_musicbrainz_query(query)
        if not mb_query:
            return []

        self._respect_rate_limit()
        payload = self._get_json(
            f"{MUSICBRAINZ_API_BASE}/recording",
            params={"query": mb_query, "fmt": "json", "limit": limit},
        )

        results: list[SpotifyTrack] = []
        for rec in payload.get("recordings") or []:
            rec_id = rec.get("id") or ""
            if not rec_id:
                continue
            artists = _extract_mb_artists(rec.get("artist-credit"))
            release = self._pick_release(rec.get("releases") or [])
            release_id = release.get("id")
            album_artists = _extract_mb_artists(release.get("artist-credit")) or list(artists)

            media_list = release.get("media") or []
            first_media = media_list[0] if media_list else {}
            disc_num = first_media.get("position")
            total_tracks = first_media.get("track-count") or release.get("track-count")

            track_num = None
            tracks_in_media = first_media.get("track") or []
            if tracks_in_media:
                try:
                    track_num = int(str(tracks_in_media[0].get("number", "")).strip())
                except ValueError:
                    track_num = None

            isrcs = rec.get("isrcs") or []
            raw_tags = sorted(
                (t for t in (rec.get("tags") or []) if isinstance(t, dict) and t.get("name")),
                key=lambda t: t.get("count") or 0,
                reverse=True,
            )
            genres = tuple(t["name"] for t in raw_tags[:3])
            cover_url = f"{COVER_ART_ARCHIVE_BASE}/release/{release_id}/front-500" if release_id else None

            results.append(
                SpotifyTrack(
                    track_id=rec_id,
                    title=rec.get("title", ""),
                    artists=artists,
                    album=release.get("title", ""),
                    album_artists=album_artists,
                    release_date=release.get("date", ""),
                    track_number=track_num,
                    total_tracks=total_tracks,
                    disc_number=disc_num,
                    total_discs=len(media_list) if media_list else None,
                    duration_ms=rec.get("length"),
                    isrc=isrcs[0] if isrcs else None,
                    cover_url=cover_url,
                    primary_artist_id=None,
                    spotify_url=f"https://musicbrainz.org/recording/{rec_id}",
                    album_id=release_id,
                    genres=genres,
                    source="musicbrainz",
                )
            )
        return results

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        return track, list(track.genres)


class SpotifyProviderAdapter:
    """Adapter exposing SpotifyClient through the MetadataProvider interface."""

    name = "spotify"
    supports_fielded_search = True

    def __init__(self, client: SpotifyClient) -> None:
        self._client = client

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        return self._client.search_tracks(query, limit=limit)

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        genres = self._client.get_artist_genres(track.primary_artist_id)
        return track, genres

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        return self._client.download_cover_art(cover_url)


class AutoProvider:
    """Cascades across account-free providers: Deezer -> iTunes -> YT Music -> MusicBrainz -> YouTube."""

    name = "auto"
    supports_fielded_search = True

    def __init__(
        self,
        primary: MetadataProvider | None = None,
        secondary: MetadataProvider | None = None,
        providers: list[MetadataProvider] | None = None,
        timeout: float = 15.0,
    ) -> None:
        if providers is not None:
            self.providers = list(providers)
        elif primary is not None or secondary is not None:
            self.providers = [
                primary or DeezerProvider(timeout=timeout),
                secondary or ITunesProvider(timeout=timeout),
            ]
        else:
            self.providers = [
                DeezerProvider(timeout=timeout),
                ITunesProvider(timeout=timeout),
                YouTubeMusicProvider(timeout=timeout),
                MusicBrainzProvider(timeout=timeout),
                YouTubeVideoProvider(timeout=timeout),
            ]
        self._by_name: dict[str, MetadataProvider] = {p.name: p for p in self.providers}

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        """Fallback linear search for direct manual queries (e.g. interactive custom search)."""
        last_err: SpotifyAPIError | None = None
        for provider in self.providers:
            try:
                results = provider.search_tracks(query, limit=limit)
                if results:
                    return results
            except SpotifyAPIError as exc:
                last_err = exc
                continue
        if last_err is not None:
            raise last_err
        return []

    def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
        provider = self._by_name.get(track.source, self.providers[0])
        return provider.enrich_track(track)

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        if not cover_url:
            return None
        if "coverartarchive.org" in cover_url and "musicbrainz" in self._by_name:
            return self._by_name["musicbrainz"].download_cover_art(cover_url)
        return self.providers[0].download_cover_art(cover_url)
