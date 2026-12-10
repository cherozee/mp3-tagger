"""Spotify Web API client using Client Credentials OAuth flow."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests

TOKEN_URL = "https://accounts.spotify.com/api/token"
API_BASE_URL = "https://api.spotify.com/v1"


class SpotifyAPIError(RuntimeError):
    """Raised when Spotify API authentication or requests fail unrecoverably."""


@dataclass(frozen=True)
class SpotifyTrack:
    """Normalized track metadata returned by a music catalog provider."""

    track_id: str
    title: str
    artists: list[str]
    album: str
    album_artists: list[str]
    release_date: str
    track_number: int | None
    total_tracks: int | None
    disc_number: int | None
    total_discs: int | None
    duration_ms: int | None
    isrc: str | None
    cover_url: str | None
    primary_artist_id: str | None
    spotify_url: str | None
    album_id: str | None = None
    genres: tuple[str, ...] = ()
    source: str = "spotify"

    @property
    def artist_display(self) -> str:
        return ", ".join(self.artists)

    @property
    def release_year(self) -> str:
        return self.release_date[:4] if self.release_date else ""


def _detect_image_mime(data: bytes, content_type: str | None) -> str:
    """Determine image MIME type from HTTP Content-Type or magic bytes."""
    if content_type:
        cleaned = content_type.split(";", 1)[0].strip().lower()
        if cleaned in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
            return "image/jpeg" if cleaned == "image/jpg" else cleaned

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _parse_track(item: dict[str, Any]) -> SpotifyTrack:
    """Convert raw Spotify track JSON object into a SpotifyTrack."""
    album = item.get("album") or {}
    raw_artists = item.get("artists") or []
    artists = [a["name"] for a in raw_artists if a.get("name")]
    primary_artist_id = raw_artists[0].get("id") if raw_artists else None

    raw_album_artists = album.get("artists") or []
    album_artists = [a["name"] for a in raw_album_artists if a.get("name")] or list(artists)

    images = album.get("images") or []
    # Spotify orders images largest-first, but sort defensively by pixel area.
    best_image = max(
        images,
        key=lambda img: (img.get("width") or 0) * (img.get("height") or 0),
        default=None,
    )
    cover_url = best_image.get("url") if best_image else None

    external_ids = item.get("external_ids") or {}
    external_urls = item.get("external_urls") or {}

    return SpotifyTrack(
        track_id=item.get("id", ""),
        title=item.get("name", ""),
        artists=artists,
        album=album.get("name", ""),
        album_artists=album_artists,
        release_date=album.get("release_date", ""),
        track_number=item.get("track_number"),
        total_tracks=album.get("total_tracks"),
        disc_number=item.get("disc_number"),
        total_discs=None,
        duration_ms=item.get("duration_ms"),
        isrc=external_ids.get("isrc"),
        cover_url=cover_url,
        primary_artist_id=primary_artist_id,
        spotify_url=external_urls.get("spotify"),
    )


class SpotifyClient:
    """Thin Spotify Web API wrapper with token caching, retries, and media cache."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        timeout: float = 15.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._timeout = timeout
        self._max_retries = max_retries
        self._session = session or requests.Session()

        self._access_token: str | None = None
        self._token_expires_at: float = 0.0
        self._artist_genre_cache: dict[str, list[str]] = {}
        self._cover_cache: dict[str, tuple[bytes, str]] = {}

    def _authenticate(self) -> str:
        """Fetch a fresh Client Credentials bearer token."""
        try:
            response = self._session.post(
                TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(self._client_id, self._client_secret),
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise SpotifyAPIError(f"Failed to connect to Spotify auth endpoint: {exc}") from exc

        if response.status_code != 200:
            raise SpotifyAPIError(
                f"Spotify authentication failed ({response.status_code}): {response.text}"
            )

        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise SpotifyAPIError("Spotify authentication response did not include access_token.")

        expires_in = int(payload.get("expires_in", 3600))
        self._access_token = token
        # Refresh 30 seconds early to avoid race conditions around expiry.
        self._token_expires_at = time.monotonic() + max(expires_in - 30, 1)
        return token

    def _get_token(self, force_refresh: bool = False) -> str:
        if force_refresh or not self._access_token or time.monotonic() >= self._token_expires_at:
            return self._authenticate()
        return self._access_token

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """Execute an authenticated Spotify API request with 401/429/5xx handling."""
        refreshed = False
        last_error: Exception | None = None
        base_headers = dict(kwargs.pop("headers", None) or {})

        for attempt in range(self._max_retries + 1):
            token = self._get_token(force_refresh=False)
            headers = {**base_headers, "Authorization": f"Bearer {token}"}

            try:
                response = self._session.request(
                    method,
                    url,
                    headers=headers,
                    timeout=self._timeout,
                    **kwargs,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt < self._max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise SpotifyAPIError(f"Spotify API request failed: {exc}") from exc

            if response.status_code == 401 and not refreshed:
                refreshed = True
                self._get_token(force_refresh=True)
                continue

            if response.status_code == 429 and attempt < self._max_retries:
                retry_after = response.headers.get("Retry-After", "1")
                try:
                    delay = max(float(retry_after), 0.5)
                except ValueError:
                    delay = 1.0
                time.sleep(min(delay, 30.0))
                continue

            if 500 <= response.status_code < 600 and attempt < self._max_retries:
                time.sleep(min(2**attempt, 8))
                continue

            return response

        raise SpotifyAPIError(f"Spotify API request exhausted retries: {last_error}")

    def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
        """Search Spotify for tracks matching query."""
        cleaned = query.strip()
        if not cleaned:
            return []

        response = self._request(
            "GET",
            f"{API_BASE_URL}/search",
            params={"q": cleaned, "type": "track", "limit": limit},
        )
        if response.status_code != 200:
            raise SpotifyAPIError(
                f"Spotify search failed ({response.status_code}): {response.text}"
            )

        data = response.json()
        items = (data.get("tracks") or {}).get("items") or []
        return [_parse_track(item) for item in items]

    def get_artist_genres(self, artist_id: str | None) -> list[str]:
        """Best-effort fetch of genres for an artist ID (cached per session)."""
        if not artist_id:
            return []
        if artist_id in self._artist_genre_cache:
            return self._artist_genre_cache[artist_id]

        try:
            response = self._request("GET", f"{API_BASE_URL}/artists/{artist_id}")
        except SpotifyAPIError:
            self._artist_genre_cache[artist_id] = []
            return []

        if response.status_code != 200:
            self._artist_genre_cache[artist_id] = []
            return []

        genres = [g for g in (response.json().get("genres") or []) if isinstance(g, str) and g]
        self._artist_genre_cache[artist_id] = genres
        return genres

    def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
        """Download cover art bytes and MIME type (cached per URL)."""
        if not cover_url:
            return None
        if cover_url in self._cover_cache:
            return self._cover_cache[cover_url]

        try:
            response = self._session.get(cover_url, timeout=self._timeout)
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
