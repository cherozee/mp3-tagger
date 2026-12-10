"""Track hint extraction, Spotify query construction, and confidence scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from spotify_tagger.spotify_client import SpotifyAPIError, SpotifyTrack

_YOUTUBE_ID_RE = re.compile(
    r"(?:\s*\[(?P<bracket_id>[A-Za-z0-9_-]{11})\]"
    r"|(?<!\s)-(?=[A-Za-z0-9_-]*(?:\d|_))(?=[A-Za-z0-9_-]*[A-Za-z])"
    r"(?P<dash_id>[A-Za-z0-9_-]{11}))\s*$"
)
_NOISE_PATTERNS = [
    _YOUTUBE_ID_RE,
    re.compile(
        r"[\(\[【]\s*(?:official\s*(?:music\s*)?(?:video|audio|visualizer|lyric\s*video)|"
        r"(?:music|lyric)\s*video|lyrics?|audio(?:\s*only)?|visualizer|"
        r"hd|hq|4k|1080p|720p|480p|360p|explicit|clean|mv|m/v|cover|full\s*ver\.?|"
        r"\d{2,4}\s*kbps)\s*[\)\]】]",
        re.IGNORECASE,
    ),
    re.compile(r"\s*-\s*topic\s*$", re.IGNORECASE),
    re.compile(
        r"(?:^|\s)(?:공식\s*뮤직비디오|뮤직비디오|뮤비|가사|음원|official\s*music\s*video|m/v)(?=\s|$)",
        re.IGNORECASE,
    ),
]
_LEADING_TRACK_NUM_RE = re.compile(r"^\s*\d{1,3}\s*(?:\.\s+|\s+-\s+)")
_FEATURE_SUFFIX_RE = re.compile(
    r"\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\b[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_EDITION_SUFFIX_RE = re.compile(
    r"\s*[\(\[]\s*(?:remaster(?:ed)?(?:\s*\d{4})?|deluxe(?:\s*edition)?|"
    r"album\s*version|single\s*version|radio\s*edit)\s*[\)\]]",
    re.IGNORECASE,
)
_DASH_SPLIT_RE = re.compile(r"\s+[-–—]\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LocalTrackHints:
    """Search hints derived from existing tags, audio duration, and filename."""

    title: str | None
    artist: str | None
    album: str | None
    duration_ms: int | None
    source_stem: str
    youtube_video_id: str | None = None


@dataclass(frozen=True)
class RankedCandidate:
    """A catalog search result paired with its match confidence score (0.0 - 1.0)."""

    track: SpotifyTrack
    score: float


def extract_youtube_id(stem: str) -> str | None:
    """Extract trailing 11-character YouTube video ID from a filename stem if present."""
    match = _YOUTUBE_ID_RE.search(stem.strip())
    if not match:
        return None
    return match.group("bracket_id") or match.group("dash_id")


def clean_filename_stem(stem: str) -> str:
    """Strip common download noise and leading track numbers from a filename stem."""
    # Strip trailing YouTube IDs before converting underscores to spaces so IDs with '_' still match.
    cleaned = _YOUTUBE_ID_RE.sub("", stem.strip())
    cleaned = cleaned.replace("_", " ").strip()
    for pattern in _NOISE_PATTERNS[1:]:
        cleaned = pattern.sub("", cleaned)
    cleaned = _LEADING_TRACK_NUM_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip(" -")


def parse_filename_hints(path: Path) -> tuple[str | None, str | None]:
    """Infer (artist, title) from a filename stem using common 'Artist - Title' conventions."""
    cleaned = clean_filename_stem(path.stem)
    if not cleaned:
        return None, None

    parts = [p.strip() for p in _DASH_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) >= 2:
        artist = parts[0]
        title = " - ".join(parts[1:])
        return artist, title

    return None, cleaned


def build_hints(
    path: Path,
    tagged_title: str | None,
    tagged_artist: str | None,
    tagged_album: str | None,
    duration_ms: int | None,
) -> LocalTrackHints:
    """Combine embedded tags with filename heuristics into search hints."""
    fn_artist, fn_title = parse_filename_hints(path)
    title = (tagged_title or "").strip() or fn_title
    artist = (tagged_artist or "").strip() or fn_artist
    album = (tagged_album or "").strip() or None
    return LocalTrackHints(
        title=title,
        artist=artist,
        album=album,
        duration_ms=duration_ms,
        source_stem=clean_filename_stem(path.stem),
        youtube_video_id=extract_youtube_id(path.stem),
    )


def _sanitize_query_term(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value.replace('"', "")).strip()


def build_search_queries(hints: LocalTrackHints, fielded: bool = True) -> list[str]:
    """Generate ordered, deduplicated catalog search queries from local track hints."""
    queries: list[str] = []
    title = _sanitize_query_term(hints.title or "")
    artist = _sanitize_query_term(hints.artist or "")
    album = _sanitize_query_term(hints.album or "")
    stem = _sanitize_query_term(hints.source_stem)

    if title and artist:
        if fielded:
            queries.append(f'track:"{title}" artist:"{artist}"')
        queries.append(f"{artist} {title}")
    elif title and album:
        if fielded:
            queries.append(f'track:"{title}" album:"{album}"')
        queries.append(f"{title} {album}")
        queries.append(title)
    elif title:
        queries.append(title)

    if stem and stem not in queries:
        queries.append(stem)

    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        key = q.casefold()
        if q and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique


def _normalize_text(value: str, strip_extras: bool = False) -> str:
    text = value.casefold()
    if strip_extras:
        text = _FEATURE_SUFFIX_RE.sub("", text)
        text = _EDITION_SUFFIX_RE.sub("", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _text_similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity between two track/artist strings."""
    if not a or not b:
        return 0.0

    best = 0.0
    for strip_extras in (False, True):
        na = _normalize_text(a, strip_extras=strip_extras)
        nb = _normalize_text(b, strip_extras=strip_extras)
        if not na or not nb:
            continue
        if na == nb:
            return 1.0
        seq_ratio = SequenceMatcher(None, na, nb).ratio()
        tokens_a = set(na.split())
        tokens_b = set(nb.split())
        union = tokens_a | tokens_b
        jaccard = len(tokens_a & tokens_b) / len(union) if union else 0.0
        best = max(best, 0.7 * seq_ratio + 0.3 * jaccard)
    return best


def _duration_similarity(local_ms: int | None, spotify_ms: int | None) -> tuple[float | None, float]:
    """Return (duration_score, penalty) comparing local audio length vs Spotify duration."""
    if not local_ms or not spotify_ms:
        return None, 0.0
    diff_ms = abs(local_ms - spotify_ms)
    if diff_ms <= 3_000:
        return 1.0, 0.0
    if diff_ms <= 10_000:
        return 0.75, 0.0
    if diff_ms <= 20_000:
        return 0.35, 0.05
    # Large length differences usually indicate remix/live/wrong version.
    penalty = min(0.25, 0.10 + (diff_ms - 20_000) / 120_000)
    return 0.0, penalty


def score_candidate(hints: LocalTrackHints, candidate: SpotifyTrack) -> float:
    """Score how well a Spotify track matches local hints (0.0 to 1.0)."""
    title_sim = _text_similarity(hints.title or "", candidate.title)

    artist_sim = 0.0
    if hints.artist:
        artist_candidates = [candidate.artist_display, *candidate.artists]
        artist_sim = max(
            (_text_similarity(hints.artist, name) for name in artist_candidates if name),
            default=0.0,
        )

    dur_sim, dur_penalty = _duration_similarity(hints.duration_ms, candidate.duration_ms)

    if hints.artist:
        if dur_sim is not None:
            raw = 0.55 * title_sim + 0.35 * artist_sim + 0.10 * dur_sim
        else:
            raw = 0.60 * title_sim + 0.40 * artist_sim
        raw -= dur_penalty
    else:
        # Without an artist hint, cap score below default 0.80 threshold so ambiguous
        # title-only tracks prompt for confirmation rather than risking cover/remix mismatches.
        raw = 0.85 * title_sim + (0.15 * dur_sim if dur_sim is not None else 0.0)
        raw -= dur_penalty
        raw = min(raw, 0.79)

    return round(max(0.0, min(1.0, raw)), 4)


def _score_direct_youtube_match(hints: LocalTrackHints, track: SpotifyTrack) -> float:
    """Score a track fetched directly via its filename YouTube video ID."""
    base = score_candidate(hints, track)
    _, dur_penalty = _duration_similarity(hints.duration_ms, track.duration_ms)
    if dur_penalty >= 0.15:
        return base
    title_sim = _text_similarity(hints.title or hints.source_stem, track.title)
    if not (hints.title or hints.source_stem) or title_sim >= 0.25:
        return max(base, 0.78)
    return base


def _search_single_provider(
    client: object,
    hints: LocalTrackHints,
    limit: int,
    fallback_threshold: float,
) -> list[RankedCandidate]:
    supports_fielded = getattr(client, "supports_fielded_search", True)
    queries = build_search_queries(hints, fielded=supports_fielded)
    by_id: dict[str, RankedCandidate] = {}

    if hints.youtube_video_id and hasattr(client, "lookup_by_youtube_id"):
        direct = client.lookup_by_youtube_id(hints.youtube_video_id)  # type: ignore[attr-defined]
        if direct is not None:
            key = f"{direct.source}:{direct.track_id}"
            by_id[key] = RankedCandidate(
                track=direct,
                score=_score_direct_youtube_match(hints, direct),
            )
            if by_id[key].score >= fallback_threshold:
                return [by_id[key]]

    for idx, query in enumerate(queries):
        tracks = client.search_tracks(query, limit=limit)  # type: ignore[attr-defined]
        for track in tracks:
            key = f"{track.source}:{track.track_id}"
            score = score_candidate(hints, track)
            existing = by_id.get(key)
            if existing is None or score > existing.score:
                by_id[key] = RankedCandidate(track=track, score=score)

        if by_id:
            top_score = max(c.score for c in by_id.values())
            if top_score >= fallback_threshold or idx >= 1:
                break

    return sorted(by_id.values(), key=lambda c: c.score, reverse=True)[:limit]


def search_and_rank(
    client: object,
    hints: LocalTrackHints,
    limit: int = 5,
    fallback_threshold: float = 0.65,
) -> list[RankedCandidate]:
    """Query a provider (or cascade of providers) and return scored, sorted candidates."""
    sub_providers = getattr(client, "providers", None)
    if not sub_providers:
        return _search_single_provider(client, hints, limit=limit, fallback_threshold=fallback_threshold)

    merged: dict[str, RankedCandidate] = {}
    last_error: SpotifyAPIError | None = None
    any_succeeded = False

    for sub in sub_providers:
        try:
            candidates = _search_single_provider(
                sub,
                hints,
                limit=limit,
                fallback_threshold=fallback_threshold,
            )
            any_succeeded = True
        except SpotifyAPIError as exc:
            last_error = exc
            continue

        for cand in candidates:
            key = f"{cand.track.source}:{cand.track.track_id}"
            existing = merged.get(key)
            if existing is None or cand.score > existing.score:
                merged[key] = cand

        if candidates and candidates[0].score >= fallback_threshold:
            break

    if not any_succeeded and last_error is not None:
        raise last_error

    return sorted(merged.values(), key=lambda c: c.score, reverse=True)[:limit]
