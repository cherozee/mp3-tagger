"""Spotify MP3 & Opus Tagger package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spotify_tagger.renamer import RenameOutcome, rename_audio_file, rename_audio_files

__version__ = "0.1.0"
__all__ = ["RenameOutcome", "rename_audio_file", "rename_audio_files", "find_missing_cover_art", "__version__"]


def __getattr__(name: str) -> Any:
    if name in {"RenameOutcome", "rename_audio_file", "rename_audio_files"}:
        from spotify_tagger import renamer
        return getattr(renamer, name)
    if name == "find_missing_cover_art":
        from spotify_tagger.inspector import find_missing_cover_art as _f
        return _f
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
