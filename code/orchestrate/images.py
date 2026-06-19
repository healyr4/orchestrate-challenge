"""Image loading, hashing, and a conservative cross-claim reuse registry.

- Parses the semicolon-separated ``image_paths`` field and derives image ids.
- Filters out non-image entries (``.DS_Store`` and anything without an image extension).
- Computes SHA-256 (exact-duplicate signal) and a perceptual hash (near-duplicate signal).
- A :class:`ReuseRegistry` flags the same image appearing across *different* claims/users,
  keeping the matching distance in diagnostics. Hashes are signals, not proof.
"""
from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError

from .paths import resolve_image_path

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
)
_MEDIA_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

# Map Pillow's detected format -> the media type to SEND. The Anthropic API validates the
# real content type, so we trust the decoded format (extensions can lie, e.g. WEBP bytes in a
# .jpg file). Formats not in this set are re-encoded to PNG before sending.
_PIL_FORMAT_MEDIA: dict[str, str] = {
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",  # multi-picture JPEG
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}

# Perceptual-hash Hamming distance at/under which two images are "near-identical".
# Conservative by design (correction #3): only clear matches count.
NEAR_DUP_MAX_DISTANCE = 5


def is_image_file(name: str) -> bool:
    """True if the filename has a known image extension (filters .DS_Store etc.)."""
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def parse_image_paths(field_value: str) -> list[str]:
    """Split the ``image_paths`` CSV field into individual image paths.

    Drops empty segments and non-image files; preserves order.
    """
    out: list[str] = []
    for part in (field_value or "").split(";"):
        p = part.strip()
        if p and is_image_file(p):
            out.append(p)
    return out


def image_id_from_path(image_path: str) -> str:
    """Image id = filename without extension (e.g. ``img_1``)."""
    return Path(image_path).stem


def media_type_for(image_path: str) -> str:
    return _MEDIA_TYPES.get(Path(image_path).suffix.lower(), "image/jpeg")


@dataclass
class ImageData:
    image_id: str
    rel_path: str
    abs_path: Path
    exists: bool  # True only if decodable image bytes were loaded successfully
    media_type: str
    sha256: str = ""
    phash: str = ""  # hex string form of the perceptual hash
    width: int = 0
    height: int = 0
    error: str = ""  # "" | "path_escape" | "missing" | "read_error" | "decode_error"
    _b64: str = field(default="", repr=False)
    _phash_obj: imagehash.ImageHash | None = field(default=None, repr=False)

    def base64(self) -> str:
        return self._b64


def load_image(image_path: str, dataset_dir: Path | None = None) -> ImageData:
    """Load one image: resolve+confine path, base64-encode, SHA-256 + perceptual hash.

    Fail-soft: a path escape, missing file, unreadable file, or undecodable/corrupt
    image yields an ``ImageData`` with ``exists=False`` and an ``error`` reason — so one
    bad image becomes an unusable-evidence diagnostic instead of terminating the claim
    (or the batch). Camera orientation (EXIF) is normalized before hashing so rotated
    captures do not produce misleading perceptual hashes.
    """
    image_id = image_id_from_path(image_path)
    media_type = media_type_for(image_path)

    try:
        abs_path = resolve_image_path(image_path, dataset_dir)
    except ValueError:
        return ImageData(image_id, image_path, Path(image_path), False, media_type,
                         error="path_escape")

    if not abs_path.exists():
        return ImageData(image_id, image_path, abs_path, False, media_type, error="missing")

    try:
        raw = abs_path.read_bytes()
    except OSError:
        return ImageData(image_id, image_path, abs_path, False, media_type, error="read_error")

    sha = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            fmt = (opened.format or "").upper()
            im = ImageOps.exif_transpose(opened)
            im.load()
            width, height = im.size
            ph = imagehash.phash(im)
            send_media = _PIL_FORMAT_MEDIA.get(fmt)
            if send_media is not None:
                payload = raw  # send original bytes for an API-supported format
            else:
                # Format the API does not accept (e.g. BMP/TIFF) -> re-encode to PNG.
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                payload = buf.getvalue()
                send_media = "image/png"
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        # Corrupt/undecodable: keep sha for the record, but mark unusable.
        return ImageData(image_id, image_path, abs_path, False, media_type,
                         sha256=sha, error="decode_error")

    b64 = base64.standard_b64encode(payload).decode("ascii")
    return ImageData(
        image_id=image_id,
        rel_path=image_path,
        abs_path=abs_path,
        exists=True,
        media_type=send_media,  # the actual content type we send, not the extension's
        sha256=sha,             # SHA-256 of the ORIGINAL bytes (stable reuse identity)
        phash=str(ph),
        width=width,
        height=height,
        _b64=b64,
        _phash_obj=ph,
    )


@dataclass
class ReuseMatch:
    """A corpus-reuse hit against a previously-seen image in a different claim/user."""

    kind: str  # "exact" | "near"
    distance: int  # 0 for exact; Hamming distance for near
    other_case_id: str
    other_user_id: str
    other_image_id: str


class ReuseRegistry:
    """Tracks images across claims to flag cross-case / cross-user reuse.

    Only matches against entries from a *different* case id (and we additionally report
    whether the user differs) so resubmitting the same photo within one claim is not
    treated as reuse. Distances are returned for diagnostics.
    """

    def __init__(self, near_dup_max_distance: int = NEAR_DUP_MAX_DISTANCE) -> None:
        self._near_max = near_dup_max_distance
        # registry of (case_id, user_id, image_id, sha256, phash_obj)
        self._entries: list[tuple[str, str, str, str, imagehash.ImageHash | None]] = []

    def check(self, img: ImageData, case_id: str, user_id: str) -> list[ReuseMatch]:
        """Return reuse matches for ``img`` against already-registered other-case images."""
        matches: list[ReuseMatch] = []
        if not img.exists:
            return matches
        for (c, u, iid, sha, ph) in self._entries:
            if c == case_id:
                continue  # same claim — not reuse
            if sha and img.sha256 and sha == img.sha256:
                matches.append(ReuseMatch("exact", 0, c, u, iid))
                continue
            if ph is not None and img._phash_obj is not None:
                dist = ph - img._phash_obj
                if dist <= self._near_max:
                    matches.append(ReuseMatch("near", int(dist), c, u, iid))
        return matches

    def register(self, img: ImageData, case_id: str, user_id: str) -> None:
        if img.exists:
            self._entries.append(
                (case_id, user_id, img.image_id, img.sha256, img._phash_obj)
            )
