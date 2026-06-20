"""Image layer: parsing/filtering, fail-soft loading, and the reuse registry."""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import imagehash
from PIL import Image

from orchestrate import images
from orchestrate.images import ImageData, ReuseRegistry


def _make_png(path: Path, color: tuple[int, int, int] = (10, 20, 30),
              size: tuple[int, int] = (16, 16)) -> None:
    Image.new("RGB", size, color).save(path, "PNG")


def _synthetic(image_id: str, sha: str, phash_hex: str) -> ImageData:
    return ImageData(
        image_id=image_id,
        rel_path=f"{image_id}.jpg",
        abs_path=Path(f"/virtual/{image_id}.jpg"),
        exists=True,
        media_type="image/jpeg",
        sha256=sha,
        phash=phash_hex,
        _phash_obj=imagehash.hex_to_hash(phash_hex),
    )


# --------------------------- parsing / filtering --------------------------- #
def test_parse_image_paths_splits_and_filters() -> None:
    field = (
        "images/a/img_1.jpg;images/a/img_2.JPG; ;"
        "images/a/.DS_Store;images/a/notes.txt"
    )
    assert images.parse_image_paths(field) == [
        "images/a/img_1.jpg",
        "images/a/img_2.JPG",
    ]


def test_is_image_file_uppercase_extension() -> None:
    assert images.is_image_file("IMG_1.JPG")
    assert images.is_image_file("photo.JPEG")
    assert not images.is_image_file(".DS_Store")
    assert not images.is_image_file("notes.txt")


def test_image_id_from_path() -> None:
    assert images.image_id_from_path("images/test/case_001/img_3.jpg") == "img_3"


# ------------------------------ fail-soft load ----------------------------- #
def test_missing_file_is_unusable(tmp_path: Path) -> None:
    img = images.load_image("images/nope/missing.jpg", tmp_path)
    assert img.exists is False
    assert img.error == "missing"
    assert img.base64() == ""


def test_corrupt_file_retains_sha_but_unusable(tmp_path: Path) -> None:
    raw = b"this is not a valid image"
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(raw)
    img = images.load_image("bad.jpg", tmp_path)
    assert img.exists is False
    assert img.error == "decode_error"
    assert img.base64() == ""
    # SHA-256 diagnostic is retained even though the image is unusable.
    assert img.sha256 == hashlib.sha256(raw).hexdigest()
    assert img.phash == ""


def test_valid_image_loads(tmp_path: Path) -> None:
    p = tmp_path / "good.png"
    _make_png(p)
    img = images.load_image("good.png", tmp_path)
    assert img.exists is True
    assert img.error == ""
    assert img.base64() != ""
    assert img.sha256 and img.phash
    assert (img.width, img.height) == (16, 16)


def test_path_escape_is_unusable_not_crash(tmp_path: Path) -> None:
    img = images.load_image("../escape.jpg", tmp_path)
    assert img.exists is False
    assert img.error == "path_escape"


# ------------------------------ reuse registry ----------------------------- #
def test_exact_duplicate_across_cases(tmp_path: Path) -> None:
    p1 = tmp_path / "case_001" / "img_1.png"
    p2 = tmp_path / "case_002" / "img_1.png"
    p1.parent.mkdir()
    p2.parent.mkdir()
    _make_png(p1, color=(5, 5, 5))
    p2.write_bytes(p1.read_bytes())  # byte-identical

    reg = ReuseRegistry()
    a = images.load_image("case_001/img_1.png", tmp_path)
    b = images.load_image("case_002/img_1.png", tmp_path)
    reg.register(a, "case_001", "user_1")
    matches = reg.check(b, "case_002", "user_2")
    assert any(m.kind == "exact" and m.distance == 0 for m in matches)


def test_no_reuse_within_same_case() -> None:
    reg = ReuseRegistry()
    a = _synthetic("img_1", "sha_same", "0000000000000000")
    reg.register(a, "case_001", "user_1")
    # Same sha, SAME case id -> not reuse.
    b = _synthetic("img_2", "sha_same", "0000000000000000")
    assert reg.check(b, "case_001", "user_1") == []


def test_near_duplicate_across_cases() -> None:
    reg = ReuseRegistry(near_dup_max_distance=5)
    a = _synthetic("img_1", "sha_a", "0000000000000000")
    reg.register(a, "case_001", "user_1")
    # distance 2 (two set bits), different sha + different case -> near match.
    near = _synthetic("img_2", "sha_b", "0000000000000003")
    matches = reg.check(near, "case_002", "user_2")
    assert any(m.kind == "near" and m.distance == 2 for m in matches)


def test_far_image_is_not_flagged() -> None:
    reg = ReuseRegistry(near_dup_max_distance=5)
    a = _synthetic("img_1", "sha_a", "0000000000000000")
    reg.register(a, "case_001", "user_1")
    far = _synthetic("img_2", "sha_b", "ffffffffffffffff")
    assert reg.check(far, "case_002", "user_2") == []


# ----------------------- content-based media type detection ---------------- #
def test_webp_bytes_under_jpg_name(tmp_path: Path) -> None:
    # WEBP content saved with a .jpg extension (mirrors the real dataset bug).
    p = tmp_path / "img_1.jpg"
    Image.new("RGB", (24, 18), (40, 60, 80)).save(p, "WEBP")
    raw = p.read_bytes()
    img = images.load_image("img_1.jpg", tmp_path)
    assert img.exists and img.error == ""
    assert img.media_type == "image/webp"  # detected from content, not extension
    assert base64.standard_b64decode(img.base64()) == raw  # original bytes preserved
    assert img.sha256 == hashlib.sha256(raw).hexdigest()


def test_unsupported_bmp_reencoded_to_jpeg(tmp_path: Path) -> None:
    p = tmp_path / "pic.bmp"
    Image.new("RGB", (20, 12), (1, 2, 3)).save(p, "BMP")
    raw = p.read_bytes()
    img = images.load_image("pic.bmp", tmp_path)
    assert img.exists and img.error == ""
    assert img.media_type == "image/jpeg"  # BMP is not API-supported -> normalized to JPEG (not PNG)
    assert img.transformed is True
    payload = base64.standard_b64decode(img.base64())
    assert payload[:2] == b"\xff\xd8"  # JPEG SOI signature
    assert img.sha256 == hashlib.sha256(raw).hexdigest()  # sha of ORIGINAL bmp bytes (reuse identity)
    assert (img.width, img.height) == (20, 12)


def test_real_jpeg_preserved(tmp_path: Path) -> None:
    p = tmp_path / "photo.jpg"
    Image.new("RGB", (16, 16), (200, 100, 50)).save(p, "JPEG")
    raw = p.read_bytes()
    img = images.load_image("photo.jpg", tmp_path)
    assert img.media_type == "image/jpeg"
    assert base64.standard_b64decode(img.base64()) == raw
    assert img.sha256 == hashlib.sha256(raw).hexdigest()
