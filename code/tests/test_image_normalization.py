"""Image transmission policy: pass-through when safe, normalize when unsupported/oversized.

Offline only — small generated fixtures plus the real case_046 AVIF regression file. No network.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import random

from PIL import Image

from orchestrate import config, dataio, paths, vlm
from orchestrate import images as images_mod
from orchestrate.images import (
    PAYLOAD_B64_SAFETY_BYTES,
    TARGET_MAX_LONG_EDGE_PX,
    TARGET_MAX_VISION_TOKENS,
    ANTHROPIC_MAX_IMAGE_B64_BYTES,
    ReuseRegistry,
    _b64_len,
    _normalize_to_jpeg,
    _vision_tokens,
    load_image,
)
from orchestrate.pipeline import process_claim
from orchestrate.schema import ClaimAnalysis
from orchestrate.vlm import VLMResult

_AVIF = "images/test/case_046/img_2.jpg"

_KEY_BASE = dict(
    claim_text="c", claim_object="car", requirements_text="r", history_context="",
    model="claude-opus-4-8", prompt_text="p", schema_json="s", inference_signature="i",
)


def _payload(im) -> bytes:
    return base64.b64decode(im.base64())


def _save(tmp_path, name, img, fmt, **kw):
    p = tmp_path / name
    img.save(p, format=fmt, **kw)
    return p


# ------------------------------- real AVIF --------------------------------- #
def test_real_case046_avif_becomes_supported_jpeg_within_caps() -> None:
    im = load_image(_AVIF, paths.DATASET_DIR)
    assert im.exists and im.error == ""
    assert im.media_type == "image/jpeg"          # accepted media type (was AVIF)
    assert im.transformed is True
    payload = _payload(im)
    assert _b64_len(payload) <= PAYLOAD_B64_SAFETY_BYTES        # under our policy cap
    assert _b64_len(payload) <= ANTHROPIC_MAX_IMAGE_B64_BYTES   # and under the provider limit
    assert max(im.sent_width, im.sent_height) <= TARGET_MAX_LONG_EDGE_PX
    assert _vision_tokens(im.sent_width, im.sent_height) <= TARGET_MAX_VISION_TOKENS
    with Image.open(io.BytesIO(payload)) as out:
        assert out.format == "JPEG"
        assert out.size == (im.sent_width, im.sent_height)


def test_real_case046_original_sha_unchanged_for_reuse() -> None:
    raw = (paths.DATASET_DIR / _AVIF).read_bytes()
    im = load_image(_AVIF, paths.DATASET_DIR)
    assert im.sha256 == hashlib.sha256(raw).hexdigest()  # reuse identity = ORIGINAL bytes
    assert im.cache_hash != im.sha256                    # transformed -> distinct cache identity


# ------------------------- pass-through (no recompress) -------------------- #
def test_supported_safe_jpeg_passes_through_byte_for_byte(tmp_path) -> None:
    _save(tmp_path, "img.jpg", Image.new("RGB", (64, 48), (10, 120, 200)), "JPEG", quality=92)
    raw = (tmp_path / "img.jpg").read_bytes()
    im = load_image("img.jpg", tmp_path)
    assert im.transformed is False
    assert im.media_type == "image/jpeg"
    assert _payload(im) == raw                # exact transmitted bytes preserved
    assert im.cache_hash == im.sha256         # pass-through keeps original-bytes cache identity


def test_supported_safe_webp_passes_through_byte_for_byte(tmp_path) -> None:
    _save(tmp_path, "img.webp", Image.new("RGB", (80, 60), (200, 30, 30)), "WEBP")
    raw = (tmp_path / "img.webp").read_bytes()
    im = load_image("img.webp", tmp_path)
    assert im.transformed is False
    assert im.media_type == "image/webp"
    assert _payload(im) == raw


def test_supported_safe_png_passes_through(tmp_path) -> None:
    _save(tmp_path, "img.png", Image.new("RGB", (50, 50), (0, 0, 0)), "PNG")
    im = load_image("img.png", tmp_path)
    assert im.transformed is False
    assert im.media_type == "image/png"


# ----------------------- unsupported -> JPEG, not PNG ---------------------- #
def test_unsupported_photo_does_not_become_oversized_png(tmp_path) -> None:
    noise = Image.frombytes("RGB", (700, 700), os.urandom(700 * 700 * 3))
    _save(tmp_path, "photo.bmp", noise, "BMP")  # BMP is unsupported by the API
    im = load_image("photo.bmp", tmp_path)
    assert im.transformed is True
    assert im.media_type == "image/jpeg"            # NOT image/png
    payload = _payload(im)
    assert _b64_len(payload) <= PAYLOAD_B64_SAFETY_BYTES
    png_buf = io.BytesIO()
    noise.save(png_buf, format="PNG")
    assert len(payload) < len(png_buf.getvalue())   # JPEG far smaller than a lossless PNG


# ------------- supported-but-oversized (dimension policy) -> JPEG ---------- #
def test_supported_oversized_jpeg_is_normalized_by_dimension_policy(tmp_path, monkeypatch) -> None:
    # Force the real normalization branch via realistic dimension limits: the source's long edge
    # genuinely exceeds the (patched-small) per-side limit, and output is bounded to the target.
    monkeypatch.setattr(images_mod, "ANTHROPIC_MAX_EDGE_PX", 200)        # transform trigger
    monkeypatch.setattr(images_mod, "TARGET_MAX_LONG_EDGE_PX", 200)      # output long-edge bound
    _save(tmp_path, "big.jpg", Image.new("RGB", (400, 300), (40, 90, 160)), "JPEG", quality=95)
    raw = (tmp_path / "big.jpg").read_bytes()
    im = load_image("big.jpg", tmp_path)
    payload = _payload(im)
    assert im.transformed is True
    assert im.media_type == "image/jpeg"
    assert payload != raw                                               # not the original bytes
    assert max(im.sent_width, im.sent_height) <= images_mod.TARGET_MAX_LONG_EDGE_PX
    assert (images_mod._vision_tokens(im.sent_width, im.sent_height)
            <= images_mod.TARGET_MAX_VISION_TOKENS)
    assert images_mod._b64_len(payload) <= images_mod.PAYLOAD_B64_SAFETY_BYTES
    assert images_mod._b64_len(payload) <= images_mod.ANTHROPIC_MAX_IMAGE_B64_BYTES
    assert im.cache_hash != im.sha256
    assert abs(im.sent_width / im.sent_height - 4 / 3) < 0.05            # 4:3 preserved


# ------------- payload-size branch on a SUPPORTED jpeg (reachable) --------- #
def test_payload_size_branch_downscales_supported_jpeg(tmp_path, monkeypatch) -> None:
    # Deterministic noisy JPEG so size (not format) is the reason for transformation.
    rng = random.Random(0)
    pixels = rng.randbytes(700 * 700 * 3)
    noise = Image.frombytes("RGB", (700, 700), pixels)
    path = _save(tmp_path, "big.jpg", noise, "JPEG", quality=95)
    raw = path.read_bytes()
    cap = 250_000
    assert images_mod._b64_len(raw) > cap                  # original genuinely exceeds the cap
    monkeypatch.setattr(images_mod, "PAYLOAD_B64_SAFETY_BYTES", cap)
    im = load_image("big.jpg", tmp_path)
    payload = _payload(im)
    assert im.transformed is True
    assert im.media_type == "image/jpeg"
    assert payload != raw
    assert images_mod._b64_len(payload) <= min(
        images_mod.PAYLOAD_B64_SAFETY_BYTES,
        images_mod.ANTHROPIC_MAX_IMAGE_B64_BYTES,
    )


# --------------------------- cache-key correctness ------------------------- #
def test_transformed_payload_changes_cache_identity() -> None:
    im = load_image(_AVIF, paths.DATASET_DIR)
    expected = hashlib.sha256(
        f"{im.payload_sha256}:{config.IMAGE_PREPROCESS_VERSION}".encode()
    ).hexdigest()
    assert im.cache_hash == expected
    assert im.cache_hash not in (im.sha256, im.payload_sha256)


def test_passthrough_cache_identity_is_original_sha(tmp_path) -> None:
    _save(tmp_path, "img.jpg", Image.new("RGB", (32, 32), (5, 5, 5)), "JPEG")
    im = load_image("img.jpg", tmp_path)
    assert im.cache_hash == im.sha256 == im.payload_sha256


def test_build_cache_key_differs_for_different_transmitted_payloads() -> None:
    k1 = vlm.build_cache_key(image_hashes=["HASH_A"], **_KEY_BASE)
    k2 = vlm.build_cache_key(image_hashes=["HASH_B"], **_KEY_BASE)
    assert k1 != k2


def test_passthrough_feeds_original_sha_to_cache_key(tmp_path) -> None:
    _save(tmp_path, "img.jpg", Image.new("RGB", (48, 48), (7, 7, 7)), "JPEG")
    im = load_image("img.jpg", tmp_path)
    assert im.cache_hash == im.sha256
    assert (vlm.build_cache_key(image_hashes=[im.cache_hash], **_KEY_BASE)
            == vlm.build_cache_key(image_hashes=[im.sha256], **_KEY_BASE))


class _CapturingVLM:
    model = "claude-opus-4-8"

    def __init__(self) -> None:
        self.image_hashes = None

    def analyze(self, *, image_hashes, **kwargs) -> VLMResult:
        self.image_hashes = list(image_hashes)
        return VLMResult(analysis=ClaimAnalysis(images=[], subclaims=[]), usage={},
                         cached=False, retry_count=0, error="")


def test_pipeline_passes_transformed_cache_hash_not_sha() -> None:
    claim = dataio.ClaimRow("u1", _AVIF, "c", "car")
    cap = _CapturingVLM()
    process_claim(claim, 0, vlm=cap, requirements={}, history={},
                  reuse_registry=ReuseRegistry(), dataset_dir=paths.DATASET_DIR)
    im = load_image(_AVIF, paths.DATASET_DIR)
    assert cap.image_hashes == [im.cache_hash]
    assert cap.image_hashes != [im.sha256]   # fails if production reverts to sha256


# ------------------------- EXIF + alpha conversion ------------------------- #
def test_exif_orientation_baked_into_transformed_output(tmp_path, monkeypatch) -> None:
    # Force the transform path AND a resize via a realistic small long-edge cap.
    monkeypatch.setattr(images_mod, "ANTHROPIC_MAX_EDGE_PX", 30)         # trigger (40px > 30)
    monkeypatch.setattr(images_mod, "TARGET_MAX_LONG_EDGE_PX", 30)       # output bound
    img = Image.new("RGB", (40, 20), (120, 30, 30))
    exif = img.getexif()
    exif[274] = 6  # Orientation = rotate 90° (swaps width/height on transpose)
    img.save(tmp_path / "rot.jpg", format="JPEG", exif=exif)
    im = load_image("rot.jpg", tmp_path)
    assert im.transformed is True
    assert im.sent_height > im.sent_width                       # portrait (orientation applied)
    assert abs(im.sent_width / im.sent_height - 0.5) < 0.05     # 1:2 proportions preserved
    assert max(im.sent_width, im.sent_height) <= 30             # within the patched cap
    with Image.open(io.BytesIO(_payload(im))) as out:
        assert out.size == (im.sent_width, im.sent_height)     # physically transposed JPEG
        assert out.getexif().get(274, 1) == 1                  # no unresolved orientation tag


def test_normalize_flattens_alpha_to_rgb_jpeg() -> None:
    rgba = Image.new("RGBA", (60, 40), (0, 0, 0, 0))  # fully transparent
    data, w, h = _normalize_to_jpeg(rgba)
    with Image.open(io.BytesIO(data)) as out:
        assert out.format == "JPEG"
        assert out.mode == "RGB"  # transparency flattened, no alpha channel
        assert (w, h) == out.size
