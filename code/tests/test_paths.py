"""resolve_image_path must confine CSV-supplied paths to the dataset directory."""
from __future__ import annotations

from pathlib import Path

import pytest

from orchestrate.paths import resolve_image_path


def test_valid_relative_path(tmp_path: Path) -> None:
    got = resolve_image_path("images/test/case_001/img_1.jpg", tmp_path)
    assert got == (tmp_path.resolve() / "images/test/case_001/img_1.jpg")


def test_valid_absolute_path_inside_dataset_dir(tmp_path: Path) -> None:
    inside = tmp_path / "sub" / "x.jpg"
    got = resolve_image_path(str(inside), tmp_path)
    assert got == inside.resolve()


def test_dotdot_traversal_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_image_path("../secret.jpg", tmp_path)


def test_absolute_path_outside_dataset_dir_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_image_path("/etc/passwd", tmp_path)


def test_normalized_path_inside_is_allowed(tmp_path: Path) -> None:
    # folder/../image.jpg normalizes to image.jpg, still inside the dataset dir.
    got = resolve_image_path("folder/../image.jpg", tmp_path)
    assert got == (tmp_path.resolve() / "image.jpg")
