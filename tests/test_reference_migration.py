"""Tests for moving references into the addon folder."""

from __future__ import annotations

from smart_stock.services.reference_manager import (
    migrate_legacy_references,
)

from rayforge import config


def _isolate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(config, "ADDON_DATA_DIR", tmp_path / "addon_data")


def test_references_move_from_the_manifest_name_folder(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    legacy = tmp_path / "addon_data" / "smart_stock" / "references"
    legacy.mkdir(parents=True)
    (legacy / "index.yaml").write_text("{}")
    (legacy / "camera.png").write_bytes(b"png")
    storage = (
        tmp_path / "addon_data" / "rayforge-addon-smart-stock" / "references"
    )

    migrate_legacy_references(storage)

    assert (storage / "index.yaml").read_text() == "{}"
    assert (storage / "camera.png").read_bytes() == b"png"
    assert not legacy.exists()


def test_existing_references_are_not_overwritten(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    legacy = tmp_path / "addon_data" / "smart_stock" / "references"
    legacy.mkdir(parents=True)
    (legacy / "index.yaml").write_text("old")
    storage = (
        tmp_path / "addon_data" / "rayforge-addon-smart-stock" / "references"
    )
    storage.mkdir(parents=True)
    (storage / "index.yaml").write_text("new")

    migrate_legacy_references(storage)

    assert (storage / "index.yaml").read_text() == "new"


def test_the_same_folder_is_left_alone(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    folder = tmp_path / "addon_data" / "smart_stock" / "references"
    folder.mkdir(parents=True)
    (folder / "index.yaml").write_text("{}")

    migrate_legacy_references(folder)

    assert (folder / "index.yaml").exists()


def test_a_missing_legacy_folder_is_a_no_op(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    storage = (
        tmp_path / "addon_data" / "rayforge-addon-smart-stock" / "references"
    )

    migrate_legacy_references(storage)

    assert not storage.exists()
