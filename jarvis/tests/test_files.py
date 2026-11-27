from dataclasses import replace

import pytest

import jarvis.tools.files as files
from jarvis.core.config import CONFIG


def test_workspace_sandbox_blocks_parent_traversal(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(files, "CONFIG", replace(CONFIG, workspace_dir=tmp_path))
    with pytest.raises(ValueError, match="outside"):
        files.resolve_workspace_path("../outside.txt")
    with pytest.raises(ValueError, match="outside"):
        files.resolve_workspace_path(str(tmp_path.parent / "outside.txt"))


def test_file_operations_stay_inside_workspace(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(files, "CONFIG", replace(CONFIG, workspace_dir=tmp_path))
    assert "Wrote" in files.write_file("note.txt", "hello")
    assert files.read_file("note.txt") == "hello"
    assert "Updated" in files.edit_file("note.txt", "hello", "world")
    assert files.read_file("note.txt") == "world"
