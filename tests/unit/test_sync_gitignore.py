"""Unit tests for scripts/sync_gitignore.py idempotency, auto-sync, untracking, and pre-commit guard."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import sync_gitignore  # noqa: E402


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True, capture_output=True)


def test_sync_gitignore_idempotent_and_preserves_lightweight_files(tmp_path):
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("*.pt\n.env\n.env.*\n!.env.example\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("API_KEY=changeme\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")

    # Create unignored oversized/heavy/secret artifacts
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "custom_dump.dat").write_bytes(b"0" * (2 * 1024 * 1024))  # >= 1 MiB threshold below
    (tmp_path / "kaggle.json").write_text('{"key": "secret"}', encoding="utf-8")

    rc1 = sync_gitignore.main(["--repo", str(tmp_path), "--min-mb", "1"])
    assert rc1 == 0
    gi_text = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert "*.pt" in gi_text
    assert "/artifacts/custom_dump.dat" in gi_text
    assert "/kaggle.json" in gi_text
    assert ".env.example" in gi_text and "kaggle.json" in gi_text

    # Second run / --check must be completely idempotent
    rc2 = sync_gitignore.main(["--repo", str(tmp_path), "--min-mb", "1", "--check"])
    assert rc2 == 0
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == gi_text

    # Deleting the temporary artifact prunes it on next sync
    (tmp_path / "artifacts" / "custom_dump.dat").unlink()
    rc3 = sync_gitignore.main(["--repo", str(tmp_path), "--min-mb", "1"])
    assert rc3 == 0
    gi_after = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert "/artifacts/custom_dump.dat" not in gi_after
    assert "/kaggle.json" in gi_after


def test_sync_gitignore_untracks_and_precommit_blocks_staged_risks(tmp_path):
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("*.pt\n", encoding="utf-8")
    model_file = tmp_path / "weights.pt"
    model_file.write_bytes(b"weights")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "weights.pt"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True, capture_output=True)

    # Pre-commit mode must block while tracked ignored weight exists, then pass after --untrack (keeping disk file)
    assert sync_gitignore.main(["--repo", str(tmp_path), "--pre-commit"]) == 1
    assert sync_gitignore.main(["--repo", str(tmp_path), "--untrack"]) == 0
    assert model_file.is_file()

    # Stage a secret file -> pre-commit updates .gitignore and blocks commit
    secret_file = tmp_path / "my_secret.txt"
    secret_file.write_text("token=123", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "my_secret.txt"], check=True, capture_output=True)
    assert sync_gitignore.main(["--repo", str(tmp_path), "--pre-commit"]) == 1
    assert "/my_secret.txt" in (tmp_path / ".gitignore").read_text(encoding="utf-8")
