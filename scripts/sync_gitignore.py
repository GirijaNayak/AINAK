#!/usr/bin/env python3
"""Idempotent .gitignore auto-sync and pre-commit safety guard for AI AINAK.

Standard-library Python only (Windows/macOS/Linux compatible).

Usage:
  .\\.venv\\Scripts\\python.exe scripts/sync_gitignore.py               # Scan & sync managed block
  .\\.venv\\Scripts\\python.exe scripts/sync_gitignore.py --check       # Dry-run verification (exit 1 if out of sync)
  .\\.venv\\Scripts\\python.exe scripts/sync_gitignore.py --untrack     # Safely git rm --cached tracked ignored files
  .\\.venv\\Scripts\\python.exe scripts/sync_gitignore.py --install-hook
  .\\.venv\\Scripts\\python.exe scripts/sync_gitignore.py --pre-commit
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
import subprocess
import sys

MANAGED_START = "# >>> AUTO-MANAGED BY scripts/sync_gitignore.py (DO NOT EDIT MANUALLY) >>>"
MANAGED_END = "# <<< AUTO-MANAGED BY scripts/sync_gitignore.py <<<"

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__"}

HEAVY_EXTENSIONS = {
    ".pt", ".pth", ".onnx", ".ckpt", ".h5", ".tflite", ".safetensors",
    ".bin", ".pkl", ".joblib", ".task",
    ".zip", ".tar", ".tgz", ".7z", ".rar",
    ".mp4", ".avi", ".mov", ".mkv", ".wav", ".mp3", ".flac",
    ".npy", ".npz", ".parquet", ".hdf5",
}

HEAVY_MULTI_SUFFIXES = (".tar.gz", ".pth.part")

SECRET_NAME_PATTERNS = (
    ".env",
    ".env.*",
    "kaggle.json",
    "*credentials*.json",
    "*secret*",
    "*.pem",
    "*.key",
    "*token*.json",
    "*api_key*",
    "id_rsa*",
    "id_ed25519*",
)

SECRET_SAFE_NAMES = {".env.example"}


@dataclass(frozen=True)
class FlaggedFile:
    rel_path: str
    size_bytes: int
    reason: str


def _run_git(repo_root: Path, args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        input=input_text,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _run_git_bytes(repo_root: Path, args: list[str], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        input=input_bytes,
        capture_output=True,
        check=False,
    )


def _is_secret_filename(rel_path: str) -> bool:
    name = Path(rel_path).name.lower()
    if name in SECRET_SAFE_NAMES:
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in SECRET_NAME_PATTERNS)


def _is_heavy_extension(rel_path: str) -> bool:
    lower = rel_path.lower()
    if any(lower.endswith(sfx) for sfx in HEAVY_MULTI_SUFFIXES):
        return True
    return Path(lower).suffix in HEAVY_EXTENSIONS


def _escape_gitignore_entry(rel_path: str) -> str:
    escaped = rel_path.lstrip("/")
    if escaped.startswith(("#", "!")):
        escaped = "\\" + escaped
    return "/" + escaped


def _unescape_gitignore_entry(entry: str) -> str:
    s = entry.strip()
    if s.startswith("/"):
        s = s[1:]
    if s.startswith(("\\#", "\\!")):
        s = s[1:]
    return s


def _git_check_ignored(repo_root: Path, rel_paths: list[str]) -> set[str]:
    if not rel_paths:
        return set()
    ignored: set[str] = set()
    chunk_size = 500
    for i in range(0, len(rel_paths), chunk_size):
        chunk = rel_paths[i : i + chunk_size]
        payload = ("\0".join(chunk) + "\0").encode("utf-8")
        proc = _run_git_bytes(repo_root, ["check-ignore", "--no-index", "--stdin", "-z"], input_bytes=payload)
        for raw_item in proc.stdout.split(b"\0"):
            if raw_item:
                ignored.add(raw_item.decode("utf-8", errors="replace").replace("\\", "/"))
    return ignored


def _file_risk_reasons(rel_path: str, size_bytes: int, min_bytes: int) -> list[str]:
    reasons: list[str] = []
    if size_bytes >= min_bytes:
        reasons.append(f"size>={size_bytes / (1024 * 1024):.2f}MB")
    if _is_secret_filename(rel_path):
        reasons.append("secret_pattern")
    if _is_heavy_extension(rel_path):
        reasons.append("heavy_extension")
    return reasons


def extract_managed_entries(existing_text: str) -> list[str]:
    """Return non-comment entries currently inside the auto-managed block."""
    pattern = re.compile(
        rf"(?ms)^{re.escape(MANAGED_START)}\r?\n(.*?)^{re.escape(MANAGED_END)}\r?\n?"
    )
    match = pattern.search(existing_text)
    if not match:
        return []
    entries: list[str] = []
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            entries.append(stripped)
    return entries


def scan_unignored_risks(
    repo_root: Path,
    *,
    min_bytes: int = 10 * 1024 * 1024,
) -> tuple[list[FlaggedFile], int]:
    """Walk repo and return unignored files that exceed size or match secret/heavy patterns."""
    candidates: list[tuple[str, int, str]] = []
    scanned_count = 0

    for current_root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        root_path = Path(current_root)
        for fname in files:
            fpath = root_path / fname
            if fpath.is_symlink():
                continue
            try:
                rel = fpath.relative_to(repo_root).as_posix()
                size = fpath.stat().st_size
            except OSError:
                continue
            if rel == ".gitignore":
                continue
            scanned_count += 1

            reasons = _file_risk_reasons(rel, size, min_bytes)
            if reasons:
                candidates.append((rel, size, "+".join(reasons)))

    ignored_set = _git_check_ignored(repo_root, [item[0] for item in candidates])
    flagged = [
        FlaggedFile(rel_path=rel, size_bytes=size, reason=reason)
        for rel, size, reason in candidates
        if rel not in ignored_set
    ]
    flagged.sort(key=lambda f: f.rel_path)
    return flagged, scanned_count


def render_managed_block(entries: list[str]) -> str:
    body = entries if entries else ["# (clean: all scanned >=10MB, heavy, and secret files are already covered by static rules)"]
    return "\n".join([MANAGED_START, *body, MANAGED_END]) + "\n"


def update_gitignore_text(existing_text: str, entries: list[str]) -> tuple[str, bool]:
    """Idempotently replace or append the auto-managed block in .gitignore text."""
    block = render_managed_block(entries)
    pattern = re.compile(
        rf"(?ms)^{re.escape(MANAGED_START)}\r?\n.*?^{re.escape(MANAGED_END)}\r?\n?"
    )
    if pattern.search(existing_text):
        updated = pattern.sub(block, existing_text, count=1)
    else:
        sep = "" if not existing_text or existing_text.endswith("\n") else "\n"
        extra_nl = "\n" if existing_text and not existing_text.endswith("\n\n") else ""
        updated = existing_text + sep + extra_nl + block
    return updated, updated != existing_text


def tracked_risk_files(repo_root: Path, *, min_bytes: int = 10 * 1024 * 1024) -> list[str]:
    """Return tracked files matching .gitignore rules, >=min_bytes, secret patterns, or heavy extensions."""
    ignored_tracked = _run_git(repo_root, ["ls-files", "-i", "-c", "--exclude-standard"]).stdout.splitlines()
    risks: set[str] = {line.strip().replace("\\", "/") for line in ignored_tracked if line.strip()}

    all_tracked = _run_git(repo_root, ["ls-files"]).stdout.splitlines()
    for rel in all_tracked:
        rel_clean = rel.strip().replace("\\", "/")
        if not rel_clean:
            continue
        full = repo_root / rel_clean
        is_large = full.is_file() and full.stat().st_size >= min_bytes
        if is_large or _is_secret_filename(rel_clean) or _is_heavy_extension(rel_clean):
            risks.add(rel_clean)
    return sorted(risks)


def staged_risk_files(repo_root: Path, *, min_bytes: int = 10 * 1024 * 1024) -> list[FlaggedFile]:
    """Return staged files that violate size, secret, or heavy-extension rules."""
    staged = _run_git(repo_root, ["diff", "--cached", "--name-only", "--diff-filter=ACMR"]).stdout.splitlines()
    violations: list[FlaggedFile] = []
    for raw in staged:
        rel = raw.strip().replace("\\", "/")
        if not rel:
            continue
        full = repo_root / rel
        size = full.stat().st_size if full.is_file() else 0
        reasons = _file_risk_reasons(rel, size, min_bytes)
        if reasons:
            violations.append(FlaggedFile(rel_path=rel, size_bytes=size, reason="+".join(reasons)))
    return violations


def install_pre_commit_hook(repo_root: Path) -> Path:
    """Install a cross-platform .git/hooks/pre-commit hook invoking sync_gitignore.py."""
    hooks_dir = repo_root / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-commit"
    hook_script = """#!/usr/bin/env sh
# Installed by scripts/sync_gitignore.py
set -e
REPO_ROOT="$(git rev-parse --show-toplevel)"
if [ -x "$REPO_ROOT/.venv/Scripts/python.exe" ]; then
  PY="$REPO_ROOT/.venv/Scripts/python.exe"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi
exec "$PY" "$REPO_ROOT/scripts/sync_gitignore.py" --pre-commit
"""
    hook_path.write_text(hook_script, encoding="utf-8", newline="\n")
    try:
        os.chmod(hook_path, 0o755)
    except OSError:
        pass
    return hook_path


def sync_repository(
    repo_root: Path,
    *,
    min_bytes: int = 10 * 1024 * 1024,
    check_only: bool = False,
    untrack: bool = False,
    pre_commit: bool = False,
) -> int:
    gitignore_path = repo_root / ".gitignore"
    existing = gitignore_path.read_text(encoding="utf-8") if gitignore_path.is_file() else ""

    # Retain existing managed entries that still exist on disk and still pose a size/secret/heavy risk
    retained: set[str] = set()
    for raw_entry in extract_managed_entries(existing):
        rel = _unescape_gitignore_entry(raw_entry)
        full = repo_root / rel
        if full.is_file() and _file_risk_reasons(rel, full.stat().st_size, min_bytes):
            retained.add(raw_entry)

    flagged, scanned = scan_unignored_risks(repo_root, min_bytes=min_bytes)
    new_entries = {_escape_gitignore_entry(item.rel_path) for item in flagged}
    entries = sorted(retained | new_entries)
    updated_text, changed = update_gitignore_text(existing, entries)

    if changed and not check_only:
        gitignore_path.write_text(updated_text, encoding="utf-8", newline="\n")

    tracked_risks = tracked_risk_files(repo_root, min_bytes=min_bytes)
    untracked_now: list[str] = []
    if untrack and tracked_risks and not check_only:
        proc = _run_git(repo_root, ["rm", "--cached", "--ignore-unmatch", "--", *tracked_risks])
        if proc.returncode != 0:
            print(f"[sync_gitignore] git rm --cached failed: {proc.stderr.strip()}", file=sys.stderr)
            return 1
        untracked_now = tracked_risks
        tracked_risks = tracked_risk_files(repo_root, min_bytes=min_bytes)

    staged_violations = staged_risk_files(repo_root, min_bytes=min_bytes) if pre_commit else []

    print(
        f"[sync_gitignore] scanned={scanned} unignored_flagged={len(flagged)} "
        f"gitignore_updated={changed and not check_only} untracked_now={len(untracked_now)} "
        f"tracked_risks_remaining={len(tracked_risks)}"
    )
    for item in flagged:
        print(f"  + auto-ignored: {item.rel_path} ({item.reason})")
    for path in untracked_now:
        print(f"  - untracked from index (kept on disk): {path}")

    if check_only and (changed or tracked_risks):
        if changed:
            print("[sync_gitignore] FAIL: .gitignore managed block is out of sync; run scripts/sync_gitignore.py", file=sys.stderr)
        if tracked_risks:
            print(f"[sync_gitignore] FAIL: tracked large/ignored/secret files remain: {tracked_risks}", file=sys.stderr)
        return 1

    if pre_commit:
        blocked = False
        if changed:
            print(
                "[pre-commit] .gitignore auto-managed section was updated; stage .gitignore (`git add .gitignore`) and retry.",
                file=sys.stderr,
            )
            blocked = True
        if staged_violations:
            print("[pre-commit] BLOCKED: staged files violate size/secret/heavy-artifact policy:", file=sys.stderr)
            for v in staged_violations:
                print(f"  * {v.rel_path} ({v.reason})", file=sys.stderr)
            print("Run `git reset HEAD <file>` or `git rm --cached <file>` before committing.", file=sys.stderr)
            blocked = True
        if tracked_risks:
            print(
                "[pre-commit] BLOCKED: tracked files violate .gitignore/size/secret policy. "
                "Run `python scripts/sync_gitignore.py --untrack`.",
                file=sys.stderr,
            )
            blocked = True
        if blocked:
            return 1

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auto-sync .gitignore and guard commits against bloat/secrets.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent, help="Repository root path")
    parser.add_argument("--min-mb", type=float, default=10.0, help="Size threshold in MiB (default: 10)")
    parser.add_argument("--check", action="store_true", help="Verify .gitignore and tracked files without modifying")
    parser.add_argument("--untrack", action="store_true", help="Safely git rm --cached any tracked risk files (never deletes on disk)")
    parser.add_argument("--install-hook", action="store_true", help="Install .git/hooks/pre-commit auto-sync guard")
    parser.add_argument("--pre-commit", action="store_true", help="Run in Git pre-commit mode (sync + block oversized/secret staged files)")
    args = parser.parse_args(argv)

    repo_root = args.repo.resolve()
    min_bytes = int(max(1.0, args.min_mb) * 1024 * 1024)

    if args.install_hook:
        hook_path = install_pre_commit_hook(repo_root)
        print(f"[sync_gitignore] Installed pre-commit hook at {hook_path}")

    return sync_repository(
        repo_root,
        min_bytes=min_bytes,
        check_only=args.check,
        untrack=args.untrack,
        pre_commit=args.pre_commit,
    )


if __name__ == "__main__":
    raise SystemExit(main())
