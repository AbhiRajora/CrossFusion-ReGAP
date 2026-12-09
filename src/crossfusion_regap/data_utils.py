"""Dataset preparation, hunk extraction, and leak-free splitting utilities."""

import difflib
import random
from typing import Iterable

from .metrics import edit_script


def extract_hunks_from_codes(v_code: str, f_code: str) -> tuple[str, str]:
    """Extract replaced/deleted buggy lines and replaced/inserted fixed lines via SequenceMatcher."""
    v_lines = [line.rstrip() for line in v_code.splitlines()]
    f_lines = [line.rstrip() for line in f_code.splitlines()]
    matcher = difflib.SequenceMatcher(None, v_lines, f_lines, autojunk=False)

    buggy_hunks: list[str] = []
    fixed_hunks: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            buggy_hunks.extend(v_lines[i1:i2])
        if tag in ("replace", "insert"):
            fixed_hunks.extend(f_lines[j1:j2])

    buggy_str = "\n".join(buggy_hunks).strip()
    fixed_str = "\n".join(fixed_hunks).strip()
    return (buggy_str if buggy_str else v_code), (fixed_str if fixed_str else f_code)


def classify_cpp_edit(src: str, tgt: str) -> int:
    """Classify edit type into 4 classes: 0=single-line, 1=multi-line, 2=insert, 3=delete."""
    script = edit_script(src, tgt)
    dels = sum(1 for tag, _ in script if tag == "-")
    adds = sum(1 for tag, _ in script if tag == "+")
    if dels == 1 and adds == 1:
        return 0
    if dels > 1 and adds > 0:
        return 1
    if dels == 0 and adds > 0:
        return 2
    if dels > 0 and adds == 0:
        return 3
    return 1


def build_failure_text(cwe_ids, commit_msg: str | None) -> str:
    """Format failure-signal string '[CWE-ID] <commit title>'."""
    if isinstance(cwe_ids, list):
        cwe_id = cwe_ids[0] if cwe_ids else "CWE-General"
    elif cwe_ids:
        cwe_id = str(cwe_ids)
    else:
        cwe_id = "CWE-General"
    title = commit_msg.splitlines()[0].strip() if commit_msg else "Memory corruption bug"
    return f"[{cwe_id}] {title}"


def split_by_cve_project(
    keys: Iterable[str],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically partition unique CVE/project record keys into train/val/test."""
    sorted_keys = sorted(set(keys))
    if not sorted_keys:
        return {}
    rng = random.Random(seed)
    rng.shuffle(sorted_keys)
    n_tr = max(1, int(train_frac * len(sorted_keys)))
    n_va = max(1, int(val_frac * len(sorted_keys))) if len(sorted_keys) > 2 else 0
    return {
        k: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test"))
        for i, k in enumerate(sorted_keys)
    }
