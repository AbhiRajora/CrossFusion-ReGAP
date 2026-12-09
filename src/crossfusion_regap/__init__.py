"""CrossFusion-ReGAP: Failure-Aware Automatic Program Repair package."""

from .data_utils import (
    build_failure_text,
    classify_cpp_edit,
    extract_hunks_from_codes,
    split_by_cve_project,
)
from .metrics import (
    apply_patch,
    char_f1,
    compute_ppo_reward,
    cpp_syntax_ok,
    edit_f1,
    edit_script,
    exact_match,
    fix_region_match,
    normalize_ws,
    patch_token_f1,
)

__all__ = [
    "apply_patch",
    "build_failure_text",
    "char_f1",
    "classify_cpp_edit",
    "compute_ppo_reward",
    "cpp_syntax_ok",
    "edit_f1",
    "edit_script",
    "exact_match",
    "extract_hunks_from_codes",
    "fix_region_match",
    "normalize_ws",
    "patch_token_f1",
    "split_by_cve_project",
]
