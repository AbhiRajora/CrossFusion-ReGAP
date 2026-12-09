"""Evaluation metrics and PPO edit-based reward functions for CrossFusion-ReGAP."""

from collections import Counter
import difflib
import re


def normalize_ws(text: str) -> str:
    """Collapse whitespace runs for whitespace-normalized exact match comparison."""
    return " ".join(str(text).split()).strip()


def exact_match(pred: str, ref: str) -> int:
    """Return 1 if stripped prediction matches reference character-for-character, else 0."""
    return int(str(pred).strip() == str(ref).strip())


def char_f1(pred: str, ref: str) -> float:
    """Compute whitespace-stripped character-level F1 score between prediction and reference."""
    p_clean = [c for c in str(pred) if not c.isspace()]
    r_clean = [c for c in str(ref) if not c.isspace()]
    if not p_clean and not r_clean:
        return 1.0
    if not p_clean or not r_clean:
        return 0.0
    cp, cr = Counter(p_clean), Counter(r_clean)
    common = sum((cp & cr).values())
    if common == 0:
        return 0.0
    precision = common / len(p_clean)
    recall = common / len(r_clean)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def edit_script(src: str, tgt: str) -> list[tuple[str, str]]:
    """Compute line-level diff operations ('-' / '+') between source and target code."""
    a = [line.rstrip() for line in str(src).splitlines()]
    b = [line.rstrip() for line in str(tgt).splitlines()]
    ops: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            ops += [("-", x) for x in a[i1:i2]] + [("+", x) for x in b[j1:j2]]
    return ops


def fix_region_match(src: str, pred: str, ref: str) -> int:
    """Return 1 if the changed diff region of pred matches ref relative to src."""
    p, r = str(pred).strip(), str(ref).strip()
    if p == r:
        return 1
    return int(edit_script(src, p) == edit_script(src, r))


def edit_f1(src: str, pred: str, ref: str) -> float:
    """Compute F1 overlap on line-level edit operations relative to source."""
    p = Counter(edit_script(src, pred))
    r = Counter(edit_script(src, ref))
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = sum((p & r).values())
    if common == 0:
        return 0.0
    precision = common / max(sum(p.values()), 1)
    recall = common / max(sum(r.values()), 1)
    return 2 * precision * recall / max(precision + recall, 1e-8)


def _patch_tokens(text: str) -> list[str]:
    """Tokenize C/C++ patch text into identifiers, numbers, operators, and punctuation."""
    return re.findall(
        r"[A-Za-z_]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|->|:=|//|\*\*|[^\s]",
        str(text).strip(),
    )


def patch_token_f1(pred: str, ref: str) -> float:
    """Compute token-level F1 score between two code patches."""
    p, r = Counter(_patch_tokens(pred)), Counter(_patch_tokens(ref))
    if not p or not r:
        return 0.0
    common = sum((p & r).values())
    if common == 0:
        return 0.0
    precision = common / max(sum(p.values()), 1)
    recall = common / max(sum(r.values()), 1)
    return 2 * precision * recall / max(precision + recall, 1e-8)


def cpp_syntax_ok(code: str) -> bool:
    """Verify non-empty patch and balanced parentheses, braces, and brackets."""
    s = str(code).strip()
    if not s:
        return False
    if s == "<DELETE>":
        return True
    stack: list[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    for ch in s:
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0


def apply_patch(context: str, hunk: str, patch: str) -> str:
    """Insert a predicted repair patch back into the surrounding function context."""
    if not patch or not str(patch).strip():
        return context
    p_str = str(patch).strip()
    if p_str == "<DELETE>":
        return context.replace(hunk, "") if hunk in context else context
    if hunk and hunk in context:
        return context.replace(hunk, p_str, 1)
    h_lines = [line.strip() for line in hunk.splitlines() if line.strip()]
    if h_lines and h_lines[0] in context:
        return context.replace(h_lines[0], p_str, 1)
    return p_str


def compute_ppo_reward(
    src: str,
    pred: str,
    ref: str,
    fail_signal: str = "",
    hunk: str = "",
) -> float:
    """Score a sampled repair candidate for PPO fine-tuning.

    Rewards:
      - 3.00: strict exact match
      - 2.50: whitespace-normalized exact match
      - -1.50: invalid bracket/brace syntax or empty patch
      - -1.00: verbatim copy of buggy source or hunk
      - 0.25 * token_F1 + (0.80 if fix-region matches else 0.0): partial match
    """
    del fail_signal  # kept for signature compatibility with notebook reward_fn
    pred_s = str(pred).strip()
    ref_s = str(ref).strip()
    src_s = str(src).strip()
    hunk_s = str(hunk).strip()

    if pred_s == ref_s:
        return 3.00
    if normalize_ws(pred_s) == normalize_ws(ref_s):
        return 2.50
    if not cpp_syntax_ok(pred_s):
        return -1.50
    if pred_s and normalize_ws(pred_s) in {normalize_ws(src_s), normalize_ws(hunk_s)}:
        return -1.00
    reward = 0.25 * patch_token_f1(pred_s, ref_s)
    if fix_region_match(src_s, pred_s, ref_s):
        reward += 0.80
    return float(reward)
