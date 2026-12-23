"""Stack automaton validator — balanced brackets with nesting-depth diagnostics.

A pushdown automaton for the bracket language: scan the string, PUSH on every
opening bracket, POP-and-MATCH on every closing one. A mismatch at any point
kills the string; leftover stack at the end means unclosed openers. The
interesting part is the DIAGNOSTICS — where and why a string failed, which a
bare True/False throws away.

  - ``validate(s, pairs)``: full validation with diagnostics. Returns
    ``ValidationResult(ok, error_index, error_char, max_depth, depth_trace)``.
    ``error_index`` is the character position of the first failure (-1 when
    ok), ``max_depth`` the deepest nesting reached (the "how nested is this
    expression" metric), and ``depth_trace`` the per-character depth history
    (tests use it to pin exact stack behaviour).

  - ``default_pairs()``: the standard bracket set — () [] {} — plus the
    single-pair convenience ``validate_simple(s)`` for paren-only strings.

  - ``nesting_depth(s, pairs)``: max depth alone, without full validation —
    the metric editors use for "is this expression too nested".

  - ``first_unmatched(s, pairs)``: position of the first offending character
    (a closer with no matching opener, or an opener left unclosed at EOF).
    The error_index, extracted.

Why a separate module: the repo has stack-based solutions (sort_stack.py,
monotonic_stack.py) but no PUSHDOWN AUTOMATON — the machine model behind every
expression parser. The depth trace is the teaching hook: it shows exactly when
the stack grows and shrinks, character by character.

Public surface: validate, ValidationResult, default_pairs, validate_simple,
nesting_depth, first_unmatched, ValidationError.

Time O(n). Space O(n) worst case (all openers).
"""

from __future__ import annotations

__all__ = [
    "validate",
    "ValidationResult",
    "default_pairs",
    "validate_simple",
    "nesting_depth",
    "first_unmatched",
    "ValidationError",
]

PairMap = dict[str, str]   # opener -> closer


class ValidationError(ValueError):
    """Bad pair map: empty opener or closer, or duplicate keys."""


def default_pairs() -> PairMap:
    """The standard bracket set: () [] {}."""
    return {"(": ")", "[": "]", "{": "}"}


class ValidationResult:
    """Outcome of validate(): ok flag plus the diagnostics that explain failures."""

    __slots__ = ("ok", "error_index", "error_char", "max_depth", "depth_trace")

    def __init__(
        self,
        ok: bool,
        error_index: int = -1,
        error_char: str | None = None,
        max_depth: int = 0,
        depth_trace: list[int] | None = None,
    ):
        self.ok = ok
        self.error_index = error_index
        self.error_char = error_char
        self.max_depth = max_depth
        self.depth_trace = depth_trace if depth_trace is not None else []

    def __repr__(self) -> str:
        return (
            f"ValidationResult(ok={self.ok}, error_index={self.error_index}, "
            f"error_char={self.error_char!r}, max_depth={self.max_depth})"
        )


def validate(s: str, pairs: PairMap | None = None) -> ValidationResult:
    """Validate a bracket string. Full diagnostics: failure position, max depth, trace.

    Pushdown automaton: openers push, closers pop-and-match. Three failure modes,
    each reported with its index:
      - closer with empty stack -> unmatched closer at that index;
      - closer whose top opener doesn't match it -> mismatched pair at that index;
      - non-empty stack at EOF -> unclosed opener (index = position of the LAST
        opener still on the stack, the innermost unclosed one).
    """
    if pairs is None:
        pairs = default_pairs()
    closers = {v: k for k, v in pairs.items()}
    if len(closers) != len(pairs):
        raise ValidationError("pair map has duplicate closers")

    stack: list[tuple[int, str]] = []       # (index, opener char)
    depth_trace: list[int] = []
    max_depth = 0
    for i, ch in enumerate(s):
        if ch in pairs:                     # opener: push
            stack.append((i, ch))
            depth = len(stack)
            max_depth = max(max_depth, depth)
        elif ch in closers:                 # closer: pop and match
            if not stack:
                return ValidationResult(False, i, ch, max_depth, depth_trace)
            open_idx, open_ch = stack.pop()
            if closers[ch] != open_ch:
                return ValidationResult(False, i, ch, max_depth, depth_trace)
        # Non-bracket characters: ignored (digits, letters, operators).
        depth_trace.append(len(stack))
    if stack:                               # unclosed opener(s) at EOF
        open_idx, open_ch = stack[-1]       # innermost unclosed
        return ValidationResult(False, open_idx, open_ch, max_depth, depth_trace)
    return ValidationResult(True, -1, None, max_depth, depth_trace)


def validate_simple(s: str) -> bool:
    """Parentheses-only convenience. True when every ( has its )."""
    return validate(s, {"(": ")"}).ok


def nesting_depth(s: str, pairs: PairMap | None = None) -> int:
    """Maximum nesting depth, ignoring validity. The editor metric. O(n).

    Counts openers minus closers as it scans; the running max IS the depth.
    Negative dips (a closer before its opener) are clamped at 0 — depth can't
    go below empty.
    """
    if pairs is None:
        pairs = default_pairs()
    closers = set(pairs.values())
    depth = 0
    best = 0
    for ch in s:
        if ch in pairs:
            depth += 1
            best = max(best, depth)
        elif ch in closers:
            depth = max(0, depth - 1)
    return best


def first_unmatched(s: str, pairs: PairMap | None = None) -> int:
    """Index of the first offending character, or -1 when the string is balanced.

    The error_index extracted from validate() — for callers that only need
    "where did it break".
    """
    return validate(s, pairs).error_index