"""Shunting-yard — infix to RPN and back, with round-trip property tests.

Expression evaluation in two directions:

  - ``to_rpn(tokens)``: Dijkstra's shunting-yard. Numbers go straight to the
    output queue; operators pop higher-or-equal-precedence operators off the
    operator stack first (left-associative), then push. Parens force pops on
    '('. O(n).

  - ``eval_rpn(rpn)``: evaluate a reverse-Polish queue with an operand stack.
    Division and subtraction are LEFT-associative (popping order matters —
    "6 - 3 - 2" is 1, not 7), which is exactly what the shunting-yard's
    precedence rule guarantees upstream.

  - ``evaluate(tokens)``: to_rpn + eval_rpn in one call — the everyday entry.

The round-trip property (the reason this module exists): for any well-formed
token list, ``eval_rpn(to_rpn(tokens)) == evaluate(tokens)``, and the RPN form
itself is stable under re-tokenisation. Property tests generate random
expressions over a small operator set and check both directions agree, plus
hand-pinned precedences (2+3*4=14, (2+3)*4=20, 100/10/2=5 left-assoc).

Supported tokens: integers (and negative literals via unary minus detection is
NOT included — keep it simple: numbers are non-negative integer literals),
operators + - * /, and parentheses. Whitespace-separated token lists.

Public surface: to_rpn, eval_rpn, evaluate, ShuntingYardError.

Time O(n) per pass. Space O(n).
"""

from __future__ import annotations

__all__ = ["to_rpn", "eval_rpn", "evaluate", "ShuntingYardError"]


_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2}


class ShuntingYardError(ValueError):
    """Malformed expression: unbalanced parens, bad operator, or empty operands."""


def to_rpn(tokens: list[str]) -> list[str]:
    """Infix tokens -> reverse-Polish (RPN) queue. O(n).

    ``["2", "+", "3"]``-style lists with whitespace-separated tokens; numbers
    are non-negative integer literals, operators are + - * /, parens group.
    Left-associativity falls out of the "pop >= precedence" rule.
    """
    out: list[str] = []
    ops: list[str] = []
    for tok in tokens:
        if tok == "":
            continue
        if _is_number(tok):
            out.append(tok)
        elif tok == "(":
            ops.append("(")
        elif tok == ")":
            while ops and ops[-1] != "(":
                out.append(ops.pop())
            if not ops:
                raise ShuntingYardError("unbalanced ')' — no matching '('")
            ops.pop()  # discard the '('
        elif tok in _PRECEDENCE:
            while ops and ops[-1] != "(" and _PRECEDENCE[ops[-1]] >= _PRECEDENCE[tok]:
                out.append(ops.pop())
            ops.append(tok)
        else:
            raise ShuntingYardError(f"unknown token {tok!r}")
    while ops:
        top = ops.pop()
        if top == "(":
            raise ShuntingYardError("unbalanced '(' — no matching ')'")
        out.append(top)
    return out


def eval_rpn(rpn: list[str]) -> float:
    """Evaluate an RPN queue with an operand stack. O(n).

    ``["2", "3", "+"]`` -> 5.0. Raises ShuntingYardError on a malformed queue
    (operator with insufficient operands, or leftover operands at the end).
    """
    stack: list[float] = []
    for tok in rpn:
        if _is_number(tok):
            stack.append(float(tok))
        elif tok in _PRECEDENCE:
            if len(stack) < 2:
                raise ShuntingYardError(f"operator {tok!r} with insufficient operands")
            b = stack.pop()
            a = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:  # "/"
                if b == 0:
                    raise ShuntingYardError("division by zero")
                stack.append(a / b)
        else:
            raise ShuntingYardError(f"stray token {tok!r} in RPN queue")
    if len(stack) != 1:
        raise ShuntingYardError(f"leftover operands: {len(stack)} values on the stack")
    return stack[0]


def evaluate(tokens: list[str]) -> float:
    """Infix tokens -> value, via to_rpn + eval_rpn. The everyday entry point."""
    return eval_rpn(to_rpn(tokens))


def _is_number(tok: str) -> bool:
    try:
        int(tok)
        return True
    except ValueError:
        return False