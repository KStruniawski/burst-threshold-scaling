"""Deterministic synthetic algorithmic tasks and strict exact verifiers for Paper 27.

Implements three complexity-tunable repetitive algorithmic tasks with zero
benchmark leakage:
1. Multi-digit addition (`addition`, complexity = number of digits d).
2. List reversal (`list_reversal`, complexity = list length L).
3. Tower of Hanoi (`tower_of_hanoi`, complexity = 2^n - 1 optimal moves).

Measured endpoint: exact final-answer correctness parsed via full-grammar
matching on the `ANSWER:` line (horizontal whitespace only; conflicting
multiple `ANSWER:` lines are rejected).
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

DEFAULT_LEVELS: dict[str, list[int]] = {
    "addition": [4, 6, 8, 10, 12, 16],
    "list_reversal": [4, 8, 12, 16, 20],
    "tower_of_hanoi": [2, 3, 4],
}

_HANOI_PEG_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # 24 unambiguous uppercase letters -> 12,144 triples
_MAX_HANOI_UNIQUE = 24 * 23 * 22

# Horizontal whitespace only ([ \t]*), no newline bleed into the next line
_ANSWER_LINE_RE = re.compile(r"^[ \t]*ANSWER[ \t]*:[ \t]*([^\r\n]*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)
_ADDITION_FULL_RE = re.compile(r"[+-]?\d+(?:,\d{3})*|[+-]?\d+")
_LIST_FULL_RE = re.compile(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]")
_INT_RE = re.compile(r"-?\d+")
_HANOI_SINGLE_MOVE_RE = r"[A-Z]\s*(?:->|→)\s*[A-Z]"
_HANOI_FULL_RE = re.compile(
    rf"{_HANOI_SINGLE_MOVE_RE}(?:\s*,\s*{_HANOI_SINGLE_MOVE_RE})*",
    re.IGNORECASE,
)
_HANOI_MOVE_CAPTURE_RE = re.compile(r"([A-Z])\s*(?:->|→)\s*([A-Z])", re.IGNORECASE)


@dataclass(frozen=True)
class AlgorithmicTask:
    """A single deterministic algorithmic task instance."""

    task_type: str
    level: int
    complexity: int
    seed: int
    item_idx: int
    prompt: str
    ground_truth: Any
    metadata: dict[str, Any] = field(default_factory=dict)


def task_window_tokens(task_type: str, level: int) -> int:
    """Return the pre-registered fixed decode-step window T_steps(task, c)."""
    if task_type == "addition":
        return 192 + 16 * level
    if task_type == "list_reversal":
        return 128 + 12 * level
    if task_type == "tower_of_hanoi":
        return 96 + 24 * ((2**level) - 1)
    raise ValueError(f"Unknown task_type: {task_type!r}")


def _derive_rng(base_seed: int, task_type: str, level: int, item_idx: int) -> random.Random:
    """Create a cross-process deterministic RNG from task coordinates."""
    key = f"{base_seed}:{task_type}:{level}:{item_idx}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@lru_cache(maxsize=64)
def _hanoi_triple_pool(seed: int, level: int) -> tuple[tuple[str, str, str], ...]:
    """Deterministically permute all 12,144 ordered peg triples for sampling without replacement."""
    key = f"{seed}:tower_of_hanoi_pool:{level}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    triples = list(itertools.permutations(_HANOI_PEG_ALPHABET, 3))
    rng.shuffle(triples)
    return tuple(triples)


def _generate_addition(level: int, seed: int, item_idx: int) -> AlgorithmicTask:
    if level < 1:
        raise ValueError(f"addition level (digits) must be >= 1, got {level}")
    rng = _derive_rng(seed, "addition", level, item_idx)
    low = 10 ** (level - 1)
    high = (10**level) - 1
    a = rng.randint(low, high)
    b = rng.randint(low, high)
    expected = a + b
    prompt = (
        f"Add the following two {level}-digit integers step by step from the "
        f"rightmost digit (ones place) to the leftmost digit, tracking carries.\n"
        f"Be concise: write plain-text compact lines (e.g. `d1: 7+5=12 -> 2, c=1`), "
        f"with NO markdown headings, bullet lists, or tables.\n"
        f"First number:  {a}\n"
        f"Second number: {b}\n"
        f"End your response with a single line in the exact format:\n"
        f"ANSWER: <integer>"
    )
    return AlgorithmicTask(
        task_type="addition",
        level=level,
        complexity=level,
        seed=seed,
        item_idx=item_idx,
        prompt=prompt,
        ground_truth=expected,
        metadata={"a": a, "b": b, "n_digits": level},
    )


def _generate_list_reversal(level: int, seed: int, item_idx: int) -> AlgorithmicTask:
    if level < 1 or level > 90:
        raise ValueError(f"list_reversal level must be in [1, 90], got {level}")
    rng = _derive_rng(seed, "list_reversal", level, item_idx)
    items = rng.sample(range(10, 100), level)
    expected = list(reversed(items))
    prompt = (
        f"Reverse the following list of {level} two-digit integers by reading "
        f"from the last element to the first element.\n"
        f"Input list: {items}\n"
        f"Be concise (no prose) and ALWAYS write a single line starting with "
        f"ANSWER: in the exact format (including square brackets):\n"
        f"ANSWER: [x1, x2, ...]"
    )
    return AlgorithmicTask(
        task_type="list_reversal",
        level=level,
        complexity=level,
        seed=seed,
        item_idx=item_idx,
        prompt=prompt,
        ground_truth=expected,
        metadata={"input_list": items, "length": level},
    )


def _hanoi_moves(n: int, src: str, dst: str, aux: str, out: list[tuple[str, str]]) -> None:
    if n == 0:
        return
    _hanoi_moves(n - 1, src, aux, dst, out)
    out.append((src, dst))
    _hanoi_moves(n - 1, aux, dst, src, out)


def _generate_tower_of_hanoi(level: int, seed: int, item_idx: int) -> AlgorithmicTask:
    if level < 1:
        raise ValueError(f"tower_of_hanoi level (disks) must be >= 1, got {level}")
    if not (0 <= item_idx < _MAX_HANOI_UNIQUE):
        raise ValueError(
            f"tower_of_hanoi item_idx must be in [0, {_MAX_HANOI_UNIQUE}), got {item_idx}"
        )
    src, dst, aux = _hanoi_triple_pool(seed, level)[item_idx]
    expected: list[tuple[str, str]] = []
    _hanoi_moves(level, src, dst, aux, expected)
    n_moves = (2**level) - 1
    prompt = (
        f"Solve the Tower of Hanoi puzzle with {level} disks initially stacked on "
        f"peg {src} (largest at the bottom, smallest at the top). Move all {level} disks "
        f"to peg {dst} using peg {aux} as auxiliary, never placing a larger disk on a smaller "
        f"disk. Output the optimal sequence of {n_moves} moves.\n"
        f"Write the moves briefly (no prose) and ALWAYS end with a final line starting "
        f"with ANSWER: in the exact format (using single-letter peg names):\n"
        f"ANSWER: <PEG>-><PEG>, <PEG>-><PEG>, ..."
    )
    return AlgorithmicTask(
        task_type="tower_of_hanoi",
        level=level,
        complexity=n_moves,
        seed=seed,
        item_idx=item_idx,
        prompt=prompt,
        ground_truth=expected,
        metadata={
            "n_disks": level,
            "optimal_moves": n_moves,
            "pegs": (src, dst, aux),
        },
    )


def generate_task(task_type: str, level: int, seed: int = 42, item_idx: int = 0) -> AlgorithmicTask:
    """Generate a single deterministic algorithmic task."""
    if task_type == "addition":
        return _generate_addition(level, seed, item_idx)
    if task_type == "list_reversal":
        return _generate_list_reversal(level, seed, item_idx)
    if task_type == "tower_of_hanoi":
        return _generate_tower_of_hanoi(level, seed, item_idx)
    raise ValueError(f"Unknown task_type: {task_type!r}")


def generate_dataset(
    task_type: str,
    levels: Sequence[int] | None = None,
    n_per_level: int = 40,
    base_seed: int = 42,
) -> list[AlgorithmicTask]:
    """Generate a deterministic dataset across complexity levels."""
    if task_type == "tower_of_hanoi" and n_per_level > _MAX_HANOI_UNIQUE:
        raise ValueError(f"tower_of_hanoi supports at most {_MAX_HANOI_UNIQUE} unique items.")
    chosen_levels = list(levels) if levels is not None else list(DEFAULT_LEVELS[task_type])
    dataset: list[AlgorithmicTask] = []
    for level in chosen_levels:
        for idx in range(n_per_level):
            dataset.append(generate_task(task_type, level, seed=base_seed, item_idx=idx))
    return dataset


def _extract_unambiguous_answer(response: str) -> tuple[str | None, int, str]:
    """Extract `ANSWER:` line payload; reject missing, empty, or conflicting multiple lines."""
    normalized_resp = response.replace("\r\n", "\n").replace("\r", "\n")
    matches = [m.strip() for m in _ANSWER_LINE_RE.findall(normalized_resp)]
    n_lines = len(matches)
    if n_lines == 0:
        return None, 0, "no_answer"
    non_empty = [m for m in matches if m]
    if not non_empty:
        return None, n_lines, "empty_answer"
    normalized = {re.sub(r"\s+", " ", m).upper() for m in non_empty}
    if len(normalized) > 1 or len(non_empty) != n_lines:
        return None, n_lines, "ambiguous_multiple_answers"
    return non_empty[0], n_lines, "ok"


def _is_valid_optimal_hanoi(
    moves: list[tuple[str, str]],
    n_disks: int,
    src: str = "A",
    dst: str = "C",
    aux: str = "B",
) -> bool:
    """Simulate Tower of Hanoi state machine and verify legality + optimal length."""
    if len(moves) != (2**n_disks) - 1:
        return False
    pegs: dict[str, list[int]] = {
        src: list(range(n_disks, 0, -1)),
        aux: [],
        dst: [],
    }
    for m_src, m_dst in moves:
        if m_src == m_dst or m_src not in pegs or m_dst not in pegs:
            return False
        if not pegs[m_src]:
            return False
        disk = pegs[m_src].pop()
        if pegs[m_dst] and pegs[m_dst][-1] < disk:
            return False
        pegs[m_dst].append(disk)
    return pegs[dst] == list(range(n_disks, 0, -1))


def verify_task_detailed(task: AlgorithmicTask, response: str) -> dict[str, Any]:
    """Verify model response against exact ground truth with structured diagnostics."""
    if not response or not response.strip():
        return {
            "correct": False,
            "failure_reason": "empty_response",
            "answer_found": False,
            "answer_line_count": 0,
        }

    ans_text, n_lines, status = _extract_unambiguous_answer(response)
    if ans_text is None:
        return {
            "correct": False,
            "failure_reason": status,
            "answer_found": n_lines > 0,
            "answer_line_count": n_lines,
        }

    if task.task_type == "addition":
        if not _ADDITION_FULL_RE.fullmatch(ans_text):
            return {
                "correct": False,
                "failure_reason": "invalid_grammar",
                "answer_found": True,
                "answer_line_count": n_lines,
            }
        ok = int(ans_text.replace(",", "")) == int(task.ground_truth)
    elif task.task_type == "list_reversal":
        if not _LIST_FULL_RE.fullmatch(ans_text):
            return {
                "correct": False,
                "failure_reason": "invalid_grammar",
                "answer_found": True,
                "answer_line_count": n_lines,
            }
        parsed = [int(tok) for tok in _INT_RE.findall(ans_text)]
        ok = parsed == list(task.ground_truth)
    elif task.task_type == "tower_of_hanoi":
        if not _HANOI_FULL_RE.fullmatch(ans_text):
            return {
                "correct": False,
                "failure_reason": "invalid_grammar",
                "answer_found": True,
                "answer_line_count": n_lines,
            }
        moves = [(s.upper(), d.upper()) for s, d in _HANOI_MOVE_CAPTURE_RE.findall(ans_text)]
        pegs = tuple(task.metadata.get("pegs", ("A", "C", "B")))
        src, dst, aux = pegs
        ok = moves == list(task.ground_truth) and _is_valid_optimal_hanoi(
            moves, int(task.metadata["n_disks"]), src, dst, aux
        )
    else:
        raise ValueError(f"Unknown task_type: {task.task_type!r}")

    return {
        "correct": ok,
        "failure_reason": "ok" if ok else "wrong_value",
        "answer_found": True,
        "answer_line_count": n_lines,
    }


def verify_task(task: AlgorithmicTask, response: str) -> bool:
    """Verify model response against exact ground truth using strict full-grammar parsing."""
    return bool(verify_task_detailed(task, response)["correct"])
