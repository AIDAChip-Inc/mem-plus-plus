"""The excerpt render (version label "F2") against goldens the reference implementation produced on
SYNTHETIC memories (``f2_golden.json``; never real memory text)."""
import json
import random
import re
from pathlib import Path

import pytest

from memory.turn_context._render import (
    CODE,
    FULL_CHARS,
    MIDDLE_CHARS,
    TABLE_RULE,
    _code,
    _collapse_code_blocks,
    _strip_table_rules,
    render_f2,
)
from tests.turn_context._scaling import assert_linear

GOLDEN = json.loads((Path(__file__).parent / "f2_golden.json").read_text())


@pytest.mark.parametrize("case", GOLDEN, ids=[c["name"] for c in GOLDEN])
def test_render_matches_the_reference_golden(case):
    assert render_f2(case["content"], case["summary"]) == case["expected"]


def test_goldens_cover_every_branch():
    case = {c["name"]: c for c in GOLDEN}
    assert len(case["exactly_full_chars_kept_whole"]["content"]) == FULL_CHARS
    assert "[key middle]" not in case["middle_has_no_long_sentences"]["expected"]
    assert case["one_over_full_chars_no_summary"]["expected"].startswith("[summary] \n[head] ")
    middle = case["salient_middle_over_budget"]["expected"].split("[key middle] ")[1].split("\n[tail] ")[0]
    # Over budget: the plainest sentences were left out, the decisions kept, all cleaned.
    assert "We decided to move the cache timeout" in middle and "**" not in middle
    assert middle.count("Plain prose sentence") < 15
    assert len(middle.replace(" … ", "")) <= MIDDLE_CHARS
    assert "**Head bold**" in case["markdown_head_and_tail_kept"]["expected"]


def test_table_rules_are_stripped_exactly_as_the_reference_regex_does():
    rng = random.Random(9147)
    reference = re.compile(TABLE_RULE, re.M)
    alphabet = [" ", "\n", "\t", "\r", "\u00a0", "|", ":", "-", "a"]
    for _ in range(20_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert _strip_table_rules(text) == reference.sub("", text), repr(text)


def test_a_long_run_of_blank_lines_renders_in_linear_time():
    """The reference regex is cubic here (2,000 newlines: ~40 s); the render must be linear."""
    assert_linear(lambda content: render_f2(content, ""),
                  lambda n: "x" * 700 + "\n \t" * n + "|\n:---- rule\n" + "\n" * n + "y" * 500, 40_000)


def test_code_blocks_collapse_exactly_as_the_reference_regex_does():
    rng = random.Random(9147)
    reference = re.compile(CODE, re.S)
    alphabet = ["`", "``", "```", "\n", " ", "a", "\r", "b\n", "c\nd\ne\nf\ng\n"]
    for _ in range(20_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert _collapse_code_blocks(text) == reference.sub(lambda m: _code(m.group(1)), text), repr(text)


def test_many_unclosed_code_fences_render_in_linear_time():
    assert_linear(lambda content: render_f2(content, ""),
                  lambda n: "x" * 700 + "```x" * n + "y" * 500, 40_000)
