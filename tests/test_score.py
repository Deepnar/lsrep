"""Grading and scoring, on values worked out by hand."""
import json

import pytest

from lsrep import data, grade, llm, run, score


def test_a_verdict_is_read_or_refused():
    good = grade.parse('Here: {"grade": "correct", "superseded_used": false, "abstained": true, "reason": "x", "unsupported_claims": ["c", 3]}')
    assert good == dict(grade="correct", old_value=False, abstained=True, reason="x", claims=["c"])
    assert grade.parse("no json") is None and grade.parse('{"grade": "good"}') is None and grade.parse('{"grade": ') is None


def test_the_judge_sees_the_key_of_that_moment_and_no_memory_name(toy):
    asks = {a.id: a for a in data.load("TOY").asks}
    body = json.loads(grade.request(asks["kiln@4#1"], "19 March")[1]["content"])
    assert body["REQUIRED"] == ["19 March"] and body["SUPERSEDED"] == ["12 March"]
    assert [s["text"] for s in body["SOURCES"]] == ["the kiln is due 12 March", "the kiln moved to 19 March"]
    assert set(body) == {"QUESTION", "REQUIRED", "SOURCES", "SUPERSEDED", "EXPECT_ABSTENTION", "ANSWER"}


def write(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def scored(toy):
    d = toy / "out" / "TOY"
    write(d, "pieces.jsonl", [dict(id="a", turns=[1], text="x")])
    write(d, "recalled.jsonl", [dict(ask="kiln@2#0", pieces=["a"]), dict(ask="kiln@4#1", pieces=["a"]), dict(ask="cat@2#0", pieces=[])])
    write(d, "grades.jsonl", [dict(ask="kiln@2#0", grade="correct", old_value=False, abstained=False, claims=["a detail"]),
                              dict(ask="kiln@4#1", grade="incorrect", old_value=True, abstained=False),
                              dict(ask="cat@2#0", grade="correct", old_value=False, abstained=True)])
    return toy / "out"


def test_every_measure(scored, monkeypatch):
    monkeypatch.setattr("lsrep.frame.recent", lambda turns: [])           # nothing on screen: only the memory counts
    seen = score.outcomes(scored, ["TOY"])
    assert score.spread(seen, "right")[0] == pytest.approx(2 / 3)
    assert score.spread(seen, "found")[0] == pytest.approx(0.75)          # 1 of 1, then 1 of 2; the never-said one has nothing to find
    assert score.spread(seen, "complete")[0] == 0.5
    assert score.spread(seen, "old")[0] == 1.0 and score.spread(seen, "confident")[0] == 0.0
    assert score.lost(seen) == 1.0
    assert "| synthetic | 3 |" in score.report(seen)


def test_the_strict_score_needs_the_claims_checked(scored):
    assert score.outcomes(scored, ["TOY"])[("TOY", "kiln@2#0")].get("strict") is None
    write(scored / "TOY", "claims.jsonl", [dict(ask="kiln@2#0", claims={"a detail": "invented"})])
    seen = score.outcomes(scored, ["TOY"])
    assert (seen[("TOY", "kiln@2#0")]["right"], seen[("TOY", "kiln@2#0")]["strict"], seen[("TOY", "cat@2#0")].get("strict")) == (1.0, 0.0, None)


def test_only_what_was_asked_for_is_shown(scored):
    seen = score.outcomes(scored, ["TOY"])
    text = score.report(seen, ["accuracy"], details=False)
    assert "Right %" in text and "Evidence" not in text
    assert "Evidence" in score.report(seen, ["found"], details=False) and "Right" not in score.report(seen, ["found"], details=False)


def test_the_four_points_take_the_ask_that_belongs_to_them(scored):
    points = score.at_points(score.outcomes(scored, ["TOY"]))
    assert {p: sorted(k[1] for k in v) for p, v in points.items()} == {25: [], 50: ["cat@2#0", "kiln@2#0"], 75: [], 100: ["kiln@4#1"]}


def test_turns_on_screen_count_as_found(scored):
    assert score.outcomes(scored, ["TOY"])[("TOY", "kiln@4#1")]["found"] == 1.0


def test_a_memory_that_names_no_turns_is_unknown_not_zero(scored):
    write(scored / "TOY", "pieces.jsonl", [dict(id="a", turns=[], text="x")])
    assert score.outcomes(scored, ["TOY"])[("TOY", "kiln@2#0")]["found"] is None


def test_a_comparison_uses_only_what_both_were_asked():
    row = lambda right: dict(family="f", type="t", checkpoint=1, right=right, found=None)
    a = {("H", "1"): row(1.0), ("H", "2"): row(1.0)}
    b = {("H", "1"): row(0.0), ("H", "3"): row(1.0)}
    assert score.difference(a, b, "right")[0::2] == (1.0, 1)


def test_an_interval_draws_whole_questions():
    low, high = score.interval({i: [float(i % 2)] * 10 for i in range(40)})
    assert 0.3 < low < 0.5 < high < 0.7                                    # about 40 questions wide, not 400 answers


def test_an_outage_stops_the_run_instead_of_scoring_it(toy):
    def down(job):
        raise llm.ModelError("refused")
    with pytest.raises(SystemExit, match="calls failed; stopping"):
        run.in_parallel(range(50), down, lambda j, r: None, 4, "answers")
