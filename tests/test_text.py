import pytest

from distill.expr import Path
from distill.helpers import NotCovered
from distill.hole import Hole
from distill.text import learn_text


def learn(rows, ask):
    sources = {Path("t"): [r[0] for r in rows]}
    return Hole(learn_text([r[1] for r in rows], sources)).decide({"t": ask})


@pytest.mark.parametrize(
    ("rows", "ask", "want"),
    [
        ([("Hone Albert", "Al"), ("Aysu Polat", "Po")], "Tara Bose", "Bo"),
        ([("Asha Rao", "arao"), ("Ravi Das", "rdas"), ("Meera Iyer", "miyer")], "Kabir Khan", "kkhan"),
        (
            [("check ORD-1234 now", "ORD-1234"), ("my ORD-998 is late, call 22", "ORD-998"), ("ORD-31!", "ORD-31")],
            "where is ORD-5?",
            "ORD-5",
        ),
        (
            [("2026-12-30T06:25:57Z", "Dec 2026"), ("2025-04-15T09:44:40Z", "Apr 2025")],
            "2024-01-02T01:01:01Z",
            "Jan 2024",
        ),
        ([("2.14", "2.1"), ("13.25", "13.3"), ("7.77", "7.8")], "2.15", "2.2"),
    ],
)
def test_learns_common_text_rules(rows, ask, want):
    assert learn(rows, ask)[0] == want


def test_one_example_leaves_doubt():
    # "Hone" could be the first word or everything before the space or the first run of letters.
    _, doubt = learn([("Hone Albert", "Hone")], "Mary-Ann Li")
    assert doubt.share > 0.05


def test_more_examples_remove_doubt():
    rows = [("Hone Albert", "Al"), ("Aysu Polat", "Po"), ("Christopher Bose", "Bo"), ("Li Wei", "We")]
    says, doubt = learn(rows, "Alexandra Roy")
    assert says == "Ro"
    assert doubt.share < 0.05


def test_unknown_shape_is_not_guessed():
    rows = [("check ORD-1234 now", "1234"), ("my ORD-998 is late", "998")]
    with pytest.raises(NotCovered):
        learn(rows, "where is my parcel?")
