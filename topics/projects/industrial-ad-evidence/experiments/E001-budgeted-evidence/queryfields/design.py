"""OK01. The first six OF01 questions with the original vocabulary only."""
from amend.design import LETTERS, questions

TASKS = ("kind", "where", "joint")
KEYS = tuple(task + str(j) for j in (0, 1) for task in TASKS)
CAP = 8
ARMS = dict(q64=64, q256=256, reverse64=64, repeat256=256, slice64=64, tail64=64)
CONTROLS = ("blind", "gold")


def six(c):
    q = questions(c)
    assert tuple(q)[:6] == KEYS and LETTERS == "ABCD"
    return {k:q[k] for k in KEYS}
