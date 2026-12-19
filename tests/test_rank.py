from zergrush.rank import Idea, normalize_groups, rank_clusters


def idea(i, family, angle):
    return Idea(id=f"I{i}", stage="spread", worker_id="w", model=f"m-{family}", family=family, angle=angle,
                text=f"text {i}", angles=[angle])


POOL = [
    idea(1, "claude", "a"), idea(2, "claude", "a"), idea(3, "claude", "a"),  # big but uniform
    idea(4, "claude", "a"), idea(5, "gpt", "b"),  # small but diverse
    idea(6, "gpt", "c"),  # singleton
]


def test_rank_is_size_times_diversity():
    groups = [{"title": "uniform", "members": ["I1", "I2", "I3"]},
              {"title": "diverse", "members": ["I4", "I5"]},
              {"title": "lone", "members": ["I6"]}]
    ranked = rank_clusters(groups, POOL)
    assert [c.title for c in ranked] == ["diverse", "uniform", "lone"]
    d = ranked[0]
    assert (d.size, d.diversity, d.rank_score) == (2, 4, 8)  # 2 x (2 angles x 2 families)
    assert ranked[1].rank_score == 3
    assert [c.id for c in ranked] == ["C1", "C2", "C3"]


def test_critic_score_never_filters_or_reorders():
    groups = [{"title": "big", "members": ["I1", "I2", "I3"]}, {"title": "lone", "members": ["I6"]}]
    scores = {"I1": [{"score": 0.0}], "I6": [{"score": 10.0}, {"score": 9.0}]}
    ranked = rank_clusters(groups, POOL, scores)
    assert [c.title for c in ranked] == ["big", "lone"]  # the 10/10 singleton does not jump ahead
    assert ranked[0].critic_mean == 0.0
    assert ranked[1].critic_mean == 9.5 and ranked[1].critic_n == 2
    unscored = rank_clusters([{"title": "x", "members": ["I5"]}], POOL)
    assert unscored[0].critic_mean is None  # kept, just without a score


def test_normalize_groups_makes_a_partition():
    groups = [{"title": "a", "members": ["I1", "I2", "I99"]}, {"title": "b", "members": ["I2", "I3"]}, {"members": []}]
    out = normalize_groups(groups, POOL)
    members = [m for g in out for m in g["members"]]
    assert sorted(members, key=lambda s: int(s[1:])) == [f"I{i}" for i in range(1, 7)]
    assert out[0]["members"] == ["I1", "I2"] and out[1]["members"] == ["I3"]
