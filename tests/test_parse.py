from zergrush.parse import extract_json, parse_angles, parse_clusters, parse_ideas, parse_scores


def test_extract_json_plain_fenced_and_wrapped():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 2}\n```\nDone.') == {"a": 2}
    assert extract_json('Here you go: {"a": 3} hope it helps') == {"a": 3}
    assert extract_json("[1, 2]") == [1, 2]
    assert extract_json("no json here") is None
    assert extract_json("") is None


def test_parse_ideas_shapes():
    assert parse_ideas('{"ideas": [{"text": "one"}, {"text": " "}, "two"]}') == [
        {"text": "one", "sources": []},
        {"text": "two", "sources": []},
    ]
    ideas = parse_ideas('{"ideas": [{"text": "mix", "sources": ["I1", "I4"]}]}')
    assert ideas[0]["sources"] == ["I1", "I4"]
    ideas = parse_ideas('{"ideas": [{"text": "mix", "sources": "I2 and I9"}]}')
    assert ideas[0]["sources"] == ["I2", "I9"]


def test_parse_ideas_list_fallback():
    text = "Ideas:\n1. First thing\n2) Second, from I3\n- third\nnot an item"
    assert [i["text"] for i in parse_ideas(text)] == ["First thing", "Second, from I3", "third"]
    assert parse_ideas(text)[1]["sources"] == ["I3"]


def test_parse_scores_clamps_and_skips_bad():
    s = parse_scores('{"scores": [{"id": "I1", "score": 14}, {"id": "I2", "score": "x"}, {"id": "I3", "score": "4.5"}]}')
    assert s == [{"id": "I1", "score": 10.0, "why": ""}, {"id": "I3", "score": 4.5, "why": ""}]


def test_parse_clusters():
    c = parse_clusters('{"clusters": [{"id": "C1", "title": "t", "members": ["I1", "I2"]}, {"ids": "I3, I4"}]}')
    assert c == [{"title": "t", "members": ["I1", "I2"]}, {"title": "", "members": ["I3", "I4"]}]


def test_parse_angles_shapes():
    assert parse_angles('{"angles": ["a", {"angle": "b"}, " ", 3]}') == ["a", "b"]
    assert parse_angles('["x", "y"]') == ["x", "y"]
    assert parse_angles("Here:\n1. first\n2. second") == ["first", "second"]
    assert parse_angles("nothing") == []
