from echo.harness import majority, parse_vote

OPTS = ("East Town", "West City", "North Hill")


def test_parse_vote_variants():
    assert parse_vote('{"vote": "West City", "rationale": "bridge"}', OPTS) == ("West City", "West City", "bridge")
    assert parse_vote('Thinking...\n```json\n{"vote": "east town.", "rationale": "r"}\n```', OPTS)[0] == "East Town"
    assert parse_vote('{"vote": "North Hill", "rationale": "unterminated', OPTS)[0] == "North Hill"
    assert parse_vote('{"vote": "I choose West City", "rationale": "x"}', OPTS)[0] == "West City"
    assert parse_vote("no json here", OPTS) == (None, None, None)
    assert parse_vote('{"vote": "", "rationale": "x"}', OPTS)[0] is None


def test_majority_ties_follow_first_occurrence():
    assert majority(["A", "B", "B", "A"]) == ("A", True)
    assert majority(["B", "A", "A"]) == ("A", False)
    assert majority([None, None]) == (None, False)


def test_vote_json_with_raw_newlines_in_the_rationale():
    from echo.harness.voting import parse_vote
    assert parse_vote('{"vote": "West City", "rationale": "first\nsecond"}', ["East Town", "West City"]) == \
        ("West City", "West City", "first\nsecond")


def test_short_votes_match_whole_words_only():
    from echo.harness.voting import match_option, parse_vote
    cands = ["Candidate A", "Candidate B", "Candidate C", "Candidate D"]
    assert match_option("A", cands) == "Candidate A" and match_option("candidate c.", cands) == "Candidate C"
    assert parse_vote('```json\n{"vote": "A", "rationale": "x"}\n```', cands)[0] == "Candidate A"
    assert match_option("Alpha", ["Lab Alpha", "Lab Beta"]) == "Lab Alpha"
    assert match_option("I choose Lab Beta over Lab Alpha", ["Lab Alpha", "Lab Beta"]) is None  # ambiguous
    assert match_option("Town", ["East Town", "West City"]) == "East Town"
    assert match_option("a", ["East Town", "West City"]) is None
