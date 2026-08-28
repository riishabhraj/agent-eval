from agent_eval.engine.state import StateReconstructor
from agent_eval.models.conversation import Conversation, Turn
from agent_eval.models.enums import Speaker


def _turn(index: int, speaker: Speaker, text: str) -> Turn:
    return Turn(index=index, speaker=speaker, text=text)


def test_budget_update_recorded():
    convo = Conversation(
        conversation_id="c1",
        scenario_id="s1",
        turns=[
            _turn(0, Speaker.USER, "My budget is 1 crore."),
            _turn(1, Speaker.AGENT, "Got it, noted a budget of 1 crore."),
            _turn(2, Speaker.USER, "Actually I can stretch to 1.2 crore."),
            _turn(3, Speaker.AGENT, "Understood, updating to 1.2 crore."),
        ],
    )
    snapshot = StateReconstructor().reconstruct(convo)
    assert snapshot.facts["budget"] == 12_000_000
    assert len(snapshot.updates) == 2
    assert snapshot.updates[0].new_value == 10_000_000
    assert snapshot.updates[1].old_value == 10_000_000
    assert snapshot.updates[1].new_value == 12_000_000
    # value_as_of before the second update should still be the old figure
    assert snapshot.value_as_of("budget", turn_index=2) == 10_000_000
    assert snapshot.value_as_of("budget", turn_index=3) == 12_000_000


def test_no_update_when_value_repeats():
    convo = Conversation(
        conversation_id="c2",
        scenario_id="s2",
        turns=[
            _turn(0, Speaker.USER, "I want a 3BHK."),
            _turn(1, Speaker.AGENT, "Great, a 3BHK it is."),
            _turn(2, Speaker.USER, "Yes, 3BHK please."),
        ],
    )
    snapshot = StateReconstructor().reconstruct(convo)
    assert snapshot.facts["configuration"] == "3BHK"
    assert len(snapshot.updates) == 1  # second mention is same value, not a new update
