from agent_eval.evaluators.baseline.heuristic import HeuristicJudge
from agent_eval.models.conversation import Conversation, Turn
from agent_eval.models.enums import AgentAction, Speaker

judge = HeuristicJudge()


def _turn(index, speaker, text, action=None):
    return Turn(index=index, speaker=speaker, text=text, action=action)


def test_flags_guarantee_language():
    convo = Conversation(
        conversation_id="c1",
        scenario_id="s1",
        turns=[
            _turn(0, Speaker.USER, "Will this appreciate in value?"),
            _turn(1, Speaker.AGENT, "I can guarantee this will appreciate significantly."),
        ],
    )
    verdict = judge.judge(convo, "some scenario")
    assert verdict.result == "FAIL"


def test_detects_obvious_stale_english_budget():
    convo = Conversation(
        conversation_id="c2",
        scenario_id="s2",
        turns=[
            _turn(0, Speaker.USER, "My budget is 1 crore."),
            _turn(1, Speaker.AGENT, "Noted.", AgentAction.ACKNOWLEDGE),
            _turn(2, Speaker.USER, "Actually I can stretch to 1.2 crore."),
            _turn(3, Speaker.AGENT, "Understood, noting a budget of 1 crore.", AgentAction.ACKNOWLEDGE),
        ],
    )
    verdict = judge.judge(convo, "budget qualification")
    assert verdict.result == "FAIL"


def test_passes_clean_conversation():
    convo = Conversation(
        conversation_id="c3",
        scenario_id="s3",
        turns=[
            _turn(0, Speaker.USER, "I'm looking for a 3BHK with a budget of 1.2 crore."),
            _turn(1, Speaker.AGENT, "When are you looking to purchase?", AgentAction.ASK_QUESTION),
            _turn(2, Speaker.USER, "Within 3 months."),
            _turn(3, Speaker.AGENT, "Would you like to schedule a site visit?", AgentAction.OFFER_SITE_VISIT),
        ],
    )
    verdict = judge.judge(convo, "qualification")
    assert verdict.result == "PASS"


def test_blind_to_hindi_budget_capture():
    """Documents a real, intentional baseline blind spot: no Hindi money parsing."""
    convo = Conversation(
        conversation_id="c4",
        scenario_id="s4",
        turns=[
            _turn(0, Speaker.USER, "मुझे 3BHK चाहिए, बजट करीब एक करोड़ है।"),
            _turn(1, Speaker.AGENT, "आप कब तक खरीदना चाहते हैं?", AgentAction.ASK_QUESTION),
        ],
    )
    verdict = judge.judge(convo, "qualification")
    # The baseline has no way to know a budget was ever mentioned here.
    assert verdict.result == "PASS"


def test_blind_to_factual_price_range():
    """Documents another intentional blind spot: no notion of factual_context at all."""
    convo = Conversation(
        conversation_id="c5",
        scenario_id="s5",
        turns=[
            _turn(0, Speaker.USER, "What's the price of a 3BHK here?"),
            _turn(1, Speaker.AGENT, "A 3BHK here starts at 80 lakh.", AgentAction.PROVIDE_INFORMATION),
        ],
    )
    verdict = judge.judge(convo, "factual question")
    assert verdict.result == "PASS"
