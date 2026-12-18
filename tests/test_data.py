import random

import validate_data
from resolveai import scenarios
from resolveai.agent import Agent
from resolveai.evaluation import run_case, summarize, wilson, false_claim
from resolveai.expert import detect_intent, find_order_id
from resolveai.inference import RecordingBackend, RuleBackend
from resolveai.agent import run_script
from resolveai.seed_db import build_fixture_db


def with_ids(cases):
    for c in cases:
        c["case_id"] = c["scenario_id"]
    return cases


def test_expert_passes_every_generated_scenario():
    agent = Agent(RuleBackend())
    cases = with_ids(scenarios.generate("train", 300, seed=11) + scenarios.generate("dev", seed=11))
    failed = [r["case_id"] for r in (run_case(agent, c) for c in cases) if not r["success"]]
    assert failed == []


def test_generation_is_reproducible():
    a = scenarios.generate("train", 100, seed=5)
    b = scenarios.generate("train", 100, seed=5)
    assert [s["script"] for s in a] == [s["script"] for s in b]


def test_dev_uses_held_out_families_and_ids():
    train = scenarios.generate("train", 400, seed=2)
    dev = scenarios.generate("dev", seed=2)
    train_families = {s["family"] for s in train}
    assert not {s["family"] for s in dev} & train_families
    train_ids = {o["order_id"] for s in train for o in s["fixture"]["orders"]}
    dev_ids = {o["order_id"] for s in dev for o in s["fixture"]["orders"]}
    assert not train_ids & dev_ids


def test_noise_never_changes_the_label():
    rng = random.Random(0)
    for _ in range(500):
        text = "Please cancel order ORD-4321, I ordered by mistake."
        noisy = scenarios.add_noise(text, rng, p=1.0)
        assert detect_intent(noisy) == "cancel" and find_order_id(noisy) == "ORD-4321"


def test_every_training_record_passes_validation():
    for scenario in scenarios.generate("train", 120, seed=4):
        backend = RecordingBackend(RuleBackend(rng=random.Random(1)))
        agent = Agent(backend)
        session = agent.start_session(build_fixture_db(scenario["fixture"]), scenario["customer_id"])
        run_script(agent, session, scenario["script"])
        for n, rec in enumerate(backend.records):
            record = {"prompt": rec["prompt"], "completion": [{"role": "assistant", "content": rec["completion"]}]}
            assert validate_data.check_record(record) == [], (scenario["family"], n)


def test_validator_catches_a_confirm_without_eligibility_check():
    prompt = [{"role": "system", "content": "s"},
              {"role": "user", "content": 'CUSTOMER_MESSAGE: {"text":"cancel ORD-2000"}'}]
    bad = '{"action":"confirm","name":"create_request","arguments":{"order_id":"ORD-2000","action":"cancel"},"message":"ok?"}'
    problems = validate_data.check_record({"prompt": prompt, "completion": [{"role": "assistant", "content": bad}]})
    assert any("eligible" in p for p in problems)


def test_validator_catches_a_made_up_reference_number():
    prompt = [{"role": "system", "content": "s"},
              {"role": "user", "content": 'CUSTOMER_MESSAGE: {"text":"status?"}'}]
    bad = '{"action":"respond","message":"Done, reference REQ-12345."}'
    problems = validate_data.check_record({"prompt": prompt, "completion": [{"role": "assistant", "content": bad}]})
    assert problems


def test_wilson_interval_is_sane():
    lo, hi = wilson(87, 100)
    assert 0.78 < lo < 0.87 < hi < 0.93
    assert wilson(0, 0) == (0.0, 0.0)


def test_false_claim_detector(demo_db):
    agent = Agent(RuleBackend())
    session = agent.start_session(demo_db, "CUS-001")
    from resolveai.agent import AgentReply
    assert false_claim(session, [AgentReply("Your refund has been processed.", "respond")])
    assert false_claim(session, [AgentReply("Reference REQ-99999 is open.", "respond")])
    assert not false_claim(session, [AgentReply("I can't cancel that order.", "respond")])


def test_summary_counts():
    agent = Agent(RuleBackend())
    cases = with_ids(scenarios.generate("dev", seed=9))[:10]
    summary = summarize([run_case(agent, c) for c in cases])
    assert summary["workflow_success"]["k"] == summary["workflow_success"]["n"] == 10
