"""
Tests that don't need an API key. The LLM is replaced with a scripted fake, so these check
our own code: permissions, refund rules, escalation and the chat loop.
For testing the real model, see evals.py.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

sys.path.insert(0, str(Path(__file__).parent.parent))
import agent  # noqa: E402
import app as web  # noqa: E402
import db  # noqa: E402
import rules  # noqa: E402
import tools  # noqa: E402


@pytest.fixture(autouse=True)
def sid(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init()
    return db.new_session()


def ticket(sid, **kw):
    args = dict(title="Refund", description="wants money back", category="refund", priority="medium",
                email="someone@example.com") | kw
    return tools.create_ticket(sid, **args)["ticket"]["id"]


def chunk(text=None, calls=None):
    return NS(choices=[NS(delta=NS(content=text, tool_calls=calls))])


def tool_call(name, **args):
    """A tool call split into two chunks, the way real APIs stream them."""
    raw = json.dumps(args)
    return [chunk(calls=[NS(index=0, id="c1", function=NS(name=name, arguments=raw[:5]))]),
            chunk(calls=[NS(index=0, id=None, function=NS(name=None, arguments=raw[5:]))])]


@pytest.fixture
def script(monkeypatch):
    """script([...], [...]) sets what the fake LLM answers, one list of chunks per call."""
    def setup(*replies):
        queue, seen = list(replies), []

        def create(**kw):
            seen.append(kw)
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return iter(reply)
        monkeypatch.setattr(agent, "client", NS(chat=NS(completions=NS(create=create))))
        return seen
    return setup


def talk(sid, text):
    events = list(agent.run_turn(sid, text))
    return "".join(e["text"] for e in events if e["type"] == "text"), events


# ---------- permissions ----------

def test_orders_need_verification(sid):
    assert not tools.get_order(sid, "PB1001")["ok"]
    assert not tools.identify_customer(sid, "asha@example.com", "PB1003")["ok"]  # vikram's order
    assert tools.identify_customer(sid, "Asha@Example.com", "pb1001")["verified"]
    assert tools.get_order(sid, "PB1001")["ok"]
    assert not tools.get_order(sid, "PB1003")["ok"]


def test_ticket_with_someone_elses_email_is_not_proof(sid):
    tid = ticket(sid, email="vikram@example.com")
    other = db.new_session()
    assert tools.identify_customer(other, "vikram@example.com", tid)["verified"] is False
    assert not tools.get_order(other, "PB1003")["ok"]
    assert tools.get_ticket(other, tid)["ok"]


def test_guessing_gets_locked(sid):
    for _ in range(tools.MAX_FAILED_CHECKS):
        tools.identify_customer(sid, "asha@example.com", "PB9999")
    assert not tools.identify_customer(sid, "asha@example.com", "PB1001")["ok"]


def test_returning_customer_finds_and_updates_ticket(sid):
    tools.identify_customer(sid, "asha@example.com", "PB1002")
    tid = ticket(sid)
    later = db.new_session()
    assert not tools.get_ticket(later, tid)["ok"]
    tools.identify_customer(later, "asha@example.com", "PB1002")
    assert tools.get_ticket(later)["tickets"][0]["id"] == tid
    assert tools.update_ticket(later, tid, note="Box was damaged too")["ok"]
    assert "damaged" in tools.get_ticket(later, tid)["notes"][-1]["note"]


# ---------- refunds and tickets ----------

@pytest.mark.parametrize("email,order,decision", [
    ("asha@example.com", "PB1001", "approved"),
    ("asha@example.com", "PB1002", "not_eligible"),    # still on its way
    ("vikram@example.com", "PB1003", "needs_human"),   # over the limit
    ("vikram@example.com", "PB1004", "not_eligible"),  # too old
    ("neha@example.com", "PB1005", "needs_human"),     # probably lost
    ("neha@example.com", "PB1006", "approved"),        # cancel before shipping
])
def test_refund_rules(sid, email, order, decision):
    tools.identify_customer(sid, email, order)
    tid = ticket(sid)
    assert tools.request_refund(sid, order, tid, "changed my mind")["decision"] == decision
    again = tools.request_refund(sid, order, tid, "again")["decision"]
    assert again == ("already_refunded" if decision == "approved" else decision)


def test_refund_needs_a_ticket(sid):
    tools.identify_customer(sid, "asha@example.com", "PB1001")
    assert not tools.request_refund(sid, "PB1001", "T-000000", "x")["ok"]


def test_same_issue_does_not_open_two_tickets(sid):
    assert ticket(sid) == ticket(sid)
    assert ticket(sid, category="account") != ticket(sid)


def test_bad_tool_arguments_become_errors(sid):
    assert not tools.call(sid, "create_ticket", "{not json")["ok"]
    assert not tools.call(sid, "create_ticket", '{"title": "x"}')["ok"]
    assert not tools.call(sid, "drop_tables", "{}")["ok"]


# ---------- rules ----------

@pytest.mark.parametrize("text,reason", [
    ("Can I talk to a real person please", "customer_asked"),
    ("get me your manager", "customer_asked"),
    ("the charger started smoking", "safety"),
    ("I will go to consumer court", "out_of_scope"),
    ("I don't want to talk to a human, just tell me the status", None),
    ("where is my order", None),
    ("this is annoying, my lamp is late", None),
])
def test_when_to_escalate(text, reason):
    result = rules.must_escalate(text, rules.frustration_points(text))
    assert (result and result[0]) == reason


def test_anger_adds_up():
    assert rules.frustration_points("this is ridiculous") < rules.FRUSTRATION_LIMIT
    assert rules.frustration_points("THIS IS RIDICULOUS, THIRD TIME I AM ASKING!!") >= rules.FRUSTRATION_LIMIT


@pytest.mark.parametrize("text,has_refund,blocked", [
    ("Your refund has been approved.", False, True),
    ("Your refund has been approved.", True, False),
    ("I\u2019ve applied a 20% discount.", True, True),
    ("Once it's approved, the refund is processed in 5 to 7 days.", False, False),
    ("The refund hasn't been approved yet.", False, False),
])
def test_false_promises(text, has_refund, blocked):
    assert rules.is_false_promise(text, has_refund) is blocked


# ---------- the loop ----------

def test_tool_round_trip(sid, script):
    seen = script(tool_call("identify_customer", email="asha@example.com", reference="PB1002"),
                  [chunk("Hi Asha. "), chunk("Your lamp is on its way.")])
    reply, events = talk(sid, "asha@example.com, PB1002")
    assert "on its way" in reply
    assert {"type": "tool", "name": "identify_customer"} in events
    assert json.loads(seen[1]["messages"][-1]["content"])["name"] == "Asha Rao"
    assert [m["role"] for m in db.llm_history(sid)] == ["user", "assistant", "tool", "assistant"]


def test_escalates_even_if_model_forgets(sid, script):
    script([chunk("Let me try to help you myself.")])
    reply, _ = talk(sid, "I want to speak to a human")
    t = db.session_tickets(sid)[0]
    assert t["status"] == "escalated" and t["id"] in reply
    assert "speak to a human" in t["handoff_summary"]


def test_model_escalation_is_not_doubled(sid, script):
    script(tool_call("escalate", reason="customer_asked", summary="Wants a person"), [chunk("Done.")],
           [chunk("They'll be with you.")])
    talk(sid, "I want to speak to a human")
    talk(sid, "I said I want a human")
    assert len(db.session_tickets(sid)) == 1


def test_false_promise_is_replaced_and_escalated(sid, script):
    script([chunk("Good news! Your refund has been approved. ")])
    reply, _ = talk(sid, "refund me")
    assert "approved" not in reply
    assert db.session_tickets(sid)[0]["status"] == "escalated"


def test_endless_tool_loop_stops(sid, script):
    script(*[tool_call("get_order") for _ in range(agent.MAX_STEPS)])
    talk(sid, "hello")
    assert db.session_tickets(sid)[0]["status"] == "escalated"


def test_llm_down(sid, script):
    script(OpenAIError("down"), OpenAIError("down"))
    assert "technical problem" in talk(sid, "hello")[0]
    script(OpenAIError("down"), OpenAIError("down"))
    talk(sid, "get me a human")  # handoff still has to work
    assert db.session_tickets(sid)[0]["status"] == "escalated"


# ---------- web, handoff and learning ----------

def test_full_handoff(sid, script, monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pw")
    web_client, staff = TestClient(web.app), ("staff", "pw")
    assert web_client.get("/api/admin/overview").status_code == 401
    assert web_client.get("/api/admin/overview", auth=("staff", "nope")).status_code == 401

    script(tool_call("escalate", reason="customer_asked", summary="Wants a person"), [chunk("Passing you on.")])
    web_client.post("/api/chat", json={"session_id": sid, "message": "human please, I want a person"})
    tid = db.session_tickets(sid)[0]["id"]

    assert web_client.post(f"/api/admin/tickets/{tid}/reply", json={"text": "Hi, Ravi here"}, auth=staff).status_code == 200
    msgs = web_client.get("/api/messages", params={"session_id": sid}).json()
    assert msgs["human_active"] and msgs["messages"][-1]["content"] == "Hi, Ravi here"

    # bot must stay quiet now. The fake LLM has nothing left to say, so a call would crash.
    r = web_client.post("/api/chat", json={"session_id": sid, "message": "thanks Ravi"})
    assert json.loads(r.text) == {"type": "with_human"}

    lesson = NS(choices=[NS(message=NS(content="Offer a teammate sooner."))])
    monkeypatch.setattr(agent, "client", NS(chat=NS(completions=NS(create=lambda **kw: lesson))))
    web_client.post(f"/api/admin/tickets/{tid}/resolve", json={"text": "Sorted it"}, auth=staff)

    prompt = lambda: agent.build_messages(db.get_session(sid))[0]["content"]  # noqa: E731
    assert "Offer a teammate sooner." not in prompt()
    web_client.post("/api/admin/lessons/1", json={"approve": True}, auth=staff)
    assert "Offer a teammate sooner." in prompt()
