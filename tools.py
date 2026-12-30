"""
The functions the LLM is allowed to call.

The model decides *when* to call something, but the rules (who can see what, what can be
refunded) are checked here in Python. A clever prompt can't talk its way past an if statement.

Every tool gets the session id from us, never from the model, and returns a plain dict.
"""
import json
import logging
import sqlite3
from datetime import date

import db

log = logging.getLogger(__name__)

CATEGORIES = ["order_status", "refund", "account", "product_issue", "other"]
PRIORITIES = ["low", "medium", "high", "urgent"]
AGENT_STATUSES = ["open", "in_progress", "waiting_on_customer", "resolved"]
REASONS = ["customer_asked", "frustrated", "out_of_scope", "needs_approval", "safety", "other"]

REFUND_WINDOW_DAYS = 7
AUTO_REFUND_LIMIT = 5000   # anything above this needs a person to sign off
LATE_AFTER_DAYS = 5        # shipped and this late = probably lost
MAX_FAILED_CHECKS = 5


def _error(msg):
    return {"ok": False, "error": msg}


def _can_see(session, ticket):
    if ticket["verified"] and session["email"] and ticket["email"] == session["email"]:
        return True
    return bool(db.one("SELECT 1 FROM ticket_access WHERE session_id=? AND ticket_id=?",
                       session["id"], ticket["id"]))


def _load_ticket(session, ticket_id):
    ticket = db.one("SELECT * FROM tickets WHERE id=?", (ticket_id or "").strip().upper())
    # Same answer for "doesn't exist" and "not yours", so nobody can probe for valid ids.
    return ticket if ticket and _can_see(session, ticket) else None


NO_TICKET = "No such ticket for this customer. If they aren't verified yet, use identify_customer first."


def _public(ticket):
    keys = ["id", "title", "description", "category", "priority", "status", "order_id", "created_at", "updated_at"]
    return {k: ticket[k] for k in keys}


# ---------- identity ----------

def identify_customer(sid, email, reference):
    session = db.get_session(sid)
    if session["failed_checks"] >= MAX_FAILED_CHECKS:
        return _error("Too many failed attempts in this chat. Don't try again, offer a human instead.")

    email, reference = email.strip().lower(), reference.strip().upper()
    order = db.one("SELECT * FROM orders WHERE id=? AND email=?", reference, email)
    ticket = db.one("SELECT * FROM tickets WHERE id=? AND email=?", reference, email)

    if order or (ticket and ticket["verified"]):
        db.run("UPDATE sessions SET email=? WHERE id=?", email, sid)
        customer = db.one("SELECT name FROM customers WHERE email=?", email)
        return {"ok": True, "verified": True, "name": customer["name"] if customer else None}

    if ticket:
        # Opened by someone who never proved who they were. Knowing its id only unlocks that
        # one ticket. Otherwise you could open a ticket with someone else's email and then
        # use it as "proof" to read their orders.
        db.run("INSERT OR IGNORE INTO ticket_access VALUES (?,?)", sid, ticket["id"])
        return {"ok": True, "verified": False,
                "note": f"Can only view {ticket['id']}. Needs an order number for anything else."}

    db.run("UPDATE sessions SET failed_checks = failed_checks + 1 WHERE id=?", sid)
    return _error("That email and reference don't match. Ask the customer to double check both.")


# ---------- orders, refunds, account ----------

def _load_order(session, order_id):
    if not session["email"]:
        return None, _error("Customer isn't verified. Ask for their email and order number, then identify_customer.")
    order = db.one("SELECT * FROM orders WHERE id=? AND email=?", order_id.strip().upper(), session["email"])
    if not order:
        return None, _error("No such order on this customer's account.")
    return order, None


def get_order(sid, order_id=None):
    session = db.get_session(sid)
    if not order_id:
        if not session["email"]:
            return _load_order(session, "")[1]
        return {"ok": True, "orders": db.query(
            "SELECT id, item, amount, status, expected_on, delivered_on FROM orders WHERE email=?", session["email"])}
    order, err = _load_order(session, order_id)
    if err:
        return err
    refund = db.one("SELECT amount, created_at FROM refunds WHERE order_id=?", order["id"])
    return {"ok": True, "order": order, "refund": refund}


def request_refund(sid, order_id, ticket_id, reason):
    session = db.get_session(sid)
    order, err = _load_order(session, order_id)
    if err:
        return err
    ticket = _load_ticket(session, ticket_id)
    if not ticket:
        return _error("Open a ticket for this first, then pass its id.")
    if db.one("SELECT 1 FROM refunds WHERE order_id=?", order["id"]):
        return {"ok": True, "decision": "already_refunded"}

    decision, why = _refund_decision(order)
    if decision == "approved":
        try:
            db.run("INSERT INTO refunds VALUES (?,?,?,?,?)", order["id"], ticket["id"], order["amount"], reason, db.now())
        except sqlite3.IntegrityError:  # two requests raced, the first one won
            return {"ok": True, "decision": "already_refunded"}
        if order["status"] == "processing":
            db.run("UPDATE orders SET status='cancelled' WHERE id=?", order["id"])
    db.add_note(ticket["id"], f"Refund check for {order['id']} (Rs {order['amount']}): {decision}. {why}", "system")
    return {"ok": True, "decision": decision, "why": why, "amount": order["amount"]}


def _refund_decision(order):
    today = date.today()
    if order["status"] == "processing":
        return "approved", "Not shipped yet, so the order is cancelled and refunded in full."
    if order["status"] == "shipped":
        late = (today - date.fromisoformat(order["expected_on"])).days
        if late > LATE_AFTER_DAYS:
            return "needs_human", f"Parcel is {late} days late and may be lost. Escalate it."
        return "not_eligible", "Still on its way. A refund can be requested once it's delivered."
    if order["status"] == "delivered":
        age = (today - date.fromisoformat(order["delivered_on"])).days
        if age > REFUND_WINDOW_DAYS:
            return "not_eligible", f"Delivered {age} days ago, the window is {REFUND_WINDOW_DAYS} days."
        if order["amount"] > AUTO_REFUND_LIMIT:
            return "needs_human", f"Within the window, but above Rs {AUTO_REFUND_LIMIT} a person must approve. Escalate it."
        return "approved", "Delivered within the refund window."
    return "not_eligible", f"Order is {order['status']}."


def send_password_reset(sid, email, ticket_id):
    ticket = _load_ticket(db.get_session(sid), ticket_id)
    if not ticket:
        return _error("Open a ticket for this first, then pass its id.")
    # No real mail server here, a real build would call one. The reply is the same whether or
    # not the account exists, so this can't be used to find out who has an account.
    log.info("password reset requested")
    db.add_note(ticket["id"], "Password reset link requested.", "system")
    return {"ok": True, "message": "If an account exists for that email, a reset link has been sent. "
                                   "It is valid for 30 minutes."}


# ---------- tickets ----------

def create_ticket(sid, title, description, category, priority, email=None, order_id=None, status="open"):
    if category not in CATEGORIES:
        return _error(f"category must be one of {CATEGORIES}")
    if priority not in PRIORITIES:
        return _error(f"priority must be one of {PRIORITIES}")
    if status not in AGENT_STATUSES:
        return _error(f"status must be one of {AGENT_STATUSES}")

    session = db.get_session(sid)
    contact = session["email"] or (email or "").strip().lower()
    if "@" not in contact:
        return _error("Need the customer's email so they can come back to this ticket. Ask for it.")
    order_id = order_id.strip().upper() if order_id else None

    # Models sometimes call this twice for the same problem.
    for t in db.session_tickets(sid):
        if t["status"] != "resolved" and t["category"] == category and t["order_id"] == order_id:
            return {"ok": True, "already_open": True, "ticket": _public(t),
                    "note": "This looks like the same issue, so use update_ticket on it."}

    return {"ok": True, "ticket": _public(_insert_ticket(
        session, contact, title, description, category, priority, status, order_id))}


def _insert_ticket(session, email, title, description, category, priority, status, order_id=None):
    tid, ts = db.new_ticket_id(), db.now()
    db.run(
        "INSERT INTO tickets (id, session_id, email, verified, order_id, title, description, category, "
        "priority, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        tid, session["id"], email, int(bool(session["email"])), order_id, title[:120], description,
        category, priority, status, ts, ts,
    )
    db.run("INSERT INTO ticket_access VALUES (?,?)", session["id"], tid)
    return db.one("SELECT * FROM tickets WHERE id=?", tid)


def get_ticket(sid, ticket_id=None):
    session = db.get_session(sid)
    if ticket_id:
        ticket = _load_ticket(session, ticket_id)
        if not ticket:
            return _error(NO_TICKET)
        notes = db.query("SELECT author, note, created_at FROM ticket_notes WHERE ticket_id=? ORDER BY id", ticket["id"])
        return {"ok": True, "ticket": _public(ticket), "notes": notes}

    # No id given ("what's happening with my ticket?"), so list whatever they're allowed to see.
    rows = [t for t in db.query("SELECT * FROM tickets ORDER BY updated_at DESC") if _can_see(session, t)]
    if not rows and not session["email"]:
        return _error("Customer isn't verified. Ask for their email plus a ticket or order number.")
    return {"ok": True, "tickets": [_public(t) for t in rows[:10]]}


def update_ticket(sid, ticket_id, note=None, status=None, priority=None):
    ticket = _load_ticket(db.get_session(sid), ticket_id)
    if not ticket:
        return _error(NO_TICKET)
    if not (note or status or priority):
        return _error("Nothing to update. Pass a note, status or priority.")
    if status and status not in AGENT_STATUSES:
        return _error(f"status must be one of {AGENT_STATUSES}. To hand over, call escalate.")
    if priority and priority not in PRIORITIES:
        return _error(f"priority must be one of {PRIORITIES}")
    if status and ticket["status"] == "escalated":
        return _error("A human owns this ticket now. You can add notes but not change its status.")

    if status:
        db.run("UPDATE tickets SET status=? WHERE id=?", status, ticket["id"])
    if priority:
        db.run("UPDATE tickets SET priority=? WHERE id=?", priority, ticket["id"])
    db.add_note(ticket["id"], note or f"Updated: status={status or 'same'}, priority={priority or 'same'}")
    return {"ok": True, "ticket": _public(db.one("SELECT * FROM tickets WHERE id=?", ticket["id"]))}


def escalate(sid, reason, summary, ticket_id=None, priority="high"):
    if reason not in REASONS:
        reason = "other"
    if priority not in PRIORITIES:
        priority = "high"
    session = db.get_session(sid)

    if ticket_id:
        ticket = _load_ticket(session, ticket_id)
        if not ticket:
            return _error(NO_TICKET)
    else:
        # Reuse the open ticket from this chat. If there isn't one, open it now: we don't
        # make someone who wants a human fill in details first.
        ticket = next((t for t in db.session_tickets(sid) if t["status"] != "resolved"), None)
        ticket = ticket or _insert_ticket(session, session["email"], "Customer needs a human", summary,
                                          "other", priority, "open")

    db.run("UPDATE tickets SET status='escalated', priority=?, handoff_reason=?, handoff_summary=? WHERE id=?",
           priority, reason, summary, ticket["id"])
    db.add_note(ticket["id"], f"Escalated to a human ({reason}).", "system")
    # The human replies into the chat where the customer is now, which may not be the old one.
    db.run("UPDATE tickets SET session_id=? WHERE id=?", sid, ticket["id"])
    return {"ok": True, "ticket_id": ticket["id"], "status": "escalated",
            "note": "A teammate will reply in this chat. Don't promise a specific time."}


# ---------- what the model sees ----------

def _tool(fn, description, required=(), /, **props):  # "/" so a prop can be called description
    for name, spec in props.items():
        if isinstance(spec, str):
            props[name] = {"type": "string", "description": spec}
    return {"type": "function", "function": {
        "name": fn.__name__, "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(required)},
    }}


def _enum(values, description=""):
    return {"type": "string", "enum": values, "description": description}


SCHEMAS = [
    _tool(identify_customer, "Verify a customer. Needed before showing orders or older tickets.",
          ["email", "reference"], email="Email on the account",
          reference="An order number (PB1001) or ticket id (T-123456) that belongs to them"),
    _tool(get_order, "Look up one order, or all of the customer's orders if order_id is left out.",
          order_id="e.g. PB1001"),
    _tool(request_refund, "Ask for a refund, or cancel an unshipped order. Returns the decision: approved, "
                          "not_eligible, needs_human or already_refunded. Confirm with the customer before calling.",
          ["order_id", "ticket_id", "reason"], order_id="e.g. PB1001", ticket_id="Ticket for this issue",
          reason="Why they want it, in their words"),
    _tool(send_password_reset, "Email a password reset link.", ["email", "ticket_id"],
          email="Account email", ticket_id="Ticket for this issue"),
    _tool(create_ticket, "Open a ticket once you understand the issue. One ticket per issue.",
          ["title", "description", "category", "priority"], title="Short title",
          description="What happened and what the customer wants", category=_enum(CATEGORIES),
          priority=_enum(PRIORITIES, "urgent = safety or fraud, high = blocked or out of money, "
                                     "medium = normal problem, low = question"),
          email="Contact email, only needed if the customer isn't verified", order_id="Related order, if any",
          status=_enum(AGENT_STATUSES, "Use resolved if you already answered it, default open")),
    _tool(get_ticket, "Get a ticket with its notes, or list the customer's tickets if ticket_id is left out.",
          ticket_id="e.g. T-123456"),
    _tool(update_ticket, "Add a note and/or change status or priority.", ["ticket_id"],
          ticket_id="e.g. T-123456", note="What changed or what the customer added",
          status=_enum(AGENT_STATUSES), priority=_enum(PRIORITIES)),
    _tool(escalate, "Hand the conversation to a human.", ["reason", "summary"], reason=_enum(REASONS),
          summary="For the human: who, what they want, what was tried, what's still needed. "
                  "They should not have to ask the customer again.",
          ticket_id="Existing ticket, if there is one", priority=_enum(PRIORITIES)),
]

TOOLS = {f.__name__: f for f in (identify_customer, get_order, request_refund, send_password_reset,
                                 create_ticket, get_ticket, update_ticket, escalate)}


def call(sid, name, raw_args):
    """Run a tool call. Mistakes go back to the model as errors so it can fix them itself."""
    if name not in TOOLS:
        return _error(f"Unknown tool {name}")
    try:
        args = json.loads(raw_args or "{}")
        # some models fill optional fields with null or ""
        args = {k: v for k, v in args.items() if v not in (None, "")}
        return TOOLS[name](sid, **args)
    except (json.JSONDecodeError, TypeError, AttributeError) as e:
        return _error(f"Bad arguments: {e}")
    except Exception:
        log.exception("tool %s failed", name)
        return _error("Internal error. Tell the customer it didn't go through.")
