"""
Hard rules that sit around the LLM.

The model handles the judgement calls. These are the cases where we don't want to depend on
its mood: someone asks for a person, someone is in danger, someone is clearly fed up. If the
model misses one of these, agent.py escalates anyway.
"""
import re

ASKS_FOR_HUMAN = re.compile(
    r"\b(talk|speak|chat|connect|transfer|escalate|put|get|give|want|need)\b.{0,25}"
    r"\b(human|real person|person|live agent|agent|representative|manager|supervisor|someone real)\b", re.I)
DOES_NOT_WANT_HUMAN = re.compile(r"\b(don'?t|do not|no need|not necessary|rather not)\b.{0,30}\b(human|person|agent|manager)\b", re.I)

SAFETY = re.compile(
    r"\b(caught fire|on fire|smok(e|ing)|burn(t|ed|ing)|explod(ed|ing)|electric shock|shocked me|"
    r"injur(ed|y)|hospital)\b", re.I)
LEGAL = re.compile(r"\b(lawyer|legal action|sue you|consumer court|police)\b", re.I)

ANGRY = re.compile(
    r"\b(ridiculous|useless|pathetic|worst|terrible|unacceptable|scam|fraud|fed up|sick of|joke|wtf|"
    r"bullshit|idiots?|stupid)\b", re.I)
REPEATING = re.compile(r"\b(already told|told you|again and again|(second|third|fourth|fifth|\d+(rd|th)) time|"
                       r"how many times|still not|still waiting)\b", re.I)

FRUSTRATION_LIMIT = 3


def frustration_points(text):
    """One annoyed word is normal. It takes a mix of signals, or a few messages, to hit the limit."""
    points = min(len(ANGRY.findall(text)), 2)
    points += 1 if REPEATING.search(text) else 0
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 15 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        points += 1
    if "!!" in text or "??" in text:
        points += 1
    return points


def must_escalate(text, frustration):
    """Returns (reason, priority), or None if the model can carry on by itself."""
    text = text.replace("\u2019", "'")
    if SAFETY.search(text):
        return "safety", "urgent"
    if LEGAL.search(text):
        return "out_of_scope", "high"
    if ASKS_FOR_HUMAN.search(text) and not DOES_NOT_WANT_HUMAN.search(text):
        return "customer_asked", "high"
    if frustration >= FRUSTRATION_LIMIT:
        return "frustrated", "high"
    return None


# ---------- checking what the bot says ----------

MONEY_CLAIM = re.compile(
    r"\b(refund|cancellation|replacement|exchange|credit|discount|coupon|voucher|compensation)\b[^.?!]{0,50}"
    r"\b(approved|processed|initiated|issued|applied|completed|confirmed|on its way)\b"
    r"|\bI(?:'ve| have)\s+(?:\w+\s+)?(refunded|cancelled|canceled|credited|issued|applied)\b", re.I)
NOT_A_CLAIM = re.compile(r"\b(if|once|when|whether|after|until|before|unless|not|no|cannot|needs?|must|would|could|\w+n't)\b", re.I)
CAN_NEVER_PROMISE = re.compile(r"\b(replacement|exchange|discount|coupon|voucher|compensation)\b", re.I)


def is_false_promise(sentence, has_refund):
    """
    True if the sentence says money moved when our database says it didn't. It's a simple
    pattern check that catches the costly lie, not every possible one.
    """
    sentence = sentence.replace("\u2019", "'")
    if not MONEY_CLAIM.search(sentence) or NOT_A_CLAIM.search(sentence):
        return False
    return bool(CAN_NEVER_PROMISE.search(sentence)) or not has_refund
