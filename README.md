<!-- # Pocket Bazaar support agent

An AI support agent for a made-up online store. It answers order questions, processes refunds,
sends password resets, keeps a ticket for every issue, and hands over to a person when it should.

## Run it

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# put your API key in .env, then:
python app.py
```

- Chat: http://localhost:8000
- Dashboard: http://localhost:8000/dashboard (any username, password from `.env`)

The default model is `openai/gpt-oss-120b` on Groq. Any provider with an OpenAI-style API works,
and `.env.example` shows the OpenRouter setup.

## Try these

| Email | Order | What happens |
|---|---|---|
| asha@example.com | PB1001 | Delivered 2 days ago, refund goes through |
| asha@example.com | PB1002 | Still on its way |
| vikram@example.com | PB1003 | Rs 12,999, refund needs a person |
| vikram@example.com | PB1004 | Too old to refund |
| neha@example.com | PB1005 | Very late, goes to a person |
| neha@example.com | PB1006 | Not shipped, can be cancelled |

To see ticket follow-up, note the ticket id, click "New chat", and ask what's happening with it.
To see a handoff, ask for a person, then reply from the dashboard.
Delete `support.db` to start over.

## How it works

```
chat.html -> app.py -> agent.py (LLM loop) -> tools.py (rules + actions) -> db.py (SQLite)
                          |
                       rules.py (when to escalate, what the bot may not claim)
```

**The model talks, the code decides.** The LLM chooses which tool to call, but refund limits,
identity checks and permissions are in `tools.py`. Prompt injection can't approve a refund.

**Escalation has two layers.** The model escalates on its own judgement. `rules.py` also checks each
message for requests for a person, safety issues, legal threats and built-up frustration. If the model
misses one, the code escalates anyway, even when the LLM is down.

**It can't easily make promises.** Replies are streamed sentence by sentence. If one says a refund went
through and the database disagrees, the customer never sees it and a person is brought in.

**It learns with approval.** Escalated and badly rated chats produce a suggested lesson. Lessons
are only added to the prompt after someone approves them on the dashboard, so customers can't train the bot.

**Speed.** Fast model, streamed replies, and policies kept in the prompt so there's no search step.
The dashboard shows the median time to first reply.

**Voice** uses the browser's own speech recognition and speech output, best in Chrome or Edge. Chrome may
send the audio to Google to transcribe it.

## Tests

```bash
python -m pytest     # our code, with a fake LLM, no key needed
python evals.py 3    # the real model, 9 conversations, 3 runs each
```

## Known limits

- Email plus order number is a weak identity check. A real store would use login or a one-time code.
- The 5 wrong guesses limit is per chat, so a public version also needs rate limiting.
- Refunds and reset emails are simulated.
- The keyword rules are English only. In other languages, escalation depends on the model.
- The false promise check is a pattern match. It catches the obvious cases, not every wording. -->
