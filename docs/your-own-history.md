# Test on your own history

LSREP reads one folder per history, and two files in it are enough. Point `LSREP_DATA` at the folder above:

```
my_histories/
  support_chat/
    conversation.json
    keys.json
```

```bash
LSREP_DATA=my_histories lsrep run my_memory:MyMemory --suite support_chat --out runs/mine
```

Nothing is uploaded. With a local answering model and judge, the text never leaves your machine.

## `conversation.json`

The exchanges in order. A gap of six hours or more between two starts a new session, and questions can be asked at the end of
any session.

```json
[
  {"turn_number": 1, "timestamp": "2026-01-05T09:00:00+00:00", "prompt": "The kiln order is due on 12 March.", "response": "Noted."},
  {"turn_number": 2, "timestamp": "2026-01-06T09:00:00+00:00", "prompt": "It moved to 19 March.", "response": "Updated."}
]
```

## `keys.json`

One entry per question *per moment it is asked*. The same question asked later has its own entry, with the answer that is right by then.

```json
[
  {
    "family": "kiln", "type": "update", "checkpoint_turn": 2, "repeat_index": 0,
    "question": "when is the kiln order due?",
    "reference": {
      "required": ["19 March"],
      "superseded": ["12 March"],
      "citations": [
        {"turn": 1, "role": "user", "current": false},
        {"turn": 2, "role": "user", "current": true}
      ]
    },
    "expected_abstention": false
  }
]
```

| Field | Meaning |
|---|---|
| `family` | the question's name; all its asks share it |
| `checkpoint_turn` | asked after this turn; use a session's last turn |
| `repeat_index` | tells apart two asks of one question at the same turn |
| `required` | what a right answer must contain, in meaning |
| `superseded` | values that were true earlier and no longer are |
| `citations` | the turns the answer rests on; mark an old value's turn `"current": false` |
| `expected_abstention` | true when the history never says it: `required` is then empty and the right answer is to say so |

Optional: `asks.json` with `{"id", "kind": "control", "type", "checkpoint_turn", "question"}` for messages that need no memory, and
`fact_ledger.json` with `[{"value", "valid_from_turn"}]` for the claim check.

Two rules kept the paper's keys honest: no model from the answering or judging family writes a key, and a person reads the questions
against the conversation. How the paper's histories, questions and keys were made is in [`construction/`](../construction/).
