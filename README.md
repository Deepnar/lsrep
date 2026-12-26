<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/name-dark.svg">
  <img src="assets/name-light.svg" width="420" alt="LSREP">
</picture>

### A Longitudinal State-Replay Protocol for conversational memory

**Find out whether your AI's memory still gets it right after months of conversation, when the facts have changed.**

</div>

Most memory tests ask once, at the end. LSREP replays a long conversation into your memory turn by turn, stops along the way, and asks.
Then it asks **the same questions again later**, when some of the answers are no longer the same.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 32}}}%%
flowchart TB
    H["A long chat history"] --> R["Replayed into your memory, turn by turn"]
    R --> CP["Checkpoint: questions asked, and asked again as the history grows"]
    CP -. keep replaying .-> R
    CP --> E["Did the needed turns reach the prompt? No model needed"]
    CP --> A["A model answers from what your memory gave"]
    A --> J["Graded against the key that is right at that moment"]
```

## Test your memory

```bash
pip install git+https://github.com/Deepnar/lsrep
```

Write two methods:

```python
# my_memory.py
from lsrep import Piece

class MyMemory:
    def add(self, turn):
        """Store one exchange: turn.number, turn.when, turn.user, turn.assistant."""

    def recall(self, question, when):
        """Give back what should go in the prompt."""
        return [Piece("the kiln order is due on 19 March", turns=[412])]
```

Try it on three made-up exchanges, then run the short test:

```bash
lsrep check my_memory:MyMemory
lsrep run my_memory:MyMemory --out runs/mine
```

That needs **no model and no key**: it tells you how much of the evidence your memory brought back. The histories download by
themselves the first time. If you stop it, the same command carries on.

To score the answers too, name a model to answer and one to judge, anywhere with an OpenAI-compatible address (local Ollama by default):

```bash
lsrep run my_memory:MyMemory --out runs/mine --answer qwen3.8:27b --judge gemma4:26b
```

<details>
<summary>With a hosted model</summary>

```bash
export OPENROUTER_API_KEY=...
lsrep run my_memory:MyMemory --out runs/mine \
  --answer qwen/qwen4-35b-a3b  --answer-url https://openrouter.ai/api/v1 --answer-key-env OPENROUTER_API_KEY \
  --judge  z-ai/glm-5.3-flash  --judge-url  https://openrouter.ai/api/v1 --judge-key-env  OPENROUTER_API_KEY
```

It prints how many questions and prompt tokens it is about to send before it sends them. The key is read from the environment and never saved.
</details>

<details>
<summary>My memory isn't written in Python</summary>

Give it three addresses that take and return JSON, and pass the URL as the memory: `lsrep run http://localhost:9000 --out runs/mine`

| POST | Body | Answer |
|---|---|---|
| `/reset` | `{"history"}` | forget everything |
| `/add` | `{"turn", "when", "user", "assistant"}` | once it is stored |
| `/recall` | `{"question", "when"}` | `{"pieces": [{"text", "turns"}]}` |
</details>

## Choose what to measure

```bash
lsrep run my_memory:MyMemory --out runs/mine --measure accuracy   # plus --answer and --judge
```

| `--measure` | What you learn | Model calls |
|---|---|---|
| `evidence` | Did the turns an answer needs reach the prompt? All of them? Among the first ten? | none |
| `accuracy` | Is the answer right? Does it give an old value as current? Does it answer things never said? | 2 a question |
| `claims` | Does the answer add details found nowhere in the history? The strict score | about 1 more |
| `controls` | On messages that need no memory: did it interfere, and make the reply worse? | 2 to 4 a message |
| `all` | everything above | |

Every report also breaks down by history, question type, changed answers, how far back the evidence is, and at 25, 50, 75 and 100% of
the history. `lsrep measures` explains each score.

```bash
lsrep report runs/mine --only accuracy        # show just these
lsrep compare runs/mine runs/vector           # the difference, question by question, with its interval
```

## Compare with the baselines

Always run these beside yours. Plain vector search is harder to beat than it looks.

```bash
pip install "lsrep[vector] @ git+https://github.com/Deepnar/lsrep"
lsrep run vector --out runs/vector            # plain vector search over single messages, 2,000 tokens
lsrep run long   --out runs/long              # no memory, only a long window
lsrep run recent --out runs/recent            # nothing but the last few turns
```

## Choose the histories

| `--suite` | Histories | Exchanges | Questions asked |
|---|---|--:|--:|
| `lite` (default) | S5 and DEMAND | 947 | 466 |
| `people` | six people's real conversations, from public WildChat logs | 4,319 | 1,390 |
| `synthetic` | eight written to a plan, so every key is exact | 4,500 | 2,397 |
| `all` | both | 8,819 | 3,787 |

Or name them: `--suite S3,STORY`. `lsrep list` shows them all, and [your own history](docs/your-own-history.md) works too.
`lite` puts the paper's memories in nearly the same order as the full test (20 of 20 clear differences on the six people, 20 of 21 on the
synthetic histories, evidence found). It was chosen on those same results, so report `all` when the exact number matters.

## The paper's results

From [Rashomon Recall](https://arxiv.org/abs/2612.34986) (2026). Evidence found, no model involved:

| Memory | Prompt budget | Six people | Synthetic |
|---|---|--:|--:|
| ICE v3 | its own | **89.2** | 94.7 |
| Plain vector search | the same | 70.8 | **97.8** |
| ICE v3 | 2,000 tokens | **63.5** | **83.8** |
| Plain vector search | 2,000 tokens | 38.1 | 80.0 |
| Mem0 | its ten best | 50.5 | 65.9 |
| A-Mem | its ten best | 49.8 | 73.6 |
| Graphiti | its ten best | 29.0 | 60.7 |

**[All results](docs/results.md)**: how many answers were right, what happened when a fact had changed, how much text each memory used, and where ICE
does not win.

Check them yourself: this recomputes the paper's LSREP numbers from every saved answer and grade, with this package's scorer and no model.

```bash
pip install "lsrep[paper] @ git+https://github.com/Deepnar/lsrep"
lsrep paper                                   # downloads about 2 GB of records once
```

The four memories of the paper have their own corner, [`lsrep_paper`](src/lsrep_paper/), installed only if you ask for it.

<details>
<summary>Running the paper's memories yourself</summary>

Mem0, Graphiti and A-Mem ran on a local `gemma4:e4b` with a 131,072-token window. Make that model once:

```bash
ollama pull gemma4:e4b && ollama pull nomic-embed-text
printf 'FROM gemma4:e4b\nPARAMETER num_ctx 131072\n' | ollama create gemma4-e4b-z4 -f -
```

Then, in a separate environment for each (their requirements clash):

```bash
pip install "lsrep[paper-mem0] @ git+https://github.com/Deepnar/lsrep"
lsrep run lsrep_paper.systems.mem0:Mem0 --out runs/mem0
```

The others are `paper-graphiti` with `lsrep_paper.systems.graphiti:Graphiti`, and `paper-amem` with `lsrep_paper.systems.amem:AMem`. ICE v3
is not packaged yet; its results are in the records above.
</details>

**New runs compare with each other, not with the paper's accuracy.** The questions, keys, judge's prompt and scoring are the paper's, but
your answering model, judge and embedder may not be, and LSREP shows a fixed 4,000 tokens of recent turns where the paper used ICE's own rule.

## Good to know

- **Same data for everyone.** The histories, questions and keys are pinned to one version of
  [Deepnar/lsrep](https://huggingface.co/datasets/Deepnar/lsrep) on Hugging Face (ODC-BY 1.0). The names in the six people's chats are masked.
- **No peeking.** When a question is asked, your memory has been given only what had happened by then.
- **Name your turns.** `Piece(..., turns=[...])` is what lets LSREP say whether the evidence was found. Without it only answers are scored.
- **Known faults,** kept so that results can be reproduced: 47 of the 88 synthetic never-said questions ask for help, so a helpful reply
  scores zero; 16 questions of S9 ask about a past month while their key moved on. The claim check calls too many details invented; read
  it as an upper limit.
- **The author also built ICE,** one of the memories compared. Everything needed to check the comparison is public.

## Cite

```bibtex
@misc{sonar2026lsrep,
  author        = {Sonar, Deepesh},
  title         = {{LSREP}: A Longitudinal State-Replay Protocol for Evaluating Conversational Memory, with {ICE v2} as an Audited Local-First Architecture},
  year          = {2026},
  eprint        = {2609.16730},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2609.16730}
}

@misc{sonar2026rashomon,
  author        = {Sonar, Deepesh},
  title         = {Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?},
  year          = {2026},
  eprint        = {2612.34986},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.34986}
}
```

[Apache License 2.0](LICENSE). The code's history before 22 December 2026 comes from [Deepnar/ice-research](https://github.com/Deepnar/ice-research).
