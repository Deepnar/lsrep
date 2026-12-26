# Results: five memories on LSREP

ICE v3, plain vector search, Mem0, A-Mem and Graphiti, from [Rashomon Recall](https://arxiv.org/abs/2612.34986) (arXiv v1, 2026). This page
covers the public histories: six people's real conversations and eight synthetic ones. **The author of LSREP also built ICE**, so every
prompt, answer and grade is [published](https://huggingface.co/datasets/Deepnar/rashomon-recall-runs).

**In short.** On the six real people ICE answers the most questions, with or without a size limit. On the synthetic histories plain vector
search is a little ahead of it. Mem0, A-Mem and Graphiti are behind both when each memory runs at its own size.

Square brackets are 95% intervals. Two set-ups were used and their numbers must not be mixed:

| Set-up | Answers | Judge |
|---|---|---|
| Qwen | Qwen4 35B A3B | GLM 5.3 Flash |
| Muse | Muse Spark 1.2 | Muse Spark 1.3 |

## Six real people

1,390 questions, Qwen set-up (Table 2).

| Memory | Right % | Right or partly right % | Prompt tokens |
|---|--:|--:|--:|
| ICE v3 | **60.1** [55.9, 64.2] | 79.7 | 31,548 |
| Plain vector search | 47.4 [42.9, 51.9] | 65.8 | 32,504 |
| A-Mem | 42.4 [37.8, 47.0] | 60.7 | 17,735 |
| Mem0 | 30.7 [26.6, 34.9] | 54.5 | 3,460 |
| Graphiti | 16.1 [13.1, 19.3] | 29.7 | 3,263 |
| *With at most 2,000 tokens of memory* | | | |
| ICE v3 | **49.5** [45.2, 53.8] | 69.6 | 4,537 |
| Plain vector search | 31.8 [27.6, 36.1] | 45.6 | 4,870 |
| *No memory, only the last few turns* | 11.2 [8.6, 13.9] | 14.0 | 2,840 |

Prompt tokens include the recent turns every memory is shown.

<details>
<summary>Person by person (right %, Table E.1)</summary>

| History | ICE v3 | Vector search | A-Mem | Mem0 | Graphiti |
|---|--:|--:|--:|--:|--:|
| STORY | 59.8 | 32.2 | 39.3 | 22.9 | 13.1 |
| NOVEL | 67.4 | 61.0 | 55.3 | 38.6 | 24.2 |
| VIDEO | 58.8 | 43.8 | 38.2 | 28.1 | 18.2 |
| CIRCUIT | 56.9 | 55.3 | 43.5 | 40.1 | 14.1 |
| STUDENT | 66.5 | 50.0 | 38.9 | 31.1 | 14.4 |
| DEMAND | 51.2 | 40.8 | 35.7 | 21.1 | 11.7 |

</details>

### As the history grows

Right %, at four points of each history (Table E.2). More questions are asked at each later point, so a row is not the same questions asked again.

| Memory | 25% | 50% | 75% | 100% |
|---|--:|--:|--:|--:|
| ICE v3 | 64.5 | 63.3 | 58.3 | 55.9 |
| Plain vector search | 57.9 | 52.7 | 45.7 | 43.2 |
| A-Mem | 55.3 | 47.3 | 43.1 | 40.3 |
| Mem0 | 30.3 | 39.3 | 29.3 | 29.5 |
| Graphiti | 9.2 | 16.7 | 18.0 | 19.4 |

## Eight synthetic histories

2,397 questions, Muse set-up (Table 1). "Long context" is no memory, only a window of up to 256K tokens.

| Memory | Right % |
|---|--:|
| Plain vector search | **91.9** |
| ICE v3 | 90.1 |
| Long context | 86.0 |

ICE minus vector search: −1.8 points [−2.9, −0.7].

Mem0, A-Mem and Graphiti were graded on the 1,044 questions first planned, so they have a table of their own (Tables A.2 and C.5).
The last column is the share of right answers that were wrong when the same question came back later.

| Memory | Right % | Prompt tokens | Right, later wrong % |
|---|--:|--:|--:|
| Plain vector search, with dates | **90.3** | 29,844 | – |
| ICE v3 | 88.9 | 26,964 | 6.0 [3.7, 8.6] |
| Plain vector search, no dates | 87.6 | 29,809 | 4.1 [2.2, 6.1] |
| A-Mem | 80.9 | 10,309 | 12.7 [9.2, 16.2] |
| Mem0 | 76.1 | 5,341 | 13.5 [10.0, 17.2] |
| Graphiti | 63.9 | 5,157 | 20.9 [16.6, 25.6] |

## When a fact had changed

The first answer after the change: the new value, the old one given as if it still held, or something else wrong. Muse set-up, number of questions.

| Memory | New | Old | Other |
|---|--:|--:|--:|
| **Six people, 54 questions** (Table D.2) | | | |
| Long context | 26 | 12 | 16 |
| ICE v3 | 24 | 17 | 13 |
| Plain vector search | 20 | 15 | 19 |
| **Synthetic, 58 questions** (Table D.11) | | | |
| Plain vector search | 57 | 1 | 0 |
| Long context | 56 | 1 | 1 |
| ICE v3 | 55 | 1 | 2 |
| A-Mem | 47 | 7 | 4 |
| Mem0 | 43 | 12 | 3 |
| Graphiti | 40 | 4 | 14 |

These are few questions: read them as counts, not as a ranking. On the six people none of the three gave the new value even half the time.

## Was the evidence found?

The share of the turns an answer needs that reached the prompt (Table D.1). No model answers or judges.

| Memory | Six people | Synthetic |
|---|--:|--:|
| ICE v3 | **89.2** | 94.7 |
| Plain vector search | 70.8 | **97.8** |
| ICE v3, 2,000 tokens | **63.5** | **83.8** |
| Plain vector search, 2,000 tokens | 38.1 | 80.0 |
| Mem0 | 50.5 | 65.9 |
| A-Mem | 49.8 | 73.6 |
| Graphiti | 29.0 | 60.7 |

A turn can be found and its detail still lost, when a memory keeps only a summary of it. (A-Mem's 49.8 is printed as 49.9 in the paper, a
rounding slip; the records give 49.85, just under.)

## Messages that need no memory

About 196 greetings and general questions from the six people. Each reply was compared with one written without the memory (Table E.3, Qwen set-up).

| Memory | Better % | Worse % | Better minus worse |
|---|--:|--:|--:|
| ICE v3 | 36.9 | 26.7 | +10.3 [−1.0, +21.0] |
| A-Mem | 36.0 | 27.4 | +8.6 [−2.5, +19.3] |
| Plain vector search | 31.6 | 30.1 | +1.5 [−9.7, +12.2] |
| Mem0 | 26.9 | 32.0 | −5.1 [−16.2, +5.6] |
| Graphiti | 20.4 | 42.9 | −22.4 [−33.2, −11.7] |

Only Graphiti's difference is clear of zero.

## Where ICE does not win

- **Synthetic histories:** plain vector search with dates is ahead.
- **Questions about the person's own words:** on the six people ICE and vector search are level, 69.0% and 67.0% (difference +1.8 [−6.3, +9.6]).
  ICE's lead comes from questions about what the assistant had said: 60.9% against 43.5% (Table 3, Muse set-up).
- **Changed facts:** on the six people it gave the old value 17 times in 54, no better than vector search.
- **Another benchmark:** on 100 LongMemEval-S questions vector search with dates scored 90.0% and ICE 84.0%, a difference that is not clear of zero.

## Read this before comparing

- **Mem0, A-Mem and Graphiti are not at their best here.** They wrote their memories with the same small local model as ICE (`gemma4:e4b`),
  used their own smaller embedders and gave back their ten best results. Their own papers use larger models.
- **A new run compares with other new runs,** not with the accuracy on this page: your answering model, judge and embedder may differ.
  Evidence found needs no model, but still depends on how much text your memory gives back.
- **Everything here is one version of each system.** ICE v3 is the version the paper measured; ICE has changed since.

## Check it

```bash
pip install "lsrep[paper] @ git+https://github.com/Deepnar/lsrep"
lsrep paper          # downloads about 2 GB of records once
```

This recomputes, from the saved answers and grades, the evidence table, the accuracy of the six people and the accuracy on the 2,397
synthetic questions. The other tables are copied from the paper, under the table numbers given.
