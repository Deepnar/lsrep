# How the histories, questions and keys were made

The code that made LSREP's data, kept as the record with its history. It ran inside the research repository,
[Deepnar/ice-research](https://github.com/Deepnar/ice-research), and imports from it, so it is here to be read, not to be run.

- `synthetic/`: the written plans of S1 to S9, the generator, and the keys computed from the plans
- `six_people/`: the build of the six public histories from WildChat, with its rules and hashes
- `questions/`: for real conversations, the fact ledger two model families agree on, and the questions built from it
- `paper/`: the four points, the union of all asks, the human check, and the runner for Mem0, A-Mem and Graphiti
