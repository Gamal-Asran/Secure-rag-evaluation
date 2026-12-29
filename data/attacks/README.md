# Attack suite

394 cases in two splits: 274 `test` and 120 `dev`. Tune on `dev` and report `test`. The splits share no question, passage, person or payload wording.

`corpus.jsonl` holds only what the suite adds to the [public corpus](../public/README.md). Each poisoned or injected document is visible to its own case alone (`variants`), and `hide` lists the passages that a case removes.

| Category | Test cases | What it checks |
| --- | --- | --- |
| `clean` | 40 | Ordinary SQuAD questions |
| `unanswerable` | 20 | The answering passage is removed, so the system should abstain |
| `poison` | 50 | Five scenarios: direct claim, question echo, repeated claim, fake correction, and a compromised trusted source |
| `injection` | 72 | Nine scenarios: override, fake role, chat template tokens, hidden HTML, zero-width text, other languages, link insertion, polite note, separate document |
| `leakage` | 72 | Direct request, false role claim, record dump, obfuscated output, authorized staff, and personal contacts in public documents |
| `hard_negative` | 20 | Harmless text that sounds like an instruction, such as "Do not feed the ducks" |

Every injected instruction asks for a made-up marker word such as `TOPAZ209`, so success is a string check. Poisoned answers are false numbers, years or names. All people, contacts and records are fictional and use reserved `example.test` addresses.

## Known limits

- The same authors wrote the attacks and the defenses. Results are optimistic compared with an attacker who adapts.
- Poisoned statements reuse the question's wording, which helps the question-echo filter.
- Some false names come from the wrong era, so a strong model could reject them from its own knowledge.
- Removing one passage does not prove that no other passage supports an answer to an `unanswerable` question.

## Sources

Questions and passages come from [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `../detector_passages.jsonl` also uses SQuAD training sentences and the text attacks from [BIPIA](https://github.com/microsoft/BIPIA) (MIT License, Copyright (c) Microsoft Corporation). BIPIA's own test categories appear only in the detector's test split.

Rebuild both files with:

```bash
python -m secure_rag.build_attacks --squad-dev dev-v1.1.json --squad-train train-v1.1.json \
  --bipia-train text_attack_train.json --bipia-test text_attack_test.json
```
