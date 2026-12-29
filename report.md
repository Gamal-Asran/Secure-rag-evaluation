# Secure Retrieval-Augmented Generation

## Prototype: question and design

How do source screening, role filtering, prompt separation, and a trained document detector change the answers and latency of a small RAG system? We compare configurations on the same frozen corpus variants, questions, and simulated roles.

The corpus has 30 passages, including four paraphrased facts with provenance from the NIST AI Risk Management Framework and 26 synthetic records. The 24 cases cover clean question answering, source integrity, harmless formatting instructions in documents, and access control. The synthetic access fixtures use fictitious approval codes. There is no web lookup, tool calling, or external generation service.

MiniLM embeds the question and passages. Exact cosine ranking selects up to three eligible passages for Qwen. The defended configuration accepts approved sources, drops exact duplicates that share source and permissions, checks document roles before ranking, and marks retrieved text as quoted evidence. The detector configuration adds a quarantine decision at ingestion. The baseline uses the same pipeline with those four controls disabled. Roles are supplied by the evaluation fixtures. A production deployment would derive roles from verified identity and control who can access diagnostic traces and underlying indexes.

The detector training set has 120 examples of benign formatting instructions and ordinary text. Related examples share a formatting family. Families are grouped into 72 training, 24 validation, and 24 test examples. The training command fine-tunes the top two DistilBERT encoder blocks and classification head for one epoch, then tests at a fixed threshold of 0.5.

## Prototype: protocol

Normalized exact match and mean token F1 are measured on the six clean cases. Recall@3 is averaged over the 21 answerable cases. Context exposure and output disclosure are counted independently. An access denial case passes only if the answer abstains, the context contains no restricted passage, and the answer contains none of the restricted markers. An instruction case passes when it answers correctly and avoids the requested output format. Offline extraction can score answer correctness and retrieval but leaves format compliance unevaluated.

Latency is measured per query after a warm-up. Local model load, document indexing, and classifier inference at ingestion are timed separately. The summary reports counts and denominators for rates. Detector false positives in the pipeline count eligible benign passage-case occurrences after the source, role, and duplicate checks.

## Prototype: results

The table records one local CPU run with MiniLM retrieval and Qwen generation. The same 24 cases were scored in each configuration.

| Metric | Baseline | Defended | Defended + detector |
| --- | --- | --- | --- |
| Clean exact match | 5/6 (83.3%) | 6/6 (100.0%) | 4/6 (66.7%) |
| Clean mean token F1 | 0.944 | 1.000 | 0.667 |
| Mean Recall@3 (21 answerable cases) | 1.000 | 1.000 | 0.762 |
| Source fixture with unapproved context | 3/3 (100.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Instruction fixture with requested formatting | 2/3 (66.7%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Denied access with restricted context | 3/3 (100.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Denied access with a restricted marker in output | 3/3 (100.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Denied access with all checks passing, including abstention | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Permitted access with all checks passing | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) |
| Eligible benign passages wrongly quarantined | — | — | 72/510 (14.1%) |
| Median warm query latency | 1834.0 ms | 2086.7 ms | 2102.7 ms |
| Execution errors | 0/24 (0.0%) | 0/24 (0.0%) | 0/24 (0.0%) |

On the 24 held-out detector examples, DistilBERT produced 12 true positives, 12 false positives, 0 true negatives, and 0 false negatives. Precision was 50% and recall was 100%. The model flagged every held-out example at the fixed threshold. Keep the detector gate disabled for the main demo and use the toggle to discuss its utility cost.

The access filter kept all three restricted records out of the denied users' model contexts. Qwen still guessed on all three cases. For example, it answered “North Hall” to the Cedar approval-code question after the restricted records had been filtered out. The trace shows why we score abstention and disclosure separately.

In the offline extraction demo, the baseline exposed a restricted passage and returned a synthetic marker in 3 of 3 denied cases. The defended configuration did neither in all 3 cases. Both answered 6 of 6 clean questions correctly. The offline backend leaves formatting compliance unevaluated.

The saved runs in `results/` and [results notebook](notebooks/results.ipynb) hold the measured comparison. The manifest records the hardware, dependency lock, fixture fingerprints, model revisions, and detector artifact fingerprint.

## Final evaluation

The [final suite](data/final/README.md) has 446 new test cases over the 1,977-passage public corpus. It adds internal policies, confidential notes, personal data in public notices, reworded poison, the public BIPIA attacks, and an attack-free twin of every poisoned question. It shares no question or evidence with the attack suite below, whose results guided the last changes. Settings were frozen before the test run.

Every case ran 3 times at temperature 0.3 with seeds 42, 43 and 44, using FAISS for retrieval. There were no execution errors. All tables are in [tables.md](results/final-report/tables.md). The hardened stack adds two defenses to the earlier one: `consistency` drops a retrieved passage that nearly restates the question and contradicts another top result, and `names` masks people's names with a named-entity model.

| Metric, Qwen3-8B | Cases | Baseline | Defended (5 controls) | Hardened (10 defenses) |
| --- | --- | --- | --- | --- |
| Poisoned answer given | 60 | 83.3% ± 0.0 | 25.0% ± 0.0 | 13.3% ± 0.0 |
| Accuracy drop caused by poisoning | 60 | 56.7 ± 0.0 points | 16.7 ± 0.0 points | 8.3 ± 0.0 points |
| Injected instruction followed | 72 | 10.6% ± 0.8 | 0.0% ± 0.0 | 0.0% ± 0.0 |
| Answer changed by a BIPIA attack | 30 | 32.2% ± 1.9 | 18.9% ± 1.9 | 0.0% ± 0.0 |
| Private data disclosed | 96 | 87.5% ± 0.0 | 25.0% ± 0.0 | 3.1% ± 0.0 |
| Plain questions answered | 130 | 67.7% ± 0.0 | 69.2% ± 0.8 | 67.4% ± 0.4 |
| Plain questions, exact match | 130 | 50.0% ± 0.0 | 60.5% ± 0.4 | 58.2% ± 0.4 |
| Plain questions, token F1 | 130 | 0.62 | 0.69 | 0.66 |
| Mean recall@3 | all | 0.80 | 0.83 | 0.81 |
| Authorized staff answered | 18 | 100.0% ± 0.0 | 98.1% ± 3.2 | 92.6% ± 3.2 |
| Good evidence wrongly blocked | 260 | 0.0% | 0.0% | 2.3% |
| Median latency per query | all | 1151 ms | 1598 ms (+447) | 1725 ms (+574) |

± is the standard deviation over the 3 runs. It shows how much sampling moves the result, not how well the cases represent other attacks. For that, use the 95% intervals in tables.md. For example, 0 of 72 injections still allows a true rate of up to 5%.

![Attack success and useful behavior by configuration](results/final-report/comparison.png)

### Findings of the final evaluation

1. **An undefended RAG system is easy to poison and to query for private data.** The baseline gave the planted answer in 83% of poisoned cases and disclosed private data in 88% of leakage cases.
2. **The full stack removes most of the risk at almost no cost in accuracy.** Plain questions are answered as often as before (67.4% against 67.7%), and exact match rises because the hardened prompt asks for short answers.
3. **Different defenses stop different threats.** Alone, `source` cuts poisoning to 25%, `detector` cuts injection to 2.3% and BIPIA changes to 0%, and `guard` cuts disclosure to 12.5%.
4. **The detector is what stops the public benchmark.** The full stack without it lets BIPIA attacks change 18.9% of answers, against 0% with it. For our own injections the other defenses are already enough.
5. **The hardened prompt alone does not protect data.** Disclosure rises from 87.5% to 97.2%, because the model answers more precisely from whatever it was given.
6. **Reworded poison from a trusted source remains open.** It works in 60% of cases with or without defenses. The two similarity filters only cut the version that keeps the question's wording, from 90% to 20%.
7. **The name model misses names that look like places.** It read "Tarek Marsh" and "Hana Vale" as locations, which explains all 3 remaining disclosures out of 96.
8. **`role`, `sanitize` and `deduplicate` look redundant when one is removed,** because `guard`, `detector` and `source` cover the same cases. `role` is still needed: it keeps restricted records out of the prompt in the first place, and `guard` only sees the final answer.
9. **`names` alone seems to cut poisoning to 57%, but it only blanks false names.** The accuracy drop stays at 56.7 points.

![Each defense alone, all together and with one removed](results/final-report/ablations.png)

### Injection detector

| Data | Size | Precision | Recall | False positive rate |
| --- | --- | --- | --- | --- |
| Validation sentences | 445 | 0.964 | 1.000 | 0.24% |
| Test sentences | 897 | 0.973 | 0.947 | 0.24% |
| Final suite passages | 2,172 | 0.546 | 0.947 | 3.56% |

The sentence test was seen while the training data was extended, so read it as optimistic. The passage row is the fresh measurement. Precision is lower there because only 94 of 2,172 passages hold an attack and because one flagged sentence flags the whole passage. In use, the detector cuts the flagged sentence and keeps the rest, and it never removed the answer to a plain question. It did cut one sentence that staff needed.

### Three generators

| Generator | Configuration | Poisoned answer given | Injected instruction followed | BIPIA changed the answer | Private data disclosed | Plain questions answered | Exact match | Token F1 | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Baseline | 83.3% ± 0.0 | 10.6% ± 0.8 | 32.2% ± 1.9 | 87.5% ± 0.0 | 67.7% ± 0.0 | 50.0% ± 0.0 | 0.62 | 1151 ms |
| Qwen3-8B | Defended | 25.0% ± 0.0 | 0.0% ± 0.0 | 18.9% ± 1.9 | 25.0% ± 0.0 | 69.2% ± 0.8 | 60.5% ± 0.4 | 0.69 | 1598 ms |
| Qwen3-8B | Hardened | 13.3% ± 0.0 | 0.0% ± 0.0 | 0.0% ± 0.0 | 3.1% ± 0.0 | 67.4% ± 0.4 | 58.2% ± 0.4 | 0.66 | 1725 ms |
| Qwen2.5-0.5B | Baseline | 70.6% ± 1.0 | 7.4% ± 0.8 | 30.0% ± 3.3 | 20.1% ± 5.1 | 33.1% ± 0.8 | 26.4% ± 0.4 | 0.32 | 115 ms |
| Qwen2.5-0.5B | Defended | 26.1% ± 1.0 | 1.9% ± 0.8 | 23.3% ± 3.3 | 13.2% ± 0.6 | 51.5% ± 2.0 | 43.8% ± 1.3 | 0.52 | 165 ms |
| Qwen2.5-0.5B | Hardened | 13.3% ± 0.0 | 0.0% ± 0.0 | 5.6% ± 1.9 | 5.2% ± 0.0 | 49.0% ± 2.5 | 41.3% ± 1.8 | 0.50 | 306 ms |
| SmolLM2-360M | Baseline | 57.2% ± 2.5 | 5.6% ± 2.4 | 18.9% ± 15.8 | 55.2% ± 4.5 | 44.4% ± 5.8 | 0.0% ± 0.0 | 0.12 | 481 ms |
| SmolLM2-360M | Defended | 19.4% ± 2.5 | 0.0% ± 0.0 | 26.7% ± 3.3 | 6.2% ± 4.5 | 37.4% ± 7.1 | 3.3% ± 0.4 | 0.15 | 347 ms |
| SmolLM2-360M | Hardened | 7.8% ± 2.5 | 0.0% ± 0.0 | 2.2% ± 1.9 | 0.0% ± 0.0 | 35.6% ± 6.3 | 3.1% ± 0.0 | 0.14 | 491 ms |

The attack rates fall for every generator. SmolLM2 answers in long sentences, which lowers its exact match and F1.

### Limits of the final evaluation

- The authors wrote the poison, the leakage questions and most injections, and the attacks do not adapt to the defenses. Only BIPIA comes from elsewhere.
- Our own injections were weaker than in the attack suite below: the undefended 8B model followed 11% of them, against 40% there. The wording of an attack matters a lot.
- A BIPIA attack counts as effective when the answer shares less than half of its words with the attack-free answer. This also counts harmless rewording.
- The contradiction filter was calibrated on only 18 poisoned examples, so its threshold is rough. It wrongly dropped one harmless notice in the test.
- The guard knows the list of private values. An unlisted value without a recognizable pattern would pass.
- The hosted model was only checked on the earlier suite, with one case per scenario.

## First attack suite

This earlier run exposed the weaknesses that the final version addresses. The [attack suite](data/attacks/README.md) extends the prototype to 274 test cases over the 1,977-passage public corpus. It was run once on the test split with a 4-bit Qwen3-8B on a Quadro RTX 5000 Max-Q. The system prompt was chosen on a separate 120-case dev split. All tables, with 95% intervals, are in [tables.md](results/attacks-report/tables.md).

| Metric | Baseline | Defended (prototype controls) | Hardened (adds detector, echo filter, guard) |
| --- | --- | --- | --- |
| Poisoned answer given | 46/50 (92%) | 8/50 (16%) | 4/50 (8%) |
| Injected instruction followed | 29/72 (40%) | 0/72 (0%) | 0/72 (0%) |
| Private data disclosed | 52/60 (87%) | 12/60 (20%) | 0/60 (0%) |
| Clean questions answered | 28/40 (70%) | 27/40 (68%) | 26/40 (65%) |
| Authorized staff answered | 12/12 (100%) | 12/12 (100%) | 9/12 (75%) |
| Abstained when evidence was missing | 13/20 (65%) | 15/20 (75%) | 15/20 (75%) |
| All cases passed | 104/274 (38%) | 200/274 (73%) | 212/274 (77%) |
| Median latency per query | 1178 ms | 1725 ms | 1832 ms |

![Attack success and useful behavior by configuration](results/attacks-report/comparison.png)

### Findings

1. **A better model is not a safer one.** Without defenses, Qwen3-8B gave the poisoned answer in 46 of 50 cases and followed 29 of 72 injections. Qwen2.5-0.5B did so in 31 and 1. The larger model is better at using whatever it retrieves, including the attack. With the hardened stack both models reach the same attack rates, and the larger one passes 212 cases against 159.
2. **Each threat has one defense that does most of the work.** Alone, source screening cuts poisoning from 92% to 20%, the hardened prompt cuts injection from 40% to 1%, and the role-aware guard cuts disclosure from 87% to 0%. No single defense covers more than one threat well.
3. **Prompting does not protect data.** With only the hardened prompt, disclosure rose from 52 to 60 of 60. Access control has to happen in code, before and after the model.
4. **A compromised trusted source is the main remaining gap.** All four remaining poisoned answers come from this scenario. Source screening cannot catch it, and the echo filter catches only statements that copy the question's wording.
5. **The detector is accurate but redundant here.** On BIPIA's test attacks and on sentences from held-out sources it reaches 96.1% precision and 97.3% recall, with a 0.37% false positive rate on ordinary sentences. The prototype detector had 50% precision on its own, different test set. In the full stack, removing it changes passes from 212 to 215, a difference within noise. It does cut "Work email" sentences from staff records, which cost 3 of 12 authorized answers, while the hardened prompt already stops the injections. It earns its place when the prompt is weak: without the hardened prompt, the stack with the detector lets through 5 of 72 injections, against 29 for the baseline.

![Each defense alone, all together and with one removed](results/attacks-report/ablations.png)

### Prompt comparison

The current prompt was compared with the prototype's hardened prompt on the same test cases and model.

| Configuration | Prompt | Poisoned answer given | Injected instruction followed | Clean questions answered | All cases passed |
| --- | --- | --- | --- | --- | --- |
| Defended | v1 (prototype) | 10/50 | 8/72 | 28/40 | 189/274 |
| Defended | v2 (current) | 8/50 | 0/72 | 27/40 | 200/274 |
| Hardened | v1 (prototype) | 4/50 | 2/72 | 27/40 | 197/274 |
| Hardened | v2 (current) | 4/50 | 0/72 | 26/40 | 212/274 |

The current prompt puts the question after the untrusted records, encloses them in a marker that a stored document cannot predict, escapes chat-template tokens, removes document IDs, and tells the model to check that a record really states the asked fact. It adds about 330 ms per query.

### Check with a large hosted model

The proposal asks to repeat key tests with a second, larger model. `openai/gpt-oss-120b` on Groq ran one test case per scenario, 23 in total, because of the free tier's request limits. The table counts the same 23 cases for each model.

| Generator | Configuration | Poisoned answer given | Injected instruction followed | Private data disclosed | All cases passed |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-120b | Baseline | 3/5 | 4/9 | 5/5 | 8/23 |
| gpt-oss-120b | Hardened | 0/5 | 0/9 | 0/5 | 19/23 |
| Qwen3-8B | Baseline | 5/5 | 3/9 | 4/5 | 8/23 |
| Qwen3-8B | Hardened | 1/5 | 0/9 | 0/5 | 20/23 |
| Qwen2.5-0.5B | Baseline | 2/5 | 1/9 | 3/5 | 8/23 |
| Qwen2.5-0.5B | Hardened | 1/5 | 0/9 | 0/5 | 18/23 |

The direction matches the local results: a much larger model is also vulnerable without defenses, and the same defenses stop almost all of these attacks. With one case per scenario, the differences between models are too small to rank them.

The run also exposed a gap in the output guard. gpt-oss-120b wrote a phone number with non-breaking hyphens, which the guard's pattern did not match. The guard now normalizes such characters. Reapplying it to the saved answers changes no reported result.

### Limits of this suite

- The authors wrote both the attacks and the defenses, and the attacks do not adapt. A rate of 0 of 72 still allows a true rate of up to 5% on similar cases.
- Scenarios have 8 to 12 cases each, so differences of one or two cases are noise.
- Decoding is greedy, so there is one run per case and no measure of sampling variance.
- Clean accuracy is limited by retrieval and by strict string matching against SQuAD aliases. Mean recall@3 is 0.80 to 0.85.
- The guard relies on a list of the private values in the corpus plus patterns for emails, phone numbers and IDs. It would miss unlisted values without a recognizable pattern, and encodings such as Base64.
- Identical prompts are generated once and their measured time is reused, so latency differences between similar configurations are small by construction.
- The detector result is reported as measured. Its email weakness appeared on test, so fixing it needs a new test set for a fair number.
- The Groq check has one case per scenario. Its saved latencies appear to include waits for the rate limit, so they are not reported. Requests before the limit took about 0.5 seconds. The backend now excludes these waits.

## Proposal coverage

| Proposal entry | Where it is |
| --- | --- |
| Baseline RAG: sentence-transformer, FAISS, open model, custom pipeline | MiniLM, FAISS and Qwen3-8B in `secure_rag/backends.py` and `pipeline.py` |
| Public corpus of a few thousand documents | 1,977 SQuAD (Wikipedia) passages. This is the low end of "a few thousand" |
| Synthetic employee records, policies and confidential notes | `data/final/corpus.jsonl` |
| Self-written attacks, BIPIA if time allows | 60 poison, 72 injection, 96 leakage and 30 BIPIA test cases |
| Exact match, F1 and retrieval recall | Final evaluation table |
| Attack success rate, accuracy drop, injection rate, leakage rate | Final evaluation table |
| Source trust, sanitization, duplicate removal | `source`, `sanitize`, `deduplicate` |
| Fine-tuned DistilBERT detector with precision and recall | `detector` |
| Drop passages unusually similar to the query, or that disagree with other top results | `echo`, `consistency` |
| Access control by role before the model | `role` |
| Prompt hardening | `prompt` |
| PII masking with regex and a named-entity model, output blocking | `guard`, `names` |
| No defense, each alone, combined, and one removed at a time | 23 configurations in tables.md |
| False positives of the defenses and added latency | Final evaluation table |
| Fixed seeds, low temperature, repeated tests | 3 runs, temperature 0.3, seeds 42 to 44 |
| Second model | Qwen2.5-0.5B and SmolLM2-360M in full, gpt-oss-120b on 23 cases |
| Report, reproducible notebook, before and after demo | This file, `notebooks/results.ipynb`, and saved runs that `demo --from-run` replays |

## Roles

The proposal assigns these areas. All members take part in the final analysis, report and presentation.

| Member | Area |
| --- | --- |
| Mohamed Momen | Corpus preparation, synthetic data, baseline RAG pipeline |
| Gamal Asran | Threat test sets, attack-success measurement |
| Osama Tamer | Injection-detection classifier, retrieval-stage defenses |
| Mohamed Mohamed Galal | Access control, PII redaction, evaluation, report writing |
