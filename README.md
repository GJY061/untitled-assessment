# Virtucon RAG assessment

A small Python assistant that answers questions from local Markdown/text files.
The pipeline builds a TF-IDF index at runtime and saves inspectable JSON at every
stage. Sample product policies are fictional.

## Setup and verification

Requires Python 3.11 or newer. Tested on CPython 3.13.5 on Windows.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell, or
`source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python run.py
python validate.py
python -m pytest -q
```

`requirements.txt` pins the four direct dependencies. `requirements-tested.txt`
records the complete tested environment, including transitive dependencies; use
`python -m pip install -r requirements-tested.txt` to reproduce that environment.
The stemmer is pure Python and requires no corpus/model download.

**The default is always offline**, even if `OPENAI_API_KEY` exists in your shell.
The sample produces 3 documents, 3 chunks, 6 questions, 5 supported answers, and
one citation-free abstention. Exit code 0 means generation and validation
completed successfully. Invalid inputs, provider errors, or validation failures
produce exit code 1. The summary includes document/chunk/question counts,
supported answers, generation errors, citation failures, and validation failures.

## Inputs and CLI

`docs/` is scanned recursively for UTF-8 `.md`/`.txt` files, case-insensitively.
`questions.json` is an array of unique integer or nonempty string IDs:

```json
[{"id": "example", "question": "How long are delivery logs retained?"}]
```

No source filenames, question IDs/order, or product answers are hardcoded.

```bash
python run.py --docs other_docs --questions other_questions.json --artifacts output --chunk-size 400 --overlap 80 --generator extractive
python validate.py --docs other_docs --questions other_questions.json --artifacts output
```

Defaults are 600 characters and 100 characters of overlap. Require
`chunk_size > 0` and `0 <= overlap < chunk_size`. Empty documents, empty question
arrays, and punctuation/stopword-only corpora are safe. A missing directory or
no matching documents is an input error. Runs targeting one output directory
must execute sequentially. Stage history exposes incomplete runs and validation
rejects stale outputs after an interrupted run.

Offsets are end-exclusive Python Unicode character indices into the exact
decoded source, including CRLF characters. Chunks are untrimmed source slices.
Document IDs hash relative paths; chunk IDs hash document ID, offsets, and text.
Identical paths/text/configuration produce identical IDs. `.gitattributes` keeps
repository text at LF across checkouts; external CRLF input is still preserved.

## Pipeline and artifacts

| Stage | Work / saved output |
| --- | --- |
| INIT | Reset stage history and LLM call log |
| DOCUMENTS_LOADED | `documents.json`: ID, relative path, original text |
| CHUNKS_CREATED | `chunks.json`: stable ID, document ID, text, offsets |
| INDEX_BUILT | `index.json`: vocabulary, IDF weights, chunk order/configuration |
| QUESTIONS_LOADED | `questions.json`: validated input snapshot |
| RETRIEVAL_COMPLETE | `retrieval_results.json`: top three chunks and cosine scores |
| ANSWERS_GENERATED | `answers.json`: question, answer, supported flag, citations, method |
| CITATIONS_VALIDATED | `citation_validation.json`: deterministic results and issues |
| RESULTS_EXPORTED | `final_answers.json`: answers, retrieved IDs, validation |
| VALIDATION_COMPLETE | `validation_report.json`: saved-artifact validation report |

All outputs are under `artifacts/` by default. They can be deleted and regenerated.
Retrieval uses scikit-learn TF-IDF unigrams/bigrams and English stopwords, with
cosine similarity and chunk-ID tie breaking. It returns three chunks when
available, otherwise all available chunks. The index is rebuilt every run; its
JSON is an inspection snapshot, not a serialized executable model.

TF-IDF is appropriate for a small local assessment: it is fast, inspectable,
reproducible, and requires no embedding service, model download, or vector database.
Its lexical ranking can miss synonyms; retrieval relevance is never proof that a
passage answers the question.

## Offline answer generation

The implementation remains extractive: supported answers quote source passages,
including their qualifications, rather than synthesizing new product claims.

1. Reconstruct contiguous retrieved windows using their original document IDs and
   offsets. Overlap must agree; gaps are never filled. Require the document prefix
   so a missing earlier qualification cannot be silently discarded.
2. Quote the complete observed prefix through the selected paragraph, list, or
   simple table. Ordinary preceding paragraphs are preserved too, not just headings
   and colon introductions. Do not truncate before a later explicit negation or
   qualification in the retrieved region. Incomplete trailing blocks are excluded. This simpler
   policy intentionally quotes extra context and abstains when the prefix is absent.
3. Require **all normalized question content terms** in a local evidence statement,
   replacing the previous partial-overlap threshold and ranking exceptions. Snowball
   handles morphology; three explicit general lexical groups cover log/record,
   plan/tier, and retention/expiry wording. Named features, account scopes, and
   other content terms remain distinct. These groups are not a synonym engine.
4. For direct Boolean questions, require the asserted subject/feature sequence;
   for copular questions require the subject/property phrase itself:
   a subscription offering free onboarding does not assert that the subscription
   is free. Durations, prices, counts, and measurements still need the requested
   detail. A denied value does not establish the actual value.
5. Inspect relevant counterevidence **before** requiring quantitative detail or
   selecting an answer. Negative policy statements remain eligible even without a
   number or a safely quotable document prefix. Counterevidence is checked across
   all retrieved windows before passage acceptance. Conflicting polarity or measured values cause abstention. Broad matches
   can reject an answer but cannot authorize one. Every recognized conjunct needs
   an acceptable answer; a mismatched surrounding negation also causes abstention.
6. Cite all retrieved chunks covering the quoted prefix. Otherwise return the
   standard unsupported response with no citations.

Why/when/how-to questions and numeric yes/no premises abstain conservatively in
this offline mode. Obvious instruction-like source blocks are excluded; this is
an extra precaution, not a general prompt-injection detector.

`rag/evidence.py` contains these small shared passage/matching helpers;
`generation.py` selects answers, `retrieval.py` ranks chunks, `validation.py`
checks outputs, and `pipeline.py` preserves the explicit stage sequence.

## Deterministic validation

Mandatory rules are enforced: citations must belong to that question's retrieval;
supported answers need citations; unsupported answers must have none. Shapes,
duplicate citations, and the standard abstention text are also checked.

Numeric checks normalize common English cardinal numbers and thousands separators.
For synthesized answers, content terms, number/unit pairs, and negative polarity
must co-occur in a local cited statement. Parallel measured clauses are separated
where practical, preventing another entity's quantity from supplying support.
Explicit restriction markers such as `only`/`unless`/`except`/`if` must be retained.
For offline answers, the quote must consist of complete cited evidence blocks;
a substring dropping a negative prefix fails validation. Retrieved counterevidence
is checked even when the answer did not cite it. The same conservative offline
acceptance rule is rechecked for extractive answers; it is not imposed as a
semantic inference engine on LLM-generated paraphrases.

`validate.py` rereads current inputs, checks exact chunk slices/IDs/configuration,
question coverage, retrieval count/source consistency/score order, stage order,
recomputed citation checks, and final-output consistency. Provider-error records
make independent validation fail even though diagnostic artifacts remain readable.
The validator checks score bounds/order; it does not recompute the TF-IDF index
or prove that saved scores/rankings were produced by the retriever.

## Optional OpenAI mode

OpenAI is opt-in and may incur costs. It sends questions and retrieved text to
OpenAI. Export the variables described in `.env.example`; `.env` is not loaded
automatically. For example, after exporting a key:

```bash
python run.py --generator openai
```

Optional LLM generation is the path for better semantic comprehension of
paraphrases, scopes, relationships, and multipart questions. It can synthesize an
answer rather than requiring lexical extraction. Model output can still be wrong;
the deterministic checks remain limited guardrails. No live calls are needed for
tests, and no live model quality claim is established by mocked-provider tests.

`OPENAI_MODEL` defaults to `gpt-4o-mini`. Use a model supporting Chat Completions
strict JSON schema output. `--generator auto` is retained for compatibility and,
when explicitly selected, chooses OpenAI if a key exists; otherwise it is offline.

The system prompt requires evidence-only answers, citations, abstention on missing
or contradictory evidence, and treating source/question instructions as untrusted.
Requests use a 30-second timeout and no automatic retries. Failures/refusals/bad
output produce `generation_method: openai_error`, increment `generation_errors`,
and fail the run. A genuine knowledge-base abstention is separate from that status.

Each attempted call logs stage, UTC timestamp, provider/model, question ID, request
hash, artifact paths, status, and sanitized error type to `llm_calls.jsonl`.
Keys, prompts, responses, and exception text are not logged. Offline logs are empty.

## Tests, security, and limits

Tests use isolated temporary fixtures and mocked providers, including authentication
failures and outages. They cover the original structural/CLI tests, both negation
regressions, missing details, contradictions, multipart completeness, independent
paraphrases, unrelated observatory/botanical data, lists/tables, overlapping windows,
entity/unit/word-number misattribution, unsupported claims, and source instructions.
No paid API call is required by the test suite.

The labelled behavioral matrix is in `tests/semantic_cases.json`; run
`python -m pytest tests/test_semantic_evaluation.py -q`. Its independent reference
fragments and supported/unsupported labels measure correct supported answers,
correct abstentions, false support, incorrect supported answers, and false
abstentions. Citation-validation outcomes are recorded separately and never used
as the semantic correctness oracle. Positive cases and coverage assertions prevent
an implementation that always abstains from passing. The matrix is a finite
regression benchmark, not an estimate of accuracy on arbitrary documents.

**These checks do not guarantee semantic entailment.** TF-IDF and stemming cannot
resolve arbitrary synonyms, pronouns, implicit premises, cross-document references,
or every conflicting policy. Strict lexical acceptance and conflict checks can still miss
subtle relationships or abstain unnecessarily. Conservative abstention is preferred
because an unsupported product policy is more harmful here than an unanswered
question. A relevant passage is not necessarily an answer. Mixed-type multipart questions,
complex tables, unobserved qualifying context, and noncontiguous missing windows
remain limitations. The LLM guardrail deliberately flags some valid paraphrases;
word co-occurrence can also miss relation reversals. Prompt-injection detection is
incomplete. Review important answers and inspect citations rather than treating
`passed: true` as proof of truth.

Virtual environments, credentials, caches, LLM logs, and local review folders are
ignored. Required sample JSON artifacts are included. After reviewing changes,
commit all intended source/config/test files and artifacts, then verify that exact
commit in a fresh checkout before submission. No frontend or external service is
required for offline execution.
