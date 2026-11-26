# RAG assessment

A small Python pipeline that answers questions from local Markdown and text files.
It builds a TF-IDF index at runtime, retrieves evidence, generates answers, and
checks citations. It runs without credentials and writes each intermediate result
as readable JSON. All product information in the sample knowledge base is fictional.

## Setup and run

Requires Python 3.10 or newer. Tested on Python 3.13.

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Then install and run:

```bash
python -m pip install -r requirements.txt
python run.py
python validate.py
python -m pytest -q
```

With no `OPENAI_API_KEY`, `python run.py` uses the deterministic extractive
generator. To guarantee an offline run even if your shell has a key:

```bash
python run.py --generator extractive
```

The sample has six questions: five have direct evidence; the GraphQL question is
unsupported. Successful runs exit with code 0. Invalid inputs or failed validation
exit with code 1. The CLI prints document, chunk, question, supported-answer, and
validation-failure counts. Generated JSON artifacts are included in the repository
for review, but can all be deleted and regenerated from the inputs.

## Inputs and configuration

`docs/` is scanned recursively for `.md` and `.txt` files (case insensitive).
Files are UTF-8. `questions.json` is an array with unique integer or nonempty
string IDs:

```json
[{"id": "example", "question": "How long are delivery logs retained?"}]
```

Replace either input freely; filenames, question order, and answers are not
hardcoded. Defaults are 600 characters per chunk and 100 overlapping characters.
All offsets are end-exclusive Python Unicode character indices into the decoded
source text, including original CRLF newlines; they are not byte or token offsets.
Chunks are exact slices, without whitespace trimming. Blank chunks are skipped.
The last window ends at the document end without creating a redundant tail.

```bash
python run.py --docs other_docs --questions other_questions.json --artifacts output --chunk-size 400 --overlap 80 --generator extractive
python validate.py --docs other_docs --questions other_questions.json --artifacts output
```

Require `chunk_size > 0` and `0 <= overlap < chunk_size`. A missing input directory
or no matching files is an error. Empty document files, punctuation-only corpora,
and empty question arrays are supported; no usable evidence produces abstentions.
Each run rewrites its outputs and resets its LLM call log. Run sequentially into
one artifact directory, or use separate directories for concurrent runs. If a run
fails early, its stage history identifies where it stopped; validation rejects
an incomplete run even if older outputs are still present.

## Source layout

```text
run.py                       CLI for the full pipeline
validate.py                  Independent saved-artifact validation CLI
rag/
  io.py                      UTF-8 JSON reading and writing
  ingestion.py               Recursive document and question loading
  chunking.py                Exact character windows and stable chunk IDs
  retrieval.py               TF-IDF index and cosine retrieval
  generation.py              OpenAI and extractive answer generators
  validation.py              Citation, numeric, and artifact checks
  pipeline.py                Explicit stage orchestration
docs/                        Fictional sample knowledge base
questions.json               Sample supported and unsupported questions
tests/                       Unit, integration, CLI, and mocked-provider tests
artifacts/                   Regenerated intermediate and final JSON
```

## Pipeline and artifacts

`stage_history.json` records the exact sequence below. A stage is recorded after
its output is written, so it also makes interrupted runs visible.

| Stage | Output / responsibility |
| --- | --- |
| INIT | Reset stage history and `llm_calls.jsonl` |
| DOCUMENTS_LOADED | `documents.json`: relative paths, document IDs, exact text |
| CHUNKS_CREATED | `chunks.json`: chunk IDs, document IDs, text, source offsets |
| INDEX_BUILT | `index.json`: TF-IDF vocabulary, IDF weights, chunk order, configuration |
| QUESTIONS_LOADED | `questions.json`: snapshot of validated questions |
| RETRIEVAL_COMPLETE | `retrieval_results.json`: top 3 chunks per question with scores |
| ANSWERS_GENERATED | `answers.json`: answer, supported flag, citations, generator used |
| CITATIONS_VALIDATED | `citation_validation.json`: deterministic checks and issues |
| RESULTS_EXPORTED | `final_answers.json`: answers, retrieved IDs, citation validation |
| VALIDATION_COMPLETE | `validation_report.json`: independent artifact validation report |

Document IDs hash the path relative to the document root. Chunk IDs hash the
document ID, offsets, and exact text. Repeating a run over unchanged inputs gives
the same IDs; unrelated documents do not renumber chunks. Changed text or offsets
intentionally change IDs.

The retriever uses scikit-learn TF-IDF unigrams and bigrams with English stopwords,
then cosine similarity. Ties are sorted by chunk ID. It returns exactly three
chunks when available, otherwise all available chunks, including zero scores.
Generation rejects zero-score evidence. The sparse matrix lives in memory; the
index JSON is an inspectable snapshot, not a pickle or a cached runtime index.
Each run fits the index again using only the current documents.

## Answer generation

The default `--generator auto` chooses OpenAI when `OPENAI_API_KEY` is nonempty,
and extractive generation otherwise. `--generator openai` requires a key.

### Deterministic extractive fallback

The fallback normalizes word case, removes English stopwords and a small set of
generic question words, and applies simple plural/past-tense suffix rules.
It requires at least two meaningful question terms and requires every meaningful
term to occur in retrieved evidence with a positive score. A complete source
sentence must cover at least 75% of those terms (and at least two terms).
Sentences cut by a chunk boundary are excluded. It selects the sentence with the
most matching terms, breaking ties by retrieval rank and source position, and
copies that sentence verbatim with its chunk ID. Otherwise it returns:

> The knowledge base does not provide enough information to answer this.

This is a conservative relevance heuristic, not an LLM or a semantic entailment
test. It can miss synonyms, headings, tables, text without sentence punctuation,
or evidence split over several sentences. It can quote a relevant sentence that
does not fully resolve a nuanced or multipart question. Its advantage is that
every supported offline answer is an exact source quotation. The threshold is
intentionally conservative; OpenAI mode is preferable for natural synthesis.

### OpenAI mode

Read `.env.example` for variable names. Export variables in your shell;
the application does not load `.env` automatically.

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-4o-mini"  # optional; this is the default
python run.py --generator openai
```

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"
python run.py --generator openai
```

Use a model supporting Chat Completions strict JSON schema output. The request
schema requires `answer`, `supported`, and `citations`; application code attaches
the original question and ID. The system prompt requires evidence-only answers,
exact retrieved citation IDs, abstention for missing or contradictory evidence,
and treating evidence as untrusted data. No other documents are sent to the model.
OpenAI mode sends questions and retrieved text to OpenAI and may incur API costs.

Each attempted call appends metadata to `artifacts/llm_calls.jsonl`: stage, UTC
timestamp, provider, model, question ID, request hash, input/output artifact paths,
and success/error status. Keys, prompts, responses, and exception text are not
logged. Requests use a 30-second timeout and no automatic retries. Provider
failures, refusals, truncation, or malformed output produce a standard abstention
marked `openai_error` and a logged error type. A provider error is an operational
failure, so inspect the log before treating that abstention as a content judgment.
Offline runs leave the call log empty. The log and `.env` files are gitignored.

## Validation and design limits

Citation validation runs after generation and checks:

- Every cited ID belongs to that question's retrieved chunks.
- Supported answers have citations; unsupported answers have none and use the
  standard abstention text.
- Citations are unique, and numeric tokens in supported answers appear in cited
  text. Whole numbers are compared, so `4` does not match `14`; thousands
  separators are normalized.

Failed checks remain visible in the artifacts and cause a nonzero pipeline exit.
They are not silently marked as passed. `python validate.py` recomputes citation
checks rather than trusting stored flags. It also checks JSON files, exactly one
record per question, current source/input consistency, exact chunk slices,
retrieval count and score order, stage order, and consistency of combined output.
It does not call a model or regenerate answers.

These checks do not prove semantic correctness. A number can appear in a cited
chunk but refer to a different policy, unit, or entity; spelled-out quantities,
contradictions, and misleading nonnumeric claims require deeper evaluation.
Character windows can cut sentences, and TF-IDF cannot resolve arbitrary
paraphrases. For this small assessment, inspectable stages and explicit limits
are preferable to a vector database, orchestration framework, or hidden retries.

Tests cover exact offsets (including Unicode and CRLF), stable IDs, configurable
windows, runtime ranking, fewer than three chunks, empty vocabularies, replacement
fixtures, unsupported questions, citation/numeric failures, artifact tampering,
repeatability, both CLIs, and mocked OpenAI schema/error/logging behavior. Live
OpenAI calls are optional and are not required by the test suite.

API references: [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
and [OpenAI structured output](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat).
