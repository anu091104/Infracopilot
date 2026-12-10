# Phase 3: Answers with citations

Phases 1 and 2 found the right documentation. Phase 3 turns it into an answer: an LLM writes a reply using only the retrieved sources, cites them as `[1]`, `[2]`, and says so when the docs don't cover the question.

## The pipeline

```
question
  -> retrieval (recursive_512 + hybrid + rerank + boost, from Phase 2)
  -> confidence gate: best reranker score below MIN_RERANK_SCORE?
       yes -> "I couldn't find this in the documentation I have." (no LLM call)
       no  -> top 5 sources (max 2 per file) -> prompt -> Gemini, streamed
  -> parse [n] citations -> show the sources actually used
```

## Concepts

| Concept | One-line idea | Where |
|---------|---------------|-------|
| Grounding | The model answers only from the sources it is given | `SYSTEM_PROMPT` in `generation/prompt.py` |
| Citations | Numbered sources, so every claim can be checked | `build_user_prompt()`, `parse_citations()` |
| Refusal | A fixed sentence when the docs don't cover the question | `REFUSAL` in `generation/prompt.py` |
| Prompt injection defence | Sources are data, not instructions | rule 6 in `SYSTEM_PROMPT` |
| Confidence gate | Don't ask the LLM when retrieval found nothing relevant | `Answerer.stream()` in `generation/answerer.py` |
| Streaming | Show words as they arrive; "time to first token" is the latency users feel | `generation/llm.py` |
| Temperature 0 | Consistent, factual output | `generation/llm.py` |
| Answer evaluation | Citation, grounding and refusal rates, plus speed | `scripts/eval_answers.py` |

## New and changed files

```
generation/
├── prompt.py        # system prompt, numbered sources, refusal sentence
├── llm.py           # Gemini streaming client with retries
└── answerer.py      # retrieve -> gate -> generate -> check citations
eval/
└── unanswerable.json  # 8 questions the docs can't answer
scripts/
├── ask.py           # ask questions from the terminal (streamed)
├── eval_answers.py  # measure answer quality and speed
└── check_setup.py   # now checks Phase 3 too
.env.example         # new optional settings
```

## Setup

`GEMINI_API_KEY` must be set in `.env`. The default model is `gemini-2.5-flash-lite` (fast, with generous free-tier limits). To use another model, add `GENERATION_MODEL=...` to `.env` with a name from Google AI Studio.

```powershell
python -m scripts.check_setup
```

## Running Phase 3

### Step 1: ask questions

```powershell
python -m scripts.ask "What does backoffLimit do?"
python -m scripts.ask "How do I run a task every night at 2am?" --show-sources
python -m scripts.ask "How do I set a timeout for an AWS Lambda function?"
python -m scripts.ask
```

The last command starts interactive mode: keep asking, press Enter on an empty line to quit. After each answer you see the cited sources and the timing: retrieval, first words, total.

### Step 2: evaluate the answers

Quick check first (5 answerable + 5 unanswerable):

```powershell
python -m scripts.eval_answers --limit 5
```

Then the full set (28 answerable + 8 unanswerable, a few minutes because of the pause between LLM calls):

```powershell
python -m scripts.eval_answers
```

### Step 3: tune the confidence gate

The report shows the best reranker score for answerable and unanswerable questions. Pick a `MIN_RERANK_SCORE` between the two groups, add it to `.env`, and run the evaluation again:

```
MIN_RERANK_SCORE=-2
```

- Too high: real questions get refused.
- Too low: off-topic questions reach the LLM, which then has to refuse by itself (it usually does, but that costs time and tokens).

### Step 4: read the answers

Open the `answers_....jsonl` file in `eval/results/`. Numbers say whether an answer cited the right file, not whether the answer is correct and clear. Read at least 10 answers and note anything wrong. That reading is the starting point for Phase 4.

## Results (fill this in)

| Metric | Value |
|--------|-------|
| Answerable: answered | |
| Answerable: cited a relevant file (grounded) | |
| Answers with invalid citations | |
| Unanswerable: correctly refused | |
| MIN_RERANK_SCORE used | |
| Median time to first words | |
| Median total time | |

## Stretch tasks (do these yourself)

1. **Tune the gate** with the score ranges from the report, and record how refusals and answers change.
2. **Measure each stage.** Retrieval takes most of the time. Find out which part (embedding, vector search, keyword search, reranker) is slowest, and why.
3. **Try a stronger model.** Set `GENERATION_MODEL` to a bigger model and compare the answers by reading them.
4. **Partial answers.** Write 3 questions the docs answer only partly, and check that the model answers that part and says what's missing.

## What I learned (Phase 3)

-
-
-
