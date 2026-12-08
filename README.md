# Mental Health Text Classification: Zero-Shot vs. Clinical Boundary Rubrics

Testing a local `qwen2.5:7b` model on 7-class mental health text classification via Ollama, comparing zero-shot prompts with clinical boundary rubrics (`Anxiety`, `Bipolar`, `Depression`, `Normal`, `Personality disorder`, `Stress`, `Suicidal`).

## Summary of Results

- **1,000-sample zero-shot baseline:** **53.50%** (`535/1,000`) exact match. Main confusions included `Personality disorder -> Anxiety` (59), `Stress -> Anxiety` (57), and `Depression <-> Suicidal`.
- **19-sample boundary check (V2/V3):** Improved from **7/19** (Baseline) to **10/19** (V3), with trade-offs in `Suicidal` over-flagging and shifts toward `Normal` or `Personality disorder`.
- **70-sample generalisation test (10 per class):** **57.14%** (`40/70`, Baseline) vs. **55.71%** (`39/70`, V3). `Suicidal` rose from **8/10** to **10/10** (with 4 inflows from other classes), while `Anxiety` (`5/10 -> 3/10`) and `Bipolar` (`7/10 -> 5/10`) dropped, including health-anxiety cases moving to `Stress`.

## Limitations & Next Steps

- Social-media labels are noisy and ambiguous, and single-label choices do not capture overlapping states or uncertainty.
- Next steps include structured clinical criteria/retrieval, uncertainty or escalation handling, and comparisons with smaller models such as `llama3.2:3b`.
