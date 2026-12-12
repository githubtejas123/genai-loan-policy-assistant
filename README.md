# Loan Policy Assistant (Generative AI for Banking)

A small chat assistant that answers customer questions about a bank's personal loan policy. It finds the right section of the policy first, then writes the answer using only that text, and shows which section it used.

Built as a beginner-friendly Generative AI project for a banking use case: a customer care team can answer policy questions faster and consistently, and every answer can be checked against its source.

## How it works
```
Question  ->  TF-IDF search over 12 policy sections  ->  top 3 sections
                                                          |
                  similarity too low? -> "Not in the policy, contact customer care"
                                                          |
                  otherwise -> LLM writes a short answer from those sections only
                               (no API key? the app shows the matching policy text instead)
                                                          |
                                         Answer + source sections shown in the app
```
Two safety ideas are built in:
1. **Answer only from the policy.** The LLM prompt says to use the supplied sections only and to say "not found" otherwise.
2. **Decline weak matches.** If no section is similar enough to the question, the assistant declines before calling the LLM.

## Files
```
app.py                  Streamlit chat app
assistant.py            search, decline rule and LLM call
evaluate.py             tests the search step on 25 questions
data/loan_policy.md     the (fictional) 12-section loan policy used as the knowledge source
data/test_questions.csv 20 policy questions + 5 out-of-scope questions, with the expected section
results/eval_results.csv  per-question test results
results/summary.md      summary table
requirements.txt, .env.example, .gitignore
```

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
- **Without an API key** the app runs in search-only mode and shows the most relevant policy section.
- **With a key** (get one from the Anthropic Console) it writes short answers:
  ```bash
  export ANTHROPIC_API_KEY=your-key        # Windows PowerShell: $env:ANTHROPIC_API_KEY="your-key"
  streamlit run app.py
  ```
  The model name can be changed with `ANTHROPIC_MODEL`. Never commit your key (`.env` is in `.gitignore`).

Run the test: `python evaluate.py`

## Test results (search step, 25 questions)
| Measure | Result |
|---|---|
| Policy questions tested | 20 |
| Correct section ranked first | 17 of 20 (85%) |
| Correct section in the top 3 | 17 of 20 (85%) |
| Policy questions wrongly declined | 0 of 20 (0%) |
| Out-of-scope questions correctly declined | 2 of 5 (40%) |

**What the test shows**
- The 3 misses were paraphrases that share no words with the policy: "earn every month" (policy says *income*), "30 month repayment period" (policy says *tenure*) and "pay part of my loan early" (policy says *prepayment*). Keyword search cannot connect these. A next step is to use embeddings, which match meaning instead of words.
- Search alone only declined 2 of 5 off-topic questions, because words like "loan" and "account" still match the policy. Raising the decline threshold fixes this but starts rejecting real questions:

| Decline threshold | Policy questions wrongly declined (of 20) | Off-topic questions declined (of 5) |
|---|---|---|
| 0.12 (used) | 0 | 2 |
| 0.15 | 3 | 2 |
| 0.19 | 5 | 5 |

  I kept 0.12 so that real questions are not turned away, and rely on the LLM instruction to say "not found" for the rest. The numbers above were measured on the same 25 questions used to choose the threshold, so they are a rough guide only.
- The test measures the search step only. I have not measured answer quality from the LLM.

## What I gained
- Built a working retrieval-augmented (RAG) assistant end to end: policy text, search, prompt, app.
- Learned to measure instead of guess: a 25-question test showed 85% correct retrieval and exactly where it fails.
- Learned the trade-off between declining too many and too few questions.
- Practised writing a safe prompt for a banking setting (answer from the source only, no personal financial advice).

## Limits and next steps
- Sample Bank and its policy are fictional. Do not use the answers as real advice.
- Replace TF-IDF with embeddings to fix paraphrase misses, and add a score for answer quality.
- Add a screenshot of the app to this README after you run it.
