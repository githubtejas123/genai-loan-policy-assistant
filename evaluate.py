"""Test the retrieval step on 25 questions (20 about the policy, 5 that are not) and save the results."""
import pandas as pd

from assistant import MIN_SCORE, PolicyIndex, load_sections

index = PolicyIndex(load_sections())
tests = pd.read_csv("data/test_questions.csv")

rows = []
for _, t in tests.iterrows():
    hits = index.retrieve(t.question, k=3)
    top_titles = [h["title"] for h in hits]
    declined = hits[0]["score"] < MIN_SCORE
    if t.type == "in_scope":
        rows.append({"id": t.id, "type": t.type, "question": t.question, "expected": t.expected_section,
                     "top1": top_titles[0], "top1_correct": top_titles[0] == t.expected_section,
                     "top3_correct": t.expected_section in top_titles, "top_score": round(hits[0]["score"], 3),
                     "declined": declined})
    else:
        rows.append({"id": t.id, "type": t.type, "question": t.question, "expected": "(decline)",
                     "top1": top_titles[0], "top1_correct": declined, "top3_correct": declined,
                     "top_score": round(hits[0]["score"], 3), "declined": declined})

res = pd.DataFrame(rows)
res.to_csv("results/eval_results.csv", index=False)

ins, outs = res[res.type == "in_scope"], res[res.type == "out_of_scope"]
n_in, n_out = len(ins), len(outs)
summary = [
    ("Policy questions tested", n_in),
    ("Correct section ranked first (top-1)", f"{ins.top1_correct.sum()} of {n_in} ({ins.top1_correct.mean():.0%})"),
    ("Correct section in the top 3", f"{ins.top3_correct.sum()} of {n_in} ({ins.top3_correct.mean():.0%})"),
    ("Policy questions wrongly declined", f"{ins.declined.sum()} of {n_in} ({ins.declined.mean():.0%})"),
    ("Out-of-scope questions correctly declined", f"{outs.declined.sum()} of {n_out} ({outs.declined.mean():.0%})"),
    ("Decline threshold (similarity)", MIN_SCORE),
]
lines = ["| Measure | Result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in summary]
open("results/summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nMissed in top-3 / wrongly declined / not declined:")
print(res[(res.type == "in_scope") & (~res.top3_correct | res.declined)][["id", "question", "top1", "top_score"]].to_string(index=False))
print(res[(res.type == "out_of_scope") & (~res.declined)][["id", "question", "top1", "top_score"]].to_string(index=False))
print("\nScores of out-of-scope questions:", res[res.type == "out_of_scope"].top_score.tolist())
