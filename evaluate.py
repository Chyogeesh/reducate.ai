"""Run the 25 questions, then score them after you mark each answer by hand."""
import argparse, csv, time

import ollama
import psutil

from app import Assistant, REFUSAL


def run(pdf, mode):
    with open("questions.csv", encoding="utf-8") as f:
        questions = [q for q in csv.DictReader(f) if q["question"].strip()]
    if not questions:
        raise SystemExit("Fill in questions.csv first.")
    bot = Assistant(pdf, mode)
    rows = []
    for q in questions:
        start = time.time()
        answer, hits = bot.ask(q["question"])
        secs = round(time.time() - start, 2)
        correct = made_up = ""
        if q["type"] == "unanswerable":
            refused = REFUSAL.lower().rstrip(".") in answer.lower()
            correct, made_up = int(refused), int(not refused)
        rows.append({**q, "answer": answer, "pages": " ".join(str(h["page"]) for h in hits),
                     "seconds": secs, "correct": correct, "made_up": made_up})
        print(q["id"], secs, "s")
    out = f"results_{mode}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    models = sum(m.size for m in ollama.ps().models) / 1e9
    app = psutil.Process().memory_info().rss / 1e9
    print(f"Saved {out}. Memory: models {models:.2f} GB, Python {app:.2f} GB")


def score(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if any(r["correct"] not in ("0", "1") or r["made_up"] not in ("0", "1") for r in rows):
        raise SystemExit("Mark every row: correct and made_up must be 0 or 1.")
    for kind in ("easy", "hard", "unanswerable", None):
        part = [r for r in rows if kind in (None, r["type"])]
        if part:
            acc = 100 * sum(int(r["correct"]) for r in part) / len(part)
            print(f"{kind or 'overall':13} accuracy {acc:.0f}% ({len(part)} questions)")
    print(f"average time  {sum(float(r['seconds']) for r in rows) / len(rows):.2f} s")
    print(f"made up       {sum(int(r['made_up']) for r in rows)} of {len(rows)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pdf", nargs="?")
    p.add_argument("--mode", choices=["vector", "hybrid"], default="vector")
    p.add_argument("--score")
    a = p.parse_args()
    if a.score:
        score(a.score)
    elif a.pdf:
        run(a.pdf, a.mode)
    else:
        p.error("give a PDF path or --score results.csv")
