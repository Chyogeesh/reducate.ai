# On-device document Q&A

Answers questions about one PDF and shows the pages and passages used. After the models are downloaded, nothing leaves the laptop.

## Run it (Python 3.9+)
1. Install Ollama from https://ollama.com
2. `ollama pull qwen2.5:1.5b` and `ollama pull nomic-embed-text`
3. `pip install -r requirements.txt`
4. Save a public PDF of 40+ pages as `doc.pdf`
5. `python app.py doc.pdf`

## Evaluate
1. Fill `questions.csv` (10 easy, 10 hard, 5 unanswerable).
2. `python evaluate.py doc.pdf --mode vector`
3. `python evaluate.py doc.pdf --mode hybrid`
4. Mark `correct` and `made_up` (0 or 1) in each results file.
5. `python evaluate.py --score results_vector.csv` (and the hybrid file)

## How it works
Each page is split into 180-word chunks with 40-word overlap. `vector` mode ranks chunks by embedding similarity. `hybrid` mode also ranks by BM25 keywords and merges both ranks. The top 4 chunks go to the model, which is told to refuse if the answer is absent.

## Limits
Scanned PDFs need OCR first. Tables may extract poorly. The index is rebuilt on each start.
