# Question Answering System (NLTK + Flask)

Rule-based QA system: preprocessing -> TF-IDF passage search -> keyword sentence scoring -> answer extraction (NER / regex).

## Run
```bash
pip install -r backend/requirements.txt
cd backend
python setup_nltk.py        # one time
python app.py               # open http://127.0.0.1:5000
```
Put your dataset files in `data/`. The app auto-picks the first one found:
`dev-v2.0.json`, `dev-v1.1.json`, `train-v2.0.json`, `train-v1.1.json`, else the tiny `sample.json`.
Command-line evaluation: `python evaluate.py 500`

## Project map (matches the 5 modules)
| Module | Where |
|---|---|
| User question input | `frontend/index.html` (Ask tab) |
| Text preprocessing | `qa_engine.py` -> `preprocess()`, `nltk_lab()` |
| Keyword matching and search | `QAEngine.retrieve()` (TF-IDF), `extract_answer()` (sentence scoring) |
| Answer extraction | `_candidate()` (NER + regex by question type) |
| Response display | `frontend/index.html` (highlighted answer + source) |
| Evaluation | `evaluate()` -> Exact Match and F1 |

## Review 2 demo order
1. Open NLTK Lab and show tokenization, stopwords, stemming, lemmatization, POS tags, NER.
2. Ask questions (who / when / where / how many) and show the highlighted answer.
3. Ask an unanswerable question to show "No answer found".
4. Run Evaluation and show EM / F1.

## Tuning
- Threshold in the Evaluation tab controls how often it says "No answer found".
- Only the first 3000 passages are indexed (`MAX_PARAGRAPHS` in `app.py`).
