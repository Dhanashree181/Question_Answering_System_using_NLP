"""Core NLP engine: preprocessing -> retrieval -> sentence scoring -> answer extraction."""
import collections
import json
import math
import random
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOP = set(stopwords.words("english"))
STEM = PorterStemmer()
LEM = WordNetLemmatizer()

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_RE = re.compile(rf"\b(?:{MONTHS})(?:\s+\d{{1,2}})?(?:,?\s+\d{{3,4}})?|\b(?:1\d{{3}}|20\d{{2}})s?\b")
NUM_RE = re.compile(r"\b\d[\d,.]*(?:\s?(?:million|billion|thousand|percent|%|km|miles|years|metres|meters|metre|feet|people))?")


# ---------- Module 2: text preprocessing ----------
def preprocess(text):
    """lowercase -> tokenize -> drop stopwords/punctuation -> stem."""
    tokens = word_tokenize(text.lower())
    return [STEM.stem(t) for t in tokens if t.isalnum() and t not in STOP]


def entities(text):
    """Named entities via NLTK POS tagging + ne_chunk."""
    tree = nltk.ne_chunk(nltk.pos_tag(word_tokenize(text)))
    return [(" ".join(w for w, _ in st.leaves()), st.label()) for st in tree if hasattr(st, "label")]


def nltk_lab(text):
    """Shows each NLTK concept step by step (used for the Review 2 demo)."""
    text = text[:2000]
    tokens = word_tokenize(text)
    clean = [t for t in tokens if t.isalnum() and t.lower() not in STOP]
    return {
        "sentences": sent_tokenize(text),
        "tokens": tokens,
        "without_stopwords": clean,
        "stems": [STEM.stem(t) for t in clean],
        "lemmas": [LEM.lemmatize(t.lower()) for t in clean],
        "pos_tags": [f"{w}/{t}" for w, t in nltk.pos_tag(tokens)],
        "entities": [f"{e} ({l})" for e, l in entities(text)],
    }


# ---------- Dataset ----------
def load_squad(path, max_paragraphs=None):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    paragraphs = []
    for art in raw["data"]:
        for p in art["paragraphs"]:
            qas = [{"question": qa["question"], "answers": [a["text"] for a in qa.get("answers", [])]}
                   for qa in p["qas"]]
            paragraphs.append({"title": art.get("title", ""), "context": p["context"], "qas": qas})
            if max_paragraphs and len(paragraphs) >= max_paragraphs:
                return paragraphs
    return paragraphs


# ---------- Modules 3 & 4: matching and answer extraction ----------
def question_type(q):
    ql = q.lower()
    if re.search(r"\bhow (many|much|long|old|far|tall|large|big)\b", ql):
        return "NUMBER"
    if re.search(r"\b(when|what year|which year|what century)\b", ql):
        return "DATE"
    if re.search(r"\b(who|whom|whose)\b", ql):
        return "PERSON"
    if re.search(r"\bwhere\b", ql):
        return "PLACE"
    return "OTHER"


def _candidate(sentence, question, qtype):
    if qtype == "OTHER":
        return None
    if qtype == "DATE":
        cands = [m.group(0) for m in DATE_RE.finditer(sentence)]
    elif qtype == "NUMBER":
        cands = [m.group(0) for m in NUM_RE.finditer(sentence)]
    else:
        labels = {"PERSON": {"PERSON", "ORGANIZATION"}, "PLACE": {"GPE", "LOCATION", "FACILITY", "GSP"}}[qtype]
        cands = [t for t, lab in entities(sentence) if lab in labels]
    q_words = set(preprocess(question))
    for c in cands:
        toks = set(preprocess(c))
        if c.strip() and not (toks and toks <= q_words):
            return c.strip().rstrip(".,;")
    return None


def extract_answer(question, context, threshold=0.3):
    """Score sentences by IDF-weighted keyword overlap, then pull a short answer from the best one."""
    q_tokens = preprocess(question)
    q_set = set(q_tokens)
    sents = sent_tokenize(context)
    s_sets = [set(preprocess(s)) for s in sents]
    n = len(sents)
    # rarer keywords (within this passage) count more than words that appear in every sentence
    w = {t: math.log(1 + n / max(1, sum(t in ss for ss in s_sets))) for t in q_set}
    total = sum(w.values()) or 1.0
    scored = sorted(((sum(w[t] for t in q_set & ss) / total, i) for i, ss in enumerate(s_sets)), reverse=True)
    qtype = question_type(question)
    best = None  # (final, score, sentence, candidate)
    for score, i in scored[:3]:
        cand = _candidate(sents[i], question, qtype)
        final = score + (0.3 if cand else 0.0)  # bonus if the sentence contains the expected answer type
        if score > 0 and (best is None or final > best[0]):
            best = (final, score, sents[i], cand)
    res = {"found": False, "score": 0.0, "sentence": "", "qtype": qtype, "answer": "",
           "method": "none", "question_tokens": q_tokens}
    if best:
        _, score, sent, cand = best
        res.update(score=round(score, 3), sentence=sent, found=score >= threshold)
        if res["found"]:
            res["answer"], res["method"] = (cand, "entity/regex") if cand else (sent, "best sentence")
    return res


class QAEngine:
    def __init__(self, paragraphs):
        self.paragraphs = paragraphs
        self.vec = TfidfVectorizer(analyzer=preprocess)
        self.matrix = self.vec.fit_transform([p["context"] for p in paragraphs])

    def retrieve(self, question, k=3):
        sims = cosine_similarity(self.vec.transform([question]), self.matrix)[0]
        return [(int(i), float(sims[i])) for i in sims.argsort()[::-1][:k]]

    def answer(self, question, context=None, threshold=0.3):
        if context and context.strip():
            r = extract_answer(question, context, threshold)
            r.update(source="Your own text", passage=context, retrieval_score=None)
            return r
        best = None
        for idx, sim in self.retrieve(question):
            r = extract_answer(question, self.paragraphs[idx]["context"], threshold)
            combined = r["score"] + 0.5 * sim
            if best is None or combined > best[0]:
                best = (combined, r, idx, sim)
        _, r, idx, sim = best
        r.update(source=self.paragraphs[idx]["title"], passage=self.paragraphs[idx]["context"],
                 retrieval_score=round(sim, 3))
        return r


# ---------- Evaluation (Exact Match + F1, SQuAD style) ----------
def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1_score(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    n = sum((collections.Counter(p) & collections.Counter(g)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def evaluate(paragraphs, n=300, threshold=0.3, seed=42):
    items = [(p["context"], qa) for p in paragraphs for qa in p["qas"]]
    random.Random(seed).shuffle(items)
    has, no = [], []
    for ctx, qa in items[:n]:
        r = extract_answer(qa["question"], ctx, threshold)
        pred = r["answer"] if r["found"] else ""
        golds = qa["answers"] or [""]
        em = max(float(normalize(pred) == normalize(g)) for g in golds)
        f1 = max(f1_score(pred, g) for g in golds)
        (has if qa["answers"] else no).append((em, f1))
    allr = has + no
    avg = lambda rows, i: round(100 * sum(r[i] for r in rows) / len(rows), 2) if rows else None
    return {"questions": len(allr), "answerable": len(has), "unanswerable": len(no),
            "exact_match": avg(allr, 0), "f1": avg(allr, 1),
            "f1_answerable": avg(has, 1), "no_answer_accuracy": avg(no, 0)}
