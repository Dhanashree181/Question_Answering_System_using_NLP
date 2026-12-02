"""Command-line evaluation:  python evaluate.py 500"""
import sys
from app import load_default_paragraphs
from qa_engine import evaluate

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
paragraphs, name = load_default_paragraphs()
print(f"Dataset: {name}")
print(evaluate(paragraphs, n=n))
