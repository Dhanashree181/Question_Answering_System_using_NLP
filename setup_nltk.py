"""Run once: python setup_nltk.py  (downloads the NLTK data the project needs)."""
import nltk

PACKAGES = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",
            "maxent_ne_chunker", "maxent_ne_chunker_tab", "words"]
for pkg in PACKAGES:
    nltk.download(pkg, quiet=True)
    print("ok:", pkg)
