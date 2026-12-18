import nltk
from nltk import PunktTokenizer

nltk.download('punkt_tab')

corpus = [
    "Hello DA631E! How are you? NLP is great.",
    "Dr. Smith arrived at 5 p.m. She was tired.",
    "She earned a Ph.D. in computer science. Her research focuses on NLP.",
    "The temperature reached 37.5°C. It was unusually hot.",
    "What about this one?Typos are tricky."
]

# See: https://aclanthology.org/J06-4003/ (2006)
# Trained to distinguish abbreviations from sentences on a English corpus.
sentence_splitter = PunktTokenizer(lang="english")

for text in corpus:
    # here, tokenization = sentence splitting.
    sentences = sentence_splitter.tokenize(text)
    print()
    print(text)
    for sentence in sentences:
        print("\t" + sentence)

