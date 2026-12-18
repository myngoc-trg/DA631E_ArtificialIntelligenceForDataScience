import nltk
from nltk.tokenize import word_tokenize

corpus = [
    "Wait...what?!",     # Punctuation and contractions
    "New York", # Ambiguous word boundaries

    # Morphology and subwords
    "unhappiness",

    # Numbers, dates and special characters
    "Meet me on 2026-11-07.",
    "My phone number is +46 70 123 45 67.",
    "Visit example.com/path?q=nlp",

    # Social media and informal language
    "I love NLP ❤️",
    "This is soooo good!!!",
    "@jane What do you think? #NaturalLanguageProcessing",
    "LOL, that's hilarious 😂😂",
]


for text in corpus:
    tokens = word_tokenize(text)
    print(text + " → " + str(tokens))