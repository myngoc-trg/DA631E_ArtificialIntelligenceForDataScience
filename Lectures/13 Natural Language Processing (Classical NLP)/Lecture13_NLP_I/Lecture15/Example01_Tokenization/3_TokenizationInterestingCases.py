import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt_tab')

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


# Based on conventions used for tokenizing the Penn Treebank (1989-1996). See: https://aclanthology.org/J93-2004/
# Regex Based.
tokenizer_default = nltk.NLTKWordTokenizer()

# This tokenizer is also Regex based (whitespace).
tokenizer_whitespace = nltk.WhitespaceTokenizer()

# Special handling for tweets (rule based).
tokenizer_tweet = nltk.tokenize.TweetTokenizer()

for text in corpus:
    print()
    print(text)
    print("Default Tokenizer: " + str(tokenizer_default.tokenize(text)))
    print("Whitespace Tokenizer: " + str(tokenizer_whitespace.tokenize(text)))
    print("Tweet Tokenizer: " + str(tokenizer_tweet.tokenize(text)))
