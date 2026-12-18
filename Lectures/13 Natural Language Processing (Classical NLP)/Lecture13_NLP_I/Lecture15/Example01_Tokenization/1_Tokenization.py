import nltk
from nltk.tokenize import word_tokenize

# Download tokenizer data (once)
# https://www.nltk.org/api/nltk.tokenize.punkt.html
nltk.download('punkt_tab')

text = "Natural Language Processing is fascinating. Let's learn NLP!"

# Tokenize text
tokens = word_tokenize(text)

print(tokens)