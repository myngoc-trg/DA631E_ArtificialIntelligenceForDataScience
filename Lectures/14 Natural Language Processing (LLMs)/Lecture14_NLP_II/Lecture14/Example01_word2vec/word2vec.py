import sys

if sys.version_info[:2] != (3, 9):
    raise RuntimeError(
        f"Python 3.9 seems to be required for gensim (?!), "
        f"but Python {sys.version_info.major}.{sys.version_info.minor} is running."
    )

# pip install gensim
import gensim.downloader as api

# Load the pre-trained Google News Word2Vec model
# https://huggingface.co/fse/word2vec-google-news-300
print("Loading model...")
model = api.load("word2vec-google-news-300")

# 1. Word Vectors
word = "computer"
vector = model[word]
print("Word:", word)
print("Vector:", vector)
print("Number of dimensions:", len(vector))
print()
# note: some tokens are multiple words.
# word2vec algorithm doesn't describe tokenization...
# Words also have their original case.

# 1. Word similarity
similarity = model.similarity("king", "queen")
print("Similarity between king and queen:", similarity)

# 2. Find similar words
similar_words = model.most_similar("computer", topn=5)

print("\nWords similar to computer:")
for word, score in similar_words:
    print(word, score)

# 3. Word analogies
# king - man + woman = queen
result = model.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=5
)

print("\nKing is to man as ... is to woman:")
for word, score in result:
    print(word, score)

print()
# 4. Compare two word pairs
print('similarity("car","vehicle")', model.similarity("car", "vehicle"))
print('similarity("car","banana")', model.similarity("car", "banana"))
