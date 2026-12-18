import nltk

nltk.download('punkt_tab')

# 1. Define sentences
sentences = [
    "I like my cat",
    "I like my fish",
    "I love my dog"
]

# 2. Tokenize sentences
tokenized_sentences = []

print()

for sentence in sentences:
    words = nltk.word_tokenize(sentence.lower())
    tokenized_sentences.append(words)
    print(sentence + " -> " + str(set(words)))

print()

# 3. Build vocabulary
vocabulary = []

for words in tokenized_sentences:
    for word in words:
        if word not in vocabulary:
            vocabulary.append(word)

print("Vocabulary:", vocabulary)

# 4. Create Bag of Words vectors
vectors = []

for words in tokenized_sentences:
    vector = []

    for word in vocabulary:
        vector.append(words.count(word))

    vectors.append(vector)

# 5. Print vectors
for i in range(len(sentences)):
    print(sentences[i])
    print(vectors[i])