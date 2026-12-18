import math

from nltk import word_tokenize

from SentimentCorpus import positive_texts, negative_texts, test_texts

def tokenize_to_bow(text):
    return set(word_tokenize(text.lower())) # bag of words (occurrence).

# CREATE TRAINING DATA - Balanced dataset: 50 positive, 50 negative
training_data = []
for text in positive_texts:
    training_data.append((text, "positive"))
for text in negative_texts:
    training_data.append((text, "negative"))

# TOKENIZATION AND VOCABULARY
vocabulary = set()
for text, label in training_data:
    vocabulary.update(tokenize_to_bow(text))
print("Vocabulary size:", len(vocabulary))

# COUNT DOCUMENTS PER CLASS
document_counts = { "positive": 0, "negative": 0 }
for text, label in training_data:
    document_counts[label] += 1

total_documents = len(training_data)
print("\nTraining documents:", total_documents)
print("Positive documents:", document_counts["positive"])
print("Negative documents:", document_counts["negative"])

# CALCULATE WORD DOCUMENT FREQUENCIES
# Each word is counted at most once per text.
word_counts = { "positive": {}, "negative": {} }
for word in vocabulary:
    word_counts["positive"][word] = 0
    word_counts["negative"][word] = 0

for text, label in training_data:
    words = tokenize_to_bow(text)
    for word in words:
        word_counts[label][word] += 1

# CALCULATE CLASS PRIOR PROBABILITIES
priors = {"positive": (document_counts["positive"] / total_documents),
          "negative": (document_counts["negative"] / total_documents)}

print("\nCLASS PRIORS")
print("Positive:", priors["positive"])
print("Negative:", priors["negative"])

# NAIVE BAYES CLASSIFICATION (BERNOULLI NAIVE BAYES)
for text in test_texts:
    test_words = tokenize_to_bow(text)

    scores = {}
    for label in ["positive", "negative"]:
        # We work with logs, to avoid underflow.
        score = math.log(priors[label]) # Start with log prior

        for word in vocabulary:
            present = word_counts[label][word] # Number of documents containing the word
            class_total = document_counts[label] # Number of documents in this class

            probability = ((present + 1) / (class_total + 2)) # Laplace smoothing. (+ one occurrence and one absence).

            # Word Presence (or Absence) is a Benoulli event.
            # With logs, adding is equivalent to multiplying the probabilities.
            if word in test_words:
                # Word is present in test text
                score += math.log(probability)
            else:
                # Word is absent from test text
                score += math.log(1 - probability)

        scores[label] = score # We use the log directly as as the score (there is no point in convering back to a prob.)

    prediction = max(scores, key=scores.get) # Select the class with the highest score

    print("\n----------------------------------------")
    print("Text:", text)
    print("Positive score:", round(scores["positive"], 4))
    print("Negative score:", round(scores["negative"], 4))
    print("Predicted sentiment:", prediction)