import nltk
from nltk_visualizer import render_tagged

text = """
Malmö is the third-largest city in Sweden, after Stockholm and Gothenburg, and the seventh-largest city in the Nordic region. 
Located on the Öresund strait on the southwestern coast of Sweden, it is the largest city in Scania, with a municipal population of 365,644 in 2024, and is the gubernatorial seat of Skåne County. 
Malmö received its city privileges in 1353, and today Malmö's metropolitan region is home to over 700,000 people.
"""

# We now have a simple NLP pipeline:

# Step 1 - Sentence splitting
sentences = nltk.sent_tokenize(text)

sentences_pos_tagged = []

for sentence in sentences:
    # Step 2 - Tokenization
    tokens = nltk.word_tokenize(sentence)

    # Step 3 - Part-of-Speech Tagging
    pos_tags = nltk.pos_tag(tokens)
    sentences_pos_tagged.append(pos_tags)

# Generate HTML
render_tagged(
    sentences_pos_tagged,
    title="POS Tagging Example",
    output_file="pos_tagging_output.html"
)