import nltk
from nltk import Tree

from nltk_visualizer import render_tagged

nltk.download('maxent_ne_chunker_tab')
nltk.download('words')

text = open("malmo_wiki.txt", encoding="utf-8").read()

# We now have a simple NLP pipeline:

# Step 1 - Sentence splitting
sentences = nltk.sent_tokenize(text)

tagged_sentences = []
named_entity_sentence_spans = []

for sentence in sentences:
    named_entity_spans = []

    # Step 2 - Tokenization
    tokens = nltk.word_tokenize(sentence)

    # Step 3 - Part-of-Speech Tagging
    tagged = nltk.pos_tag(tokens)
    tagged_sentences.append(tagged)

    # Step 4: Named Entity Recognition
    named_entities = nltk.ne_chunk(tagged)
    for named_entity in named_entities:
        if isinstance(named_entity, Tree):
            # Full list of NE types see: https://www.nltk.org/book/ch07.html?utm_source=chatgpt.com#tab-ne-types
            label = (named_entity).label() # e.g. ORGANIZATION
            span = " ".join([pair[0] for pair in named_entity])
        else:
            # not a named entity.
            span = named_entity[0]
            label = "_" # named_entity[1] (hide the POS tag)

        named_entity_spans.append((span, label))

    named_entity_sentence_spans.append(named_entity_spans)

print("starting to render")
# Generate HTML
render_tagged(
    named_entity_sentence_spans,
    title="NER Example",
    output_file="ner_output.html"
)