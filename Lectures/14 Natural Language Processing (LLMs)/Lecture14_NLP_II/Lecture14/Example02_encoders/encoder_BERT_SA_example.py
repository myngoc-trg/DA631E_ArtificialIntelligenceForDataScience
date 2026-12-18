
# pip install transformers torch matplotlib seaborn

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# BERT: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2018, Google). https://arxiv.org/abs/1810.04805
# DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. (2020, Hugging Face). https://arxiv.org/abs/1910.01108
# Fine-tuned for sentiment analysis on SST-2 (https://huggingface.co/datasets/stanfordnlp/sst2https://huggingface.co/datasets/stanfordnlp/sst2) (apx. 2022)
model_name = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    output_attentions=True
)

reviews = [
    "The food was excellent and the service was fantastic.",
    "The food was terrible and the service was very slow.",
    "The food was good, but the service was disappointing."
]

# Classify all reviews:
for review in reviews:

    inputs = tokenizer(review, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    prediction = torch.argmax(probabilities).item()

    sentiment = model.config.id2label[prediction]
    confidence = probabilities[0, prediction].item()

    print(f"\nReview: {review}")
    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence:.2%}")

review = "The food was good, but the service was disappointing."

inputs = tokenizer(review, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# Get attention from the last layer, first attention head
attention = outputs.attentions[-1][0, 0].numpy()

# Get corresponding tokens
tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

# Visualise attention
# Note the [CLS] and [SEP]...
plt.figure(figsize=(10, 8))

sns.heatmap(
    attention,
    xticklabels=tokens,
    yticklabels=tokens,
    cmap="Blues"
)

plt.title("Transformer Self-Attention")
plt.xlabel("Tokens being attended to")
plt.ylabel("Attending tokens")
plt.tight_layout()
plt.show()

# Remember: no text! not a generative model!