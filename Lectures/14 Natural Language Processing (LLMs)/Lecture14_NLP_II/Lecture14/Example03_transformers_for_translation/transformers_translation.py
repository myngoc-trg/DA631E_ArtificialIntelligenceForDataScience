# From: https://github.com/benblamey/youve_seen_this_before_right

import sys
# You need to install the package:
# https://pypi.org/project/transformers/
# pip --install transformers
import transformers

# See: https://huggingface.co/Helsinki-NLP/opus-mt-en-sv
# A Transformer-based neural machine translation model.
MODEL_NAME = "Helsinki-NLP/opus-mt-sv-en" # sv -> en
#MODEL_NAME = "Helsinki-NLP/opus-mt-en-sv" # en -> sv

if __name__ == "__main__":
    print("(Down)Loading model, may take a while...")
    print(MODEL_NAME)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    print("✔ Model " + MODEL_NAME + " loaded")

    print("Enter text:")
    for line_original in sys.stdin:
        if len(line_original.strip()) > 0:
            # Tokenize the input text and translate
            inputs = tokenizer(line_original, return_tensors="pt", padding=True)
            translated = model.generate(**inputs)
            # (returns a vector)

            # Decode the translated tokens
            line_translated = tokenizer.decode(translated[0], skip_special_tokens=True)
        else:
            line_translated = ""

        print("Translation:")
        print(line_translated)
        print("Enter text:")
