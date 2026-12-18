import json
import sys
import logging

# Note: enable auto

# pip install llama-cpp-python
from llama_cpp import Llama
# https://llama-cpp-python.readthedocs.io/en/latest/api-reference/

logging.basicConfig(level=logging.ERROR)

# Model downloaded from https://huggingface.co/RichardErkhov/mistralai_-_Mixtral-8x7B-Instruct-v0.1-gguf
# Mixtral – Model family developed by Mistral AI.
# 8x7B – Mixture-of-Experts (MoE) architecture with 8 experts, each containing apx 7 billion parameters.
# Instruct – Instruction-tuned model, optimized to follow user instructions and answer questions.
# v0.1 – Model version 0.1.
# Q3 – Approximately 3-bit quantization, reducing memory requirements at the expense of some accuracy.
# K – K-quantization format, using block-wise quantization techniques.
# S – Small variant, prioritizing smaller file size over model quality.
# GGUF – GPT-Generated Unified Format, file format used by llama.cpp and compatible inference applications.
# file size: apx 20GB.
# Download yourself and enter filename:
model_path  =  str("/Users/ao6425/downloads/Mixtral-8x7B-Instruct-v0.1.Q3_K_S.gguf")

llm : Llama = None

def init_llm():
    global llm
    if llm is None:
        sys.stderr.write("Loading LLAMA model...\n")
        # (This model is intended to be loaded into Llama-cpp-python, not into the transformers-compatible API)
        llm = Llama(model_path=model_path,
                    verbose=False,
                    n_threads=10,
                    seed=42,  # fixed seed
                    temperature=0,  # disables creativity
                    )

if __name__ == '__main__':
    init_llm()

    # example system prompt:
    # "Text analysis tool for topic extraction for education material. Extract topics from the given text. Extract only meaningful content from PDF text. Exclude common words and irrelevant details. Respond only with a comma-separated list of max 3 high-level computer science keywords, without preamble."

    while True:
        system_prompt = input("Enter System Prompt: ")
        user_prompt = input("Enter User Prompt: ")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        print("generating tokens...")
        response = llm.create_chat_completion(messages=messages,
                                              temperature=0,
                                              max_tokens=15)
        print(response)
