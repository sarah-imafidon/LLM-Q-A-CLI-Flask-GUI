#!/usr/bin/env python3
"""
LLM_QA_CLI.py
Simple CLI that:
 - accepts a natural-language question
 - applies basic preprocessing (lowercasing, tokenization, punctuation removal)
 - constructs a prompt and sends it to an LLM API (OpenAI example)
 - displays the final answer
"""

import os
import re
import sys
import json
import openai

# Config: set OPENAI_API_KEY in your environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    sys.exit("ERROR: Please set the OPENAI_API_KEY environment variable and rerun.")

openai.api_key = OPENAI_API_KEY

def preprocess(text: str) -> str:
    """Lowercase, remove punctuation (except question marks kept optionally), and simple tokenization."""
    text = text.strip().lower()
    # remove punctuation except keep question marks for clarity
    text = re.sub(r"[^\w\s\?]", "", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text

def build_prompt(processed_question: str) -> str:
    """Construct a prompt for the LLM. You can expand system/instruction content here."""
    prompt = (
        "You are an assistant that answers clearly and concisely.\n"
        "The user asked:\n\n"
        f"\"{processed_question}\"\n\n"
        "Provide a short, direct answer. If you need clarification, ask one specific clarifying question. "
        "If the user asked for code, return the code block. Keep the answer under 300 words."
    )
    return prompt

def call_llm(prompt: str, model: str = "gpt-3.5-turbo") -> str:
    """
    Call OpenAI ChatCompletion (example).
    Replace this function if you use another provider.
    """
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.2,
            n=1,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR calling LLM API: {str(e)}"

def main():
    print("LLM Q&A CLI — type your question and press Enter. Ctrl+C or empty line to exit.")
    try:
        while True:
            user_q = input("\nQuestion: ").strip()
            if user_q == "":
                print("Exiting.")
                break

            processed = preprocess(user_q)
            print("\nProcessed question:", processed)

            prompt = build_prompt(processed)
            print("\nSending to LLM...")
            answer = call_llm(prompt)

            print("\n=== LLM Answer ===")
            print(answer)
            print("==================")

    except KeyboardInterrupt:
        print("\nGoodbye.")

if __name__ == "__main__":
    main()
