import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# MODEL_NAME = "openai/gpt-oss-120b"
import os
import streamlit as st

def get_api_key():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except (KeyError, FileNotFoundError):
            api_key = None

    if not api_key:
        raise ValueError("Groq API key is not configured.")

    return api_key


def generate_response(prompt):
    # api_key = os.getenv("GROQ_API_KEY")
    api_key = get_api_key()

    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment variables.")

    if not prompt or not prompt.strip():
        raise ValueError("Please enter a prompt.")

    client = Groq(api_key=api_key)

    completion = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "Explain technical concepts clearly "
                    "using beginner-friendly language."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.3,
        max_completion_tokens=1024
    )

    response = completion.choices[0].message.content

    return response