"""
config.py
---------
Centralizes all configuration: environment variables, API keys, and
LLM construction. Every other module asks THIS file for an LLM instance
instead of building one itself, so provider-switching logic lives in
exactly one place.
"""

import os
from dotenv import load_dotenv

# Load variables from a local .env file (if present) into the process env.
# This does nothing on Streamlit Cloud, where you instead set secrets in
# the dashboard -- see app.py for how those get mapped to env vars too.
load_dotenv()


class Settings:
    """Simple settings holder read from environment variables."""

    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # Default models. Both providers offer generous free tiers.
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GOOGLE_MODEL: str = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")


settings = Settings()


def get_llm(provider: str, api_key: str | None = None, temperature: float = 0.3):
    """
    Build and return a chat LLM instance.

    Parameters
    ----------
    provider : "groq" or "google"
    api_key  : overrides the key loaded from .env (used when the Streamlit
                sidebar lets the user paste their own key at runtime)
    temperature : creativity/randomness of the model's output

    Returns
    -------
    A LangChain chat model instance implementing .invoke() / used as a
    graph node, ready to be used anywhere in the app.
    """
    provider = provider.lower().strip()

    if provider == "groq":
        from langchain_groq import ChatGroq

        key = api_key or settings.GROQ_API_KEY
        if not key:
            raise ValueError(
                "No Groq API key found. Set GROQ_API_KEY in your .env file "
                "or paste it into the sidebar."
            )
        return ChatGroq(
            model=settings.GROQ_MODEL,
            temperature=temperature,
            api_key=key,
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = api_key or settings.GOOGLE_API_KEY
        if not key:
            raise ValueError(
                "No Google API key found. Set GOOGLE_API_KEY in your .env file "
                "or paste it into the sidebar."
            )
        return ChatGoogleGenerativeAI(
            model=settings.GOOGLE_MODEL,
            temperature=temperature,
            google_api_key=key,
        )

    raise ValueError(f"Unknown provider '{provider}'. Use 'groq' or 'google'.")