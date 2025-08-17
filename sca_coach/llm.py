import os
import streamlit as st

try:
    from openai import OpenAI
    OPENAI_READY = True
except Exception:
    OPENAI_READY = False

from .config import SYSTEM_PROMPT, LLM_MODEL

def llm_complete(prompt: str, temperature: float = 0.2, model: str = LLM_MODEL) -> str:
    if not OPENAI_READY or not os.environ.get("OPENAI_API_KEY"): 
        return ""
    try:
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        st.warning(f"LLM call failed, falling back: {e}")
        return ""