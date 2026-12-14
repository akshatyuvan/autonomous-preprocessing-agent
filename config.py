"""
config.py — Central configuration loaded from environment variables.
Never hardcode API keys or paths. Always use this module.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env file if present

# LLM
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
# Which endpoint serves the LLM: "ollama" = local Llama 3.2 3B (free, offline);
# "openai" = OpenAI API (paid credits). Swapping provider is a .env change, never a code change.
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
# Ollama serves an OpenAI-compatible API locally: free, offline, no quota.
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# ChromaDB
CHROMA_HOST: str = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "data_quality_patterns")

# Agent behaviour
MAX_CRITIC_ROUNDS: int = int(os.getenv("MAX_CRITIC_ROUNDS", "3"))

# Feed retrieved labelled cases into the Critic prompt (Step 6). Off by default:
# building the store downloads an embedding model on first use.
CRITIC_RETRIEVAL: bool = os.getenv("CRITIC_RETRIEVAL", "false").strip().lower() == "true"
# Ollama model name of the fine-tuned Critic (e.g. "critic-ft"). Empty = the prompted
# baseline (OLLAMA_MODEL + tool calling). Setting it also turns retrieval OFF for the
# Critic, because retrieval measurably hurt the fine-tuned model (1.00 -> 0.86, p=0.0001).
CRITIC_MODEL: str = os.getenv("CRITIC_MODEL", "").strip()
# Which past cases the Critic sees: off | hybrid (Step 6: text similarity) | corrective
# (Part A: hybrid + label-blind relevance gate). Empty = CRITIC_RETRIEVAL alias
# (true -> hybrid, false -> off), so existing .env files keep working.
CRITIC_RETRIEVAL_MODE: str = os.getenv("CRITIC_RETRIEVAL_MODE", "").strip().lower()
# WHEN to search: always (today's behaviour) | rule (code, by uncertainty) | llm (agentic).
CRITIC_ROUTER: str = os.getenv("CRITIC_ROUTER", "always").strip().lower()
# Which past cases retrieval searches: train (the frozen 300; evaluation always uses this)
# or live (train + human-verified cases from data/case_store/verified.jsonl).
CASE_STORE: str = os.getenv("CASE_STORE", "live").strip().lower()
CASE_STORE_DIR: str = os.getenv("CASE_STORE_DIR", "data/case_store")

# Paths
DATA_DIR: str = os.getenv("DATA_DIR", "data")
RAW_DIR: str = f"{DATA_DIR}/raw"
CLEANED_DIR: str = f"{DATA_DIR}/cleaned"
CORRUPTED_DIR: str = f"{DATA_DIR}/corrupted"
