from pathlib import Path
import os

# Root paths
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
INDEX_DIR = DATA_DIR / "index"
MEMORY_DIR = DATA_DIR / "memory"
EVAL_DIR = DATA_DIR / "eval"
PROMPTS_DIR = BASE_DIR / "prompts"
LOGS_DIR = BASE_DIR / "logs"

# Local data files
ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"
TICKETS_FILE = DATA_DIR / "tickets.json"
LEDGER_FILE = DATA_DIR / "ledger.json"
AUDIT_LOG_FILE = LOGS_DIR / "audit.jsonl"
POLICY_CACHE_DB = INDEX_DIR / "policy_cache.db"

# Models & API
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
SMALL_MODEL = os.getenv("SMALL_MODEL", "gpt-4o-mini")
LARGE_MODEL = os.getenv("LARGE_MODEL", "gpt-4o")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

# Budgets & Thresholds
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_SCHEMA_RETRIES = int(os.getenv("MAX_SCHEMA_RETRIES", "2"))
TOKEN_BUDGET_CONTEXT = int(os.getenv("TOKEN_BUDGET_CONTEXT", "4000"))
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
RAG_TOP_K_HYBRID = int(os.getenv("RAG_TOP_K_HYBRID", "20"))
RAG_TOP_K_RERANK = int(os.getenv("RAG_TOP_K_RERANK", "3"))
