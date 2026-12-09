# -*- coding: utf-8 -*-
"""Global configuration: paths, models and hyperparameters.

Set API keys through environment variables for your own environment.
"""
import os


# ---------- Paths ----------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
for _d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------- LexRAG data paths (populated by scripts/download_lexrag.py) ----------
# By default the pipeline reads data/raw/LexRAG; override with the LEXRAG_ROOT
# environment variable if the data live elsewhere.
_DEFAULT_LEXRAG_ROOT = os.path.join(PROJECT_ROOT, "data", "raw", "LexRAG")
LEXRAG_ROOT = os.environ.get("LEXRAG_ROOT", _DEFAULT_LEXRAG_ROOT)
DATASET_PATH = os.path.join(LEXRAG_ROOT, "data", "dataset.json")      # 1,013 dialogues x 5 turns
LAW_LIBRARY_PATH = os.path.join(LEXRAG_ROOT, "data", "law_library.jsonl")  # 17,229 provisions as measured

# ---------- API keys (use environment variables; never hard-code) ----------
# Any OpenAI-compatible endpoint works. For example, Alibaba Cloud Bailian
# (DashScope) in OpenAI-compatible mode:
#   OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
#   OPENAI_API_KEY=sk-xxx (created in the Bailian console)
# Other compatible providers usable with the OpenAI SDK:
#   DeepSeek    https://api.deepseek.com/v1            model deepseek-chat
#   Zhipu GLM   https://open.bigmodel.cn/api/paas/v4   model glm-4-flash (free) / glm-4-plus
#   SiliconFlow https://api.siliconflow.cn/v1          model Qwen/Qwen2.5-7B-Instruct etc. (free tier)
#   Moonshot    https://api.moonshot.cn/v1             model moonshot-v1-8k
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")

# ---------- Model configuration ----------
# Rewriting, generation and judging all use the OpenAI-compatible interface;
# switching provider only requires changing the model name and base URL.
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "qwen-turbo")   # R1/R2 rewriters (high volume, cost-efficient)
GEN_MODEL = os.environ.get("GEN_MODEL", "qwen-plus")            # generator
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen-plus")        # judge
REWRITE_CONCURRENCY = int(os.environ.get("REWRITE_CONCURRENCY", "8"))  # rewriting worker threads

# Embedding model. Two loading modes are supported:
#   A) HuggingFace online (default): direct access from mainland China often
#      times out; set HF_ENDPOINT=https://hf-mirror.com if needed.
#   B) Local directory: run scripts/download_models.py (ModelScope) to fetch
#      the weights into models/ and they are picked up automatically.
# Note: GTE-Qwen2-1.5B-instruct (ModelScope iic build) produced degenerate
# similarities under transformers 5.16 (every sentence pair above 0.86), so
# BAAI/bge-large-zh-v1.5 is used instead: natively supported by
# sentence-transformers, no remote code, reliable for Chinese retrieval.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-large-zh-v1.5")
EMBED_MODEL_LOCAL_DIR = os.environ.get(
    "EMBED_MODEL_LOCAL_DIR",
    os.path.join(PROJECT_ROOT, "models", "bge-large-zh-v1.5"),
)

TOP_K = 10        # number of provisions retrieved
GEN_TOP_N = 5     # number of provisions cited in generation
MAX_TOKENS = 512  # maximum generation length
SEED = 42

# ---------- Experiment scale ----------
PILOT_DIALOGS = 100   # pilot: 100 dialogues (500 queries)
FULL_DIALOGS = 1013   # main experiment: full set

# ---------- Feature computation ----------
COREF_PRONOUNS = set("我你他她它这那该其自己我们你们他们她们它们这些那些谁哪".strip())

# ---------- Router ----------
ROUTER_TYPE = "lr"    # "rule" | "lr" | "xgb"
TEST_RATIO = 0.2      # test fraction for the dialogue-level split