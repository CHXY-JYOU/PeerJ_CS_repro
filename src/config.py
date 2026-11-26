# -*- coding: utf-8 -*-
"""全局配置：路径、模型、超参。按实际环境修改 API_KEY 等。"""
import os


# ---------- 路径 ----------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
for _d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------- LexRAG 数据路径（由 scripts/download_lexrag.py 下载） ----------
# 仓库默认读取 data/raw/LexRAG；如数据放在别处，用环境变量 LEXRAG_ROOT 覆盖。
_DEFAULT_LEXRAG_ROOT = os.path.join(PROJECT_ROOT, "data", "raw", "LexRAG")
LEXRAG_ROOT = os.environ.get("LEXRAG_ROOT", _DEFAULT_LEXRAG_ROOT)
DATASET_PATH = os.path.join(LEXRAG_ROOT, "data", "dataset.json")      # 1,013 对话 × 5 轮
LAW_LIBRARY_PATH = os.path.join(LEXRAG_ROOT, "data", "law_library.jsonl")  # 实测 17,229 条

# ---------- API 密钥（用环境变量，勿硬编码提交） ----------
# 国内可走阿里云百炼 DashScope 的 OpenAI 兼容模式：
#   OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
#   OPENAI_API_KEY=sk-xxx（百炼控制台创建）
# 其他兼容平台备选（OpenAI SDK 直接可用）：
#   DeepSeek    https://api.deepseek.com/v1           模型 deepseek-chat
#   智谱 GLM    https://open.bigmodel.cn/api/paas/v4  模型 glm-4-flash(免费)/glm-4-plus
#   硅基流动    https://api.siliconflow.cn/v1         模型 Qwen/Qwen2.5-7B-Instruct 等（有免费档）
#   Moonshot    https://api.moonshot.cn/v1            模型 moonshot-v1-8k
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")

# ---------- 模型配置 ----------
# 改写/生成/裁判统一走 OpenAI 兼容接口；换平台只需改模型名与 base_url
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "qwen-turbo")   # R1/R2 改写器（量大批量，turbo 性价比最高）
GEN_MODEL = os.environ.get("GEN_MODEL", "qwen-plus")            # 生成器
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen-plus")        # 裁判
REWRITE_CONCURRENCY = int(os.environ.get("REWRITE_CONCURRENCY", "8"))  # 改写并发线程数

# 嵌入模型：存在两种加载方式
#   A) HuggingFace 在线（默认）：大陆直连常超时，可设环境变量 HF_ENDPOINT=https://hf-mirror.com
#   B) 本地目录：先跑 scripts/download_models.py 用 ModelScope 下载到 models/ 后自动命中
# 注：GTE-Qwen2-1.5B-instruct（ModelScope iic 版）在 transformers 5.16 下语义错乱（所有句子相似度>0.86），
#     已切换为 BAAI/bge-large-zh-v1.5（官方 ST 原生支持、无 remote code、中文检索可靠）
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-large-zh-v1.5")
EMBED_MODEL_LOCAL_DIR = os.environ.get(
    "EMBED_MODEL_LOCAL_DIR",
    os.path.join(PROJECT_ROOT, "models", "bge-large-zh-v1.5"),
)

TOP_K = 10        # 检索返回条数
GEN_TOP_N = 5     # 生成引用条数
MAX_TOKENS = 512  # 生成长度上限
SEED = 42

# ---------- 实验档位 ----------
PILOT_DIALOGS = 100   # Pilot：100 段对话（500 条查询）
FULL_DIALOGS = 1013   # 主实验：全量

# ---------- 属性计算 ----------
COREF_PRONOUNS = set("我你他她它这那该其自己我们你们他们她们它们这些那些谁哪".strip())

# ---------- 决策器 ----------
ROUTER_TYPE = "lr"    # "rule" | "lr" | "xgb"
TEST_RATIO = 0.2      # 对话级划分测试比例
