from pathlib import Path
import os

from dotenv import load_dotenv

# 1. Locate project root (master_thesis)
# __file__ = .../src/invoice_agent/config.py
ROOT_DIR = Path(__file__).resolve().parents[2]  # go up: config.py → invoice_agent → src → master_thesis

# 2. Load .env from root
load_dotenv(ROOT_DIR / ".env")

# 3. Read env vars
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Optional sanity check (you can remove or keep)
if OPENAI_API_KEY is None:
    raise RuntimeError("OPENAI_API_KEY not set in .env or environment")

# 4. Other config values
SCRATCHPAD_MAX_N = 3
#DEFAULT_MODEL = "openai:gpt-4o"  # or whatever you use in AISuite
DEFAULT_MODEL = "gpt-4o"
# 5. Debug with LangSmith

#OPENAI_API_KEY=<your-openai-api-key>
