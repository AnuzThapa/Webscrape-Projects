import os, json, asyncio
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    CacheMode,
    LLMConfig
)

from crawl4ai.extraction_strategy import LLMExtractionStrategy

load_dotenv()

URL_TO_SCRAPE="https://web.lmarena.ai/leaderboard/"

class Model(BaseModel):
    rank: int = Field(..., description="Position in the list")
    model_name: str
    score: float
    ci: float
    votes: int
    org: str
    license: str

INSTRUCTION_TO_LLM = """
You are given a LLM leaderboard page. 
Return an array of model objects (rank, model, score, 95% CI, Votes, Org, License). 
For model name, extract the complete name e.g. Claude 3.7 Sonnet (20250219) instead of just "Anthropic"
Return **only** valid JSON matching the schema – no markdown.
"""


llm_cfg = LLMConfig(
    provider="ollama/llama3.2:latest",          # ✅ include model in the provider string
    # base_url="https://api.deepseek.com/v1"
)

llm_strategy = LLMExtractionStrategy(
    llm_config=llm_cfg,
    schema=Model.model_json_schema(),      
    extraction_type="schema",
    instruction=INSTRUCTION_TO_LLM,
    chunk_token_threshold=1000,
    apply_chunking=True, overlap_rate=0.0,
    input_format="markdown",
)

crawl_cfg = CrawlerRunConfig(
    extraction_strategy=llm_strategy,
    cache_mode=CacheMode.DISABLED,
    remove_overlay_elements=True,
    exclude_external_links=True,
)
browser_cfg = BrowserConfig(headless=True, verbose=True, text_mode=True)
async def main():
    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        result = await crawler.arun(URL_TO_SCRAPE, config=crawl_cfg)

        if result.success:
            data = json.loads(result.extracted_content)
            print("✅ extracted", len(data), "items")
            for p in data[:10]: print(p)
        else:
            print("❌ error:", result.error_message)
            print(llm_strategy.show_usage())   # token cost insight


if __name__ == "__main__":
    asyncio.run(main())