"""datseekr (WebScout): open-source web research. Real search + scraping + structured extraction.

The LLM plans and reads pages; every value in the output must be found on a scraped page.
"""

from .client import WebScout
from .recipes import Recipe, list_recipes, register_recipe
from .llm import BaseLLM, OllamaLLM, OpenAICompatibleLLM
from .schemas.models import FieldSpec, ResearchPlan, Source
from .schemas.result import ResearchResult

# Shortcuts: datseekr.scrape("any question", mode="autonomous") == WebScout.scrape(...)
scrape = WebScout.scrape
ascrape = WebScout.ascrape

__version__ = "0.1.0"
__all__ = ["WebScout", "ResearchResult", "ResearchPlan", "FieldSpec", "Source", "BaseLLM", "OllamaLLM",
           "OpenAICompatibleLLM", "Recipe", "list_recipes", "register_recipe", "__version__", "scrape", "ascrape"]
