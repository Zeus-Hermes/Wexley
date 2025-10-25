"""
Web search tool for WEXLEY using Tavily.
"""

import logging
from typing import List, Dict
from tavily import TavilyClient

logger = logging.getLogger(__name__)


class WebSearch:
    """Handle web searches using Tavily."""

    def __init__(self, api_key: str):
        """Initialize web search with Tavily API key."""
        self.client = TavilyClient(api_key=api_key)
        logger.info("Web search initialized with Tavily")

    def search(self, query: str, max_results: int = 3) -> List[Dict[str, str]]:
        """
        Search the web.

        Args:
            query: Search query
            max_results: Maximum number of results to return

        Returns:
            List of search results with title, link, and snippet
        """
        try:
            logger.info(f"Searching web for: {query}")

            # Use Tavily search
            response = self.client.search(
                query=query,
                max_results=max_results,
                search_depth="basic"  # "basic" or "advanced"
            )

            results = []
            for result in response.get('results', []):
                results.append({
                    'title': result.get('title', ''),
                    'link': result.get('url', ''),
                    'snippet': result.get('content', '')
                })

            logger.info(f"Found {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"Web search error: {e}")
            return []

    def quick_answer(self, query: str) -> str:
        """
        Get a quick answer using Tavily.

        Args:
            query: Question to answer

        Returns:
            Quick answer text or empty string
        """
        try:
            response = self.client.qna_search(query=query)
            return response or ""

        except Exception as e:
            logger.error(f"Quick answer error: {e}")
            return ""