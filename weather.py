"""
Weather information via Tomorrow.io API.
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class WeatherTool:
    """Weather information provider."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        logger.info("Weather tool initialized")

    async def get_current(self, location: str = "auto") -> Dict[str, Any]:
        """
        Get current weather.

        Args:
            location: Location string or "auto" for IP-based

        Returns:
            Current weather data
        """
        # TODO: Implement Tomorrow.io API call
        logger.info(f"Getting weather for: {location}")
        return {"ok": True, "data": {"status": "not_implemented"}}
