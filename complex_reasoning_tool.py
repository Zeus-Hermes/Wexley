"""
Tool for performing deeper analysis or reasoning on provided text context using Gemini.
"""

import logging
import google.generativeai as genai
import asyncio

logger = logging.getLogger(__name__)


class ComplexReasoningTool:
    """Uses a separate Gemini call for in-depth analysis."""

    def __init__(self, api_key: str, model_name: str = 'gemini-2.5-flash'):
        """
        Initializes the tool with the API key and model name.

        Args:
            api_key: The Google AI API key.
            model_name: The Gemini model to use for analysis (e.g., 'gemini-2.5-flash').
        """
        self.api_key = api_key
        self.model_name = model_name
        # Configure a separate client instance if needed, or rely on global config
        # genai.configure(api_key=api_key) # Be cautious if global config is already done
        self.model = genai.GenerativeModel(self.model_name)
        logger.info(f"Complex Reasoning Tool initialized with model: {self.model_name}")

    async def analyze(self, context: str, question: str) -> str:
        """
        Performs analysis on the provided context based on the user's question.

        Args:
            context: The text context to analyze (e.g., previous search results).
            question: The specific question asking for analysis (e.g., "Why does this matter?").

        Returns:
            The generated analysis text, or an error message.
        """
        if not context or not context.strip():
            return "Error: No context provided for analysis, mate. What were we looking at?"
        if not question or not question.strip():
            # Use a default analysis goal if no specific question provided
            question = "Summarize the significance or impact of the following information."

        analysis_prompt = f"""You are an analytical assistant. Based *only* on the provided context below, answer the user's question about its significance or impact. Be concise (3-5 sentences) but insightful.

Context:
---
{context}
---

User's Question: {question}

Your Analysis:"""

        logger.debug(f"Sending analysis prompt to {self.model_name}:\n{analysis_prompt}")

        try:
            # Run the synchronous Gemini call in a thread pool executor
            response = await asyncio.to_thread(
                self.model.generate_content,
                analysis_prompt
            )

            # --- Safely extract text ---
            analysis_text = ""
            if response.candidates:
                if response.candidates[0].content and response.candidates[0].content.parts:
                    part = response.candidates[0].content.parts[0]
                    if hasattr(part, 'text') and part.text:
                        analysis_text = part.text

            if analysis_text:
                logger.info("Analysis generated successfully.")
                logger.debug(f"Analysis result: {analysis_text[:100]}...")
                # Add a prefix indicating the source of the analysis
                return f"Right, based on the info I pulled, here's my take: {analysis_text}"
            else:
                # Check finish reason if available
                finish_reason = getattr(response.candidates[0], 'finish_reason',
                                        'UNKNOWN') if response.candidates else 'UNKNOWN'
                logger.warning(f"Analysis generation produced no text. Finish Reason: {finish_reason}")
                return f"Couldn't quite wrap my head around the 'why' based on the snippets I got (Reason: {finish_reason}). Maybe try asking differently?"


        except Exception as e:
            logger.error(f"Error during complex reasoning analysis: {e}", exc_info=True)
            return f"Bollocks. Hit a snag trying to analyze that: {str(e)}"