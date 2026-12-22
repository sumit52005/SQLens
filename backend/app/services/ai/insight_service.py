import logging
from typing import Dict, Any, Optional, List
from app.schemas.ai import AIInsightResult, IntentAnalysis, QueryResultColumn
from app.services.ai.base_provider import BaseAIProvider
from app.services.ai.gemini_provider import GeminiProvider

logger = logging.getLogger("sqlens.insight_service")

MAX_INSIGHT_ROWS = 50


class InsightService:
    """
    Phase 8 — Insight Service.
    Generates natural-language executive summaries and highlights based ONLY on returned query rows.
    """

    def __init__(self, provider: Optional[BaseAIProvider] = None):
        self.provider = provider or GeminiProvider()

    async def generate_result_insights(
        self,
        question: str,
        columns: List[QueryResultColumn],
        rows: List[Dict[str, Any]],
        intent: Optional[IntentAnalysis] = None
    ) -> AIInsightResult:
        """
        Extracts sample result rows and invokes Gemini to generate data insights.
        """
        if not rows:
            return AIInsightResult(
                summary_insight="The query executed successfully, but returned no matching data rows to analyze.",
                key_highlights=[]
            )

        col_names = [c.name for c in columns]
        intent_summary = intent.summary if intent else f"Query for question: {question}"

        # Slice sample rows to MAX_INSIGHT_ROWS (50) to keep LLM context light
        sample_rows = rows[:MAX_INSIGHT_ROWS]

        try:
            insight_res = await self.provider.generate_insights(
                question=question,
                intent_summary=intent_summary,
                columns=col_names,
                sample_rows=sample_rows
            )
            # If provider returned empty highlights, build fallback highlights from data
            if not insight_res.key_highlights and rows:
                insight_res.key_highlights = self._generate_fallback_highlights(col_names, rows)
            return insight_res
        except Exception as e:
            logger.error(f"Insight generation fallback triggered due to error: {e}")
            fallback_highlights = self._generate_fallback_highlights(col_names, rows)
            first_row_desc = ", ".join(f"{k}: {v}" for k, v in list(rows[0].items())[:3])
            return AIInsightResult(
                summary_insight=f"Returned {len(rows)} matching record{'s' if len(rows) != 1 else ''}. Top record: {first_row_desc}.",
                key_highlights=fallback_highlights
            )

    def _generate_fallback_highlights(self, col_names: List[str], rows: List[Dict[str, Any]]) -> List[str]:
        """Generates grounded data highlights directly from result rows as an instant fallback."""
        highlights = [f"Total rows retrieved: {len(rows)}"]
        if not rows:
            return highlights

        first_row = rows[0]
        # Find numeric column to highlight top metric
        for col in col_names:
            val = first_row.get(col)
            if isinstance(val, (int, float)):
                highlights.append(f"Top {col}: {val:,}" if isinstance(val, int) else f"Top {col}: {val:.2f}")
                break

        if len(rows) > 1:
            last_row = rows[-1]
            for col in col_names:
                val = last_row.get(col)
                if isinstance(val, (int, float)):
                    highlights.append(f"Min {col} in view: {val:,}" if isinstance(val, int) else f"Min {col} in view: {val:.2f}")
                    break

        return highlights
