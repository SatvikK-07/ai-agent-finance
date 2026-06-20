"""Adapters for external market and financial news data."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import pandas as pd
import yfinance as yf


class MarketDataError(RuntimeError):
    """Raised when live market data cannot be retrieved."""


POSITIVE_WORDS = {
    "beat",
    "beats",
    "growth",
    "gain",
    "gains",
    "record",
    "surge",
    "upgrade",
    "profit",
    "strong",
    "bullish",
    "outperform",
}
NEGATIVE_WORDS = {
    "miss",
    "misses",
    "loss",
    "losses",
    "fall",
    "falls",
    "drop",
    "downgrade",
    "weak",
    "lawsuit",
    "risk",
    "bearish",
    "underperform",
    "cut",
}


def _sentiment(text: str) -> tuple[str, float]:
    words = {word.strip(".,:;!?()[]{}'\"").lower() for word in text.split()}
    score = len(words & POSITIVE_WORDS) - len(words & NEGATIVE_WORDS)
    label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
    normalized = max(-1.0, min(1.0, score / 3))
    return label, round(normalized, 2)


class YahooMarketData:
    """Small, replaceable yfinance adapter."""

    @staticmethod
    @lru_cache(maxsize=64)
    def price_history(tickers: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
        if not tickers:
            raise ValueError("At least one ticker is required")
        try:
            frame = yf.download(
                list(tickers),
                period=period,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            raise MarketDataError(f"Market data request failed: {exc}") from exc
        if frame.empty:
            raise MarketDataError("No market data was returned")

        close = frame["Close"] if "Close" in frame else frame
        if isinstance(close, pd.Series):
            close = close.to_frame(name=tickers[0])
        close.columns = [str(column).upper() for column in close.columns]
        return close.sort_index()

    @staticmethod
    def snapshots(tickers: list[str]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for ticker in tickers:
            symbol = ticker.strip().upper()
            try:
                history = YahooMarketData.price_history((symbol,), "1y")[symbol].dropna()
                if len(history) < 2:
                    raise MarketDataError("Insufficient history")
                latest = float(history.iloc[-1])
                previous = float(history.iloc[-2])
                daily_change = latest / previous - 1
                returns = history.pct_change().dropna()
                results[symbol] = {
                    "price": round(latest, 2),
                    "daily_change_pct": round(daily_change * 100, 2),
                    "52_week_low": round(float(history.min()), 2),
                    "52_week_high": round(float(history.max()), 2),
                    "annualized_volatility_pct": round(float(returns.std() * (252**0.5) * 100), 2),
                    "currency_note": "Currency is the listing currency.",
                    "source": f"https://finance.yahoo.com/quote/{symbol}",
                }
            except Exception as exc:
                results[symbol] = {"error": str(exc)}
        return {
            "as_of": datetime.now(UTC).isoformat(),
            "provider": "Yahoo Finance via yfinance",
            "snapshots": results,
        }

    @staticmethod
    def news(tickers: list[str], limit: int = 5) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for ticker in tickers:
            try:
                raw_news = yf.Ticker(ticker).news or []
            except Exception as exc:
                items.append({"ticker": ticker, "error": str(exc)})
                continue
            for raw_item in raw_news[:limit]:
                content = raw_item.get("content", raw_item)
                title = content.get("title", "Untitled")
                summary = content.get("summary", content.get("description", ""))
                canonical = content.get("canonicalUrl", {})
                url = canonical.get("url") if isinstance(canonical, dict) else canonical
                label, score = _sentiment(f"{title} {summary}")
                items.append(
                    {
                        "ticker": ticker,
                        "title": title,
                        "summary": summary[:500],
                        "url": url,
                        "sentiment": label,
                        "sentiment_score": score,
                    }
                )
        scored = [item["sentiment_score"] for item in items if "sentiment_score" in item]
        overall = sum(scored) / len(scored) if scored else 0
        return {
            "as_of": datetime.now(UTC).isoformat(),
            "provider": "Yahoo Finance news",
            "overall_sentiment_score": round(overall, 2),
            "methodology": "Transparent keyword sentiment; use as a triage signal, not a forecast.",
            "items": items,
        }

