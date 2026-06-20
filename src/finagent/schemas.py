"""Typed request and response models shared across the agent."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class RiskTolerance(StrEnum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class Holding(BaseModel):
    ticker: str = Field(description="Public market ticker symbol")
    value: float = Field(gt=0, description="Current market value of this holding")

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized or len(normalized) > 15:
            raise ValueError("ticker must contain between 1 and 15 characters")
        allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^=")
        if any(character not in allowed for character in normalized):
            raise ValueError("ticker contains unsupported characters")
        return normalized


class UserProfile(BaseModel):
    user_id: str
    monthly_income: float = Field(default=0, ge=0)
    monthly_expenses: float = Field(default=0, ge=0)
    liquid_savings: float = Field(default=0, ge=0)
    high_interest_debt: float = Field(default=0, ge=0)
    debt_apr: float = Field(default=0, ge=0, le=1)
    risk_tolerance: RiskTolerance = RiskTolerance.MODERATE
    horizon_years: int = Field(default=10, ge=1, le=80)


class GoalProjectionInput(BaseModel):
    goal_name: str
    target_amount: float = Field(gt=0)
    current_savings: float = Field(default=0, ge=0)
    years: float = Field(gt=0, le=80)
    expected_annual_return: float = Field(default=0.05, ge=-0.5, le=0.5)
    annual_inflation: float = Field(default=0.025, ge=0, le=0.25)


class SavingsPlanInput(BaseModel):
    monthly_income: float = Field(gt=0)
    monthly_expenses: float = Field(ge=0)
    liquid_savings: float = Field(default=0, ge=0)
    high_interest_debt: float = Field(default=0, ge=0)
    debt_apr: float = Field(default=0, ge=0, le=1)

