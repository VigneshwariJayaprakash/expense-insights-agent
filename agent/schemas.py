"""
Pydantic schema models for type-safe transaction ingestion.
Enforces 100% validation between CSV input and LLM reasoning layers.
"""

from datetime import date
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator
import uuid


class TransactionType(str, Enum):
    PURCHASE = "Purchase"
    REFUND = "Refund"


class TransactionStatus(str, Enum):
    SETTLED = "Settled"
    PENDING = "Pending"


class MerchantCategory(str, Enum):
    TRAVEL = "Travel"
    DINING = "Dining"
    OFFICE_SUPPLIES = "Office Supplies"
    SOFTWARE = "Software"
    ADVERTISING = "Advertising"
    UTILITIES = "Utilities"
    HEALTHCARE = "Healthcare"
    ENTERTAINMENT = "Entertainment"
    RETAIL = "Retail"
    FINANCE = "Finance"


class Quarter(str, Enum):
    Q1 = "Q1"
    Q2 = "Q2"
    Q3 = "Q3"
    Q4 = "Q4"


class Transaction(BaseModel):
    """Validated Amex transaction record."""

    transaction_id: str = Field(..., description="Unique transaction UUID")
    account_id: str = Field(..., description="Amex account identifier")
    cardholder_name: str = Field(..., min_length=2, max_length=100)
    transaction_date: date
    merchant_name: str = Field(..., min_length=1, max_length=200)
    merchant_category: MerchantCategory
    amount_usd: float = Field(..., gt=-50000, lt=500000)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    transaction_type: TransactionType
    status: TransactionStatus
    is_flagged: bool = Field(default=False)
    city: str
    state: str = Field(..., min_length=2, max_length=2)
    country: str = Field(default="USA")
    quarter: Quarter
    month: str

    @field_validator("transaction_id")
    @classmethod
    def validate_uuid(cls, v: str) -> str:
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError(f"transaction_id must be a valid UUID, got: {v}")
        return v

    @field_validator("amount_usd")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        return round(v, 2)

    @model_validator(mode="after")
    def validate_refund_amount(self) -> "Transaction":
        if self.transaction_type == TransactionType.REFUND and self.amount_usd > 0:
            self.amount_usd = -abs(self.amount_usd)
        return self

    def to_embedding_text(self) -> str:
        """Convert transaction to text for vector embedding."""
        return (
            f"Transaction {self.transaction_id}: {self.cardholder_name} "
            f"spent ${self.amount_usd:.2f} at {self.merchant_name} "
            f"({self.merchant_category.value}) on {self.transaction_date} "
            f"in {self.city}, {self.state}. "
            f"Status: {self.status.value}. Quarter: {self.quarter.value}. "
            f"{'⚠️ FLAGGED as anomaly.' if self.is_flagged else ''}"
        )

    def to_summary_dict(self) -> dict:
        """Compact dict for LLM context injection."""
        return {
            "id": self.transaction_id[:8],
            "date": str(self.transaction_date),
            "merchant": self.merchant_name,
            "category": self.merchant_category.value,
            "amount": self.amount_usd,
            "flagged": self.is_flagged,
            "cardholder": self.cardholder_name,
        }


class TransactionBatch(BaseModel):
    """Validated batch of transactions for bulk ingestion."""

    transactions: list[Transaction]
    source_file: Optional[str] = None

    @property
    def total_spend(self) -> float:
        return round(sum(t.amount_usd for t in self.transactions if t.amount_usd > 0), 2)

    @property
    def flagged_count(self) -> int:
        return sum(1 for t in self.transactions if t.is_flagged)

    @property
    def category_totals(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for t in self.transactions:
            if t.amount_usd > 0:
                key = t.merchant_category.value
                totals[key] = round(totals.get(key, 0) + t.amount_usd, 2)
        return dict(sorted(totals.items(), key=lambda x: x[1], reverse=True))


class AgentQuery(BaseModel):
    """Validated user query to the agent."""

    question: str = Field(..., min_length=3, max_length=1000)
    account_id: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    top_k: int = Field(default=10, ge=1, le=50)


class AgentResponse(BaseModel):
    """Structured agent response."""

    answer: str
    sources: list[dict] = Field(default_factory=list)
    tool_used: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    flagged_transactions: list[str] = Field(default_factory=list)
