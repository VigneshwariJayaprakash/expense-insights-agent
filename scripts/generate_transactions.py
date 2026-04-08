"""
Mock Amex-style transaction data generator.
Produces 50K+ realistic financial records for agent testing.
"""

import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

MERCHANT_CATEGORIES = {
    "Travel": ["Delta Airlines", "United Airlines", "Marriott Hotels", "Hilton", "Airbnb", "Hertz", "Uber"],
    "Dining": ["Chipotle", "Starbucks", "McDonald's", "Cheesecake Factory", "DoorDash", "Grubhub"],
    "Office Supplies": ["Staples", "Office Depot", "Amazon Business", "Best Buy"],
    "Software": ["AWS", "Microsoft 365", "Slack", "Zoom", "GitHub", "Figma", "Notion"],
    "Advertising": ["Google Ads", "Meta Ads", "LinkedIn Ads", "Twitter Ads"],
    "Utilities": ["AT&T", "Verizon", "Comcast Business", "WeWork"],
    "Healthcare": ["CVS Pharmacy", "Walgreens", "UnitedHealth", "Delta Dental"],
    "Entertainment": ["Netflix", "Spotify", "AMC Theatres", "Ticketmaster"],
    "Retail": ["Amazon", "Target", "Walmart", "Costco"],
    "Finance": ["PayPal", "Stripe", "Square", "Brex"],
}

ACCOUNT_IDS = [f"AMEX-{str(uuid.uuid4())[:8].upper()}" for _ in range(20)]
CARDHOLDERS = [
    "Alice Johnson", "Bob Smith", "Carol White", "David Lee",
    "Emma Davis", "Frank Miller", "Grace Wilson", "Henry Moore",
    "Iris Taylor", "Jack Anderson", "Karen Thomas", "Liam Jackson",
    "Mia Harris", "Noah Martin", "Olivia Garcia", "Paul Martinez",
    "Quinn Robinson", "Rachel Clark", "Sam Rodriguez", "Tina Lewis",
]

ANOMALY_ACCOUNTS = random.sample(ACCOUNT_IDS, 4)  # Accounts with anomalous spend


def generate_amount(category: str, is_anomaly: bool = False) -> float:
    ranges = {
        "Travel": (200, 3000),
        "Dining": (10, 250),
        "Office Supplies": (20, 500),
        "Software": (10, 2000),
        "Advertising": (100, 10000),
        "Utilities": (50, 1500),
        "Healthcare": (15, 800),
        "Entertainment": (10, 200),
        "Retail": (25, 1500),
        "Finance": (5, 5000),
    }
    low, high = ranges.get(category, (10, 1000))
    amount = random.uniform(low, high)
    if is_anomaly:
        amount *= random.uniform(3, 8)  # Spike anomaly
    return round(amount, 2)


def generate_transactions(num_records: int = 52000) -> list[dict]:
    transactions = []
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)
    delta = end_date - start_date

    for i in range(num_records):
        account_id = random.choice(ACCOUNT_IDS)
        cardholder = CARDHOLDERS[ACCOUNT_IDS.index(account_id)]
        category = random.choice(list(MERCHANT_CATEGORIES.keys()))
        merchant = random.choice(MERCHANT_CATEGORIES[category])
        is_anomaly = account_id in ANOMALY_ACCOUNTS and random.random() < 0.08

        txn_date = start_date + timedelta(days=random.randint(0, delta.days))

        transactions.append({
            "transaction_id": str(uuid.uuid4()),
            "account_id": account_id,
            "cardholder_name": cardholder,
            "transaction_date": txn_date.strftime("%Y-%m-%d"),
            "merchant_name": merchant,
            "merchant_category": category,
            "amount_usd": generate_amount(category, is_anomaly),
            "currency": "USD",
            "transaction_type": random.choice(["Purchase", "Purchase", "Purchase", "Refund"]),
            "status": random.choice(["Settled", "Settled", "Settled", "Pending"]),
            "is_flagged": is_anomaly,
            "city": random.choice(["New York", "San Francisco", "Chicago", "Austin", "Seattle", "Phoenix"]),
            "state": random.choice(["NY", "CA", "IL", "TX", "WA", "AZ"]),
            "country": "USA",
            "quarter": f"Q{(txn_date.month - 1) // 3 + 1}",
            "month": txn_date.strftime("%B"),
        })

    return transactions


def main():
    output_path = Path(__file__).parent.parent / "data" / "transactions.csv"
    output_path.parent.mkdir(exist_ok=True)

    print("Generating 52,000 mock Amex transactions...")
    transactions = generate_transactions(52000)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=transactions[0].keys())
        writer.writeheader()
        writer.writerows(transactions)

    print(f"✅ Generated {len(transactions):,} transactions → {output_path}")
    print(f"   Flagged anomalies: {sum(1 for t in transactions if t['is_flagged']):,}")


if __name__ == "__main__":
    main()
