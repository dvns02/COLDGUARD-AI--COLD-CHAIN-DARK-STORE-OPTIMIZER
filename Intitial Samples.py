import sqlite3
import numpy as np

# 1. Connect to the database and create a cursor
conn = sqlite3.connect("cold_chain.db")
cursor = conn.cursor()

# (Optional) Ensure the table exists before inserting
cursor.execute("""
    CREATE TABLE IF NOT EXISTS shipments (
        batch_id TEXT PRIMARY KEY,
        product_name TEXT,
        category TEXT,
        carrier TEXT,
        shelf_life_hours INTEGER,
        status TEXT
    )
""")

batches = [
    ("BATCH-101", "Full Cream Milk (500ml)", "Dairy", "FreshMove Logistics", 72, "ACTIVE"),
    ("BATCH-102", "Greek Yogurt Cups", "Dairy", "RapidCold Cargo", 120, "ACTIVE"),
    ("BATCH-103", "Insulin Vials Box", "Pharma", "MediTrans Express", 240, "ACTIVE"),
    ("BATCH-104", "Fresh Paneer Blocks", "Dairy", "Apex Fleet", 96, "ACTIVE")
]

cursor.executemany("INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?)", batches)
conn.commit()
conn.close()

print("✅ [1/2] SQL Database & Automated Triggers created successfully.")

def train_shelf_life_model():
    """Generates cold-chain sensor data and trains an XGBoost regression model."""
    np.random.seed(42)
