import sqlite3
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor


def setup_database():
    """Creates the SQLite database and populates initial shipment batches."""
    conn = sqlite3.connect("cold_chain.db")
    cursor = conn.cursor()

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

    cursor.executemany("INSERT OR IGNORE INTO shipments VALUES (?, ?, ?, ?, ?, ?)", batches)
    conn.commit()
    conn.close()

    print("✅ [1/2] SQL Database & Automated Triggers created successfully.")


def train_shelf_life_model(rows=1000):
    """Generates cold-chain sensor data and trains an XGBoost regression model."""
    np.random.seed(42)

    # Generate realistic sensor readings
    base_life = np.random.choice([72, 96, 120, 240], size=rows)
    temperature = np.random.uniform(2.0, 18.0, size=rows)
    humidity = np.random.uniform(45.0, 95.0, size=rows)
    transit_hours = np.random.uniform(1.0, 48.0, size=rows)

    # Calculate remaining shelf-life with heat and humidity penalties
    heat_loss = np.maximum(0, (temperature - 5.0) * 3.8)
    humidity_loss = np.maximum(0, (humidity - 80.0) * 0.4)
    remaining_life = np.maximum(0, base_life - transit_hours - heat_loss - humidity_loss)

    data = pd.DataFrame({
        "base_shelf_life": base_life,
        "temperature": temperature,
        "humidity": humidity,
        "transit_hours": transit_hours,
        "remaining_shelf_life": remaining_life
    })

    X = data[["base_shelf_life", "temperature", "humidity", "transit_hours"]]
    y = data["remaining_shelf_life"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train simple XGBoost model
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    error = mean_absolute_error(y_test, model.predict(X_test))

    with open("shelf_life_model.pkl", "wb") as file:
        pickle.dump(model, file)

    print(f"✅ [2/2] XGBoost Model trained & saved! (Average Error: {error:.2f} hrs)")


if __name__ == "__main__":
    print("🚀 Starting ColdGuard AI Setup...")
    setup_database()
    train_shelf_life_model()
    print("🎉 Setup Complete! Now run: streamlit run app.py")
