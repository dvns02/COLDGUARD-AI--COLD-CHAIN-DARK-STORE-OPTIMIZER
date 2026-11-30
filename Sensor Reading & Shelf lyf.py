import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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
