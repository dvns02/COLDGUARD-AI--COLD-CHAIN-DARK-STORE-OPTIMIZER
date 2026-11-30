import sqlite3


def create_tables(db_name="coldguard.db"):
    """Creates SQLite database, tables, and automated SQL trigger."""
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    cursor.executescript("""
    DROP TABLE IF EXISTS system_alerts;
    DROP TABLE IF EXISTS visual_inspections;
    DROP TABLE IF EXISTS sensor_logs;
    DROP TABLE IF EXISTS shipments;

    CREATE TABLE shipments (
        shipment_id TEXT PRIMARY KEY,
        product_name TEXT,
        category TEXT,
        vendor_name TEXT,
        base_shelf_life_hrs INTEGER,
        status TEXT DEFAULT 'ACTIVE'
    );

    CREATE TABLE sensor_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        shipment_id TEXT,
        temperature REAL,
        humidity REAL,
        transit_hours REAL,
        predicted_remaining_hrs REAL,
        logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id)
    );

    CREATE TABLE visual_inspections (
        inspection_id INTEGER PRIMARY KEY AUTOINCREMENT,
        shipment_id TEXT,
        camera_stage TEXT,
        objects_detected INTEGER,
        defect_status TEXT,
        confidence REAL,
        checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id)
    );

    CREATE TABLE system_alerts (
        alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
        shipment_id TEXT,
        alert_type TEXT,
        severity TEXT,
        message TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TRIGGER trg_temp_breach
    AFTER INSERT ON sensor_logs
    FOR EACH ROW
    WHEN NEW.temperature > 8.0
    BEGIN
        INSERT INTO system_alerts (shipment_id, alert_type, severity, message)
        VALUES (
            NEW.shipment_id,
            'TEMP_BREACH',
            'CRITICAL',
            'Temperature reached ' || NEW.temperature || '°C. Batch Quarantined!'
        );
        UPDATE shipments SET status = 'QUARANTINED' WHERE shipment_id = NEW.shipment_id;
    END;
    """)

    conn.commit()
    conn.close()
    print("✅ SQL Tables & Triggers created successfully!")


def insert_sample_shipments(db_name="coldguard.db"):
    """Inserts initial sample shipments into the database."""
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    batches = [
        ("BATCH-101", "Full Cream Milk (500ml)", "Dairy", "FreshMove Logistics", 72, "ACTIVE"),
        ("BATCH-102", "Greek Yogurt Cups", "Dairy", "RapidCold Cargo", 120, "ACTIVE"),
        ("BATCH-103", "Insulin Vials Box", "Pharma", "MediTrans Express", 240, "ACTIVE"),
        ("BATCH-104", "Fresh Paneer Blocks", "Dairy", "Apex Fleet", 96, "ACTIVE")
    ]

    cursor.executemany("INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?)", batches)
    conn.commit()
    conn.close()
    print("✅ Sample shipments inserted successfully!")


if __name__ == "__main__":
    create_tables()
    insert_sample_shipments()
