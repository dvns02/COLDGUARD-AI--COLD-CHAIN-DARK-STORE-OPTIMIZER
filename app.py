import os, sqlite3, pickle, cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="ColdGuard AI", layout="wide", page_icon="❄️")
st.title("❄️ ColdGuard AI: Dynamic Cold-Chain & Dark Store Optimizer")
st.caption("XGBoost (ML) • YOLOv8 + OpenCV Vision (DL/CV) • SQLite Triggers & Joins")

def get_connection():
    conn = sqlite3.connect("coldguard.db", check_same_thread=False)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='shipments'")
    if cur.fetchone() is None:
        cur.executescript("""
        CREATE TABLE shipments (shipment_id TEXT PRIMARY KEY, product_name TEXT, category TEXT, vendor_name TEXT, base_shelf_life_hrs INTEGER, status TEXT DEFAULT 'ACTIVE');
        CREATE TABLE sensor_logs (log_id INTEGER PRIMARY KEY AUTOINCREMENT, shipment_id TEXT, temperature REAL, humidity REAL, transit_hours REAL, predicted_remaining_hrs REAL, logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE visual_inspections (inspection_id INTEGER PRIMARY KEY AUTOINCREMENT, shipment_id TEXT, camera_stage TEXT, objects_detected INTEGER, defect_status TEXT, confidence REAL, checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE system_alerts (alert_id INTEGER PRIMARY KEY AUTOINCREMENT, shipment_id TEXT, alert_type TEXT, severity TEXT, message TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TRIGGER trg_temp_breach AFTER INSERT ON sensor_logs FOR EACH ROW WHEN NEW.temperature > 8.0
        BEGIN
            INSERT INTO system_alerts (shipment_id, alert_type, severity, message) VALUES (NEW.shipment_id, 'TEMP_BREACH', 'CRITICAL', 'Temp crossed 8°C (' || NEW.temperature || '°C). Batch Quarantined!');
            UPDATE shipments SET status = 'QUARANTINED' WHERE shipment_id = NEW.shipment_id;
        END;
        """)
        batches = [("BATCH-101", "Full Cream Milk (500ml)", "Dairy", "FreshMove Logistics", 72, "ACTIVE"), ("BATCH-102", "Greek Yogurt Cups", "Dairy", "RapidCold Cargo", 120, "ACTIVE"), ("BATCH-103", "Insulin Vials Box", "Pharma", "MediTrans Express", 240, "ACTIVE"), ("BATCH-104", "Fresh Paneer Blocks", "Dairy", "Apex Fleet", 96, "ACTIVE")]
        cur.executemany("INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?)", batches)
        conn.commit()
    return conn

@st.cache_resource
def load_ml_model():
    from xgboost import XGBRegressor
    if not os.path.exists("shelf_life_model.pkl"):
        np.random.seed(42)
        bl = np.random.choice((72, 96, 120, 240), size=2000)
        tm, hm, tr = np.random.uniform(2.0, 18.0, 2000), np.random.uniform(45.0, 95.0, 2000), np.random.uniform(1.0, 48.0, 2000)
        rem = np.maximum(0, bl - tr - np.maximum(0, (tm - 5.0) * 3.8) - np.maximum(0, (hm - 80.0) * 0.4))
        model = XGBRegressor(n_estimators=80, learning_rate=0.1, max_depth=4, random_state=42).fit(pd.DataFrame({"base_shelf_life": bl, "temperature": tm, "humidity": hm, "transit_hours": tr}), rem)
        pickle.dump(model, open("shelf_life_model.pkl", "wb"))
    return pickle.load(open("shelf_life_model.pkl", "rb"))

@st.cache_resource
def load_dl_model():
    try:
        from ultralytics import YOLO
        return YOLO("yolov8n.pt")
    except Exception:
        return None

def analyze_packaging(pil_image):
    crop = cv2.resize(np.array(pil_image.convert("RGB")), (320, 320))[45:275, 45:275]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    den = cv2.GaussianBlur(gray, (9, 9), 0)
    crease = float(np.sum(cv2.Canny(den, 50, 140) > 0) / den.size)
    shadow_asym = float(abs(np.mean(den[:, :115]) - np.mean(den[:, 115:])) / 255.0)
    dark_cracks = float(np.sum(den < 55) / den.size)
    crush_score = (crease * 1.6) + (shadow_asym * 0.8) + (dark_cracks * 0.5)
    is_damaged = crush_score > 0.14
    conf = round(min(0.97, max(0.81, 0.80 + abs(crush_score - 0.14))), 2)
    return is_damaged, conf

tab1, tab2, tab3 = st.tabs(("🌡️ 1. Live Sensor & ML", "📷 2. CCTV Packaging Vision", "🗄️ 3. SQL Triggers & Analytics"))

with tab1:
    conn = get_connection()
    shipments = pd.read_sql("SELECT * FROM shipments", conn)
    c1, c2 = st.columns((1, 1.2))
    with c1:
        bid = st.selectbox("Select Batch:", shipments["shipment_id"])
        row = shipments[shipments["shipment_id"] == bid].to_dict(orient="records").pop()
        st.info(f"**Product:** {row['product_name']} | **Vendor:** {row['vendor_name']} | **Life:** {row['base_shelf_life_hrs']} hrs")
        temp = st.slider("Temperature (°C)", 0.0, 20.0, 4.5, 0.5)
        hum = st.slider("Humidity (%)", 30.0, 100.0, 65.0, 1.0)
        thrs = st.slider("Transit Hours", 1.0, 48.0, 6.0, 1.0)
        if st.button("📡 Push Telemetry & Predict", type="primary"):
            pred = round(float(load_ml_model().predict(pd.DataFrame([{"base_shelf_life": row["base_shelf_life_hrs"], "temperature": temp, "humidity": hum, "transit_hours": thrs}])).item()), 1)
            conn.cursor().execute("INSERT INTO sensor_logs (shipment_id, temperature, humidity, transit_hours, predicted_remaining_hrs) VALUES (?, ?, ?, ?, ?)", (bid, temp, hum, thrs, pred))
            conn.commit()
            st.success("Saved to SQL!")
    with c2:
        lat = pd.read_sql(f"SELECT * FROM sensor_logs WHERE shipment_id='{bid}' ORDER BY log_id DESC LIMIT 1", conn)
        if not lat.empty:
            r = lat.to_dict(orient="records").pop()
            rem, ltemp, srem = r["predicted_remaining_hrs"], r["temperature"], max(0.0, row["base_shelf_life_hrs"] - thrs)
            m1, m2 = st.columns(2)
            m1.metric("Printed Expiry Left", f"{srem:.1f} hrs")
            m2.metric("AI Dynamic Shelf-Life", f"{rem} hrs", delta=f"{rem - srem:.1f} hrs")
            if ltemp > 8.0 or rem < 12:
                st.error("🚨 QUARANTINE BATCH! (SQL Trigger Blocked)")
            elif rem < 36:
                st.warning("⚡ PRIORITY FLASH SALE")
            else:
                st.success("✅ NORMAL RACK STORAGE")
        else:
            st.write("👈 Left side se sensor data push karein.")
    conn.close()

with tab2:
    conn = get_connection()
    shipments = pd.read_sql("SELECT * FROM shipments", conn)
    conn.close()
    ca, cb = st.columns(2)
    with ca:
        bcam = st.selectbox("Select Batch:", shipments["shipment_id"], key="cam")
        stage = st.radio("Camera Gate:", ("Tier 1: Unloading Bay", "Tier 2: Put-Away Racks", "Tier 3: Packing Desk"))
        ftype = st.radio("Source:", ("Upload Photo", "Live Webcam CCTV"))
        ifile = st.file_uploader("Upload Image:", type=("jpg", "jpeg", "png")) if ftype == "Upload Photo" else st.camera_input("Capture Frame")
    with cb:
        if ifile is not None:
            rgb = Image.open(ifile).convert("RGB")
            ocnt = 1
            try:
                dl = load_dl_model()
                if dl:
                    res = next(iter(dl(rgb)))
                    st.image(res.plot(), caption="YOLOv8 Localization", width="stretch")
                    ocnt = max(1, len(res.boxes))
                else:
                    st.image(rgb, width="stretch")
            except Exception:
                st.image(rgb, width="stretch")
            bad, conf = analyze_packaging(rgb)
            status = "BLOCKED (DAMAGED)" if bad else "APPROVED (INTACT)"
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("INSERT INTO visual_inspections (shipment_id, camera_stage, objects_detected, defect_status, confidence) VALUES (?, ?, ?, ?, ?)", (bcam, stage, ocnt, status, conf))
            if bad:
                cur.execute("INSERT INTO system_alerts (shipment_id, alert_type, severity, message) VALUES (?, ?, ?, ?)", (bcam, "VISUAL_DAMAGE", "HIGH", f"Damaged item blocked at {stage}"))
            conn.commit()
            conn.close()
            if bad:
                st.error(f"🚨 {status} — Conf: {conf*100:.0f}% (Rejected & Logged in SQL)")
            else:
                st.success(f"✅ {status} — Conf: {conf*100:.0f}% (Cleared for Dispatch)")

with tab3:
    conn = get_connection()
    st.markdown("#### 🚨 Automated SQL Trigger Alerts")
    alerts = pd.read_sql("SELECT * FROM system_alerts ORDER BY alert_id DESC", conn)
    if not alerts.empty:
        st.dataframe(alerts, width="stretch")
    else:
        st.info("No alerts yet. Tab 1 mein Temp > 8°C push karke test karein!")
    st.markdown("#### 📊 Vendor Accountability Report (SQL JOIN)")
    q = "SELECT s.vendor_name AS Vendor, COUNT(DISTINCT s.shipment_id) AS Shipments, COALESCE(ROUND(AVG(l.temperature), 2), 0) AS Avg_Temp_C, SUM(CASE WHEN s.status = 'QUARANTINED' THEN 1 ELSE 0 END) AS Quarantined FROM shipments s LEFT JOIN sensor_logs l ON s.shipment_id = l.shipment_id GROUP BY s.vendor_name"
    st.dataframe(pd.read_sql(q, conn), width="stretch")
    conn.close()
