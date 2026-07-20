"""
Generates a small synthetic energy-infrastructure maintenance-log dataset
and loads it into the SQL database - standing in for the kind of
conventional SQL repository an AI data-understanding layer needs to make
searchable via natural language.

Equipment types (switchgear, circuit breakers, transformers, PLCs) mirror
a typical energy-sector asset maintenance log.
"""
from app.database import SessionLocal, init_db
from app.models import EquipmentLog

SAMPLE_RECORDS = [
    dict(equipment_id="AIS-SW-101", equipment_type="Air Insulated Switchgear", location="Substation A",
         description="Panel reported intermittent overheating on phase B busbar during peak load; thermal camera showed hotspot near breaker connection.",
         status="under_maintenance", last_maintenance_date="2026-05-12"),
    dict(equipment_id="AIS-SW-104", equipment_type="Air Insulated Switchgear", location="Substation A",
         description="Routine inspection found no anomalies. Contact resistance within spec.",
         status="operational", last_maintenance_date="2026-06-01"),
    dict(equipment_id="CB-220-07", equipment_type="Circuit Breaker", location="Substation B",
         description="Operator reported unusual vibration and noise during breaker closing operation; mechanism may need lubrication.",
         status="operational", last_maintenance_date="2026-04-20"),
    dict(equipment_id="CB-220-11", equipment_type="Circuit Breaker", location="Substation B",
         description="Short circuit protection tripped unexpectedly; suspected relay miscalibration causing false trip.",
         status="under_maintenance", last_maintenance_date="2026-07-02"),
    dict(equipment_id="PLC-CTL-3", equipment_type="PLC Controller", location="Control Room 1",
         description="Firmware update required; sensor readings intermittently drop out on input module 2.",
         status="operational", last_maintenance_date="2026-06-15"),
    dict(equipment_id="PLC-CTL-5", equipment_type="PLC Controller", location="Control Room 2",
         description="Calibration drift detected on pressure sensor; recommend recalibration during next scheduled downtime.",
         status="operational", last_maintenance_date="2026-05-28"),
    dict(equipment_id="TRF-11KV-2", equipment_type="Transformer", location="Substation C",
         description="Oil leak detected at base gasket; oil level below minimum threshold, requires immediate attention.",
         status="under_maintenance", last_maintenance_date="2026-07-10"),
    dict(equipment_id="ESB-SUBB-1", equipment_type="Emergency Stop Button", location="Substation B",
         description="Emergency stop button tested and functioning correctly during monthly safety drill.",
         status="operational", last_maintenance_date="2026-06-30"),
    dict(equipment_id="AIS-SW-118", equipment_type="Air Insulated Switchgear", location="Substation C",
         description="Busbar connection showed signs of corrosion; cleaned and re-torqued to spec, no further action required.",
         status="operational", last_maintenance_date="2026-06-22"),
    dict(equipment_id="CB-220-15", equipment_type="Circuit Breaker", location="Substation C",
         description="Breaker failed to close remotely via SCADA; local operation works fine, suspected control wiring fault.",
         status="under_maintenance", last_maintenance_date="2026-07-15"),
]


def main():
    init_db()
    db = SessionLocal()
    try:
        if db.query(EquipmentLog).count() > 0:
            print("Database already seeded.")
            return
        for rec in SAMPLE_RECORDS:
            db.add(EquipmentLog(**rec))
        db.commit()
        print(f"Seeded {len(SAMPLE_RECORDS)} equipment log records.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
