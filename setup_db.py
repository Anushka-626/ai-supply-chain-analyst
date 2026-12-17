"""Load the DataCo CSV into a clean, local SQLite database."""
from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DB_FILE = ROOT / "supply_chain.db"
TABLE = "supply_chain"

COLUMNS = [
    "order_id", "order_item_id", "order_date", "shipping_date",
    "days_for_shipping_real", "days_for_shipment_scheduled",
    "delivery_status", "late_delivery_risk", "category_name",
    "product_name", "department_name", "market", "order_country",
    "order_region", "order_status", "shipping_mode", "sales",
    "order_item_total", "order_item_quantity", "order_profit_per_order",
]

NUMERIC_COLUMNS = [
    "order_id", "order_item_id", "days_for_shipping_real",
    "days_for_shipment_scheduled", "late_delivery_risk", "sales",
    "order_item_total", "order_item_quantity", "order_profit_per_order",
]


def build_database():
    # Support both commonly used filenames.
    candidates = [
        DATA / "DataCoSupplyChainDatasetc.csv",
        DATA / "DataCoSupplyChainDataset.csv",
    ]
    csv_file = next((p for p in candidates if p.is_file()), None)
    if csv_file is None:
        raise FileNotFoundError(
            "Put DataCoSupplyChainDatasetc.csv (or DataCoSupplyChainDataset.csv) "
            "inside the data folder."
        )

    try:
        df = pd.read_csv(csv_file, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_file, encoding="ISO-8859-1", low_memory=False)

    print("Source:", csv_file.name)
    print("Original shape:", df.shape)

    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    df = df.rename(columns={
        "order_date_dateorders": "order_date",
        "shipping_date_dateorders": "shipping_date",
    })

    missing = [column for column in COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"CSV has missing expected columns: {missing}")

    # Keep only useful business data; omit names, emails, passwords,
    # customer identifiers and detailed customer addresses.
    df = df[COLUMNS].copy()
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicate selected rows removed:", before - len(df))

    for column in ["order_date", "shipping_date"]:
        raw = df[column]
        parsed = pd.to_datetime(
            raw, format="%m/%d/%Y %H:%M", errors="coerce"
        )
        invalid = raw.notna() & parsed.isna()
        # Support otherwise valid variations (e.g. dates with seconds).
        if invalid.any():
            parsed.loc[invalid] = pd.to_datetime(
                raw.loc[invalid], format="mixed", dayfirst=False,
                errors="coerce"
            )
        print(f"{column}: {parsed.isna().sum()} missing/unparsed dates")
        df[column] = parsed.dt.strftime("%Y-%m-%d %H:%M:%S")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.empty:
        raise ValueError("The CSV contains no usable records.")

    # Build a new database first so an import error does not overwrite
    # an existing working database. Re-running replaces supply_chain.db.
    temporary = ROOT / "supply_chain_build.tmp"
    temporary.unlink(missing_ok=True)
    try:
        conn = sqlite3.connect(temporary)
        try:
            df.to_sql(TABLE, conn, index=False, if_exists="fail", chunksize=5000)
            conn.execute("CREATE INDEX idx_order_id ON supply_chain(order_id)")
            conn.execute("CREATE INDEX idx_order_date ON supply_chain(order_date)")
            conn.execute("CREATE INDEX idx_market ON supply_chain(market)")
            conn.commit()
            rows = conn.execute("SELECT COUNT(*) FROM supply_chain").fetchone()[0]
        finally:
            conn.close()
        temporary.replace(DB_FILE)
    finally:
        temporary.unlink(missing_ok=True)

    print("Database created:", DB_FILE)
    print("Table:", TABLE)
    print("Rows:", rows)
    print("Columns:", len(df.columns))
    print("Use streamlit run app.py to launch the analyst.")


if __name__ == "__main__":
    build_database()
