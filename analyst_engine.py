"""Schema-grounded SQL generation, validation, querying and explanations."""
from pathlib import Path
import re
import sqlite3
import time

import pandas as pd
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import SQLAlchemyError
from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "supply_chain.db"
TABLE = "supply_chain"
MAX_ROWS = 1000
QUERY_TIMEOUT = 15

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|"
    r"PRAGMA|ATTACH|DETACH|EXEC|VACUUM|REINDEX|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)


# Curated SQL for the six sample questions. Exact normalized question matches
# only: arbitrary user questions still go through natural-language-to-SQL.
def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower().rstrip("?.!"))


SHIPPING_COMPARISON = """
WITH order_shipping AS (
    SELECT order_id, order_region,
           MAX(days_for_shipping_real) AS actual_days,
           MAX(days_for_shipment_scheduled) AS scheduled_days
    FROM supply_chain
    WHERE order_id IS NOT NULL AND order_region IS NOT NULL
    GROUP BY order_id, order_region
)
SELECT order_region,
       ROUND(AVG(actual_days), 2) AS avg_actual_shipping_days,
       ROUND(AVG(scheduled_days), 2) AS avg_scheduled_shipping_days,
       COUNT(*) AS order_count
FROM order_shipping
WHERE actual_days IS NOT NULL AND scheduled_days IS NOT NULL
GROUP BY order_region
ORDER BY order_region
""".strip()

SALES_BY_MARKET = """
SELECT market, ROUND(SUM(sales), 2) AS total_sales
FROM supply_chain
WHERE market IS NOT NULL
GROUP BY market
ORDER BY total_sales DESC
""".strip()

LATE_BY_MODE = """
WITH order_shipping AS (
    SELECT order_id, shipping_mode,
           MAX(late_delivery_risk) AS late_flag
    FROM supply_chain
    WHERE order_id IS NOT NULL
      AND shipping_mode IS NOT NULL
      AND late_delivery_risk IN (0, 1)
    GROUP BY order_id, shipping_mode
)
SELECT shipping_mode,
       ROUND(100.0 * AVG(late_flag), 2) AS late_delivery_rate_pct,
       COUNT(*) AS order_count
FROM order_shipping
GROUP BY shipping_mode
ORDER BY late_delivery_rate_pct DESC
""".strip()

SALES_BY_CATEGORY = """
SELECT category_name, ROUND(SUM(sales), 2) AS total_sales
FROM supply_chain
WHERE category_name IS NOT NULL
GROUP BY category_name
ORDER BY total_sales DESC
""".strip()

MONTHLY_SALES = """
SELECT strftime('%Y-%m', order_date) AS order_month,
       ROUND(SUM(sales), 2) AS total_sales
FROM supply_chain
WHERE strftime('%Y-%m', order_date) IS NOT NULL
GROUP BY order_month
ORDER BY order_month
""".strip()

ORDERS_BY_MARKET = """
SELECT market, COUNT(DISTINCT order_id) AS unique_orders
FROM supply_chain
WHERE market IS NOT NULL
GROUP BY market
ORDER BY unique_orders DESC
""".strip()

SAMPLE_QUERIES = {
    "what are the total sales by market": SALES_BY_MARKET,
    "show total sales by market": SALES_BY_MARKET,
    "which shipping mode has the highest late delivery rate for unique orders": LATE_BY_MODE,
    "which shipping mode has the highest late delivery rate": LATE_BY_MODE,
    "which product categories generate the highest total sales": SALES_BY_CATEGORY,
    "which product categories generate the highest sales": SALES_BY_CATEGORY,
    "compare average actual and scheduled shipping duration by region for unique orders": SHIPPING_COMPARISON,
    "compare actual and scheduled shipping duration by region": SHIPPING_COMPARISON,
    "compare average actual and scheduled shipping duration by region": SHIPPING_COMPARISON,
    "show monthly sales trends": MONTHLY_SALES,
    "how many unique orders are there in each market": ORDERS_BY_MARKET,
}


def init_database():
    # Don't accidentally create an empty SQLite database.
    if not DB_FILE.is_file():
        raise FileNotFoundError(
            f"{DB_FILE.name} is missing. Run python setup_db.py first."
        )

    # SQLite read-only connection: generated SQL cannot modify this database.
    def connect_read_only():
        return sqlite3.connect(DB_FILE.as_uri() + "?mode=ro", uri=True)

    engine = create_engine("sqlite://", creator=connect_read_only)
    try:
        if TABLE not in inspect(engine).get_table_names():
            raise ValueError(
                "The supply_chain table is missing. Run python setup_db.py."
            )
        db = SQLDatabase(
            engine, include_tables=[TABLE], sample_rows_in_table_info=0
        )
        return engine, db
    except Exception:
        engine.dispose()
        raise


def validate_sql(raw_sql: str) -> str:
    cleaned = raw_sql.strip()
    # Accept a SQL code fence if the model adds one.
    fenced = re.fullmatch(r"```(?:sql)?\s*(.*?)\s*```", cleaned,
                         flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("The model returned an empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Only one SQL statement is allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT and read-only CTE queries are allowed.")
    if FORBIDDEN_KEYWORDS.search(cleaned):
        raise ValueError("Query contains a prohibited SQL keyword.")
    if not re.search(r"\bsupply_chain\b", cleaned, re.IGNORECASE):
        raise ValueError("Query must use the supply_chain table.")
    return cleaned


def generate_validated_sql(
    llm: ChatGroq, schema: str, question: str, dialect: str = "sqlite",
    previous_error: str = ""
) -> str:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a senior supply chain data analyst. "
            "Generate ONE valid read-only SQL query for the user's question. "
            "Output only SQL, without markdown, comments or explanation.\n\n"
            "Rules:\n"
            "- SQL dialect: {dialect}.\n"
            "- The only physical table is supply_chain. "
            "Never invent orders, order_items, items, or other tables.\n"
            "- Use only actual column names from the provided schema.\n"
            "- CRITICAL: the region column is order_region, NOT region. "
            "Use order_region in SELECT, GROUP BY, WHERE and ORDER BY.\n"
            "- Country means order_country; category means category_name; "
            "product means product_name. Do not invent item_price or lead_time.\n"
            "- delivery_status is not an order fulfillment status. "
            "Never filter on delivery_status = 'shipped'. "
            "Do not add status filters unless requested.\n"
            "- To compare actual and scheduled shipping duration by region, "
            "first group by order_id and order_region, taking MAX of each "
            "shipping duration per order. Then calculate AVG in each order_region "
            "over orders with both durations present.\n"
            "- If a previous error reports a nonexistent column, identify the "
            "corresponding actual schema column and regenerate the entire query.\n"
            "- Do not join imaginary tables. CTEs with supply_chain are allowed.\n"
            "- Use strftime('%Y-%m', order_date) for monthly sales trends.\n"
            "- Use SUM(sales) for total sales; order_item_total is a separate metric.\n"
            "- Use COUNT(DISTINCT order_id) to count orders.\n"
            "- Each row represents an order item. "
            "For order-level rates and shipping times, aggregate by order_id "
            "first so orders with many items are not overweighted.\n"
            "- Use days_for_shipping_real for actual shipping duration "
            "and days_for_shipment_scheduled for scheduled duration.\n"
            "- For historical late-delivery rates, use late_delivery_risk "
            "(1 = late) with a clearly stated order/item grain. "
            "For unique orders, aggregate the flag per order using MAX.\n"
            "- Use floating-point division for percentages; protect zero denominators.\n"
            "- Do not describe historical indicators as future predictions.\n"
            "- Order time-series results chronologically. "
            "Return only the columns and metrics requested.\n"
            "- If a required field is absent, do not invent it. "
            "Return SELECT 'Requested metric unavailable' AS message "
            "FROM supply_chain LIMIT 1.\n\n"
            "Actual database schema:\n{schema}\n"
        ),
        (
            "human",
            "Question: {question}\n"
            "Previous validation or execution error (if any): {previous_error}"
        ),
    ])
    chain = prompt | llm | StrOutputParser()
    raw_sql = chain.invoke({
        "schema": schema,
        "question": question,
        "dialect": dialect,
        "previous_error": previous_error or "None; first attempt.",
    })
    return validate_sql(raw_sql)


def execute_safe_query(engine, sql_query: str) -> pd.DataFrame:
    sql_query = validate_sql(sql_query)
    with engine.connect() as conn:
        raw = conn.connection.driver_connection
        deadline = time.monotonic() + QUERY_TIMEOUT
        physical_names = {
            row[0].lower() for row in raw.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }

        # A second guardrail: permit only reads from the intended table.
        # This is scoped to the generated query, not library introspection.
        def authorizer(action, arg1, arg2, database, trigger):
            if action == sqlite3.SQLITE_READ:
                name = (arg1 or "").lower()
                if name == TABLE and database in ("main", None):
                    return sqlite3.SQLITE_OK
                # SQLite may report COUNT(*) on a computed CTE with an
                # empty column name and no physical database name.
                if (database is None and arg2 == ""
                        and name not in physical_names
                        and not name.startswith("sqlite_")):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION:
                return (sqlite3.SQLITE_DENY
                        if (arg2 or "").lower() in
                        {"load_extension", "readfile", "writefile"}
                        else sqlite3.SQLITE_OK)
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        raw.set_authorizer(authorizer)
        raw.set_progress_handler(
            lambda: int(time.monotonic() > deadline), 1000
        )
        try:
            result = conn.exec_driver_sql(sql_query)
            columns = list(result.keys())
            rows = result.fetchmany(MAX_ROWS + 1)
            result.close()
        finally:
            raw.set_progress_handler(None, 0)
            raw.set_authorizer(None)

    frame = pd.DataFrame(rows[:MAX_ROWS], columns=columns)
    frame.attrs["truncated"] = len(rows) > MAX_ROWS
    return frame


def analyze_question(llm, engine, schema: str, question: str):
    """Use curated sample queries; retry generated SQL failures once."""
    sample_query = SAMPLE_QUERIES.get(normalize_question(question))
    if sample_query is not None:
        df = execute_safe_query(engine, sample_query)
        df.attrs["query_source"] = "Predefined SQL"
        return sample_query, df, 0

    previous_error = ""
    for attempt in range(2):
        sql_query = ""
        try:
            sql_query = generate_validated_sql(
                llm, schema, question, dialect=engine.dialect.name,
                previous_error=previous_error
            )
            df = execute_safe_query(engine, sql_query)
            df.attrs["query_source"] = "AI-generated SQL"
            return sql_query, df, attempt
        except (ValueError, SQLAlchemyError) as exc:
            if attempt == 1:
                raise RuntimeError(
                    "The model could not produce a valid query after two "
                    f"attempts. Last error: {exc}"
                ) from exc
            previous_error = f"SQL: {sql_query or 'Rejected during validation'}\nError: {exc}"


def explain_results(llm: ChatGroq, question: str, sql_query: str,
                    df: pd.DataFrame) -> str:
    preview = df.head(40).to_string(index=False)
    partial = len(df) > 40 or df.attrs.get("truncated", False)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a supply chain and logistics data analyst. "
            "Explain the provided SQL results in three to four clear sentences. "
            "Use only the numbers and information in the result. "
            "Do not invent values, causal explanations or future predictions. "
            "If the data is only a preview, clearly limit conclusions to "
            "the displayed rows. If a metric is unavailable, say so plainly. "
            "For a regional shipping comparison, report the actual and "
            "scheduled averages in days and explain the difference. "
            "Use the supplied SQL to determine whether results are order-level "
            "or item-level and whether rows with missing values were excluded."
        ),
        (
            "human",
            "Question: {question}\nSQL: {sql_query}\n"
            "Partial result: {partial}\n"
            "Returned rows supplied to you: {preview}"
        ),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "question": question, "sql_query": sql_query,
        "partial": partial, "preview": preview
    })
