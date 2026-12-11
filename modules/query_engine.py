
import duckdb
import pandas as pd


def execute_sql_query(df, query):

    """Execute a read-only SQL query on the uploaded dataset."""

    if not query or not query.strip():
        return None, "Please enter an SQL query."

    sql = query.strip().rstrip(";").strip()

    # Allow only SELECT or WITH queries
    if not (
        sql.upper().startswith("SELECT ")
        or sql.upper().startswith("WITH ")
    ):
        return None, "Only SELECT queries are allowed."

    # Prevent multiple SQL statements
    if ";" in sql:
        return None, "Please enter only one SQL query."

    connection = duckdb.connect(database=":memory:")

    try:
        connection.register("dataset", df)

        result = connection.execute(sql).df()

        return result, None

    except Exception as error:
        return None, str(error)

    finally:
        connection.close()
