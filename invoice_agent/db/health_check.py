# src/invoice_agent/startup_checks.py

from sqlalchemy import text

from invoice_agent.db.postgres.init_db import init_db
from invoice_agent.db.postgres.session import engine
from invoice_agent.db.minio.minio_client import minio_client, MINIO_BUCKET


def ping_postgres() -> bool:
    """
    Checks whether Postgres is reachable.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        print(f"[startup] Postgres ping failed: {e}")
        return False


def ping_minio() -> bool:
    """
    Checks whether MinIO is reachable and whether the configured bucket exists.
    """
    try:
        exists = minio_client.bucket_exists(MINIO_BUCKET)
        if not exists:
            print(f"[startup] MinIO reachable, but bucket '{MINIO_BUCKET}' does not exist.")
            return False
        return True
    except Exception as e:
        print(f"[startup] MinIO ping failed: {e}")
        return False


def bootstrap() -> None:
    """
    Minimal startup bootstrap:
    1. Ping Postgres
    2. Create tables if needed
    3. Ping MinIO and confirm bucket exists
    """
    if not ping_postgres():
        raise RuntimeError("Postgres is not reachable.")

    init_db()
    print("[startup] Postgres OK and schema initialized.")

    if not ping_minio():
        raise RuntimeError("MinIO is not reachable or bucket is missing.")

    print("[startup] MinIO OK.")

'''
if __name__ == "__main__":
    bootstrap()
    print("[startup] All checks passed.")
'''