# src/invoice_agent/db_receipts.py

"""
Minimal SQLAlchemy models for the receipts/invoices pipeline.

We keep this deliberately small:
- User: owner of documents (can stay trivial for now)
- Document: a file we processed (PDF/JPG)
- ReceiptHeader: structured fields extracted by LayoutLMv3

Later we can extend this with:
- line items table
- episodic memory
- more datasets / doc types
"""

import os
from datetime import datetime

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    DateTime,
    ForeignKey,
    Text,
    JSON,
    Numeric,
    Date,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker


# ---------------------------------------------------------------------
# Engine / Base / Session
# ---------------------------------------------------------------------

# Adjust this to your actual connection string or env var
#DATABASE_URL = os.getenv(
#    "RECEIPTS_DB_URL",
#    "postgresql+psycopg2://postgres:postgres@localhost:5432/invoice_agent_db",
#)
DATABASE_URL = "postgresql+psycopg2://invoice_agent:password@localhost:5433/invoice_agent_db"
engine = create_engine(DATABASE_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

Base = declarative_base()


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------

class User(Base):
    """
    Minimal user model.

    For now, we just need *some* user to own documents.
    You can extend this later with auth info, tenant IDs, etc.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=True)
    name = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    documents = relationship("Document", back_populates="user")


class Document(Base):
    """
    One row per uploaded/processed file (PDF/JPG).

    - `type` can be "receipt", "invoice", "docile", etc.
    - `status` is for tracking pipeline progress (uploaded, processed, failed, ...).
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)

    dataset = Column(String, nullable=True)       # e.g. "sroie", "docile", "prod"
    external_id = Column(String, nullable=True)   # e.g. original filename or dataset ID
    type = Column(String, nullable=False, default="receipt")

    original_name = Column(String, nullable=True) # "invoice_001.jpg"
    file_path = Column(String, nullable=True)     # path on disk / storage
    status = Column(String, nullable=False, default="uploaded")

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    user = relationship("User", back_populates="documents")

    # One-to-one: each Document has at most one structured header row
    receipt_header = relationship(
        "ReceiptHeader",
        back_populates="document",
        uselist=False,
        cascade="all, delete-orphan",
    )


class ReceiptHeader(Base):
    """
    Structured fields for a receipt/invoice extracted by LayoutLMv3.

    This is aligned with your current InvoiceExtraction:
      - company
      - address
      - date
      - total

    We store:
      - the raw strings
      - a JSON dump of all fields for flexibility

    Later we can:
      - add parsed date / numeric total / currency
      - add line items table linked to this header
    """
    __tablename__ = "receipt_headers"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )

    # Core fields from LayoutLMv3 (raw strings)
    company = Column(Text, nullable=True)
    address = Column(Text, nullable=True)
    date_raw = Column(String(128), nullable=True)    # e.g. "12-01-1921:13SH01ZK09"
    total_raw = Column(String(128), nullable=True)   # e.g. "RM33.90"

    # Optional: store all fields as JSON for flexibility
    # Example: {"company": "...", "address": "...", "date": "...", "total": "..."}
    #raw_fields = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )
    date_iso = Column(Date, nullable=True)
    total_amount = Column(Numeric(12, 2), nullable=True)
    currency = Column(String(8), nullable=True)

    raw_fields = Column(JSON, nullable=True)
    document = relationship("Document", back_populates="receipt_header")

class EpisodicMemory(Base):
    """
    Generic episodic memory entry for vector search.

    Each row represents one 'memory' text that the agent can later retrieve,
    optionally linked to a Document and/or an agent run.
    """
    __tablename__ = "episodic_memory"

    id = Column(Integer, primary_key=True, index=True)

    # Who this memory belongs to
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)

    # Optional linkage to a processed document
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)

    # Optional linkage to a specific agent run / trace
    agent_run_id = Column(Integer, nullable=True)

    # Scope / namespace for the memory (e.g. "global", "receipts", "invoices")
    scope = Column(String, nullable=False, default="global")

    # The actual text content of the memory (what we embed in Chroma)
    text = Column(Text, nullable=False)

    # Tags for filtering, stored as JSON list for simplicity
    tags = Column(JSON, nullable=True)

    # Optional quality score (can be used to filter or sort memories)
    quality_score = Column(Numeric(5, 2), nullable=True)

    # Free-form extra metadata (anything you want to attach)
    extra_metadata = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    # Relationships
    user = relationship("User", backref="episodic_memories")
    document = relationship("Document", backref="episodic_memories")
# ---------------------------------------------------------------------
# DB init helper
# ---------------------------------------------------------------------

def init_db() -> None:
    """
    Create all tables if they don't exist yet.
    Call this once at startup or via a small script.
    """
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init_db()
    print("Receipt schema created/verified.")
