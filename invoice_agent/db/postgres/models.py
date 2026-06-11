from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from .base import Base


class Document(Base):
    """
    One uploaded document.

    Stores only document metadata and pointers to the current result.
    OCR/IE/rerun artifacts are stored in MinIO, not here.
    """

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    thread_id = Column(String, nullable=True, index=True)

    dataset = Column(String, nullable=True)       # "docile", "sroie", "prod", etc.
    external_id = Column(String, nullable=True)   # dataset id / import id
    document_type = Column(String, nullable=True) # "tax_invoice", "receipt", etc.

    original_name = Column(String, nullable=False)
    #mime_type = Column(String, nullable=True)
    #sha256 = Column(String(64), nullable=True, index=True)

    bucket = Column(String, nullable=False)
    original_object_key = Column(Text, nullable=False)

    status = Column(String, nullable=False, default="uploaded")
    # uploaded, processing, completed, failed

    current_run_id = Column(String, nullable=True)
    current_result_id = Column(Integer, nullable=True)

    error_message = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    runs = relationship(
        "PipelineRun",
        back_populates="document",
        cascade="all, delete-orphan",
    )

    extraction_results = relationship(
        "ExtractionResult",
        back_populates="document",
        cascade="all, delete-orphan",
    )


class PipelineRun(Base):
    """
    One pipeline execution for one document.

    Stores run metadata and MinIO keys for artifacts:
    OCR, initial IE, validator verdict, rerun IE, final JSON, Excel.
    """

    __tablename__ = "pipeline_runs"

    id = Column(String, primary_key=True, index=True)

    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    variant = Column(String, nullable=False, default="prod_default")
    # examples:
    # "ie_only"
    # "ie_plus_validation_rerun"
    # "prod_default"

    status = Column(String, nullable=False, default="running")
    # running, completed, failed

    main_checkpoint = Column(String, nullable=True)
    rerun_checkpoint = Column(String, nullable=True)
    rerun_triggered = Column(Boolean, nullable=False, default=False)

    # Store MinIO keys here, for example:
    # {
    #   "ocr": ".../ocr.json",
    #   "initial_ie": ".../initial_ie.json",
    #   "validator": ".../validator_verdict.json",
    #   "rerun_ie": ".../rerun_ie.json",
    #   "final_json": ".../final_result.json",
    #   "excel": ".../final_result.xlsx"
    # }
    artifact_keys = Column(JSON, nullable=True)

    #langsmith_trace_url = Column(Text, nullable=True)

    # Small summary only, not full artifacts.
    summary = Column(JSON, nullable=True)
    # example:
    # {
    #   "initial_field_count": 12,
    #   "final_field_count": 15,
    #   "avg_confidence": 0.82,
    #   "validator_score": 0.41
    # }

    error_message = Column(Text, nullable=True)

    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    finished_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    document = relationship("Document", back_populates="runs")

    extraction_results = relationship(
        "ExtractionResult",
        back_populates="run",
    )


class ExtractionResult(Base):
    """
    Final user-facing extraction result.

    The full heterogeneous extraction is stored in result_json because
    different document types have different field schemas.
    """

    __tablename__ = "extraction_results"

    id = Column(Integer, primary_key=True, index=True)

    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    run_id = Column(
        String,
        ForeignKey("pipeline_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    is_current = Column(Boolean, nullable=False, default=True)

    document_type = Column(String, nullable=True)

    # Full final cleaned extraction result.
    # Contains fields, line_items, validation metadata, and source artifact references.
    result_json = Column(JSON, nullable=False)

    # MinIO export/artifact keys.
    final_json_key = Column(Text, nullable=True)
    excel_key = Column(Text, nullable=True)

    status = Column(String, nullable=False, default="completed")
    # completed, failed, needs_review

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    document = relationship("Document", back_populates="extraction_results")
    run = relationship("PipelineRun", back_populates="extraction_results")