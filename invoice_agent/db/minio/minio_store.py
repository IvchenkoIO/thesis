from __future__ import annotations

import io
import json
from typing import Any, BinaryIO

from minio.error import S3Error

from .minio_client import minio_client, MINIO_BUCKET


def put_bytes(
    *,
    object_key: str,
    data_bytes: bytes,
    content_type: str,
    metadata: dict[str, str] | None = None,
):
    data = io.BytesIO(data_bytes)

    minio_client.put_object(
        bucket_name=MINIO_BUCKET,
        object_name=object_key,
        data=data,
        length=len(data_bytes),
        content_type=content_type,
        metadata=metadata or {},
    )
    return object_key


def put_json(
    *,
    object_key: str,
    payload: dict[str, Any],
    metadata: dict[str, str] | None = None,
    indent: int | None = 2,
) -> str:
    raw = json.dumps(payload, ensure_ascii=False, indent=indent).encode("utf-8")
    return put_bytes(
        object_key=object_key,
        data_bytes=raw,
        content_type="application/json",
        metadata=metadata,
    )


def put_fileobj(
    *,
    object_key: str,
    file_obj: BinaryIO,
    content_type: str,
    metadata: dict[str, str] | None = None,
) -> str:
    file_obj.seek(0, 2)
    file_size = file_obj.tell()
    file_obj.seek(0)

    minio_client.put_object(
        bucket_name=MINIO_BUCKET,
        object_name=object_key,
        data=file_obj,
        length=file_size,
        content_type=content_type,
        metadata=metadata or {},
    )
    return object_key


def get_bytes(*, object_key: str) -> bytes:
    response = minio_client.get_object(MINIO_BUCKET, object_key)
    try:
        return response.read()
    finally:
        response.close()
        response.release_conn()


def get_json(*, object_key: str) -> dict[str, Any]:
    raw = get_bytes(object_key=object_key)
    return json.loads(raw.decode("utf-8"))


def object_exists(*, object_key: str) -> bool:
    try:
        minio_client.stat_object(MINIO_BUCKET, object_key)
        return True
    except S3Error as e:
        if e.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
            return False
        raise