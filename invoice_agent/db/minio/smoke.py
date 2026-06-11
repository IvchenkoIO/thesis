import os
import uuid
from dotenv import load_dotenv

from artifact_store import S3ArtifactStore
from artifact_keys import run_prefix, original_key, page_img_key, page_ocr_key

def main():
    load_dotenv()

    store = S3ArtifactStore.from_env()
    run_id = str(uuid.uuid4())

    # Upload a fake original
    store.put_bytes(
        original_key(run_id, "original.txt"),
        b"hello invoice artifacts",
        content_type="text/plain; charset=utf-8",
    )

    # Upload a fake page image
    store.put_bytes(
        page_img_key(run_id, 1),
        b"\x89PNG\r\n\x1a\nFAKEPNGDATA",
        content_type="image/png",
    )

    # Upload fake OCR JSON
    store.put_json(
        page_ocr_key(run_id, 1),
        {"page": 1, "words": [{"text": "TOTAL", "bbox": [0,0,10,10]}]},
    )

    # Check exists
    ok1 = store.exists(original_key(run_id, "original.txt"))
    ok2 = store.exists(page_img_key(run_id, 1))
    ok3 = store.exists(page_ocr_key(run_id, 1))
    print("exists:", ok1, ok2, ok3)

    # Read back OCR
    ocr = store.get_json(page_ocr_key(run_id, 1))
    print("ocr json:", ocr)

    # Presigned url (for UI)
    url = store.presign_get(page_ocr_key(run_id, 1), expires_seconds=120)
    print("presigned url:", url)

    # Cleanup: delete everything for this run
    deleted = store.delete_prefix(run_prefix(run_id))
    print("deleted objects:", deleted)

if __name__ == "__main__":
    main()