from __future__ import annotations

import time
import uuid
from typing import Any, Dict

def trace(node: str, msg: str, **data: Any) -> Dict[str, Any]:
    return {
        "trace": [{
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "node": node,
            "msg": msg,
            "data": data,
        }]
    }
