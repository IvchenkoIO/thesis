from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

from invoice_agent.graph.state import State
from invoice_agent.helper.ie.document_routing import IE_PROFILE_UNKNOWN, resolve_state_ie_profile


SUPPORTED_BACKENDS = {"layoutlmv3", "roberta"}


def infer_ie_backend(checkpoint: str) -> str:
    s = str(checkpoint or "").lower()
    if "roberta" in s:
        return "roberta"
    if "layoutlmv3" in s or "layoutlm" in s:
        return "layoutlmv3"
    raise ValueError(
        "Cannot infer IE backend from checkpoint name/path. "
        f"Checkpoint={checkpoint!r}. Include 'layoutlmv3' or 'roberta' in the checkpoint string."
    )


def checkpoint_name(checkpoint: Any) -> str:
    """
    Return a stable checkpoint identifier suitable for UI/storage keys.
    Works for absolute/relative paths and HF-style refs.
    """
    s = str(checkpoint or "").strip()
    if not s:
        return "unknown"

    normalized = s.rstrip("/\\").replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1].strip()
    return name or "unknown"


def resolve_checkpoint_ref(ref: str) -> str:
    """
    Resolve relative local checkpoint paths.

    Search order:
      1. as given
      2. relative to project root
      3. relative to invoice_agent package root

    If nothing exists, keep the original string so HF ids still work.
    """
    s = str(ref).strip()
    if not s:
        return s

    p = Path(s)

    # absolute path or existing relative path from current working dir
    if p.is_absolute() or p.exists():
        return str(p.resolve() if p.exists() else p)

    # .../src/invoice_agent/helper/ie/checkpoint_selector.py
    here = Path(__file__).resolve()

    invoice_agent_root = here.parents[2]   # .../src/invoice_agent
    source_root = here.parents[3]          # .../src
    project_root = here.parents[4]         # .../<project>

    candidates = [
        (project_root / p).resolve(),
        (source_root / p).resolve(),
        (invoice_agent_root / p).resolve(),
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return s


def normalize_checkpoint_list(value: Any) -> List[str]:
    """Normalize checkpoint config to a deduped list of resolved checkpoint refs."""
    if value is None:
        return []

    raw_items: list[Any]
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, (list, tuple)):
        raw_items = list(value)
    else:
        raise TypeError("Checkpoint config must be a string, list, or tuple")

    out: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item is None:
            continue
        s = resolve_checkpoint_ref(str(item).strip())
        if not s or s in seen:
            continue
        infer_ie_backend(s)
        seen.add(s)
        out.append(s)
    return out


def get_profile_configs(state: State) -> tuple[str, List[str], List[str]]:
    """
    Resolve IE checkpoints from state['ie_profile'].

    Important behavior:
    - no silent 'default' fallback
    - unknown documents are blocked before model execution
    """
    ie_profile = resolve_state_ie_profile(state)
    if ie_profile == IE_PROFILE_UNKNOWN:
        raise ValueError(
            "Unknown or unsupported document type: IE checkpoint selection is blocked. "
            f"doc_type={state.get('doc_type')!r}, ie_profile={state.get('ie_profile')!r}"
        )

    main_by_profile = state.get("ie_main_checkpoints") or {}
    backup_by_profile = state.get("ie_backup_checkpoints") or {}

    if not isinstance(main_by_profile, dict):
        raise TypeError("state['ie_main_checkpoints'] must be a dict")
    if not isinstance(backup_by_profile, dict):
        raise TypeError("state['ie_backup_checkpoints'] must be a dict")

    main_candidates = normalize_checkpoint_list(main_by_profile.get(ie_profile))
    backup_candidates = normalize_checkpoint_list(backup_by_profile.get(ie_profile, []))

    if not main_candidates:
        raise ValueError(f"No main IE checkpoint configured for ie_profile={ie_profile!r}")

    main_checkpoint = main_candidates[0]
    backup_candidates = [ckpt for ckpt in backup_candidates if ckpt != main_checkpoint]
    return ie_profile, [main_checkpoint], backup_candidates


def _match_choice(choice: Any, candidates: List[str]) -> str | None:
    if choice is None:
        return None

    choice_str = str(choice).strip()
    if not choice_str:
        return None

    resolved = resolve_checkpoint_ref(choice_str)
    choice_name = checkpoint_name(choice_str)
    for ckpt in candidates:
        if choice_str == ckpt or resolved == ckpt:
            return ckpt
        if checkpoint_name(ckpt) == choice_name:
            return ckpt
    return None


def select_checkpoint(state: State) -> Tuple[str, List[str], List[str], str]:
    """
    Returns:
      selected_checkpoint,
      all_candidate_checkpoints,
      available_backup_checkpoints,
      checkpoint_source

    Flow:
      - First run uses the first main checkpoint for the current ie_profile.
      - Rerun requires state['ie_used_checkpoint'] selected by validator / LLM.
    """
    ie_profile, main_candidates, backup_candidates = get_profile_configs(state)
    selected_main = main_candidates[0]

    all_candidates: List[str] = []
    for ckpt in [selected_main, *backup_candidates]:
        if ckpt not in all_candidates:
            all_candidates.append(ckpt)

    rerun = bool(state.get("ie_rerun", False))
    if not rerun:
        return selected_main, all_candidates, backup_candidates, f"main:{ie_profile}"

    requested = state.get("ie_rerun_checkpoint")
    chosen = _match_choice(requested, all_candidates)
    if chosen is None:
        raise ValueError(
            "state['ie_rerun'] is True, but requested checkpoint does not match a configured candidate. "
            f"Requested={requested!r}; allowed={all_candidates}; ie_profile={ie_profile!r}"
        )

    available_backups = [ckpt for ckpt in backup_candidates if ckpt != chosen]
    return chosen, all_candidates, available_backups, f"rerun_override:{ie_profile}"
