"""add_info: the pieces and their headings as vector DB records (the code saves them, never the AI)."""
import uuid

from nodes.add_info.split import SplitParams

SPLIT_METHOD = "admin_split"


def to_records(pieces: list[str], headings: list[str], params: SplitParams,
               user_id: str) -> tuple[list[str], list[dict]]:
    """Texts and metadatas in the same shape as the PDF chunks (text = heading + piece)."""
    batch = uuid.uuid4().hex[:8]
    texts, metadatas = [], []
    for i, (piece, heading) in enumerate(zip(pieces, headings)):
        texts.append(f"{heading}\n{piece}")
        metadatas.append({
            "chunk_id": f"admin-{batch}-{i}", "chunk": piece, "headings": heading,
            "split_method": SPLIT_METHOD, "split_params": params.model_dump_json(),
            "source": "admin", "added_by": str(user_id),
        })
    return texts, metadatas


def saved_lines(metadatas: list[dict]) -> str:
    """'- [Opening hours] The store is closed on Saturday.': one line per saved piece."""
    return "\n".join(f"- [{m['headings']}] {m['chunk']}" for m in metadatas)
