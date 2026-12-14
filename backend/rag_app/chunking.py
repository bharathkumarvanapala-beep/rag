def split_text_detailed(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size")

    normalized_chars = []
    starts = []
    ends = []
    pending_whitespace = None
    for index, character in enumerate(text):
        if character.isspace():
            if normalized_chars and pending_whitespace is None:
                pending_whitespace = index
            continue
        if pending_whitespace is not None:
            normalized_chars.append(" ")
            starts.append(pending_whitespace)
            ends.append(index)
            pending_whitespace = None
        normalized_chars.append(character)
        starts.append(index)
        ends.append(index + 1)

    normalized = "".join(normalized_chars)
    if not normalized:
        return []

    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        while end > start and normalized[end - 1].isspace():
            end -= 1
        chunk_text = normalized[start:end]
        if chunk_text:
            start_char = starts[start]
            end_char = ends[end - 1]
            previous_end = chunks[-1]["end_char"] if chunks else start_char
            chunks.append(
                {
                    "text": chunk_text,
                    "start_char": start_char,
                    "end_char": end_char,
                    "character_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                    "overlap_chars": max(0, previous_end - start_char),
                }
            )
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    return [
        chunk["text"]
        for chunk in split_text_detailed(text, chunk_size=chunk_size, overlap=overlap)
    ]
