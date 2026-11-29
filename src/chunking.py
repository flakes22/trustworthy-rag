"""Split cleaned documentation into heading-bounded, source-aligned WordPiece windows."""

import argparse
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

from src.config import (
    DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, EMBEDDING_MODEL, EMBEDDING_REVISION,
    PROCESSED_DIR,
)
from src.ingest import sha256, write_bytes, write_json


def embedding_input(section_title: str, text: str) -> str:
    """The exact string to pass to SentenceTransformer.encode for a passage."""
    return f"{section_title}\n\n{text}" if section_title else text


def token_count(tokenizer, text, *, special=False):
    return len(tokenizer.encode(text, add_special_tokens=special, truncation=False, verbose=False))


def validate_config(size, overlap, max_length, specials):
    if not 0 <= overlap < size <= max_length - specials:
        raise ValueError(f"Require 0 <= overlap < chunk size <= {max_length - specials}")


def section_boundaries(blocks, token_ends):
    """Map source paragraph, prose sentence and code-line ends to section token offsets."""
    block_starts, block_ends = [], []
    paragraph_ends, sentence_ends, line_ends = set(), set(), set()
    code_ranges = []
    pos = 0
    for block in blocks:
        value = block["text"]
        end = pos + len(value)
        block_starts.append(pos)
        block_ends.append(end)
        end_token = bisect_right(token_ends, end)
        paragraph_ends.add(end_token)
        if block["kind"] == "code":
            code_ranges.append((bisect_right(token_ends, pos), end_token))
            for match in re.finditer("\n", value):
                line_ends.add(bisect_right(token_ends, pos + match.start()))
        elif block["kind"] in ("paragraph", "list_item"):
            for match in re.finditer(r"""[.!?]['"”’)]*(?=\s)""", value):
                sentence_ends.add(bisect_right(token_ends, pos + match.end()))
        pos = end + 2  # Two newlines between source blocks.
    return block_starts, block_ends, (paragraph_ends, sentence_ends, line_ends), code_ranges


def window_end(start, limit, overlap, tokens, preferred, code_ranges):
    if limit == len(tokens):
        return limit
    earliest = start + overlap + 1

    def whole_words(end):
        return not tokens[end].startswith("##") and not tokens[end - overlap].startswith("##")

    # Pick a cut that lets the next window contain the whole example. A short
    # prefix of code can appear in both passages when the example nearly fills one.
    for left, right in code_ranges:
        if start < left < limit < right:
            first = max(earliest, left, right - (limit - start) + overlap)
            for end in range(first, min(left + overlap, limit) + 1):
                if whole_words(end):
                    return end

    # Prefer reasonably full passages; cut at complete words on both sides
    # of the shared span where the configured window permits it.
    floor = max(earliest, start + (limit - start) // 2)
    candidates = [i for i in range(limit, floor - 1, -1) if whole_words(i)]
    for boundaries in preferred:
        for i in candidates:
            if i in boundaries:
                return i
    return candidates[0] if candidates else limit


def chunk_document(doc, tokenizer, max_length, size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP):
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    validate_config(size, overlap, max_length, specials)
    chunks = []
    for section_index, section in enumerate(doc["sections"]):
        blocks = section["blocks"]
        body = "\n\n".join(block["text"] for block in blocks)
        if not body.strip():
            continue
        encoding = tokenizer(body, add_special_tokens=False, truncation=False,
                             return_offsets_mapping=True, verbose=False)
        offsets = encoding["offset_mapping"]
        if not offsets:
            raise ValueError(f"Section has text but no encodable tokens in {doc['doc_id']}")
        tokens = encoding.tokens()
        ends = [end for _, end in offsets]
        starts, stops, preferred, code_ranges = section_boundaries(blocks, ends)
        # Put indentation following a newline in the chunk that starts that line.
        cuts = [0]
        for (_, end), (next_start, _) in zip(offsets, offsets[1:]):
            newline = body.rfind("\n", end, next_start)
            cuts.append(newline + 1 if newline >= 0 else next_start)
        cuts.append(len(body))

        headings = section["heading_path"]
        title = headings[-1] if headings else doc["title"]
        capacity = min(size, max_length - specials - token_count(tokenizer, title))
        if capacity < 1 or (len(tokens) > capacity and overlap >= capacity):
            raise ValueError(f"Heading leaves insufficient room for passage and overlap: {title!r}")
        start = 0
        while start < len(tokens):
            limit = min(start + capacity, len(tokens))
            end = window_end(start, limit, overlap, tokens, preferred, code_ranges)
            # Retokenizing an isolated partial word can change its WordPiece count.
            # Check the actual slice and full encoder input with truncation disabled.
            while end > start:
                text = body[cuts[start]:cuts[end]]
                count = token_count(tokenizer, text)
                full_count = token_count(tokenizer, embedding_input(title, text), special=True)
                if count <= size and full_count <= max_length:
                    break
                end -= 1
            if not count or end <= start or (end < len(tokens) and end - start <= overlap):
                raise ValueError(f"Cannot fit a progressing window in {doc['doc_id']} under this configuration")
            first = bisect_right(stops, offsets[start][0])
            after_last = bisect_left(starts, offsets[end - 1][1])
            anchor = section["anchor"]
            anchors = list(dict.fromkeys(block.get("anchor") or anchor for block in blocks[first:after_last]))
            chunks.append({
                "chunk_id": f"{doc['doc_id']}#{anchor or section_index}:{size}-{overlap}:{start}-{end}",
                "doc_id": doc["doc_id"], "document_title": doc["title"],
                "documentation_version": doc["documentation_version"], "source_url": doc["source_url"],
                "heading_path": headings, "section_title": title, "section_anchor": anchor,
                "section_index": section_index, "block_start": first, "block_end": after_last,
                "source_anchors": anchors, "char_start": cuts[start], "char_end": cuts[end],
                "token_start": start, "token_end": end, "text": text,
                "token_count": count, "embedding_token_count": full_count,
            })
            if end == len(tokens):
                break
            start = end - overlap
    return chunks


def build_chunks(processed_dir: Path, model, size, overlap):
    tokenizer = model.tokenizer
    max_length = model.max_seq_length
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    validate_config(size, overlap, max_length, specials)
    corpus = (processed_dir / "documents.jsonl").read_bytes()
    chunks, per_doc = [], {}
    for line in corpus.splitlines():
        doc = json.loads(line)
        if doc["doc_id"] in per_doc:
            raise ValueError(f"Duplicate document ID: {doc['doc_id']}")
        rows = chunk_document(doc, tokenizer, max_length, size, overlap)
        per_doc[doc["doc_id"]] = len(rows)
        chunks.extend(rows)
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    lengths = [c["token_count"] for c in chunks]
    payload = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks).encode()
    stats = {
        "embedding_model": EMBEDDING_MODEL, "model_revision": EMBEDDING_REVISION,
        "encoder_max_seq_length": max_length, "special_tokens": specials,
        "tokenizer_model_max_length": tokenizer.model_max_length,
        "chunk_size": size, "overlap": overlap, "documents_sha256": sha256(corpus),
        "chunks_sha256": sha256(payload), "documents": len(per_doc), "total_chunks": len(chunks),
        "mean_passage_tokens": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "min_passage_tokens": min(lengths, default=0), "max_passage_tokens": max(lengths, default=0),
        "max_embedding_tokens": max((c["embedding_token_count"] for c in chunks), default=0),
        "empty_chunks": sum(not c["text"].strip() for c in chunks),
        "overlength_chunks": sum(c["token_count"] > size or c["embedding_token_count"] > max_length
                                 for c in chunks),
        "chunks_per_document": per_doc,
    }
    write_bytes(processed_dir / "chunks.jsonl", payload)
    write_json(processed_dir / "chunking_stats.json", stats)
    return stats


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--offline", action="store_true", help="Use the cached model revision")
    args = parser.parse_args()
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu",
                                local_files_only=args.offline)
    stats = build_chunks(PROCESSED_DIR, model, args.chunk_size, args.overlap)
    print(f"{stats['documents']} documents, {stats['total_chunks']} chunks, "
          f"longest encoder input {stats['max_embedding_tokens']}/{model.max_seq_length} tokens")


if __name__ == "__main__":
    main()
