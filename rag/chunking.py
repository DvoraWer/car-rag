"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks

def chunk_by_headings(doc: Doc) -> list[Chunk]:
    """One chunk per "## " section, each starting with "<title> › <section>"."""
    title = doc.meta["title"]
    chunks = []
    heading = None 
    lines = []   

    def save_section():
        body = "\n".join(lines).strip()
        if not body:
            return                           
        path = f"{title} › {heading}" if heading else title
        meta = dict(doc.meta)                 
        meta["section"] = heading
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, path + "\n\n" + body, meta))

    for line in doc.text.split("\n"):
        if line.startswith("# "):
            continue                           
        elif line.startswith("## "):
            save_section()                   
            heading = line[3:].strip()
            lines = []                      
        else:
            lines.append(line)

    save_section()                     
    return chunks
