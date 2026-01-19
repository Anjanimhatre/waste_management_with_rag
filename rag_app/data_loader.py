import re
from typing import List, Dict
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import tiktoken

# =====================================================
# CONFIG
# =====================================================
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_TOKENS = 350
OVERLAP_TOKENS = 60
MIN_TOKENS = 30

embedder = SentenceTransformer(MODEL_NAME)
tokenizer = tiktoken.get_encoding("cl100k_base")

# =====================================================
# TOKEN HELPERS
# =====================================================
def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))


def get_token_overlap(text: str, overlap_tokens: int) -> str:
    tokens = tokenizer.encode(text)
    if len(tokens) <= overlap_tokens:
        return normalize_text(text)
    return normalize_text(tokenizer.decode(tokens[-overlap_tokens:]))

# =====================================================
# TEXT HELPERS
# =====================================================
def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_section_header(line: str) -> bool:
    line = line.strip()
    if len(line) > 70:
        return False
    if re.match(r"^\d+(\.\d+)*\s+[A-Z][A-Z\s]+$", line):
        return True
    if not re.search(r"[a-z]", line) and re.search(r"[A-Z]", line) and line.count(" ") <= 8:
        return True
    return False


def normalize_section(line: str) -> str:
    line = re.sub(r"^\d+(\.\d+)*\s+", "", line)
    return line.lower().strip()

# =====================================================
# PDF LOADER
# =====================================================
def load_pdf_lines(pdf_path: str) -> List[Dict]:
    reader = PdfReader(pdf_path)
    output = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            continue

        for line in text.split("\n"):
            line = normalize_text(line)
            if line:
                output.append({
                    "text": line,
                    "page": page_num
                })
    return output

# =====================================================
# CHUNKING ENGINE
# =====================================================
def chunk_pdf(
    pdf_path: str,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS
) -> List[Dict]:

    lines = load_pdf_lines(pdf_path)

    chunks = []
    current_lines = []
    current_pages = set()
    current_tokens = 0
    current_section = "general"

    def flush_chunk():
        nonlocal current_lines, current_pages, current_tokens
        if not current_lines:
            return

        text = normalize_text(" ".join(current_lines))
        if current_tokens >= MIN_TOKENS or current_section != "general":
            chunks.append({
                "id": f"chunk_{len(chunks)}",
                "text": text,
                "section": current_section,
                "pages": sorted(current_pages),
                "tokens": current_tokens,
                "chars": len(text),
                "source": pdf_path
            })

        overlap_text = get_token_overlap(text, overlap_tokens)
        current_lines = [f"section: {current_section}", overlap_text] if overlap_text else []
        current_pages = set(chunks[-1]["pages"]) if chunks else set()
        current_tokens = count_tokens(" ".join(current_lines))

    for item in lines:
        line = item["text"]
        page = item["page"]
        line_tokens = count_tokens(line)

        # ---------- HANDLE LONG SINGLE LINES ----------
        if line_tokens > max_tokens:
            words = line.split()
            buffer = ""
            for word in words:
                if count_tokens(buffer + " " + word) > max_tokens:
                    flush_chunk()
                    buffer = word
                else:
                    buffer += " " + word
            line = buffer.strip()
            line_tokens = count_tokens(line)

        # ---------- SECTION HEADER ----------
        if is_section_header(line):
            flush_chunk()

            current_section = normalize_section(line)
            header = f"section: {current_section}. {line.title()}"

            current_lines = [header]
            current_pages = {page}
            current_tokens = count_tokens(header)
            continue

        # ---------- TOKEN LIMIT ----------
        if current_tokens + line_tokens > max_tokens:
            flush_chunk()

        # ---------- ADD LINE ----------
        current_lines.append(line)
        current_pages.add(page)
        current_tokens += line_tokens

    flush_chunk()
    return chunks

# =====================================================
# EMBEDDING
# =====================================================
def embed_chunks(
    chunks: List[Dict],
    batch_size: int = 32
) -> List[Dict]:

    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    for i, emb in enumerate(embeddings):
        chunks[i]["embedding"] = emb.tolist()

    return chunks

# =====================================================
# MAIN PIPELINE
# =====================================================
def process_pdf_for_qa(pdf_path: str) -> List[Dict]:
    """
    Full pipeline:
    PDF → section-aware chunks → token-safe overlap → embeddings
    """
    chunks = chunk_pdf(pdf_path)
    return embed_chunks(chunks)
