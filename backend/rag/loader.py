"""文档加载与切片：编码兼容、表格提取、扫描件检测，再递归切片。"""
import bisect
import importlib.util
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}
OCR_MIN_CHARS = 40


def _read_text_file(file_path: str) -> str:
    """兼容 UTF-8(BOM) / GB18030 / Big5。"""
    raw = Path(file_path).read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _table_to_markdown(rows: list[list[str]]) -> str:
    rows = [[(cell or "").strip() for cell in row] for row in rows if row]
    if len(rows) < 2:
        return ""
    width = len(rows[0])
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "|" + "---|" * width,
    ]
    for row in rows[1:]:
        padded = (row + [""] * width)[:width]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _docx_segments(file_path: str) -> list[tuple[int, str]]:
    """按段落切分 Word，返回 [(段序号, 文本)]；表格作为独立段。"""
    from docx import Document

    document = Document(file_path)
    segments: list[tuple[int, str]] = []
    seq = 0
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            seq += 1
            segments.append((seq, text))
    for table in document.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        markdown = _table_to_markdown(rows)
        if markdown:
            seq += 1
            segments.append((seq, markdown))
    return segments


def _pdf_segments(file_path: str) -> list[tuple[int, str]]:
    """按页切分 PDF，返回 [(页码, 文本)]；扫描件走 OCR；表格并入对应页。"""
    docs = PyPDFLoader(file_path).load()
    segments = [(i + 1, d.page_content) for i, d in enumerate(docs)]
    if sum(len(t) for _, t in segments) < OCR_MIN_CHARS:
        ocr_text = _ocr_pdf(file_path)
        if ocr_text:
            segments = [(1, ocr_text)]

    if importlib.util.find_spec("pdfplumber") is not None:
        page_tables: dict[int, list[str]] = {}
        try:
            import pdfplumber

            with pdfplumber.open(file_path) as pdf:
                for idx, page in enumerate(pdf.pages, 1):
                    for table in page.extract_tables() or []:
                        markdown = _table_to_markdown(table)
                        if markdown:
                            page_tables.setdefault(idx, []).append(markdown)
        except Exception:
            pass
        if page_tables:
            merged: list[tuple[int, str]] = []
            for page_no, text in segments:
                extra = "\n\n".join(page_tables.get(page_no, []))
                if extra:
                    text = text + "\n\n【表格】\n" + extra
                merged.append((page_no, text))
            segments = merged
    return segments


def _text_segments(file_path: str) -> list[tuple[int, str]]:
    """按空行切块，返回 [(起始行号, 文本)]。"""
    text = _read_text_file(file_path)
    blocks = text.split("\n\n")
    segments: list[tuple[int, str]] = []
    line_no = 1
    for block in blocks:
        if block.strip():
            segments.append((line_no, block))
        line_no += block.count("\n") + 1
    return segments


def _ocr_pdf(file_path: str) -> str:
    """对扫描件做 OCR；缺少依赖时给出可执行提示。"""
    if importlib.util.find_spec("pytesseract") is None or importlib.util.find_spec(
        "pdf2image"
    ) is None:
        raise ValueError(
            "PDF 未提取到文字，疑似扫描件。请安装 OCR 依赖（pytesseract、pdf2image，"
            "并安装 Tesseract 与 poppler），或上传文本版 PDF。"
        )
    import pytesseract
    from pdf2image import convert_from_path

    try:
        pages = convert_from_path(file_path, dpi=200)
        text = "\n".join(
            pytesseract.image_to_string(page, lang="chi_sim+eng") for page in pages
        )
    except Exception as exc:
        raise ValueError(
            f"扫描件 OCR 失败：{exc}。请确认已安装 Tesseract（含 chi_sim 语言包）与 poppler。"
        )
    return text.strip()


def load_and_split(file_path: str, source: str) -> list[dict]:
    """解析文档并切片，返回 [{"content","source","page","chunk_index"}]。

    page：PDF 为页码、DOCX 为段序号、TXT/MD 为起始行号；chunk_index 为全文切片序号。
    """
    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        segments = _pdf_segments(file_path)
    elif suffix == ".docx":
        segments = _docx_segments(file_path)
    elif suffix in {".txt", ".md"}:
        segments = _text_segments(file_path)
    else:
        raise ValueError(f"不支持的文档格式：{suffix}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )

    # 先把各段拼成全文（段间 "\n\n"），同时记录每段起始偏移，
    # 再按切片在全文中的起始位置反查它属于哪一页 / 哪一段。
    parts: list[str] = []
    starts: list[int] = []
    seg_pages: list[int] = []
    cursor = 0
    for page, seg_text in segments:
        if not seg_text.strip():
            continue
        parts.append(seg_text)
        starts.append(cursor)
        seg_pages.append(page)
        cursor += len(seg_text) + 2
    full_text = "\n\n".join(parts)

    chunks: list[dict] = []
    search_from = 0
    for piece in splitter.split_text(full_text):
        content = piece.strip()
        if not content:
            continue
        idx = full_text.find(content, search_from)
        if idx == -1:
            idx = full_text.find(piece, search_from)
        if idx < 0:
            idx = 0
        pos = bisect.bisect_right(starts, idx) - 1
        page = seg_pages[pos] if pos >= 0 else seg_pages[0]
        chunks.append({"content": content, "source": source, "page": page})
        search_from = idx + max(1, len(content) // 2)

    for idx, chunk in enumerate(chunks):
        chunk["chunk_index"] = idx
    if not chunks:
        raise ValueError("文档切片结果为空")
    return chunks
