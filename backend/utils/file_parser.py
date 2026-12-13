"""
文件内容提取工具
支持：PDF / Word(.docx) / 纯文本(.txt/.md)
"""
import io


MATERIAL_CHAR_LIMIT = 8000


def prepare_material(item: dict | str) -> dict:
    """Normalize new uploads, plain text and both historical filename formats."""
    if isinstance(item, str):
        item = {"content": item}
    name = item.get("filename") or item.get("name") or "材料"
    text = item.get("content", item.get("text"))
    if not isinstance(name, str) or not isinstance(text, str) or not text.strip():
        raise ValueError("材料内容为空，无法提取文本")
    chars = item.get("chars", len(text))
    if not isinstance(chars, int) or chars < len(text):
        chars = len(text)
    return {"filename": name, "text": text[:MATERIAL_CHAR_LIMIT], "chars": chars}


def extract_text(filename: str, content: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        return _parse_pdf(content)
    elif ext == "docx":
        return _parse_docx(content)
    elif ext in ("txt", "md", "markdown"):
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("请将文本文件转换为 UTF-8 编码后重新上传") from exc
    else:
        raise ValueError(f"不支持的文件格式：.{ext}，请上传 PDF / Word / txt / md")


def _parse_pdf(content: bytes) -> str:
    import pymupdf
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc).strip()


def _parse_docx(content: bytes) -> str:
    from docx import Document
    doc = Document(io.BytesIO(content))
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    # 表格内容也提取
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts).strip()
