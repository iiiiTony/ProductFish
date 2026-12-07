import zipfile

import pytest

from app.utils.file_parser import FileParser

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
DOCUMENT = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document {W}><w:body>
<w:p><w:r><w:t>第一章</w:t></w:r><w:r><w:tab/><w:t>绪论</w:t></w:r></w:p>
<w:p></w:p>
<w:tbl>
<w:tr><w:tc><w:p><w:r><w:t>变量</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>系数</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>数字化</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>−0.0211</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
<w:p><w:r><w:t>结论</w:t></w:r><w:r><w:br/><w:t>第二行</w:t></w:r></w:p>
</w:body></w:document>"""


def test_docx_paragraphs_and_tables(tmp_path):
    path = tmp_path / "论文.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", DOCUMENT)

    assert FileParser.is_supported(str(path))
    assert FileParser.extract_text(str(path)) == "第一章\t绪论\n变量 | 系数\n数字化 | −0.0211\n\n结论\n第二行"


def test_invalid_docx_has_a_clear_error(tmp_path):
    path = tmp_path / "旧版.docx"
    path.write_bytes(b"not a zip")

    with pytest.raises(ValueError, match="另存为 .docx"):
        FileParser.extract_text(str(path))
