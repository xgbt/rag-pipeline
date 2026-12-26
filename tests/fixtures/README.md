# 解析测试夹具

本目录只放体积小、可公开提交的文本夹具；二进制夹具由 `tests/fixture_builders.py`
在测试时确定性生成，不提交大文件。

## 已提交的文本夹具

- `frontmatter.md`：带 YAML Frontmatter 与多级标题的 Markdown。
- `plain.txt`：包含空行的 UTF-8 纯文本。

## 生成的二进制夹具

- 简单文本型 PDF（文本密度充足，走 PyMuPDF 原生解析）
- 前两页空白、正文从第三页开始的 PDF（验证空白页向后采样）
- 整页图片、无文本层的扫描型 PDF（验证 RapidOCR 轻量 OCR 路由）
- 含普通表格的文本型 PDF（验证表格还原为 Markdown 管道表）
- 含大表格且跨页延续的 PDF（验证复杂表格探测、跨页拼接与版式告警）
- 含合并单元格表格的 PDF（验证合并单元格近似还原与告警）
- 简单 DOCX（标题、段落、普通表格，走 python-docx）
- 含横向/纵向合并单元格的复杂 DOCX（验证合并单元格去重与版式告警）
- 正文内嵌图片的 DOCX（验证正文图形检测）

测试不依赖 iCloud Drive 或任何机器本地绝对路径。仓库外的
`~/Projects/rag_sources/` 仅用于人工 smoke 验证，不作为默认单测输入。
