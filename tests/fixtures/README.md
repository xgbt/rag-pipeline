# Parser fixtures

This directory contains small, non-sensitive inputs used by the offline parser tests.

## Committed text fixtures

- `frontmatter.md`: Markdown with YAML Frontmatter and nested headings.
- `plain.txt`: UTF-8 plain text with blank paragraphs.

## Generated or local binary fixtures

Binary parser fixtures are intentionally not committed. M1 tests should cover these categories with
small generated files or lightweight test doubles:

- text-based PDF with simple layout;
- scanned PDF that requires OCR;
- PDF containing a table that spans pages;
- simple DOCX with paragraphs and a table;
- complex DOCX that requires the optional Docling path.

Tests must not depend on a file inside iCloud Drive or any other machine-local path. A local PDF can
be used for manual smoke validation, while automated tests receive a committed small fixture or a
deterministic generator.
