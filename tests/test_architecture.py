"""架构治理：强制核心领域与应用用例只向内依赖。"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
PACKAGE_ROOT = SRC_ROOT / "rag_pipeline"

CORE_MODULES = {
    "rag_pipeline.domain",
    "rag_pipeline.fingerprints",
    "rag_pipeline.schema",
    "rag_pipeline.errors",
}
CORE_ALLOWED = tuple(CORE_MODULES)
APPLICATION_ALLOWED = (
    *CORE_MODULES,
    "rag_pipeline.application",
    "rag_pipeline.strategies",
    "rag_pipeline.clients.base",
    "rag_pipeline.repository.base",
)


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module = _module_name(path)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imported.add(node.module)
            elif node.level > 0:
                package_parts = module.split(".")[:-1]
                base = package_parts[: len(package_parts) - node.level + 1]
                if node.module:
                    base.extend(node.module.split("."))
                imported.add(".".join(base))
    return imported


def _violations(paths: list[Path], allowed_prefixes: tuple[str, ...]) -> list[str]:
    violations: list[str] = []
    for path in paths:
        for imported in sorted(_imported_modules(path)):
            if not imported.startswith("rag_pipeline"):
                continue
            if any(
                imported == prefix or imported.startswith(f"{prefix}.")
                for prefix in allowed_prefixes
            ):
                continue
            violations.append(f"{_module_name(path)} -> {imported}")
    return violations


def test_core_domain_does_not_depend_on_outer_layers() -> None:
    core_files = [PACKAGE_ROOT / name for name in ("domain.py", "schema.py", "fingerprints.py")]
    assert _violations(core_files, CORE_ALLOWED) == []


def test_application_does_not_import_concrete_adapters() -> None:
    app_files = sorted((PACKAGE_ROOT / "application").rglob("*.py"))
    assert _violations(app_files, APPLICATION_ALLOWED) == []


def test_application_package_reexports_use_cases() -> None:
    from rag_pipeline.application import (  # noqa: F401
        DeltaPlanner,
        DocumentPreparer,
        EmbeddingBatcher,
        EvalRunner,
        IngestWorkflow,
    )


def test_legacy_pipeline_entry_reexports_application_symbols() -> None:
    from rag_pipeline import application, pipeline

    for name in (
        "DeltaPlanner",
        "DocumentPreparer",
        "IngestPipeline",
        "IngestWorkflow",
        "build_version_publication",
        "is_current_document",
    ):
        assert getattr(pipeline, name) is getattr(application.ingestion, name)
