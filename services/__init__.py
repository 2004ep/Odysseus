# services/__init__.py
"""
Service layer exports.

Keep package-level imports lazy so importing one service module does not pull
search, docs, RAG, shell, and memory dependencies into unrelated code paths.
"""

from importlib import import_module


_EXPORTS = {
    "SearchService": ("services.search", "SearchService"),
    "SearchResult": ("services.search", "SearchResult"),
    "SearchResponse": ("services.search", "SearchResponse"),
    "DocsService": ("services.docs", "DocsService"),
    "DocChunk": ("services.docs", "DocChunk"),
    "IndexResult": ("services.docs", "IndexResult"),
    "ResearchService": ("services.research", "ResearchService"),
    "ResearchResult": ("services.research", "ResearchResult"),
    "ResearchSource": ("services.research", "ResearchSource"),
    "MemoryService": ("services.memory", "MemoryService"),
    "Memory": ("services.memory", "Memory"),
    "MemorySearchResult": ("services.memory", "MemorySearchResult"),
    "ShellService": ("services.shell", "ShellService"),
    "ShellResult": ("services.shell", "ShellResult"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
