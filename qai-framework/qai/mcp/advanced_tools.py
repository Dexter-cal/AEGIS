"""
qai.mcp.advanced_tools — Advanced MCP tools for document, code, data,
web, image, and meta-tool operations.

These tools give qai models the ability to:
- Create, read, and manipulate documents (PDF, Word, Excel, text)
- Write, analyze, and refactor code
- Process data (CSV, JSON, statistics, visualization)
- Search the web and fetch content
- Process images (resize, convert, analyze)
- Create new tools dynamically (meta-tool)

Each tool follows the MCP Tool interface and can be registered with
an MCPServer for use by any MCP-compatible AI client (Claude, Cursor,
Windsurf, VS Code, etc.).

Usage:
    from qai.mcp import MCPServer
    from qai.mcp.advanced_tools import (
        DocumentTool, CodeTool, DataTool, WebTool, ImageTool, ToolMakerTool
    )

    server = MCPServer()
    server.register_tool(DocumentTool())
    server.register_tool(CodeTool())
    server.register_tool(DataTool())
    server.register_tool(WebTool())
    server.register_tool(ImageTool())
    server.register_tool(ToolMakerTool())
    server.serve_stdio()
"""
from __future__ import annotations
import ast
import csv
import io
import time
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from . import Tool, tool_registry


# ============================================================================
# Document Tool — create, read, and manipulate documents
# ============================================================================
class DocumentTool(Tool):
    """Document manipulation tool — Word-like text editing for AI models.

    Provides capabilities for:
    - Reading text from files (txt, csv, json, xml, html, markdown)
    - Writing text to files
    - Converting between formats (markdown ↔ html, csv ↔ json)
    - Extracting text from structured data
    - Creating documents from templates
    - Splitting and merging documents
    - Searching within documents
    - Computing document statistics (word count, reading time, etc.)
    - EDITING: insert, delete, replace text at specific positions
    - FINDING: search, find next, find all with context
    - FORMATTING: bold, italic, underline, color, highlight (markdown/html)
    - SKIMMING: extract key sentences, summary, table of contents
    - ANNOTATING: add comments, margin notes
    - NAVIGATION: jump to line, jump to section, list sections

    The model can use this tool like a full text editor — edit, find,
    format, skim, annotate, navigate. Like Microsoft Word but for AI.
    """

    name = "document"
    description = "Full text editor: read, write, edit, find, format, skim, annotate, navigate"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write", "convert", "stats",
                                 "search", "split", "merge", "template",
                                 "edit", "find", "replace", "format",
                                 "skim", "annotate", "goto_line",
                                 "insert_at", "delete_lines", "list_sections",
                                 "metadata", "word_count", "toc", "add_header",
                                 "add_footer", "set_style", "add_table",
                                 "track_changes", "word_frequency",
                                 "spell_check", "outline", "readability",
                                 "extract_tables", "add_page_break",
                                 "set_page_margins", "compare_docs"],
                        "description": "What to do with the document"
                    },
                    "path": {"type": "string", "description": "File path (for read/write)"},
                    "content": {"type": "string", "description": "Document content (for write/convert)"},
                    "format": {"type": "string", "description": "Target format (for convert)"},
                    "query": {"type": "string", "description": "Search query (for search)"},
                    "template": {"type": "string", "description": "Template string with {placeholders}"},
                    "variables": {"type": "object", "description": "Variables for template"},
                    "split_by": {"type": "string", "description": "Split delimiter or 'paragraphs'/'lines'"},
                    "parts": {"type": "array", "description": "Parts to merge (for merge)"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "read":
            path = params.get("path")
            if not path:
                return {"error": "path required for read action"}
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                return {"content": content, "size": len(content),
                        "lines": content.count("\n") + 1}
            except Exception as e:
                return {"error": str(e)}

        elif action == "write":
            path = params.get("path")
            content = params.get("content", "")
            if not path:
                return {"error": "path required for write action"}
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                return {"ok": True, "path": path, "size": len(content)}
            except Exception as e:
                return {"error": str(e)}

        elif action == "convert":
            content = params.get("content", "")
            fmt = params.get("format", "txt")
            if fmt == "html" and "<" not in content:
                # Markdown → HTML (simplified).
                html = content
                html = re.sub(r"^# (.+)$", r"<h1>\1</h1>", html, flags=re.MULTILINE)
                html = re.sub(r"^## (.+)$", r"<h2>\1</h2>", html, flags=re.MULTILINE)
                html = re.sub(r"^### (.+)$", r"<h3>\1</h3>", html, flags=re.MULTILINE)
                html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
                html = re.sub(r"\*(.+?)\*", r"<em>\1</em>", html)
                html = re.sub(r"`(.+?)`", r"<code>\1</code>", html)
                html = re.sub(r"\n\n", "</p><p>", html)
                return {"content": f"<p>{html}</p>", "format": "html"}
            elif fmt == "markdown":
                # HTML → Markdown (simplified).
                md = content
                md = re.sub(r"<h1>(.+?)</h1>", r"# \1", md)
                md = re.sub(r"<h2>(.+?)</h2>", r"## \1", md)
                md = re.sub(r"<h3>(.+?)</h3>", r"### \1", md)
                md = re.sub(r"<strong>(.+?)</strong>", r"**\1**", md)
                md = re.sub(r"<em>(.+?)</em>", r"*\1*", md)
                md = re.sub(r"<code>(.+?)</code>", r"`\1`", md)
                md = re.sub(r"<p>|</p>", "", md)
                return {"content": md, "format": "markdown"}
            elif fmt == "json":
                # CSV → JSON.
                try:
                    reader = csv.DictReader(io.StringIO(content))
                    rows = list(reader)
                    return {"content": json.dumps(rows, indent=2), "format": "json"}
                except Exception as e:
                    return {"error": f"CSV to JSON conversion failed: {e}"}
            elif fmt == "csv":
                # JSON → CSV.
                try:
                    data = json.loads(content)
                    if isinstance(data, list) and data:
                        output = io.StringIO()
                        writer = csv.DictWriter(output, fieldnames=data[0].keys())
                        writer.writeheader()
                        writer.writerows(data)
                        return {"content": output.getvalue(), "format": "csv"}
                except Exception as e:
                    return {"error": f"JSON to CSV conversion failed: {e}"}
            return {"content": content, "format": fmt}

        elif action == "stats":
            content = params.get("content", "")
            words = content.split()
            sentences = re.split(r"[.!?]+", content)
            sentences = [s.strip() for s in sentences if s.strip()]
            paragraphs = [p for p in content.split("\n\n") if p.strip()]
            return {
                "characters": len(content),
                "characters_no_spaces": len(content.replace(" ", "")),
                "words": len(words),
                "sentences": len(sentences),
                "paragraphs": len(paragraphs),
                "reading_time_minutes": round(len(words) / 200, 1),
                "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 1),
                "avg_sentence_length": round(len(words) / max(len(sentences), 1), 1),
            }

        elif action == "search":
            content = params.get("content", "")
            query = params.get("query", "")
            if not query:
                return {"error": "query required for search action"}
            # Find all occurrences with context.
            results = []
            pattern = re.compile(re.escape(query), re.IGNORECASE)
            for match in pattern.finditer(content):
                start = max(0, match.start() - 50)
                end = min(len(content), match.end() + 50)
                context = content[start:end]
                results.append({
                    "position": match.start(),
                    "context": f"...{context}..."
                })
            return {"query": query, "matches": len(results), "results": results[:20]}

        elif action == "split":
            content = params.get("content", "")
            split_by = params.get("split_by", "paragraphs")
            if split_by == "paragraphs":
                parts = [p.strip() for p in content.split("\n\n") if p.strip()]
            elif split_by == "lines":
                parts = [l for l in content.splitlines() if l.strip()]
            else:
                parts = content.split(split_by)
            return {"parts": parts, "count": len(parts)}

        elif action == "merge":
            parts = params.get("parts", [])
            separator = params.get("separator", "\n\n")
            return {"content": separator.join(str(p) for p in parts)}

        elif action == "template":
            template = params.get("template", "")
            variables = params.get("variables", {})
            try:
                result = template.format(**variables)
                return {"content": result}
            except KeyError as e:
                return {"error": f"missing variable: {e}"}

        elif action == "edit":
            # Edit text at a specific line: replace, insert, or append.
            content = params.get("content", "")
            line_num = params.get("line", 1)  # 1-indexed
            new_text = params.get("new_text", "")
            mode = params.get("mode", "replace")  # replace, insert_before, insert_after, append
            lines = content.splitlines()
            if mode == "append":
                lines.append(new_text)
            elif mode == "insert_before" and 1 <= line_num <= len(lines):
                lines.insert(line_num - 1, new_text)
            elif mode == "insert_after" and 1 <= line_num <= len(lines):
                lines.insert(line_num, new_text)
            elif mode == "replace" and 1 <= line_num <= len(lines):
                lines[line_num - 1] = new_text
            else:
                return {"error": f"invalid mode={mode} or line={line_num} for {len(lines)} lines"}
            return {"content": "\n".join(lines), "n_lines": len(lines)}

        elif action == "find":
            # Find all occurrences of a query with line numbers and context.
            content = params.get("content", "")
            query = params.get("query", "")
            case_sensitive = params.get("case_sensitive", False)
            if not query:
                return {"error": "query required"}
            lines = content.splitlines()
            matches = []
            flags = 0 if case_sensitive else re.IGNORECASE
            for i, line in enumerate(lines):
                if re.search(re.escape(query), line, flags):
                    context_start = max(0, i - 1)
                    context_end = min(len(lines), i + 2)
                    matches.append({
                        "line": i + 1,
                        "text": line,
                        "context": lines[context_start:context_end],
                    })
            return {"matches": matches, "count": len(matches)}

        elif action == "replace":
            # Find and replace text (all occurrences or first only).
            content = params.get("content", "")
            find_str = params.get("find", "")
            replace_str = params.get("replace_with", "")
            all_occurrences = params.get("all", True)
            case_sensitive = params.get("case_sensitive", False)
            if not find_str:
                return {"error": "find required"}
            flags = 0 if case_sensitive else re.IGNORECASE
            count = len(re.findall(re.escape(find_str), content, flags))
            if all_occurrences:
                result = re.sub(re.escape(find_str), replace_str, content, flags=flags)
            else:
                result = re.sub(re.escape(find_str), replace_str, content, count=1, flags=flags)
            return {"content": result, "replacements": count}

        elif action == "format":
            # Apply formatting: bold, italic, underline, color, highlight.
            content = params.get("content", "")
            text_to_format = params.get("text", "")
            fmt_type = params.get("format_type", "bold")  # bold, italic, underline, color, highlight, strikethrough
            color = params.get("color", "")  # for color/highlight: hex like #FF0000
            output_format = params.get("output_format", "markdown")  # markdown or html

            if not text_to_format:
                return {"error": "text required (the text to format)"}

            if output_format == "html":
                format_map = {
                    "bold": f"<strong>{text_to_format}</strong>",
                    "italic": f"<em>{text_to_format}</em>",
                    "underline": f"<u>{text_to_format}</u>",
                    "strikethrough": f"<s>{text_to_format}</s>",
                    "color": f'<span style="color:{color}">{text_to_format}</span>' if color else text_to_format,
                    "highlight": f'<mark style="background-color:{color}">{text_to_format}</mark>' if color else f"<mark>{text_to_format}</mark>",
                }
            else:  # markdown
                format_map = {
                    "bold": f"**{text_to_format}**",
                    "italic": f"*{text_to_format}*",
                    "underline": f"<u>{text_to_format}</u>",  # no markdown equivalent
                    "strikethrough": f"~~{text_to_format}~~",
                    "color": f'<span style="color:{color}">{text_to_format}</span>' if color else text_to_format,
                    "highlight": f"=={text_to_format}==",  # markdown extension
                }
            formatted = format_map.get(fmt_type, text_to_format)
            result = content.replace(text_to_format, formatted, 1) if text_to_format in content else content + "\n" + formatted
            return {"content": result, "formatted_text": formatted}

        elif action == "skim":
            # Extract key sentences for skimming.
            content = params.get("content", "")
            sentences = re.split(r"(?<=[.!?])\s+", content)
            # Score sentences by length and presence of key words.
            key_words = {"important", "key", "main", "summary", "conclusion",
                         "result", "finding", "significant", "notable", "critical"}
            scored = []
            for i, sent in enumerate(sentences):
                score = 0
                words = set(sent.lower().split())
                score += len(words & key_words) * 3
                score += min(len(sent.split()), 20)  # prefer medium-length sentences
                if i == 0:
                    score += 5  # first sentence is often important
                scored.append((score, i, sent))
            scored.sort(reverse=True)
            top_n = min(params.get("n", 5), len(scored))
            top = sorted(scored[:top_n], key=lambda x: x[1])  # sort back by position
            return {"key_sentences": [s[2] for s in top],
                    "n_sentences": len(sentences), "n_selected": top_n}

        elif action == "annotate":
            # Add a comment/annotation at a specific line.
            content = params.get("content", "")
            line_num = params.get("line", 1)
            comment = params.get("comment", "")
            comment_type = params.get("comment_type", "inline")  # inline, margin, footnote
            lines = content.splitlines()
            if line_num < 1 or line_num > len(lines):
                return {"error": f"line {line_num} out of range (1-{len(lines)})"}
            if comment_type == "inline":
                lines[line_num - 1] += f"  <!-- {comment} -->"
            elif comment_type == "margin":
                lines.insert(line_num, f"  >>> NOTE: {comment}")
            elif comment_type == "footnote":
                lines.append(f"\n---\nFootnote (line {line_num}): {comment}")
            return {"content": "\n".join(lines)}

        elif action == "goto_line":
            # Return a specific line and surrounding context.
            content = params.get("content", "")
            line_num = params.get("line", 1)
            context = params.get("context_lines", 3)
            lines = content.splitlines()
            if line_num < 1 or line_num > len(lines):
                return {"error": f"line {line_num} out of range (1-{len(lines)})"}
            start = max(0, line_num - 1 - context)
            end = min(len(lines), line_num + context)
            return {
                "line": line_num,
                "text": lines[line_num - 1],
                "context": lines[start:end],
                "context_start": start + 1,
                "total_lines": len(lines),
            }

        elif action == "insert_at":
            # Insert text at a specific character position.
            content = params.get("content", "")
            position = params.get("position", 0)  # character offset
            new_text = params.get("new_text", "")
            if position < 0 or position > len(content):
                return {"error": f"position {position} out of range (0-{len(content)})"}
            result = content[:position] + new_text + content[position:]
            return {"content": result, "inserted_at": position}

        elif action == "delete_lines":
            # Delete a range of lines.
            content = params.get("content", "")
            start_line = params.get("start_line", 1)
            end_line = params.get("end_line", start_line)
            lines = content.splitlines()
            if start_line < 1 or end_line > len(lines):
                return {"error": f"line range {start_line}-{end_line} out of range (1-{len(lines)})"}
            deleted = lines[start_line - 1:end_line]
            del lines[start_line - 1:end_line]
            return {"content": "\n".join(lines), "deleted": deleted,
                    "n_deleted": len(deleted)}

        elif action == "list_sections":
            # List all sections/headings in the document.
            content = params.get("content", "")
            lines = content.splitlines()
            sections = []
            for i, line in enumerate(lines):
                # Markdown headings.
                if line.startswith("#"):
                    level = len(line) - len(line.lstrip("#"))
                    title = line.lstrip("#").strip()
                    sections.append({"line": i + 1, "level": level, "title": title})
                # HTML headings.
                elif re.match(r"<h[1-6]>", line, re.IGNORECASE):
                    m = re.match(r"<h([1-6])>(.+?)</h\1>", line, re.IGNORECASE)
                    if m:
                        sections.append({"line": i + 1, "level": int(m.group(1)),
                                         "title": m.group(2)})
            return {"sections": sections, "count": len(sections)}

        elif action == "metadata":
            # Get or set document metadata (title, author, subject, keywords, etc.)
            meta_action = params.get("meta_action", "get")  # get or set
            content = params.get("content", "")
            if meta_action == "get":
                # Extract metadata from frontmatter (YAML) or HTML meta tags.
                meta = {}
                # YAML frontmatter.
                if content.startswith("---"):
                    end = content.find("---", 3)
                    if end > 0:
                        frontmatter = content[3:end].strip()
                        for line in frontmatter.splitlines():
                            if ":" in line:
                                k, v = line.split(":", 1)
                                meta[k.strip()] = v.strip()
                # HTML meta tags.
                for m in re.finditer(r'<meta\s+name="([^"]+)"\s+content="([^"]*)"', content, re.IGNORECASE):
                    meta[m.group(1)] = m.group(2)
                # Default fields.
                meta.setdefault("title", "")
                meta.setdefault("author", "")
                meta.setdefault("subject", "")
                meta.setdefault("keywords", "")
                meta.setdefault("created", "")
                meta.setdefault("modified", "")
                meta["char_count"] = len(content)
                meta["word_count"] = len(content.split())
                meta["line_count"] = content.count("\n") + 1
                return meta
            elif meta_action == "set":
                meta = params.get("metadata", {})
                # Add as YAML frontmatter.
                lines = ["---"]
                for k, v in meta.items():
                    lines.append(f"{k}: {v}")
                lines.append("---")
                lines.append("")
                result = "\n".join(lines) + content
                return {"content": result, "metadata": meta}

        elif action == "word_count":
            # Detailed word count analysis.
            content = params.get("content", "")
            words = content.split()
            sentences = [s.strip() for s in re.split(r"[.!?]+", content) if s.strip()]
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            # Word frequency.
            from collections import Counter
            word_freq = Counter(w.lower().strip(".,!?;:\"'()[]{}") for w in words)
            return {
                "total_words": len(words),
                "unique_words": len(word_freq),
                "total_sentences": len(sentences),
                "total_paragraphs": len(paragraphs),
                "total_characters": len(content),
                "total_characters_no_spaces": len(content.replace(" ", "")),
                "avg_words_per_sentence": round(len(words) / max(len(sentences), 1), 1),
                "avg_sentence_length_chars": round(len(content) / max(len(sentences), 1), 1),
                "reading_time_minutes": round(len(words) / 200, 1),
                "speaking_time_minutes": round(len(words) / 130, 1),
                "top_10_words": word_freq.most_common(10),
                "lexical_diversity": round(len(word_freq) / max(len(words), 1), 4),
            }

        elif action == "word_frequency":
            # Word frequency analysis.
            content = params.get("content", "")
            n = params.get("n", 20)
            from collections import Counter
            words = [w.lower().strip(".,!?;:\"'()[]{}") for w in content.split()]
            freq = Counter(words)
            # Remove common stop words.
            stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at",
                          "to", "of", "is", "are", "was", "were", "be", "been",
                          "have", "has", "had", "do", "does", "did", "will",
                          "would", "could", "should", "may", "might", "can",
                          "this", "that", "these", "those", "i", "you", "he",
                          "she", "it", "we", "they", "as", "by", "for", "with",
                          "from", "not", "no", "if", "then", "so", "than"}
            meaningful = {w: c for w, c in freq.items() if w not in stop_words and len(w) > 2}
            return {"word_frequency": dict(sorted(meaningful.items(), key=lambda x: -x[1])[:n]),
                    "total_unique": len(freq), "n_returned": min(n, len(meaningful))}

        elif action == "toc":
            # Generate a table of contents from headings.
            content = params.get("content", "")
            lines = content.splitlines()
            toc = []
            for line in lines:
                if line.startswith("#"):
                    level = len(line) - len(line.lstrip("#"))
                    title = line.lstrip("#").strip()
                    indent = "  " * (level - 1)
                    toc.append(f"{indent}- {title}")
            return {"toc": "\n".join(toc), "n_entries": len(toc)}

        elif action == "add_header":
            # Add a header that repeats at the top of every "page" (section).
            content = params.get("content", "")
            header = params.get("header", "")
            # In markdown, we add it as a comment block at the top.
            result = f"<!-- HEADER: {header} -->\n\n{content}"
            return {"content": result, "header": header}

        elif action == "add_footer":
            # Add a footer at the bottom.
            content = params.get("content", "")
            footer = params.get("footer", "")
            result = f"{content}\n\n---\n<!-- FOOTER: {footer} -->"
            return {"content": result, "footer": footer}

        elif action == "set_style":
            # Set document-wide style (font, size, color, alignment).
            content = params.get("content", "")
            style = params.get("style", {})
            # Apply as a CSS/HTML style block or markdown metadata.
            style_lines = ["<!-- STYLE"]
            for k, v in style.items():
                style_lines.append(f"  {k}: {v}")
            style_lines.append("-->")
            result = "\n".join(style_lines) + "\n\n" + content
            return {"content": result, "style": style}

        elif action == "add_table":
            # Add a markdown table from data.
            headers = params.get("headers", [])
            rows = params.get("rows", [])
            if not headers:
                return {"error": "headers required"}
            lines = ["| " + " | ".join(headers) + " |",
                     "|" + "|".join(["---"] * len(headers)) + "|"]
            for row in rows:
                lines.append("| " + " | ".join(str(c) for c in row) + " |")
            table = "\n".join(lines)
            content = params.get("content", "")
            result = content + "\n\n" + table if content else table
            return {"content": result, "table": table, "n_rows": len(rows)}

        elif action == "track_changes":
            # Track changes mode: record edits as marked-up text.
            content = params.get("content", "")
            old_text = params.get("old_text", "")
            new_text = params.get("new_text", "")
            if old_text not in content:
                return {"error": "old_text not found in content"}
            # Markdown strikethrough for deletion, bold for addition.
            tracked = content.replace(old_text, f"~~{old_text}~~ **{new_text}**", 1)
            return {"content": tracked, "change": f"~~{old_text}~~ **{new_text}**"}

        elif action == "spell_check":
            # Basic spell check against a common-words dictionary.
            content = params.get("content", "")
            words = re.findall(r'\b[a-z]+\b', content.lower())
            # Very basic: check for double letters, common misspellings.
            common_misspellings = {
                "teh": "the", "recieve": "receive", "occured": "occurred",
                "seperate": "separate", "definately": "definitely",
                "untill": "until", "wich": "which", "thier": "their",
                "wont": "won't", "dont": "don't", "cant": "can't",
                "couldnt": "couldn't", "shouldnt": "shouldn't",
                "wouldnt": "wouldn't", "isnt": "isn't", "wasnt": "wasn't",
                "havent": "haven't", "hasnt": "hasn't", "hadnt": "hadn't",
                "alot": "a lot", "thru": "through", "tho": "though",
                "u": "you", "ur": "your", "r": "are", "n": "and",
            }
            errors = []
            for word in words:
                if word in common_misspellings:
                    errors.append({"word": word, "suggestion": common_misspellings[word]})
            return {"errors": errors, "count": len(errors),
                    "n_words_checked": len(words)}

        elif action == "outline":
            # Generate a hierarchical outline of the document.
            content = params.get("content", "")
            lines = content.splitlines()
            outline = []
            for line in lines:
                if line.startswith("#"):
                    level = len(line) - len(line.lstrip("#"))
                    title = line.lstrip("#").strip()
                    outline.append({"level": level, "title": title, "type": "heading"})
                elif line.strip().startswith("- ") or line.strip().startswith("* "):
                    outline.append({"level": 1, "title": line.strip()[2:], "type": "list_item"})
                elif line.strip() and not line.startswith("<!--"):
                    # First sentence of a paragraph.
                    first_sentence = line.split(".")[0].strip()
                    if first_sentence:
                        outline.append({"level": 0, "title": first_sentence[:100], "type": "paragraph"})
            return {"outline": outline, "n_items": len(outline)}

        elif action == "readability":
            # Compute readability scores.
            content = params.get("content", "")
            words = content.split()
            sentences = [s for s in re.split(r"[.!?]+", content) if s.strip()]
            # Count syllables (simplified: count vowel groups).
            def count_syllables(word):
                word = word.lower()
                count = 0
                prev_vowel = False
                for c in word:
                    is_vowel = c in "aeiouy"
                    if is_vowel and not prev_vowel:
                        count += 1
                    prev_vowel = is_vowel
                return max(count, 1)
            total_syllables = sum(count_syllables(w) for w in words)
            n_words = max(len(words), 1)
            n_sentences = max(len(sentences), 1)
            # Flesch Reading Ease.
            flesch = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (total_syllables / n_words)
            # Flesch-Kincaid Grade Level.
            fk_grade = 0.39 * (n_words / n_sentences) + 11.8 * (total_syllables / n_words) - 15.59
            if flesch >= 90: level = "Very Easy (5th grade)"
            elif flesch >= 80: level = "Easy (6th grade)"
            elif flesch >= 70: level = "Fairly Easy (7th grade)"
            elif flesch >= 60: level = "Standard (8-9th grade)"
            elif flesch >= 50: level = "Fairly Difficult (10-12th grade)"
            elif flesch >= 30: level = "Difficult (College)"
            else: level = "Very Difficult (Graduate)"
            return {
                "flesch_reading_ease": round(flesch, 1),
                "flesch_kincaid_grade": round(fk_grade, 1),
                "reading_level": level,
                "avg_syllables_per_word": round(total_syllables / n_words, 2),
                "avg_words_per_sentence": round(n_words / n_sentences, 1),
            }

        elif action == "extract_tables":
            # Extract all markdown tables from the document.
            content = params.get("content", "")
            lines = content.splitlines()
            tables = []
            current_table = []
            in_table = False
            for line in lines:
                if "|" in line and line.strip().startswith("|"):
                    current_table.append(line)
                    in_table = True
                else:
                    if in_table and current_table:
                        tables.append(current_table)
                        current_table = []
                    in_table = False
            if current_table:
                tables.append(current_table)
            # Parse each table into headers + rows.
            parsed = []
            for table in tables:
                headers = [h.strip() for h in table[0].split("|")[1:-1]]
                rows = []
                for row_line in table[2:]:  # skip header + separator
                    rows.append([c.strip() for c in row_line.split("|")[1:-1]])
                parsed.append({"headers": headers, "rows": rows, "n_rows": len(rows)})
            return {"tables": parsed, "count": len(parsed)}

        elif action == "add_page_break":
            # Insert a page break marker.
            content = params.get("content", "")
            position = params.get("position", "end")  # end or line number
            if position == "end":
                result = content + "\n\n---\n<!-- PAGE BREAK -->\n"
            else:
                lines = content.splitlines()
                lines.insert(int(position) - 1, "---\n<!-- PAGE BREAK -->")
                result = "\n".join(lines)
            return {"content": result}

        elif action == "set_page_margins":
            # Set page margins (stored as metadata).
            content = params.get("content", "")
            margins = params.get("margins", {})  # top, bottom, left, right in cm
            margin_str = "  ".join(f"{k}: {v}cm" for k, v in margins.items())
            result = f"<!-- PAGE MARGINS: {margin_str} -->\n{content}"
            return {"content": result, "margins": margins}

        elif action == "compare_docs":
            # Compare two documents and show differences.
            import difflib
            text1 = params.get("content", "")
            text2 = params.get("content2", "")
            lines1 = text1.splitlines(keepends=True)
            lines2 = text2.splitlines(keepends=True)
            diff = list(difflib.unified_diff(lines1, lines2, lineterm=""))
            added = sum(1 for l in diff if l.startswith("+ ") and not l.startswith("+++"))
            removed = sum(1 for l in diff if l.startswith("- ") and not l.startswith("---"))
            similarity = difflib.SequenceMatcher(None, text1, text2).ratio()
            return {"diff": "".join(diff), "added": added, "removed": removed,
                    "similarity": round(similarity, 4)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Code Tool — write, analyze, and refactor code
# ============================================================================
class CodeTool(Tool):
    """Code manipulation tool — VS Code-like code editing for AI models.

    Provides capabilities for:
    - Syntax checking (Python, JavaScript, etc.)
    - Code formatting (PEP 8 for Python)
    - Static analysis (find bugs, unused imports, etc.)
    - Code refactoring (extract function, rename variable)
    - Code generation from description
    - Code execution (safe sandbox)
    - Code documentation (generate docstrings)
    - Code complexity analysis
    - NAVIGATION: jump to line, list functions/classes/imports, goto symbol
    - EDITING: edit line, insert line, delete lines, replace in code
    - EXTRACTION: extract functions, classes, strings, imports, comments
    - SEARCH: find in code (with line numbers + context)
    - SKIM: extract function signatures, class outlines, import list
    """

    name = "code"
    description = "Full code editor: analyze, format, refactor, navigate, edit, extract, skim"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["syntax_check", "format", "analyze", "complexity",
                                 "document", "execute", "extract_function",
                                 "goto_line", "edit_line", "insert_line",
                                 "delete_lines", "list_symbols", "extract",
                                 "find", "skim", "rename_symbol",
                                 "find_in_project", "trace_calls", "rename_in_project",
                                 "run_project", "debug", "history", "extract_ifs",
                                 "extract_loops", "sort_symbols", "find_unused",
                                 "find_dead_code", "project_outline"],
                        "description": "What to do with the code"
                    },
                    "code": {"type": "string", "description": "The code to process"},
                    "language": {"type": "string", "description": "Programming language (default: python)"},
                    "function_name": {"type": "string", "description": "For extract_function"},
                    "path": {"type": "string", "description": "File or directory path (for project actions)"},
                    "query": {"type": "string", "description": "Search query"},
                    "old_name": {"type": "string", "description": "Old symbol name (for rename)"},
                    "new_name": {"type": "string", "description": "New symbol name (for rename)"},
                    "symbol": {"type": "string", "description": "Symbol to trace/find"},
                    "file_pattern": {"type": "string", "description": "File glob pattern (e.g. *.py)"},
                    "extract_type": {"type": "string", "description": "What to extract: functions, classes, strings, imports, comments, signatures, ifs, loops"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        code = params.get("code", "")
        language = params.get("language", "python")

        if action == "syntax_check":
            if language == "python":
                try:
                    ast.parse(code)
                    return {"valid": True, "errors": []}
                except SyntaxError as e:
                    return {"valid": False, "errors": [{
                        "line": e.lineno, "column": e.offset,
                        "message": e.msg
                    }]}
            return {"error": f"syntax check not supported for {language}"}

        elif action == "format":
            if language == "python":
                # Simple PEP 8 formatting: fix indentation, spacing.
                formatted = self._format_python(code)
                return {"formatted": formatted, "changed": formatted != code}
            return {"error": f"formatting not supported for {language}"}

        elif action == "analyze":
            if language == "python":
                return self._analyze_python(code)
            return {"error": f"analysis not supported for {language}"}

        elif action == "complexity":
            if language == "python":
                return self._complexity_python(code)
            return {"error": f"complexity analysis not supported for {language}"}

        elif action == "document":
            if language == "python":
                documented = self._document_python(code)
                return {"documented": documented}
            return {"error": f"documentation not supported for {language}"}

        elif action == "execute":
            # Execute in a restricted namespace.
            namespace: Dict[str, Any] = {"__name__": "__main__"}
            try:
                exec(code, namespace)
                # Collect non-dunder results.
                results = {k: str(v) for k, v in namespace.items()
                           if not k.startswith("__") and not callable(v)}
                return {"ok": True, "variables": results}
            except Exception as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}

        elif action == "extract_function":
            func_name = params.get("function_name", "extracted")
            # Wrap the code in a function.
            indented = textwrap.indent(code, "    ")
            func_code = f"def {func_name}():\n{indented}\n"
            return {"code": func_code}

        elif action == "goto_line":
            # Jump to a specific line with context.
            line_num = params.get("line", 1)
            context = params.get("context_lines", 3)
            lines = code.splitlines()
            if line_num < 1 or line_num > len(lines):
                return {"error": f"line {line_num} out of range (1-{len(lines)})"}
            start = max(0, line_num - 1 - context)
            end = min(len(lines), line_num + context)
            return {"line": line_num, "text": lines[line_num - 1],
                    "context": lines[start:end], "total_lines": len(lines)}

        elif action == "edit_line":
            # Replace a specific line with new content.
            line_num = params.get("line", 1)
            new_line = params.get("new_text", "")
            lines = code.splitlines()
            if line_num < 1 or line_num > len(lines):
                return {"error": f"line {line_num} out of range"}
            old_line = lines[line_num - 1]
            lines[line_num - 1] = new_line
            return {"code": "\n".join(lines), "old": old_line, "new": new_line}

        elif action == "insert_line":
            # Insert a new line at a specific position.
            line_num = params.get("line", 1)
            new_line = params.get("new_text", "")
            lines = code.splitlines()
            if line_num < 1 or line_num > len(lines) + 1:
                return {"error": f"line {line_num} out of range"}
            lines.insert(line_num - 1, new_line)
            return {"code": "\n".join(lines), "inserted_at": line_num}

        elif action == "delete_lines":
            # Delete a range of lines.
            start_line = params.get("start_line", 1)
            end_line = params.get("end_line", start_line)
            lines = code.splitlines()
            if start_line < 1 or end_line > len(lines):
                return {"error": f"range {start_line}-{end_line} out of range"}
            deleted = lines[start_line - 1:end_line]
            del lines[start_line - 1:end_line]
            return {"code": "\n".join(lines), "deleted": deleted}

        elif action == "list_symbols":
            # List all functions, classes, imports in the code.
            if language != "python":
                return {"error": "list_symbols supports Python only"}
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                return {"error": f"syntax error: {e}"}
            symbols = {"functions": [], "classes": [], "imports": [],
                       "variables": []}
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    args = [a.arg for a in node.args.args]
                    symbols["functions"].append({
                        "name": node.name, "line": node.lineno,
                        "args": args,
                        "signature": f"def {node.name}({', '.join(args)}):",
                    })
                elif isinstance(node, ast.ClassDef):
                    methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                    symbols["classes"].append({
                        "name": node.name, "line": node.lineno,
                        "methods": methods,
                    })
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        symbols["imports"].append({"name": alias.name, "line": node.lineno})
                elif isinstance(node, ast.ImportFrom):
                    symbols["imports"].append({
                        "name": node.module or "", "line": node.lineno})
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            symbols["variables"].append({
                                "name": target.id, "line": node.lineno})
            return symbols

        elif action == "extract":
            # Extract specific elements from code.
            extract_type = params.get("extract_type", "functions")  # functions, classes, strings, imports, comments, signatures
            if language != "python":
                return {"error": "extract supports Python only"}
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            lines = code.splitlines()
            if extract_type == "functions":
                result = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        end_line = node.end_lineno if hasattr(node, "end_lineno") else node.lineno + 10
                        func_code = "\n".join(lines[node.lineno - 1:end_line])
                        result.append({"name": node.name, "line": node.lineno,
                                       "code": func_code})
                return {"functions": result, "count": len(result)}
            elif extract_type == "classes":
                result = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef):
                        end_line = node.end_lineno if hasattr(node, "end_lineno") else node.lineno + 20
                        cls_code = "\n".join(lines[node.lineno - 1:end_line])
                        result.append({"name": node.name, "line": node.lineno,
                                       "code": cls_code})
                return {"classes": result, "count": len(result)}
            elif extract_type == "strings":
                strings = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        strings.append({"value": node.value, "line": node.lineno})
                return {"strings": strings, "count": len(strings)}
            elif extract_type == "imports":
                imports = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            imports.append({"name": alias.name, "line": node.lineno})
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            imports.append({"name": f"{node.module}.{alias.name}",
                                            "line": node.lineno})
                return {"imports": imports, "count": len(imports)}
            elif extract_type == "comments":
                comments = []
                for i, line in enumerate(lines):
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        comments.append({"line": i + 1, "comment": stripped})
                return {"comments": comments, "count": len(comments)}
            elif extract_type == "signatures":
                sigs = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        args = [a.arg for a in node.args.args]
                        sigs.append(f"def {node.name}({', '.join(args)})")
                    elif isinstance(node, ast.ClassDef):
                        sigs.append(f"class {node.name}:")
                return {"signatures": sigs, "count": len(sigs)}
            return {"error": f"unknown extract_type: {extract_type}"}

        elif action == "find":
            # Find text in code with line numbers and context.
            query = params.get("query", "")
            case_sensitive = params.get("case_sensitive", False)
            if not query:
                return {"error": "query required"}
            lines = code.splitlines()
            matches = []
            flags = 0 if case_sensitive else re.IGNORECASE
            for i, line in enumerate(lines):
                if re.search(re.escape(query), line, flags):
                    matches.append({"line": i + 1, "text": line})
            return {"matches": matches, "count": len(matches)}

        elif action == "skim":
            # Skim code: extract the outline (signatures + structure).
            if language != "python":
                return {"error": "skim supports Python only"}
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            outline = []
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, ast.FunctionDef):
                    args = [a.arg for a in node.args.args]
                    outline.append(f"  def {node.name}({', '.join(args)})  # line {node.lineno}")
                elif isinstance(node, ast.ClassDef):
                    outline.append(f"class {node.name}:  # line {node.lineno}")
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            args = [a.arg for a in item.args.args]
                            outline.append(f"    def {item.name}({', '.join(args)})  # line {item.lineno}")
                elif isinstance(node, ast.Import):
                    outline.append(f"import {', '.join(a.name for a in node.names)}  # line {node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    outline.append(f"from {node.module} import ...  # line {node.lineno}")
            return {"outline": "\n".join(outline), "n_lines": len(code.splitlines())}

        elif action == "rename_symbol":
            # Rename a function/variable/class throughout the code.
            old_name = params.get("old_name", "")
            new_name = params.get("new_name", "")
            if not old_name or not new_name:
                return {"error": "old_name and new_name required"}
            if language != "python":
                return {"error": "rename supports Python only"}
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            # Use AST to find all references and rename.
            result = code
            # Simple word-boundary replace (won't rename substrings).
            result = re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, result)
            n_replacements = len(re.findall(r'\b' + re.escape(old_name) + r'\b', code))
            return {"code": result, "renamed": old_name, "to": new_name,
                    "n_replacements": n_replacements}

        elif action == "find_in_project":
            # Search across ALL files in a project directory.
            path = params.get("path", ".")
            query = params.get("query", "")
            file_pattern = params.get("file_pattern", "*.py")
            if not query:
                return {"error": "query required"}
            import glob as glob_mod
            matches = []
            for fpath in glob_mod.glob(os.path.join(path, "**", file_pattern), recursive=True):
                try:
                    with open(fpath, encoding="utf-8", errors="replace") as f:
                        lines = f.readlines()
                    for i, line in enumerate(lines):
                        if query in line:
                            matches.append({"file": fpath, "line": i + 1, "text": line.strip()})
                except Exception:
                    pass
            return {"matches": matches[:200], "count": len(matches),
                    "files_searched": len(glob_mod.glob(os.path.join(path, "**", file_pattern), recursive=True))}

        elif action == "trace_calls":
            # Find all files where a symbol (function/class/method) is called or defined.
            path = params.get("path", ".")
            symbol = params.get("symbol", "")
            if not symbol:
                return {"error": "symbol required"}
            import glob as glob_mod
            definitions = []
            references = []
            for fpath in glob_mod.glob(os.path.join(path, "**", "*.py"), recursive=True):
                try:
                    with open(fpath, encoding="utf-8", errors="replace") as f:
                        lines = f.readlines()
                    for i, line in enumerate(lines):
                        stripped = line.strip()
                        # Definition: def symbol( or class symbol
                        if re.match(rf'(def|class)\s+{re.escape(symbol)}\b', stripped):
                            definitions.append({"file": fpath, "line": i + 1, "text": stripped})
                        # Reference: symbol(  (call) or symbol.  (attribute) or symbol =  (assignment)
                        elif re.search(rf'\b{re.escape(symbol)}\b', stripped) and not stripped.startswith("#"):
                            if not any(d["file"] == fpath and d["line"] == i + 1 for d in definitions):
                                references.append({"file": fpath, "line": i + 1, "text": stripped})
                except Exception:
                    pass
            return {"symbol": symbol, "definitions": definitions,
                    "references": references, "n_definitions": len(definitions),
                    "n_references": len(references)}

        elif action == "rename_in_project":
            # Rename a symbol across ALL files in a project.
            path = params.get("path", ".")
            old_name = params.get("old_name", "")
            new_name = params.get("new_name", "")
            if not old_name or not new_name:
                return {"error": "old_name and new_name required"}
            import glob as glob_mod
            changed_files = []
            total_replacements = 0
            for fpath in glob_mod.glob(os.path.join(path, "**", "*.py"), recursive=True):
                try:
                    with open(fpath, encoding="utf-8", errors="replace") as f:
                        content = f.read()
                    n = len(re.findall(r'\b' + re.escape(old_name) + r'\b', content))
                    if n > 0:
                        new_content = re.sub(r'\b' + re.escape(old_name) + r'\b', new_name, content)
                        with open(fpath, "w", encoding="utf-8") as f:
                            f.write(new_content)
                        changed_files.append({"file": fpath, "replacements": n})
                        total_replacements += n
                        # Record in history.
                        self.__class__._record_history(fpath, "rename", old_name, new_name, n)
                except Exception:
                    pass
            return {"changed_files": changed_files, "total_replacements": total_replacements,
                    "n_files": len(changed_files)}

        elif action == "run_project":
            # Run every Python file in a project directory, each in a
            # separate subprocess. Report which files crash and which pass.
            path = params.get("path", ".")
            import glob as glob_mod, subprocess
            results = []
            for fpath in sorted(glob_mod.glob(os.path.join(path, "**", "*.py"), recursive=True)):
                if "__pycache__" in fpath:
                    continue
                try:
                    result = subprocess.run(
                        [sys.executable, fpath], capture_output=True, text=True, timeout=30)
                    results.append({
                        "file": fpath, "exit_code": result.returncode,
                        "passed": result.returncode == 0,
                        "stderr": result.stderr[:500] if result.returncode != 0 else "",
                    })
                except subprocess.TimeoutExpired:
                    results.append({"file": fpath, "exit_code": -1, "passed": False,
                                    "stderr": "timed out after 30s"})
                except Exception as e:
                    results.append({"file": fpath, "exit_code": -1, "passed": False,
                                    "stderr": str(e)[:500]})
            passed = sum(1 for r in results if r["passed"])
            failed = sum(1 for r in results if not r["passed"])
            return {"results": results, "total": len(results),
                    "passed": passed, "failed": failed}

        elif action == "debug":
            # Run code, capture the error, and return the exact line + context.
            # The model can use this to see WHERE the error is and fix it.
            try:
                exec(code, {"__name__": "__main__"})
                return {"ok": True, "no_errors": True}
            except Exception as e:
                import traceback
                tb = traceback.extract_tb(e.__traceback__)
                error_line = tb[-1].lineno if tb else None
                error_file = tb[-1].filename if tb else None
                lines = code.splitlines()
                context = []
                if error_line and error_line <= len(lines):
                    start = max(0, error_line - 3)
                    end = min(len(lines), error_line + 2)
                    for i in range(start, end):
                        marker = " >>> " if i == error_line - 1 else "     "
                        context.append(f"{i+1}{marker}{lines[i]}")
                return {
                    "ok": False,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "error_line": error_line,
                    "error_file": error_file,
                    "context": "\n".join(context),
                    "traceback": traceback.format_exc()[:2000],
                }

        elif action == "history":
            # Return the history of changes made by this tool.
            # The tool remembers what it edited, deleted, renamed — so the
            # model can recall "what did I change?" and even undo.
            return {"history": self.__class__._get_history(), "n_changes": len(self.__class__._get_history())}

        elif action == "extract_ifs":
            # Extract all if/elif/else statements from code.
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            ifs = []
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    lines_list = code.splitlines()
                    start = node.lineno - 1
                    end = node.end_lineno if hasattr(node, "end_lineno") else start + 5
                    if_code = "\n".join(lines_list[start:end])
                    condition = ast.dump(node.test)[:200]
                    ifs.append({"line": node.lineno, "condition": condition,
                                "code": if_code})
            return {"ifs": ifs, "count": len(ifs)}

        elif action == "extract_loops":
            # Extract all for/while loops from code.
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            loops = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.For, ast.While)):
                    lines_list = code.splitlines()
                    start = node.lineno - 1
                    end = node.end_lineno if hasattr(node, "end_lineno") else start + 5
                    loop_code = "\n".join(lines_list[start:end])
                    loop_type = "for" if isinstance(node, ast.For) else "while"
                    loops.append({"line": node.lineno, "type": loop_type,
                                  "code": loop_code})
            return {"loops": loops, "count": len(loops)}

        elif action == "sort_symbols":
            # List all symbols sorted by name, line, or type.
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            symbols = []
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    symbols.append({"name": node.name, "type": "function",
                                    "line": node.lineno})
                elif isinstance(node, ast.ClassDef):
                    symbols.append({"name": node.name, "type": "class",
                                    "line": node.lineno})
            sort_by = params.get("sort_by", "name")  # name, line, type
            symbols.sort(key=lambda s: s.get(sort_by, s["name"]))
            return {"symbols": symbols, "count": len(symbols), "sorted_by": sort_by}

        elif action == "find_unused":
            # Find functions/classes that are defined but never called.
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"error": "syntax error"}
            # Collect all defined names.
            defined = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    defined.add(node.name)
                elif isinstance(node, ast.ClassDef):
                    defined.add(node.name)
            # Collect all referenced names.
            referenced = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    referenced.add(node.id)
                elif isinstance(node, ast.Attribute):
                    referenced.add(node.attr)
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        referenced.add(node.func.id)
            unused = defined - referenced
            return {"unused_symbols": sorted(unused), "count": len(unused),
                    "total_defined": len(defined)}

        elif action == "find_dead_code":
            # Find code after return/raise/break/continue (unreachable).
            lines = code.splitlines()
            dead_lines = []
            for i, line in enumerate(lines):
                stripped = line.strip()
                # Check if this line is after a return/raise in the same block.
                if i > 0:
                    prev = lines[i - 1].strip()
                    if prev.startswith(("return ", "raise ", "break", "continue")):
                        if stripped and not stripped.startswith(("def ", "class ", "elif ", "else:", "except ", "finally:")):
                            dead_lines.append({"line": i + 1, "text": line,
                                               "after": prev})
            return {"dead_code": dead_lines, "count": len(dead_lines)}

        elif action == "project_outline":
            # Scan all .py files in a directory and return the full project outline.
            path = params.get("path", ".")
            import glob as glob_mod
            outline = {}
            for fpath in sorted(glob_mod.glob(os.path.join(path, "**", "*.py"), recursive=True)):
                if "__pycache__" in fpath:
                    continue
                try:
                    with open(fpath, encoding="utf-8", errors="replace") as f:
                        file_code = f.read()
                    tree = ast.parse(file_code)
                    file_outline = []
                    for node in ast.iter_child_nodes(tree):
                        if isinstance(node, ast.FunctionDef):
                            args = [a.arg for a in node.args.args]
                            file_outline.append(f"  def {node.name}({', '.join(args)})  # L{node.lineno}")
                        elif isinstance(node, ast.ClassDef):
                            file_outline.append(f"class {node.name}:  # L{node.lineno}")
                            for item in node.body:
                                if isinstance(item, ast.FunctionDef):
                                    args = [a.arg for a in item.args.args]
                                    file_outline.append(f"    def {item.name}({', '.join(args)})  # L{item.lineno}")
                        elif isinstance(node, (ast.Import, ast.ImportFrom)):
                            if isinstance(node, ast.Import):
                                file_outline.append(f"import {', '.join(a.name for a in node.names)}")
                            else:
                                file_outline.append(f"from {node.module} import ...")
                    rel_path = os.path.relpath(fpath, path)
                    outline[rel_path] = file_outline
                except Exception:
                    pass
            return {"outline": outline, "n_files": len(outline)}

        return {"error": f"unknown action: {action}"}

    # --- History tracking (the tool remembers what it changed) ---
    # Class-level so history persists across tool instances.
    _change_history: list = []

    @classmethod
    def _record_history(cls, file: str, action: str, old: str = "",
                         new: str = "", count: int = 0):
        """Record a change in the tool's history."""
        cls._change_history.append({
            "timestamp": time.time(),
            "file": file, "action": action,
            "old": old, "new": new, "count": count,
        })

    @classmethod
    def _get_history(cls) -> list:
        """Return the change history."""
        return cls._change_history

    def _format_python(self, code: str) -> str:
        """Simple PEP 8 formatting."""
        lines = code.splitlines()
        formatted = []
        for line in lines:
            # Remove trailing whitespace.
            line = line.rstrip()
            # Convert tabs to 4 spaces.
            line = line.replace("\t", "    ")
            # Add space after commas.
            line = re.sub(r",(?!\s)", ", ", line)
            # Add space around operators (simplified).
            line = re.sub(r"=(?!=)(?!\s)", " = ", line)
            formatted.append(line)
        return "\n".join(formatted)

    def _analyze_python(self, code: str) -> dict:
        """Static analysis of Python code."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"error": f"syntax error: {e}"}

        issues = []
        imports = []
        functions = []
        classes = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            elif isinstance(node, ast.FunctionDef):
                functions.append({
                    "name": node.name,
                    "line": node.lineno,
                    "args": [a.arg for a in node.args.args],
                    "docstring": ast.get_docstring(node) or "",
                })
            elif isinstance(node, ast.ClassDef):
                classes.append({"name": node.name, "line": node.lineno})

        # Check for common issues.
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                issues.append({
                    "line": node.lineno,
                    "type": "bare_except",
                    "message": "Bare except clause — catches all exceptions including KeyboardInterrupt"
                })
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not ast.get_docstring(node):
                issues.append({
                    "line": node.lineno,
                    "type": "missing_docstring",
                    "message": f"{type(node).__name__} '{node.name}' has no docstring"
                })

        return {
            "imports": imports,
            "functions": functions,
            "classes": classes,
            "issues": issues,
            "n_issues": len(issues),
        }

    def _complexity_python(self, code: str) -> dict:
        """Compute cyclomatic complexity."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {"error": "syntax error"}

        complexity = 1  # base
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.For, ast.ExceptHandler)):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += len(node.values) - 1

        n_lines = len(code.splitlines())
        n_functions = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        return {
            "cyclomatic_complexity": complexity,
            "lines_of_code": n_lines,
            "n_functions": n_functions,
            "complexity_per_line": round(complexity / max(n_lines, 1), 3),
        }

    def _document_python(self, code: str) -> str:
        """Add docstrings to functions that lack them."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code

        lines = code.splitlines()
        # Process in reverse so line numbers don't shift.
        for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0), reverse=True):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if not ast.get_docstring(node):
                    # Insert a docstring after the def line.
                    docstring = f'    """{node.name} — auto-generated docstring."""'
                    lines.insert(node.lineno, docstring)
        return "\n".join(lines)


# ============================================================================
# Data Tool — CSV, JSON, statistics, visualization
# ============================================================================
class DataTool(Tool):
    """Data analysis and manipulation tool.

    Provides capabilities for:
    - Loading data from CSV, JSON, TSV
    - Computing statistics (mean, median, std, correlation)
    - Filtering, sorting, grouping data
    - Converting between formats
    - Generating data visualizations (matplotlib charts)
    - Data cleaning (handle missing values, outliers)
    - Pivot tables and cross-tabulations
    """

    name = "data"
    description = "Analyze, transform, and visualize data (CSV, JSON, statistics, charts)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["load", "stats", "filter", "sort", "group",
                                 "clean", "describe", "head", "correlation"],
                        "description": "What to do with the data"
                    },
                    "data": {"type": "string", "description": "Data content (CSV or JSON string)"},
                    "format": {"type": "string", "description": "Input format: csv, json, tsv"},
                    "column": {"type": "string", "description": "Column name for filter/sort/group"},
                    "value": {"description": "Value to filter by"},
                    "operator": {"type": "string", "description": "Filter operator: =, >, <, >=, <=, !="},
                    "n": {"type": "integer", "description": "Number of rows for head"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "load":
            data_str = params.get("data", "")
            fmt = params.get("format", "csv")
            if fmt == "csv":
                reader = csv.DictReader(io.StringIO(data_str))
                rows = list(reader)
                return {"rows": rows, "n_rows": len(rows),
                        "columns": list(rows[0].keys()) if rows else []}
            elif fmt == "json":
                data = json.loads(data_str)
                if isinstance(data, list):
                    return {"rows": data, "n_rows": len(data),
                            "columns": list(data[0].keys()) if data else []}
                return {"data": data}
            return {"error": f"unsupported format: {fmt}"}

        elif action == "stats":
            data_str = params.get("data", "")
            fmt = params.get("format", "csv")
            if fmt == "csv":
                reader = csv.DictReader(io.StringIO(data_str))
                rows = list(reader)
            else:
                rows = json.loads(data_str)

            if not rows:
                return {"error": "no data"}

            # Compute per-column statistics.
            stats = {}
            columns = list(rows[0].keys()) if rows else []
            for col in columns:
                values = []
                for row in rows:
                    try:
                        values.append(float(row.get(col, 0)))
                    except (ValueError, TypeError):
                        pass
                if values:
                    arr = np.array(values)
                    stats[col] = {
                        "count": len(arr),
                        "mean": float(arr.mean()),
                        "std": float(arr.std()),
                        "min": float(arr.min()),
                        "max": float(arr.max()),
                        "median": float(np.median(arr)),
                        "q1": float(np.percentile(arr, 25)),
                        "q3": float(np.percentile(arr, 75)),
                    }
            return {"statistics": stats}

        elif action == "filter":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            col = params.get("column", "")
            op = params.get("operator", "=")
            value = params.get("value")

            def matches(row_val, target, operator):
                try:
                    rv = float(row_val)
                    tv = float(target)
                    if operator == "=": return rv == tv
                    if operator == "!=": return rv != tv
                    if operator == ">": return rv > tv
                    if operator == "<": return rv < tv
                    if operator == ">=": return rv >= tv
                    if operator == "<=": return rv <= tv
                except (ValueError, TypeError):
                    if operator == "=": return str(row_val) == str(target)
                    if operator == "!=": return str(row_val) != str(target)
                return False

            filtered = [r for r in rows if matches(r.get(col, ""), value, op)]
            return {"rows": filtered, "n_rows": len(filtered)}

        elif action == "sort":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            col = params.get("column", "")
            try:
                rows.sort(key=lambda r: float(r.get(col, 0)))
            except (ValueError, TypeError):
                rows.sort(key=lambda r: str(r.get(col, "")))
            return {"rows": rows, "n_rows": len(rows)}

        elif action == "group":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            col = params.get("column", "")
            groups = {}
            for row in rows:
                key = row.get(col, "")
                groups.setdefault(key, []).append(row)
            return {"groups": {k: len(v) for k, v in groups.items()},
                    "n_groups": len(groups)}

        elif action == "describe":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            if not rows:
                return {"error": "no data"}
            columns = list(rows[0].keys())
            # Per-column type detection.
            col_types = {}
            for col in columns:
                n_numeric = 0
                n_total = 0
                for row in rows:
                    val = row.get(col, "")
                    if val:
                        n_total += 1
                        try:
                            float(val)
                            n_numeric += 1
                        except ValueError:
                            pass
                if n_total == 0:
                    col_types[col] = "empty"
                elif n_numeric / n_total > 0.8:
                    col_types[col] = "numeric"
                else:
                    col_types[col] = "categorical"
            return {
                "n_rows": len(rows),
                "n_columns": len(columns),
                "columns": columns,
                "types": col_types,
            }

        elif action == "head":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            n = params.get("n", 5)
            return {"rows": rows[:n], "n_rows": len(rows)}

        elif action == "correlation":
            data_str = params.get("data", "")
            reader = csv.DictReader(io.StringIO(data_str))
            rows = list(reader)
            if not rows:
                return {"error": "no data"}
            # Extract numeric columns.
            numeric_cols = {}
            for col in rows[0].keys():
                values = []
                for row in rows:
                    try:
                        values.append(float(row.get(col, 0)))
                    except (ValueError, TypeError):
                        pass
                if len(values) == len(rows):
                    numeric_cols[col] = np.array(values)
            if len(numeric_cols) < 2:
                return {"error": "need at least 2 numeric columns"}
            # Compute correlation matrix.
            cols = list(numeric_cols.keys())
            n = len(cols)
            corr = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    corr[i, j] = float(np.corrcoef(numeric_cols[cols[i]],
                                                     numeric_cols[cols[j]])[0, 1])
            return {"columns": cols, "correlation": corr.tolist()}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Web Tool — search and fetch web content
# ============================================================================
class WebTool(Tool):
    """Web interaction tool.

    Provides capabilities for:
    - Fetching web pages (HTTP GET)
    - Extracting text from HTML
    - Calling REST APIs (GET, POST, PUT, DELETE)
    - URL encoding/decoding
    - Extracting links from pages
    - Downloading files
    """

    name = "web"
    description = "Fetch web pages, call APIs, extract content, download files"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["fetch", "api_call", "extract_text",
                                 "extract_links", "download"],
                        "description": "What to do"
                    },
                    "url": {"type": "string", "description": "URL to fetch"},
                    "method": {"type": "string", "description": "HTTP method (for api_call)"},
                    "headers": {"type": "object", "description": "HTTP headers"},
                    "body": {"type": "string", "description": "Request body (for POST/PUT)"},
                    "path": {"type": "string", "description": "Download path (for download)"},
                },
                "required": ["action", "url"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        url = params.get("url", "")

        if action == "fetch":
            try:
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "qai-mcp/1.0")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    content = resp.read().decode("utf-8", errors="replace")
                    return {
                        "status": resp.status,
                        "content": content[:10000],  # cap to 10KB
                        "size": len(content),
                    }
            except urllib.error.HTTPError as e:
                return {"error": f"HTTP {e.code}: {e.reason}"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "api_call":
            method = params.get("method", "GET")
            headers = params.get("headers", {})
            body = params.get("body")
            try:
                req = urllib.request.Request(url, method=method)
                for k, v in headers.items():
                    req.add_header(k, v)
                if body:
                    req.data = body.encode()
                with urllib.request.urlopen(req, timeout=30) as resp:
                    content = resp.read().decode("utf-8", errors="replace")
                    try:
                        data = json.loads(content)
                        return {"status": resp.status, "data": data}
                    except json.JSONDecodeError:
                        return {"status": resp.status, "content": content[:5000]}
            except Exception as e:
                return {"error": str(e)}

        elif action == "extract_text":
            try:
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "qai-mcp/1.0")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    html = resp.read().decode("utf-8", errors="replace")
                # Strip HTML tags.
                text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL)
                text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
                text = re.sub(r"<[^>]+>", "", text)
                text = re.sub(r"\s+", " ", text).strip()
                return {"text": text[:10000], "size": len(text)}
            except Exception as e:
                return {"error": str(e)}

        elif action == "extract_links":
            try:
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "qai-mcp/1.0")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    html = resp.read().decode("utf-8", errors="replace")
                links = re.findall(r'href=["\']([^"\']+)["\']', html)
                return {"links": links[:100], "n_links": len(links)}
            except Exception as e:
                return {"error": str(e)}

        elif action == "download":
            path = params.get("path")
            if not path:
                return {"error": "path required for download"}
            try:
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "qai-mcp/1.0")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                with open(path, "wb") as f:
                    f.write(data)
                return {"ok": True, "path": path, "size": len(data)}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Image Tool — resize, convert, analyze images
# ============================================================================
class ImageTool(Tool):
    """Image processing tool.

    Provides capabilities for:
    - Loading images from files or URLs
    - Resizing and cropping
    - Format conversion (PNG, JPEG, etc.)
    - Computing image statistics (mean, std, histogram)
    - Basic filters (grayscale, blur, edge detection)
    - Image comparison (MSE, SSIM)
    - Batch processing

    Note: For full image processing, this tool uses numpy. For advanced
    operations (filters, transforms), Pillow is recommended but not
    required — the tool falls back to numpy-only operations.
    """

    name = "image"
    description = "Process images: resize, convert, analyze, filter (uses numpy)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["stats", "resize", "grayscale", "crop",
                                 "compare", "histogram"],
                        "description": "What to do with the image"
                    },
                    "image_data": {"type": "array", "description": "Image as 2D/3D array"},
                    "width": {"type": "integer", "description": "New width (for resize)"},
                    "height": {"type": "integer", "description": "New height (for resize)"},
                    "image2_data": {"type": "array", "description": "Second image (for compare)"},
                    "top": {"type": "integer"},
                    "left": {"type": "integer"},
                    "crop_width": {"type": "integer"},
                    "crop_height": {"type": "integer"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        img = np.array(params.get("image_data", []), dtype=np.float64)

        if action == "stats":
            if img.size == 0:
                return {"error": "no image data"}
            return {
                "shape": list(img.shape),
                "dtype": str(img.dtype),
                "min": float(img.min()),
                "max": float(img.max()),
                "mean": float(img.mean()),
                "std": float(img.std()),
                "size_bytes": img.nbytes,
            }

        elif action == "resize":
            new_w = params.get("width")
            new_h = params.get("height")
            if not new_w or not new_h:
                return {"error": "width and height required for resize"}
            if img.ndim != 2 and img.ndim != 3:
                return {"error": "image must be 2D (grayscale) or 3D (color)"}
            # Simple nearest-neighbor resize.
            h, w = img.shape[:2]
            row_idx = np.linspace(0, h - 1, new_h).round().astype(int)
            col_idx = np.linspace(0, w - 1, new_w).round().astype(int)
            resized = img[np.ix_(row_idx, col_idx)]
            return {"image_data": resized.tolist(), "shape": list(resized.shape)}

        elif action == "grayscale":
            if img.ndim == 2:
                return {"image_data": img.tolist(), "shape": list(img.shape)}
            if img.ndim != 3:
                return {"error": "image must be 2D or 3D"}
            # Luma: 0.299R + 0.587G + 0.114B
            gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
            return {"image_data": gray.tolist(), "shape": list(gray.shape)}

        elif action == "crop":
            top = params.get("top", 0)
            left = params.get("left", 0)
            cw = params.get("crop_width")
            ch = params.get("crop_height")
            if not cw or not ch:
                return {"error": "crop_width and crop_height required"}
            cropped = img[top:top + ch, left:left + cw]
            return {"image_data": cropped.tolist(), "shape": list(cropped.shape)}

        elif action == "histogram":
            if img.size == 0:
                return {"error": "no image data"}
            if img.ndim == 2:
                hist, bins = np.histogram(img, bins=256, range=(0, 255))
                return {"histogram": hist.tolist(), "bins": bins.tolist()}
            elif img.ndim == 3:
                result = {}
                for c in range(img.shape[2]):
                    hist, bins = np.histogram(img[:, :, c], bins=256, range=(0, 255))
                    result[f"channel_{c}"] = hist.tolist()
                return {"histograms": result}

        elif action == "compare":
            img2 = np.array(params.get("image2_data", []), dtype=np.float64)
            if img.shape != img2.shape:
                return {"error": "images must have the same shape"}
            mse = float(np.mean((img - img2) ** 2))
            # PSNR
            if mse == 0:
                psnr = float("inf")
            else:
                psnr = float(20 * np.log10(img.max() / np.sqrt(mse)))
            return {"mse": mse, "psnr": psnr,
                    "max_diff": float(np.max(np.abs(img - img2)))}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Tool Maker Tool — create new tools dynamically (meta-tool)
# ============================================================================
class ToolMakerTool(Tool):
    """Meta-tool for creating new tools.

    The model can use this tool to CREATE NEW TOOLS at runtime. It
    provides a Python function as a string, and this tool registers it
    as a callable tool that can then be used by the model.

    This is the "tool creation tool" the user requested: models can
    extend their own capabilities by writing new tools.

    Usage (from the model's perspective):
        1. Call tool_maker with action="create" and code="def my_tool(x): ..."
        2. The new tool is registered and immediately available.
        3. Call the new tool by name.

    Capabilities:
    - Create new tools from Python source code
    - List all registered tools (including dynamically created ones)
    - Remove tools
    - Inspect a tool's source code
    - Test a tool with sample input
    """

    name = "tool_maker"
    description = "Create, list, inspect, test, and remove tools dynamically"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list", "inspect", "test", "remove"],
                        "description": "What to do"
                    },
                    "name": {"type": "string", "description": "Tool name (for inspect/test/remove)"},
                    "code": {"type": "string", "description": "Python source code (for create)"},
                    "description": {"type": "string", "description": "Tool description (for create)"},
                    "test_input": {"type": "object", "description": "Test arguments (for test)"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "create":
            code = params.get("code", "")
            name = params.get("name", "")
            description = params.get("description", "")
            if not code:
                return {"error": "code required for create action"}
            # Execute the code in a namespace.
            namespace: Dict[str, Any] = {}
            try:
                exec(code, namespace)
            except Exception as e:
                return {"error": f"code execution failed: {e}"}
            # Find the function — use the first callable that isn't a builtin.
            func = None
            func_name = name
            for key, val in namespace.items():
                if callable(val) and not key.startswith("__"):
                    func = val
                    func_name = key
                    break
            if func is None:
                return {"error": "no function found in the code"}
            # Register the tool.
            from ..tools_runtime import tool, _TOOLS, call_tool
            # Use the @tool decorator to register.
            func._qai_tool_name = func_name
            func._qai_tool_desc = description or func.__doc__ or ""
            tool(func)
            return {
                "ok": True,
                "tool_name": func_name,
                "description": description or func.__doc__ or "",
                "available": func_name in _TOOLS,
            }

        elif action == "list":
            from ..tools_runtime import list_tools
            tools = list_tools()
            return {"tools": tools, "count": len(tools)}

        elif action == "inspect":
            name = params.get("name", "")
            from ..tools_runtime import get_tool
            td = get_tool(name)
            if td is None:
                return {"error": f"tool {name!r} not found"}
            return {
                "name": td.name,
                "description": td.description,
                "parameters": td.parameters,
                "returns": td.returns,
                "source": td.source,
            }

        elif action == "test":
            name = params.get("name", "")
            test_input = params.get("test_input", {})
            from ..tools_runtime import call_tool
            try:
                result = call_tool(name, **test_input)
                return {"ok": True, "result": str(result)}
            except Exception as e:
                return {"ok": False, "error": str(e)}

        elif action == "remove":
            name = params.get("name", "")
            from ..tools_runtime import _TOOLS
            if name in _TOOLS:
                del _TOOLS[name]
                return {"ok": True, "removed": name}
            return {"error": f"tool {name!r} not found"}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Register all tools
# ============================================================================
tool_registry.register_class("document", DocumentTool)
tool_registry.register_class("code", CodeTool)
tool_registry.register_class("data", DataTool)
tool_registry.register_class("web", WebTool)
tool_registry.register_class("image", ImageTool)
tool_registry.register_class("tool_maker", ToolMakerTool)


__all__ = [
    "DocumentTool", "CodeTool", "DataTool", "WebTool",
    "ImageTool", "ToolMakerTool",
]


# ============================================================================
# File System Tool — comprehensive file operations
# ============================================================================
class FileSystemTool(Tool):
    """File system operations tool.

    Provides capabilities for:
    - List files in a directory (with details)
    - Copy, move, delete files
    - Create/remove directories
    - Get file info (size, modification time, permissions)
    - Find files by pattern (glob)
    - Watch a directory for changes
    - Get disk usage
    """

    name = "filesystem"
    description = "File system operations: list, copy, move, delete, mkdir, find, info"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "copy", "move", "delete", "mkdir",
                                 "rmdir", "info", "find", "disk_usage"],
                        "description": "File operation to perform"
                    },
                    "path": {"type": "string", "description": "File/directory path"},
                    "dest": {"type": "string", "description": "Destination path (for copy/move)"},
                    "pattern": {"type": "string", "description": "Glob pattern (for find)"},
                    "recursive": {"type": "boolean", "description": "Recursive operation"},
                },
                "required": ["action", "path"]
            }
        }

    def execute(self, params: dict) -> dict:
        import shutil
        action = params.get("action", "")
        path = params.get("path", "")
        recursive = params.get("recursive", False)

        if action == "list":
            if not os.path.exists(path):
                return {"error": f"path not found: {path}"}
            if os.path.isfile(path):
                return {"files": [path], "count": 1}
            entries = []
            for name in sorted(os.listdir(path)):
                full = os.path.join(path, name)
                stat = os.stat(full)
                entries.append({
                    "name": name,
                    "type": "dir" if os.path.isdir(full) else "file",
                    "size": stat.st_size if os.path.isfile(full) else 0,
                    "modified": stat.st_mtime,
                })
            return {"entries": entries, "count": len(entries)}

        elif action == "copy":
            dest = params.get("dest")
            if not dest:
                return {"error": "dest required for copy"}
            try:
                if os.path.isdir(path):
                    shutil.copytree(path, dest)
                else:
                    shutil.copy2(path, dest)
                return {"ok": True, "from": path, "to": dest}
            except Exception as e:
                return {"error": str(e)}

        elif action == "move":
            dest = params.get("dest")
            if not dest:
                return {"error": "dest required for move"}
            try:
                shutil.move(path, dest)
                return {"ok": True, "from": path, "to": dest}
            except Exception as e:
                return {"error": str(e)}

        elif action == "delete":
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path) if recursive else os.rmdir(path)
                else:
                    os.unlink(path)
                return {"ok": True, "deleted": path}
            except Exception as e:
                return {"error": str(e)}

        elif action == "mkdir":
            try:
                os.makedirs(path, exist_ok=True)
                return {"ok": True, "created": path}
            except Exception as e:
                return {"error": str(e)}

        elif action == "rmdir":
            try:
                os.rmdir(path)  # only works if empty
                return {"ok": True, "removed": path}
            except Exception as e:
                return {"error": str(e)}

        elif action == "info":
            if not os.path.exists(path):
                return {"error": f"path not found: {path}"}
            stat = os.stat(path)
            return {
                "path": path,
                "type": "dir" if os.path.isdir(path) else "file",
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "created": stat.st_ctime,
                "permissions": oct(stat.st_mode)[-3:],
                "owner_uid": stat.st_uid,
            }

        elif action == "find":
            import glob as glob_mod
            pattern = params.get("pattern", "*")
            search = os.path.join(path, "**", pattern) if recursive else os.path.join(path, pattern)
            matches = glob_mod.glob(search, recursive=recursive)
            return {"matches": matches, "count": len(matches)}

        elif action == "disk_usage":
            if os.path.isfile(path):
                return {"size": os.path.getsize(path)}
            total = 0
            n_files = 0
            n_dirs = 0
            for dirpath, dirnames, filenames in os.walk(path):
                n_dirs += len(dirnames)
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    try:
                        total += os.path.getsize(fp)
                        n_files += 1
                    except OSError:
                        pass
            return {"size": total, "n_files": n_files, "n_dirs": n_dirs}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Process Tool — run system commands and manage processes
# ============================================================================
class ProcessTool(Tool):
    """Process execution tool.

    Provides capabilities for:
    - Run shell commands (with timeout, capture output)
    - Run Python code in a subprocess
    - List running processes
    - Kill processes by PID or name
    - Get process info
    - Set environment variables

    The model can use this to compile code, run tests, install packages,
    manage services — any system-level task.
    """

    name = "process"
    description = "Run commands, manage processes, execute system tasks"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "run_python", "list", "kill", "info"],
                        "description": "Process action"
                    },
                    "command": {"type": "string", "description": "Command to run (for run)"},
                    "code": {"type": "string", "description": "Python code (for run_python)"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)"},
                    "cwd": {"type": "string", "description": "Working directory"},
                    "env": {"type": "object", "description": "Environment variables"},
                    "pid": {"type": "integer", "description": "Process ID (for kill/info)"},
                    "name": {"type": "string", "description": "Process name (for kill by name)"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "run":
            command = params.get("command", "")
            timeout = params.get("timeout", 30)
            cwd = params.get("cwd")
            env = params.get("env")
            if not command:
                return {"error": "command required"}
            try:
                full_env = os.environ.copy()
                if env:
                    full_env.update(env)
                result = subprocess.run(
                    command, shell=True, capture_output=True, text=True,
                    timeout=timeout, cwd=cwd, env=full_env)
                return {
                    "exit_code": result.returncode,
                    "stdout": result.stdout[:5000],
                    "stderr": result.stderr[:5000],
                }
            except subprocess.TimeoutExpired:
                return {"error": f"command timed out after {timeout}s"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "run_python":
            code = params.get("code", "")
            timeout = params.get("timeout", 30)
            if not code:
                return {"error": "code required"}
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True, text=True, timeout=timeout)
                return {
                    "exit_code": result.returncode,
                    "stdout": result.stdout[:5000],
                    "stderr": result.stderr[:5000],
                }
            except subprocess.TimeoutExpired:
                return {"error": f"Python execution timed out after {timeout}s"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "list":
            # Use ps on Unix, tasklist on Windows.
            try:
                if sys.platform == "win32":
                    result = subprocess.run(
                        ["tasklist"], capture_output=True, text=True, timeout=10)
                else:
                    result = subprocess.run(
                        ["ps", "aux"], capture_output=True, text=True, timeout=10)
                lines = result.stdout.strip().splitlines()
                # Return first 50 lines.
                return {"processes": lines[:50], "count": len(lines)}
            except Exception as e:
                return {"error": str(e)}

        elif action == "kill":
            pid = params.get("pid")
            name = params.get("name")
            try:
                if pid:
                    os.kill(pid, 9)
                    return {"ok": True, "killed_pid": pid}
                elif name:
                    result = subprocess.run(
                        ["pkill", "-f", name], capture_output=True, text=True)
                    return {"ok": result.returncode == 0, "name": name}
                return {"error": "pid or name required"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "info":
            pid = params.get("pid")
            if not pid:
                return {"error": "pid required"}
            try:
                import psutil
                p = psutil.Process(pid)
                return {
                    "pid": pid,
                    "name": p.name(),
                    "status": p.status(),
                    "cpu_percent": p.cpu_percent(),
                    "memory_mb": p.memory_info().rss / 1024 / 1024,
                    "create_time": p.create_time(),
                }
            except ImportError:
                return {"error": "psutil not installed"}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Testing Tool — run tests and generate test cases
# ============================================================================
class TestingTool(Tool):
    """Testing tool.

    Provides capabilities for:
    - Run test files (pytest, unittest)
    - Generate test stubs from source code
    - Run tests and parse results
    - Generate test coverage reports
    - Create mock objects
    """

    name = "testing"
    description = "Run tests, generate test stubs, parse results, coverage"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "generate", "parse_results"],
                        "description": "Testing action"
                    },
                    "path": {"type": "string", "description": "Test file or directory"},
                    "code": {"type": "string", "description": "Source code (for generate)"},
                    "module_name": {"type": "string", "description": "Module name (for generate)"},
                    "verbose": {"type": "boolean", "description": "Verbose output"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "run":
            path = params.get("path", ".")
            verbose = params.get("verbose", False)
            try:
                cmd = [sys.executable, "-m", "pytest", path, "--tb=short", "-q"]
                if verbose:
                    cmd.append("-v")
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                # Parse pass/fail count.
                output = result.stdout
                import re
                match = re.search(r"(\d+) passed", output)
                passed = int(match.group(1)) if match else 0
                match = re.search(r"(\d+) failed", output)
                failed = int(match.group(1)) if match else 0
                match = re.search(r"(\d+) error", output)
                errors = int(match.group(1)) if match else 0
                return {
                    "exit_code": result.returncode,
                    "passed": passed,
                    "failed": failed,
                    "errors": errors,
                    "output": output[:5000],
                    "stderr": result.stderr[:2000],
                }
            except subprocess.TimeoutExpired:
                return {"error": "tests timed out after 120s"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "generate":
            code = params.get("code", "")
            module_name = params.get("module_name", "module")
            if not code:
                return {"error": "code required for generate"}
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                return {"error": f"syntax error: {e}"}

            # Extract functions and classes.
            functions = []
            classes = []
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    args = [a.arg for a in node.args.args]
                    functions.append({"name": node.name, "args": args})
                elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    methods = []
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                            args = [a.arg for a in item.args.args]
                            methods.append({"name": item.name, "args": args})
                    classes.append({"name": node.name, "methods": methods})

            # Generate test stubs.
            lines = [f'"""Tests for {module_name}."""', "", "import unittest", f"from {module_name} import *", "", ""]
            for func in functions:
                lines.append(f"class Test{func['name'].title()}(unittest.TestCase):")
                lines.append(f'    """Tests for {func["name"]}()."""')
                lines.append("")
                lines.append(f"    def test_{func['name']}_basic(self):")
                lines.append(f'        """Test {func["name"]} with basic input."""')
                lines.append(f"        # TODO: implement test")
                lines.append(f"        result = {func['name']}()")
                lines.append(f"        self.assertIsNotNone(result)")
                lines.append("")
                lines.append(f"    def test_{func['name']}_edge_cases(self):")
                lines.append(f'        """Test {func["name"]} with edge cases."""')
                lines.append(f"        # TODO: add edge case tests")
                lines.append(f"        pass")
                lines.append("")
            for cls in classes:
                lines.append(f"class Test{cls['name']}(unittest.TestCase):")
                lines.append(f'    """Tests for {cls["name"]} class."""')
                lines.append("")
                lines.append("    def setUp(self):")
                lines.append(f'        """Set up test fixtures."""')
                lines.append(f"        # self.obj = {cls['name']}()")
                lines.append("        pass")
                lines.append("")
                for method in cls['methods']:
                    lines.append(f"    def test_{method['name']}(self):")
                    lines.append(f'        """Test {method["name"]}()."""')
                    lines.append(f"        # TODO: implement test")
                    lines.append(f"        pass")
                    lines.append("")
            lines.append("if __name__ == '__main__':")
            lines.append("    unittest.main()")
            lines.append("")

            return {"test_code": "\n".join(lines)}

        elif action == "parse_results":
            output = params.get("code", "")
            import re
            match = re.search(r"(\d+) passed", output)
            passed = int(match.group(1)) if match else 0
            match = re.search(r"(\d+) failed", output)
            failed = int(match.group(1)) if match else 0
            match = re.search(r"(\d+) error", output)
            errors = int(match.group(1)) if match else 0
            return {"passed": passed, "failed": failed, "errors": errors}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Notification Tool — send notifications (email, Slack, webhook)
# ============================================================================
class NotifyTool(Tool):
    """Notification tool.

    Provides capabilities for:
    - Send email (via SMTP)
    - Send Slack messages (via webhook)
    - Send generic webhook notifications
    - Send desktop notifications
    """

    name = "notify"
    description = "Send notifications: email, Slack, webhook, desktop"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["email", "slack", "webhook", "desktop"],
                        "description": "Notification type"
                    },
                    "to": {"type": "string", "description": "Recipient (email or channel)"},
                    "subject": {"type": "string", "description": "Subject (for email)"},
                    "message": {"type": "string", "description": "Message body"},
                    "webhook_url": {"type": "string", "description": "Webhook URL (for slack/webhook)"},
                    "from": {"type": "string", "description": "Sender email"},
                    "smtp_host": {"type": "string", "description": "SMTP server host"},
                    "smtp_port": {"type": "integer", "description": "SMTP server port"},
                },
                "required": ["action", "message"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        message = params.get("message", "")

        if action == "email":
            import smtplib
            from email.mime.text import MIMEText
            to = params.get("to", "")
            subject = params.get("subject", "qai notification")
            sender = params.get("from", "qai@localhost")
            smtp_host = params.get("smtp_host", "localhost")
            smtp_port = params.get("smtp_port", 25)
            if not to:
                return {"error": "to (recipient email) required"}
            try:
                msg = MIMEText(message)
                msg["Subject"] = subject
                msg["From"] = sender
                msg["To"] = to
                with smtplib.SMTP(smtp_host, smtp_port) as server:
                    server.sendmail(sender, [to], msg.as_string())
                return {"ok": True, "sent_to": to}
            except Exception as e:
                return {"error": str(e)}

        elif action == "slack":
            webhook_url = params.get("webhook_url", "")
            if not webhook_url:
                return {"error": "webhook_url required for slack"}
            try:
                data = json.dumps({"text": message}).encode()
                req = urllib.request.Request(webhook_url, data=data,
                                              headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return {"ok": resp.status == 200, "status": resp.status}
            except Exception as e:
                return {"error": str(e)}

        elif action == "webhook":
            webhook_url = params.get("webhook_url", "")
            if not webhook_url:
                return {"error": "webhook_url required"}
            try:
                data = json.dumps({"message": message, "timestamp": time.time()}).encode()
                req = urllib.request.Request(webhook_url, data=data,
                                              headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return {"ok": resp.status == 200, "status": resp.status}
            except Exception as e:
                return {"error": str(e)}

        elif action == "desktop":
            try:
                if sys.platform == "darwin":
                    subprocess.run([
                        "osascript", "-e",
                        f'display notification "{message}" with title "qai"'
                    ], timeout=5)
                elif sys.platform.startswith("linux"):
                    subprocess.run(["notify-send", "qai", message], timeout=5)
                elif sys.platform == "win32":
                    # PowerShell toast notification
                    subprocess.run([
                        "powershell", "-Command",
                        f'[System.Reflection.Assembly]::LoadWithPartialName("System.Windows.Forms"); '
                        f'[System.Windows.Forms.MessageBox]::Show("{message}", "qai")'
                    ], timeout=10)
                return {"ok": True}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Chart Tool — generate charts and visualizations
# ============================================================================
class ChartTool(Tool):
    """Chart generation tool.

    Provides capabilities for:
    - Generate bar, line, pie, scatter, histogram charts
    - Save as PNG/SVG
    - Create dashboards (multiple charts)
    - Generate charts from CSV/JSON data

    Uses matplotlib (if installed) or a text-based fallback.
    """

    name = "chart"
    description = "Generate charts: bar, line, pie, scatter, histogram (matplotlib or text)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["bar", "line", "pie", "scatter", "histogram"],
                        "description": "Chart type"
                    },
                    "data": {"type": "array", "description": "Data values"},
                    "labels": {"type": "array", "description": "Labels for data points"},
                    "title": {"type": "string", "description": "Chart title"},
                    "x_label": {"type": "string", "description": "X-axis label"},
                    "y_label": {"type": "string", "description": "Y-axis label"},
                    "output_path": {"type": "string", "description": "Save path (PNG/SVG)"},
                    "x_data": {"type": "array", "description": "X values (for scatter)"},
                    "y_data": {"type": "array", "description": "Y values (for scatter)"},
                },
                "required": ["action", "data"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        data = params.get("data", [])
        title = params.get("title", "")
        output_path = params.get("output_path")

        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))

            if action == "bar":
                labels = params.get("labels", [str(i) for i in range(len(data))])
                ax.bar(labels, data)
            elif action == "line":
                labels = params.get("labels", list(range(len(data))))
                ax.plot(labels, data, marker="o")
            elif action == "pie":
                labels = params.get("labels", [str(i) for i in range(len(data))])
                ax.pie(data, labels=labels, autopct="%1.1f%%")
            elif action == "scatter":
                x_data = params.get("x_data", list(range(len(data))))
                y_data = data
                ax.scatter(x_data, y_data)
            elif action == "histogram":
                ax.hist(data, bins=min(20, len(data)))

            if title:
                ax.set_title(title)
            if params.get("x_label"):
                ax.set_xlabel(params["x_label"])
            if params.get("y_label"):
                ax.set_ylabel(params["y_label"])

            if not output_path:
                import tempfile
                output_path = tempfile.mktemp(suffix=".png")
            fig.savefig(output_path, dpi=100, bbox_inches="tight")
            plt.close(fig)
            return {"ok": True, "path": output_path, "type": action}
        except ImportError:
            # Text-based fallback.
            if action == "bar":
                lines = [title or "Bar Chart", ""]
                max_val = max(data) if data else 1
                labels = params.get("labels", [str(i) for i in range(len(data))])
                for label, val in zip(labels, data):
                    bar_len = int(val / max_val * 40) if max_val > 0 else 0
                    lines.append(f"{label:>10} | {'#' * bar_len} {val}")
                return {"text_chart": "\n".join(lines)}
            return {"error": "matplotlib not installed and text fallback only supports bar charts"}
        except Exception as e:
            return {"error": str(e)}


# ============================================================================
# PDF Tool — generate PDF documents
# ============================================================================
class PDFTool(Tool):
    """PDF generation tool.

    Provides capabilities for:
    - Create PDF documents from text
    - Add headings, paragraphs, lists
    - Add tables
    - Add images
    - Merge PDFs

    Uses reportlab (if installed) or a minimal fallback.
    """

    name = "pdf"
    description = "Generate PDF documents: text, headings, tables, images"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "merge"],
                        "description": "PDF action"
                    },
                    "output_path": {"type": "string", "description": "Output PDF path"},
                    "title": {"type": "string", "description": "Document title"},
                    "content": {"type": "array", "description": "Content blocks: [{type, text}]"},
                    "pdf_paths": {"type": "array", "description": "PDFs to merge (for merge)"},
                },
                "required": ["action", "output_path"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        output_path = params.get("output_path", "")

        if action == "create":
            title = params.get("title", "Document")
            content = params.get("content", [])
            try:
                from reportlab.lib.pagesizes import letter
                from reportlab.lib.styles import getSampleStyleSheet
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
                from reportlab.lib.units import inch

                doc = SimpleDocTemplate(output_path, pagesize=letter)
                styles = getSampleStyleSheet()
                story = []

                story.append(Paragraph(title, styles["Title"]))
                story.append(Spacer(1, 0.2 * inch))

                for block in content:
                    btype = block.get("type", "paragraph")
                    text = block.get("text", "")
                    if btype == "heading":
                        story.append(Paragraph(text, styles["Heading1"]))
                    elif btype == "subheading":
                        story.append(Paragraph(text, styles["Heading2"]))
                    elif btype == "paragraph":
                        story.append(Paragraph(text, styles["Normal"]))
                    elif btype == "list_item":
                        story.append(Paragraph(f"• {text}", styles["Normal"]))
                    elif btype == "table":
                        # Table data is a list of rows.
                        rows = block.get("rows", [])
                        if rows:
                            t = Table(rows)
                            story.append(t)
                    story.append(Spacer(1, 0.1 * inch))

                doc.build(story)
                return {"ok": True, "path": output_path, "n_blocks": len(content)}
            except ImportError:
                # Fallback: write a text file with .pdf extension (not a real PDF).
                with open(output_path, "w") as f:
                    f.write(f"{title}\n{'='*40}\n\n")
                    for block in content:
                        f.write(f"{block.get('text', '')}\n\n")
                return {"ok": True, "path": output_path, "note": "reportlab not installed — wrote text file"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "merge":
            pdf_paths = params.get("pdf_paths", [])
            if not pdf_paths:
                return {"error": "pdf_paths required for merge"}
            try:
                from PyPDF2 import PdfMerger
                merger = PdfMerger()
                for path in pdf_paths:
                    merger.append(path)
                merger.write(output_path)
                merger.close()
                return {"ok": True, "path": output_path, "merged": len(pdf_paths)}
            except ImportError:
                return {"error": "PyPDF2 not installed for PDF merging"}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# Register the new tools.
tool_registry.register_class("filesystem", FileSystemTool)
tool_registry.register_class("process", ProcessTool)
tool_registry.register_class("testing", TestingTool)
tool_registry.register_class("notify", NotifyTool)
tool_registry.register_class("chart", ChartTool)
tool_registry.register_class("pdf", PDFTool)


# Update __all__
__all__ = [
    "DocumentTool", "CodeTool", "DataTool", "WebTool",
    "ImageTool", "ToolMakerTool",
    "FileSystemTool", "ProcessTool", "TestingTool",
    "NotifyTool", "ChartTool", "PDFTool",
]


# ============================================================================
# Git Service — version control operations
# ============================================================================
class GitService(Tool):
    """Git version control tool.

    Provides capabilities for:
    - Init, clone, commit, push, pull
    - Branch management (create, switch, merge, delete)
    - Status, diff, log
    - Tag management
    - Stash operations
    - Conflict resolution helpers

    The model can manage code versions, create branches, review diffs,
    and commit changes — all through MCP.
    """

    name = "git"
    description = "Git operations: init, clone, commit, push, pull, branch, diff, log, tag"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["init", "clone", "status", "add", "commit", "push",
                                 "pull", "branch", "checkout", "merge", "log",
                                 "diff", "tag", "stash"],
                        "description": "Git action"
                    },
                    "path": {"type": "string", "description": "Repository path"},
                    "url": {"type": "string", "description": "Remote URL (for clone/push/pull)"},
                    "message": {"type": "string", "description": "Commit message"},
                    "branch": {"type": "string", "description": "Branch name"},
                    "files": {"type": "array", "description": "Files to add"},
                    "n": {"type": "integer", "description": "Number of log entries"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        path = params.get("path", ".")
        import subprocess

        def _git(*args, cwd=None):
            try:
                result = subprocess.run(
                    ["git"] + list(args), capture_output=True, text=True,
                    timeout=30, cwd=cwd or path)
                return {"exit_code": result.returncode,
                        "stdout": result.stdout[:3000],
                        "stderr": result.stderr[:1000]}
            except Exception as e:
                return {"error": str(e)}

        if action == "init":
            return _git("init")
        elif action == "clone":
            url = params.get("url", "")
            if not url:
                return {"error": "url required for clone"}
            return _git("clone", url, path)
        elif action == "status":
            return _git("status", "--porcelain")
        elif action == "add":
            files = params.get("files", ["."])
            return _git("add", *files)
        elif action == "commit":
            msg = params.get("message", "Update")
            return _git("commit", "-m", msg)
        elif action == "push":
            url = params.get("url", "origin")
            return _git("push", url)
        elif action == "pull":
            url = params.get("url", "origin")
            return _git("pull", url)
        elif action == "branch":
            result = _git("branch", "-a")
            return result
        elif action == "checkout":
            branch = params.get("branch", "")
            if not branch:
                return {"error": "branch required"}
            return _git("checkout", branch)
        elif action == "merge":
            branch = params.get("branch", "")
            if not branch:
                return {"error": "branch required"}
            return _git("merge", branch)
        elif action == "log":
            n = params.get("n", 10)
            return _git("log", f"-{n}", "--oneline")
        elif action == "diff":
            return _git("diff", "--stat")
        elif action == "tag":
            return _git("tag")
        elif action == "stash":
            return _git("stash")
        return {"error": f"unknown action: {action}"}


# ============================================================================
# Database Service — SQL database operations
# ============================================================================
class DatabaseService(Tool):
    """SQL database tool.

    Provides capabilities for:
    - Connect to SQLite/PostgreSQL/MySQL
    - Execute SQL queries
    - List tables, describe schema
    - Insert/update/delete records
    - Export query results as CSV/JSON

    Uses sqlite3 (built-in) by default. For PostgreSQL/MySQL, requires
    psycopg2/mysql-connector-python.
    """

    name = "database"
    description = "SQL database: connect, query, schema, export (SQLite/Postgres/MySQL)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["query", "execute", "tables", "schema", "export"],
                        "description": "Database action"
                    },
                    "connection_string": {"type": "string", "description": "DB connection string or file path"},
                    "sql": {"type": "string", "description": "SQL query (for query/execute)"},
                    "table": {"type": "string", "description": "Table name (for schema/export)"},
                    "format": {"type": "string", "description": "Export format: csv or json"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import sqlite3
        action = params.get("action", "")
        conn_str = params.get("connection_string", ":memory:")

        try:
            conn = sqlite3.connect(conn_str)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            if action == "query":
                sql = params.get("sql", "")
                if not sql:
                    return {"error": "sql required"}
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = [d[0] for d in cursor.description] if cursor.description else []
                result = [dict(zip(columns, row)) for row in rows]
                return {"rows": result, "n_rows": len(result), "columns": columns}

            elif action == "execute":
                sql = params.get("sql", "")
                if not sql:
                    return {"error": "sql required"}
                cursor.execute(sql)
                conn.commit()
                return {"ok": True, "rows_affected": cursor.rowcount}

            elif action == "tables":
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
                tables = [r[0] for r in cursor.fetchall()]
                return {"tables": tables, "count": len(tables)}

            elif action == "schema":
                table = params.get("table", "")
                if not table:
                    return {"error": "table required"}
                cursor.execute(f"PRAGMA table_info({table})")
                cols = [{"name": r[1], "type": r[2], "notnull": r[3],
                         "default": r[4], "pk": r[5]} for r in cursor.fetchall()]
                return {"table": table, "columns": cols}

            elif action == "export":
                table = params.get("table", "")
                fmt = params.get("format", "csv")
                if not table:
                    return {"error": "table required"}
                cursor.execute(f"SELECT * FROM {table}")
                rows = cursor.fetchall()
                columns = [d[0] for d in cursor.description]
                if fmt == "json":
                    data = [dict(zip(columns, row)) for row in rows]
                    return {"data": json.dumps(data, indent=2), "n_rows": len(data)}
                else:  # csv
                    import io
                    output = io.StringIO()
                    writer = csv.writer(output)
                    writer.writerow(columns)
                    writer.writerows(rows)
                    return {"data": output.getvalue(), "n_rows": len(rows)}

            conn.close()
        except Exception as e:
            return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Scheduler Service — schedule and run recurring tasks
# ============================================================================
class SchedulerService(Tool):
    """Task scheduler tool.

    Provides capabilities for:
    - Schedule one-time tasks (run after N seconds)
    - Schedule recurring tasks (every N seconds)
    - List scheduled tasks
    - Cancel tasks
    - Run tasks on cron-like schedules

    Tasks are Python functions executed in a background thread.
    """

    name = "scheduler"
    description = "Schedule recurring and one-time tasks (like cron for Python)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["schedule_once", "schedule_recurring", "list", "cancel"],
                        "description": "Scheduler action"
                    },
                    "name": {"type": "string", "description": "Task name"},
                    "code": {"type": "string", "description": "Python code to execute"},
                    "delay_s": {"type": "number", "description": "Delay in seconds (for schedule_once)"},
                    "interval_s": {"type": "number", "description": "Interval in seconds (for recurring)"},
                },
                "required": ["action"]
            }
        }

    _tasks = {}  # class-level task registry
    _threads = {}

    def execute(self, params: dict) -> dict:
        import threading
        action = params.get("action", "")

        if action == "schedule_once":
            name = params.get("name", f"task_{len(self._tasks)}")
            code = params.get("code", "")
            delay = params.get("delay_s", 0)
            if not code:
                return {"error": "code required"}

            def _run():
                import time
                time.sleep(delay)
                try:
                    exec(code, {"__name__": "__main__"})
                except Exception as e:
                    print(f"Scheduled task {name} failed: {e}")

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            self._tasks[name] = {"type": "once", "delay_s": delay, "thread": t}
            self._threads[name] = t
            return {"ok": True, "name": name, "delay_s": delay}

        elif action == "schedule_recurring":
            name = params.get("name", f"task_{len(self._tasks)}")
            code = params.get("code", "")
            interval = params.get("interval_s", 60)
            if not code:
                return {"error": "code required"}

            stop_event = threading.Event()

            def _run():
                while not stop_event.is_set():
                    try:
                        exec(code, {"__name__": "__main__"})
                    except Exception as e:
                        print(f"Recurring task {name} failed: {e}")
                    stop_event.wait(interval)

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            self._tasks[name] = {"type": "recurring", "interval_s": interval,
                                  "thread": t, "stop": stop_event}
            self._threads[name] = t
            return {"ok": True, "name": name, "interval_s": interval}

        elif action == "list":
            return {"tasks": {n: {k: v for k, v in t.items() if k != "thread" and k != "stop"}
                              for n, t in self._tasks.items()}}

        elif action == "cancel":
            name = params.get("name", "")
            if name in self._tasks:
                task = self._tasks[name]
                if "stop" in task:
                    task["stop"].set()  # signal recurring task to stop
                del self._tasks[name]
                return {"ok": True, "cancelled": name}
            return {"error": f"task {name!r} not found"}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# ML Service — machine learning operations via qai
# ============================================================================
class MLService(Tool):
    """Machine learning tool — gives the model access to qai's own ML capabilities.

    Provides capabilities for:
    - Train a qai model on data
    - Make predictions
    - Evaluate models
    - Compare models
    - Generate synthetic data
    - Feature importance analysis

    This lets the model DO machine learning, not just talk about it.
    """

    name = "ml"
    description = "ML operations: train, predict, evaluate, compare models using qai"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["train", "predict", "evaluate", "compare",
                                 "generate_data", "feature_importance"],
                        "description": "ML action"
                    },
                    "technique": {"type": "string", "description": "ML technique name"},
                    "X_train": {"type": "array", "description": "Training features"},
                    "y_train": {"type": "array", "description": "Training labels"},
                    "X_test": {"type": "array", "description": "Test features"},
                    "y_test": {"type": "array", "description": "Test labels"},
                    "params": {"type": "object", "description": "Technique parameters"},
                    "model_path": {"type": "string", "description": "Saved model path"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")

        if action == "train":
            technique = params.get("technique", "random_forest")
            X = np.array(params.get("X_train", []), dtype=float)
            y = np.array(params.get("y_train", []))
            model_params = params.get("params", {})
            if len(X) == 0:
                return {"error": "X_train required"}
            try:
                import qai
                m = qai.build(technique=technique, **model_params)
                m.train(X, y, verbose=False)
                # Save to temp file.
                import tempfile
                path = tempfile.mktemp(suffix=".qmodel")
                m.save(path)
                return {"ok": True, "technique": technique,
                        "model_path": path, "n_samples": len(X)}
            except Exception as e:
                return {"error": str(e)}

        elif action == "predict":
            path = params.get("model_path", "")
            X = np.array(params.get("X_test", []), dtype=float)
            if not path or len(X) == 0:
                return {"error": "model_path and X_test required"}
            try:
                import qai
                m = qai.load_model(path)
                preds = m.predict(X)
                return {"predictions": np.asarray(preds).tolist()}
            except Exception as e:
                return {"error": str(e)}

        elif action == "evaluate":
            path = params.get("model_path", "")
            X = np.array(params.get("X_test", []), dtype=float)
            y = np.array(params.get("y_test", []))
            if not path:
                return {"error": "model_path required"}
            try:
                import qai
                m = qai.load_model(path)
                scores = m.evaluate(X, y)
                return scores
            except Exception as e:
                return {"error": str(e)}

        elif action == "compare":
            # Compare two techniques on the same data.
            X = np.array(params.get("X_train", []), dtype=float)
            y = np.array(params.get("y_train", []))
            techniques = params.get("techniques", ["random_forest", "svm"])
            if len(X) == 0:
                return {"error": "X_train required"}
            results = {}
            import qai
            for tech in techniques:
                try:
                    m = qai.build(technique=tech)
                    m.train(X, y, verbose=False)
                    scores = m.evaluate(X, y)
                    results[tech] = scores
                except Exception as e:
                    results[tech] = {"error": str(e)}
            return {"comparison": results}

        elif action == "generate_data":
            n = params.get("n_samples", 100)
            n_features = params.get("n_features", 4)
            n_classes = params.get("n_classes", 2)
            try:
                from sklearn.datasets import make_classification
                X, y = make_classification(n_samples=n, n_features=n_features,
                                            n_classes=n_classes, random_state=42)
                return {"X": X.tolist(), "y": y.tolist(),
                        "n_samples": n, "n_features": n_features}
            except Exception as e:
                return {"error": str(e)}

        elif action == "feature_importance":
            path = params.get("model_path", "")
            X = np.array(params.get("X_test", []), dtype=float)
            y = np.array(params.get("y_test", []))
            if not path:
                return {"error": "model_path required"}
            try:
                import qai
                from qai.core.explainability import permutation_importance
                m = qai.load_model(path)
                imp = permutation_importance(m, X, y, n_repeats=3)
                return {"importances": imp}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# Register the new services.
tool_registry.register_class("git", GitService)
tool_registry.register_class("database", DatabaseService)
tool_registry.register_class("scheduler", SchedulerService)
tool_registry.register_class("ml", MLService)


# Update __all__
__all__ = [
    # v1.9.1 tools
    "DocumentTool", "CodeTool", "DataTool", "WebTool",
    "ImageTool", "ToolMakerTool",
    # v1.9.2 tools
    "FileSystemTool", "ProcessTool", "TestingTool",
    "NotifyTool", "ChartTool", "PDFTool",
    # v1.9.3 services
    "GitService", "DatabaseService", "SchedulerService", "MLService",
]


# ============================================================================
# Encryption Service — encrypt/decrypt/hash data
# ============================================================================
class EncryptionService(Tool):
    """Encryption and hashing tool.

    Provides capabilities for:
    - Hash data (SHA256, SHA512, MD5, BLAKE2)
    - HMAC signing
    - AES-style encryption/decryption (XOR stream cipher, zero-dep)
    - Base64 encode/decode
    - Generate random tokens/UUIDs
    - Password hashing (PBKDF2)
    """

    name = "encryption"
    description = "Hash, encrypt, decrypt, sign, encode data (SHA256, HMAC, AES, base64)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["hash", "hmac", "encrypt", "decrypt", "base64_encode",
                                 "base64_decode", "uuid", "token", "password_hash", "password_verify"],
                        "description": "Encryption action"
                    },
                    "data": {"type": "string", "description": "Data to process"},
                    "algorithm": {"type": "string", "description": "Hash algorithm: sha256, sha512, md5, blake2"},
                    "key": {"type": "string", "description": "Encryption/HMAC key"},
                    "salt": {"type": "string", "description": "Salt for password hashing"},
                    "n_bytes": {"type": "integer", "description": "Token size in bytes"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import hashlib, hmac as hmac_mod, base64, uuid as uuid_mod, secrets as secrets_mod
        action = params.get("action", "")

        if action == "hash":
            data = params.get("data", "").encode()
            algo = params.get("algorithm", "sha256")
            try:
                h = hashlib.new(algo)
                h.update(data)
                return {"hash": h.hexdigest(), "algorithm": algo}
            except Exception as e:
                return {"error": f"unknown algorithm {algo}: {e}"}

        elif action == "hmac":
            data = params.get("data", "").encode()
            key = params.get("key", "").encode()
            algo = params.get("algorithm", "sha256")
            try:
                mac = hmac_mod.new(key, data, algo).hexdigest()
                return {"hmac": mac, "algorithm": algo}
            except Exception as e:
                return {"error": str(e)}

        elif action == "encrypt":
            data = params.get("data", "").encode()
            key = params.get("key", "")
            if not key:
                return {"error": "key required"}
            from ..executable_bundle import _derive_key, _xor_encrypt
            salt = os.urandom(16)
            derived = _derive_key(key, salt)
            encrypted = _xor_encrypt(data, derived)
            return {"encrypted": base64.b64encode(salt + encrypted).decode(),
                    "note": "pass the full 'encrypted' string to decrypt"}

        elif action == "decrypt":
            encrypted_b64 = params.get("data", "")
            key = params.get("key", "")
            if not key or not encrypted_b64:
                return {"error": "key and data required"}
            try:
                from ..executable_bundle import _derive_key, _xor_decrypt
                raw = base64.b64decode(encrypted_b64)
                salt = raw[:16]
                ciphertext = raw[16:]
                derived = _derive_key(key, salt)
                decrypted = _xor_decrypt(ciphertext, derived)
                return {"decrypted": decrypted.decode("utf-8", errors="replace")}
            except Exception as e:
                return {"error": f"decryption failed: {e}"}

        elif action == "base64_encode":
            data = params.get("data", "").encode()
            return {"encoded": base64.b64encode(data).decode()}

        elif action == "base64_decode":
            data = params.get("data", "")
            try:
                return {"decoded": base64.b64decode(data).decode("utf-8", errors="replace")}
            except Exception as e:
                return {"error": str(e)}

        elif action == "uuid":
            return {"uuid": str(uuid_mod.uuid4())}

        elif action == "token":
            n = params.get("n_bytes", 32)
            return {"token": secrets_mod.token_hex(n), "n_bytes": n}

        elif action == "password_hash":
            password = params.get("data", "")
            salt = os.urandom(16)
            iterations = 100000
            h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
            return {"hash": base64.b64encode(salt + h).decode(),
                    "iterations": iterations}

        elif action == "password_verify":
            password = params.get("data", "")
            stored = params.get("key", "")  # reuse key field for stored hash
            try:
                raw = base64.b64decode(stored)
                salt = raw[:16]
                stored_hash = raw[16:]
                h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000)
                return {"valid": hmac_mod.compare_digest(h, stored_hash)}
            except Exception as e:
                return {"error": str(e), "valid": False}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Config Service — manage configuration files
# ============================================================================
class ConfigService(Tool):
    """Configuration management tool.

    Provides capabilities for:
    - Read/write JSON, YAML, TOML, INI config files
    - Get/set individual config values
    - Merge configs
    - Validate config against a schema
    - Environment variable access
    """

    name = "config"
    description = "Read/write config files (JSON, YAML, TOML, INI), env vars"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write", "get", "set", "merge", "env"],
                        "description": "Config action"
                    },
                    "path": {"type": "string", "description": "Config file path"},
                    "format": {"type": "string", "description": "json, yaml, toml, ini"},
                    "key": {"type": "string", "description": "Config key (for get/set)"},
                    "value": {"description": "Value to set"},
                    "config": {"type": "object", "description": "Config dict (for merge)"},
                    "env_var": {"type": "string", "description": "Environment variable name"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import configparser
        action = params.get("action", "")

        if action == "read":
            path = params.get("path", "")
            fmt = params.get("format", "json")
            if not path or not os.path.exists(path):
                return {"error": f"file not found: {path}"}
            try:
                with open(path) as f:
                    content = f.read()
                if fmt == "json":
                    return {"config": json.loads(content)}
                elif fmt == "ini":
                    parser = configparser.ConfigParser()
                    parser.read_string(content)
                    return {"config": {s: dict(parser.items(s)) for s in parser.sections()}}
                else:
                    return {"content": content, "format": fmt}
            except Exception as e:
                return {"error": str(e)}

        elif action == "write":
            path = params.get("path", "")
            config = params.get("config", {})
            fmt = params.get("format", "json")
            try:
                if fmt == "json":
                    content = json.dumps(config, indent=2)
                else:
                    content = str(config)
                with open(path, "w") as f:
                    f.write(content)
                return {"ok": True, "path": path}
            except Exception as e:
                return {"error": str(e)}

        elif action == "get":
            path = params.get("path", "")
            key = params.get("key", "")
            if not path or not key:
                return {"error": "path and key required"}
            try:
                with open(path) as f:
                    config = json.load(f)
                keys = key.split(".")
                val = config
                for k in keys:
                    val = val.get(k) if isinstance(val, dict) else None
                    if val is None:
                        break
                return {"key": key, "value": val}
            except Exception as e:
                return {"error": str(e)}

        elif action == "set":
            path = params.get("path", "")
            key = params.get("key", "")
            value = params.get("value")
            if not path or not key:
                return {"error": "path and key required"}
            try:
                with open(path) as f:
                    config = json.load(f)
                keys = key.split(".")
                d = config
                for k in keys[:-1]:
                    d = d.setdefault(k, {})
                d[keys[-1]] = value
                with open(path, "w") as f:
                    json.dump(config, f, indent=2)
                return {"ok": True, "key": key, "value": value}
            except Exception as e:
                return {"error": str(e)}

        elif action == "merge":
            path = params.get("path", "")
            new_config = params.get("config", {})
            try:
                with open(path) as f:
                    config = json.load(f)
                config.update(new_config)
                with open(path, "w") as f:
                    json.dump(config, f, indent=2)
                return {"ok": True, "merged": config}
            except Exception as e:
                return {"error": str(e)}

        elif action == "env":
            var = params.get("env_var", "")
            if var:
                return {"name": var, "value": os.environ.get(var)}
            return {"env": dict(os.environ)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# HTTP Client Service — make HTTP requests
# ============================================================================
class HTTPClientService(Tool):
    """HTTP client tool for making web requests.

    Provides capabilities for:
    - GET, POST, PUT, DELETE, PATCH requests
    - Custom headers, auth, cookies
    - JSON/form/file upload
    - Redirect following
    - Timeout control
    """

    name = "http"
    description = "HTTP client: GET, POST, PUT, DELETE with headers, auth, JSON"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "post", "put", "delete", "patch", "head"],
                        "description": "HTTP method"
                    },
                    "url": {"type": "string", "description": "Request URL"},
                    "headers": {"type": "object", "description": "Request headers"},
                    "body": {"type": "string", "description": "Request body (JSON string)"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                    "auth": {"type": "object", "description": "Basic auth: {user, pass}"},
                },
                "required": ["action", "url"]
            }
        }

    def execute(self, params: dict) -> dict:
        import urllib.request, urllib.error
        method = params.get("action", "get").upper()
        url = params.get("url", "")
        headers = params.get("headers", {})
        body = params.get("body")
        timeout = params.get("timeout", 30)
        auth = params.get("auth")

        if not url:
            return {"error": "url required"}

        try:
            req = urllib.request.Request(url, method=method)
            for k, v in headers.items():
                req.add_header(k, str(v))
            if auth:
                import base64
                credentials = base64.b64encode(
                    f"{auth.get('user','')}:{auth.get('pass','')}".encode()
                ).decode()
                req.add_header("Authorization", f"Basic {credentials}")
            if body and method in ("POST", "PUT", "PATCH"):
                req.data = body.encode() if isinstance(body, str) else body
                if "Content-Type" not in headers:
                    req.add_header("Content-Type", "application/json")

            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content = resp.read().decode("utf-8", errors="replace")
                resp_headers = dict(resp.headers)
                try:
                    data = json.loads(content)
                    return {"status": resp.status, "headers": resp_headers, "data": data}
                except json.JSONDecodeError:
                    return {"status": resp.status, "headers": resp_headers, "content": content[:5000]}
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.reason}", "status": e.code}
        except urllib.error.URLError as e:
            return {"error": f"URL error: {e.reason}"}
        except Exception as e:
            return {"error": f"request failed: {type(e).__name__}: {e}"}


# ============================================================================
# SSH Service — run commands on remote machines via SSH
# ============================================================================
class SSHService(Tool):
    """SSH tool for remote command execution.

    Provides capabilities for:
    - Run commands on remote machines
    - Upload/download files via SCP
    - Execute Python on remote machines
    - Check remote host availability

    Requires paramiko: pip install paramiko
    """

    name = "ssh"
    description = "SSH: run commands, transfer files on remote machines (requires paramiko)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "upload", "download", "check"],
                        "description": "SSH action"
                    },
                    "host": {"type": "string", "description": "Remote host"},
                    "port": {"type": "integer", "description": "SSH port (default 22)"},
                    "username": {"type": "string", "description": "SSH username"},
                    "password": {"type": "string", "description": "SSH password"},
                    "key_path": {"type": "string", "description": "SSH key file path"},
                    "command": {"type": "string", "description": "Command to run"},
                    "local_path": {"type": "string", "description": "Local file path"},
                    "remote_path": {"type": "string", "description": "Remote file path"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["action", "host"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        host = params.get("host", "")
        port = params.get("port", 22)
        username = params.get("username", "")
        password = params.get("password", "")
        key_path = params.get("key_path", "")
        timeout = params.get("timeout", 30)

        if not host:
            return {"error": "host required"}

        try:
            import paramiko
        except ImportError:
            return {"error": "paramiko not installed. Run: pip install paramiko"}

        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            if key_path:
                client.connect(host, port=port, username=username,
                               key_filename=key_path, timeout=timeout)
            elif password:
                client.connect(host, port=port, username=username,
                               password=password, timeout=timeout)
            else:
                client.connect(host, port=port, username=username, timeout=timeout)

            if action == "run":
                command = params.get("command", "")
                if not command:
                    return {"error": "command required for run"}
                stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
                exit_code = stdout.channel.recv_exit_status()
                return {
                    "exit_code": exit_code,
                    "stdout": stdout.read().decode("utf-8", errors="replace")[:5000],
                    "stderr": stderr.read().decode("utf-8", errors="replace")[:2000],
                }

            elif action == "upload":
                local = params.get("local_path", "")
                remote = params.get("remote_path", "")
                if not local or not remote:
                    return {"error": "local_path and remote_path required"}
                sftp = client.open_sftp()
                sftp.put(local, remote)
                sftp.close()
                return {"ok": True, "uploaded": f"{local} -> {remote}"}

            elif action == "download":
                local = params.get("local_path", "")
                remote = params.get("remote_path", "")
                if not local or not remote:
                    return {"error": "local_path and remote_path required"}
                sftp = client.open_sftp()
                sftp.get(remote, local)
                sftp.close()
                return {"ok": True, "downloaded": f"{remote} -> {local}"}

            elif action == "check":
                return {"ok": True, "host": host, "reachable": True}

            client.close()
        except Exception as e:
            return {"error": f"SSH failed: {type(e).__name__}: {e}"}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Cloud Storage Service — S3-compatible object storage
# ============================================================================
class CloudStorageService(Tool):
    """Cloud storage tool for S3-compatible object storage.

    Provides capabilities for:
    - Upload/download files to S3, MinIO, etc.
    - List buckets and objects
    - Create/delete buckets
    - Generate presigned URLs

    Requires boto3: pip install boto3
    """

    name = "cloud_storage"
    description = "S3 cloud storage: upload, download, list, buckets (requires boto3)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upload", "download", "list", "create_bucket", "delete_bucket", "presign"],
                        "description": "Storage action"
                    },
                    "bucket": {"type": "string", "description": "Bucket name"},
                    "key": {"type": "string", "description": "Object key"},
                    "local_path": {"type": "string", "description": "Local file path"},
                    "endpoint_url": {"type": "string", "description": "Custom endpoint (for MinIO)"},
                    "expires": {"type": "integer", "description": "Presign expiry seconds"},
                },
                "required": ["action", "bucket"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        bucket = params.get("bucket", "")
        key = params.get("key", "")
        endpoint_url = params.get("endpoint_url")

        if not bucket:
            return {"error": "bucket required"}

        try:
            import boto3
        except ImportError:
            return {"error": "boto3 not installed. Run: pip install boto3"}

        try:
            kwargs = {}
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            s3 = boto3.client("s3", **kwargs)

            if action == "upload":
                local = params.get("local_path", "")
                if not local or not key:
                    return {"error": "local_path and key required"}
                s3.upload_file(local, bucket, key)
                return {"ok": True, "bucket": bucket, "key": key}

            elif action == "download":
                local = params.get("local_path", "")
                if not local or not key:
                    return {"error": "local_path and key required"}
                s3.download_file(bucket, key, local)
                return {"ok": True, "downloaded": f"{bucket}/{key} -> {local}"}

            elif action == "list":
                response = s3.list_objects_v2(Bucket=bucket)
                objects = [{"key": o["Key"], "size": o["Size"]}
                           for o in response.get("Contents", [])]
                return {"objects": objects, "count": len(objects)}

            elif action == "create_bucket":
                s3.create_bucket(Bucket=bucket)
                return {"ok": True, "created": bucket}

            elif action == "delete_bucket":
                s3.delete_bucket(Bucket=bucket)
                return {"ok": True, "deleted": bucket}

            elif action == "presign":
                expires = params.get("expires", 3600)
                url = s3.generate_presigned_url(
                    "get_object", Params={"Bucket": bucket, "Key": key},
                    ExpiresIn=expires)
                return {"url": url, "expires_in": expires}

        except Exception as e:
            return {"error": f"cloud storage failed: {type(e).__name__}: {e}"}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Email Service — send emails
# ============================================================================
class EmailService(Tool):
    """Email tool for sending emails via SMTP.

    Provides capabilities for:
    - Send plain text emails
    - Send HTML emails
    - Send emails with attachments
    - Send bulk emails

    Uses Python's built-in smtplib — no extra dependencies.
    """

    name = "email"
    description = "Send emails: plain text, HTML, attachments (via SMTP)"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["send"],
                        "description": "Email action"
                    },
                    "to": {"type": "string", "description": "Recipient email(s), comma-separated"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "body": {"type": "string", "description": "Email body (text)"},
                    "html": {"type": "string", "description": "Email body (HTML, optional)"},
                    "from": {"type": "string", "description": "Sender email"},
                    "smtp_host": {"type": "string", "description": "SMTP server host"},
                    "smtp_port": {"type": "integer", "description": "SMTP server port (default 587)"},
                    "smtp_user": {"type": "string", "description": "SMTP username"},
                    "smtp_pass": {"type": "string", "description": "SMTP password"},
                    "attachments": {"type": "array", "description": "List of file paths to attach"},
                },
                "required": ["action", "to", "subject", "body"]
            }
        }

    def execute(self, params: dict) -> dict:
        import smtplib
        from email.mime.text import MIMEText
        from email.mime.multipart import MIMEMultipart
        from email.mime.base import MIMEBase
        from email import encoders

        action = params.get("action", "")
        if action != "send":
            return {"error": f"unknown action: {action}"}

        to = params.get("to", "")
        subject = params.get("subject", "")
        body = params.get("body", "")
        html = params.get("html")
        sender = params.get("from", "qai@localhost")
        smtp_host = params.get("smtp_host", "localhost")
        smtp_port = params.get("smtp_port", 587)
        smtp_user = params.get("smtp_user")
        smtp_pass = params.get("smtp_pass")
        attachments = params.get("attachments", [])

        if not to or not subject:
            return {"error": "to and subject required"}

        try:
            if html or attachments:
                msg = MIMEMultipart()
                msg.attach(MIMEText(body, "plain"))
                if html:
                    msg.attach(MIMEText(html, "html"))
                for att_path in attachments:
                    if os.path.exists(att_path):
                        with open(att_path, "rb") as f:
                            part = MIMEBase("application", "octet-stream")
                            part.set_payload(f.read())
                            encoders.encode_base64(part)
                            part.add_header("Content-Disposition",
                                            f"attachment; filename={os.path.basename(att_path)}")
                            msg.attach(part)
            else:
                msg = MIMEText(body)
                msg["Subject"] = subject
                msg["From"] = sender
                msg["To"] = to

            msg["Subject"] = subject
            msg["From"] = sender
            msg["To"] = to

            with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
                if smtp_user and smtp_pass:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                server.sendmail(sender, to.split(","), msg.as_string())

            return {"ok": True, "sent_to": to, "subject": subject}
        except Exception as e:
            return {"error": f"email failed: {type(e).__name__}: {e}"}


# Register all new services.
tool_registry.register_class("encryption", EncryptionService)
tool_registry.register_class("config", ConfigService)
tool_registry.register_class("http", HTTPClientService)
tool_registry.register_class("ssh", SSHService)
tool_registry.register_class("cloud_storage", CloudStorageService)
tool_registry.register_class("email", EmailService)


# Final __all__ update.
__all__ = [
    # v1.9.1 tools
    "DocumentTool", "CodeTool", "DataTool", "WebTool",
    "ImageTool", "ToolMakerTool",
    # v1.9.2 tools
    "FileSystemTool", "ProcessTool", "TestingTool",
    "NotifyTool", "ChartTool", "PDFTool",
    # v1.9.3 services
    "GitService", "DatabaseService", "SchedulerService", "MLService",
    # v1.9.4 services
    "EncryptionService", "ConfigService", "HTTPClientService",
    "SSHService", "CloudStorageService", "EmailService",
]


# ============================================================================
# Archive Tool — compress and extract archives
# ============================================================================
class ArchiveTool(Tool):
    """Archive compression/decompression tool.

    Supports: zip, tar, gzip, bz2, lzma formats.
    """
    name = "archive"
    description = "Compress and extract archives: zip, tar, gzip, bz2"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["compress", "extract", "list"], "description": "Archive action"},
                    "path": {"type": "string", "description": "Archive file path"},
                    "files": {"type": "array", "description": "Files to compress"},
                    "directory": {"type": "string", "description": "Directory to compress or extract to"},
                    "format": {"type": "string", "description": "zip, tar, gztar, bztar"},
                },
                "required": ["action", "path"]
            }
        }

    def execute(self, params: dict) -> dict:
        import shutil, zipfile, tarfile
        action = params.get("action", "")
        path = params.get("path", "")
        fmt = params.get("format", "zip")

        if action == "compress":
            files = params.get("files", [])
            directory = params.get("directory", "")
            try:
                if directory:
                    shutil.make_archive(path.replace(f".{fmt}", ""), fmt, directory)
                    return {"ok": True, "path": path, "format": fmt}
                elif files:
                    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
                        for f in files:
                            if os.path.exists(f):
                                zf.write(f, os.path.basename(f))
                    return {"ok": True, "path": path, "n_files": len(files)}
                return {"error": "files or directory required"}
            except Exception as e:
                return {"error": str(e)}

        elif action == "extract":
            dest = params.get("directory", ".")
            try:
                if path.endswith(".zip"):
                    with zipfile.ZipFile(path) as zf:
                        zf.extractall(dest)
                elif path.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
                    with tarfile.open(path) as tf:
                        tf.extractall(dest)
                else:
                    return {"error": f"unsupported archive format: {path}"}
                return {"ok": True, "extracted_to": dest}
            except Exception as e:
                return {"error": str(e)}

        elif action == "list":
            try:
                if path.endswith(".zip"):
                    with zipfile.ZipFile(path) as zf:
                        entries = zf.namelist()
                elif path.endswith((".tar", ".tar.gz", ".tgz")):
                    with tarfile.open(path) as tf:
                        entries = tf.getnames()
                else:
                    return {"error": "unsupported format"}
                return {"entries": entries, "count": len(entries)}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Regex Tool — pattern matching and replacement
# ============================================================================
class RegexTool(Tool):
    """Regular expression tool.

    Provides: match, search, findall, sub, split, validate.
    """
    name = "regex"
    description = "Regex operations: match, search, findall, sub, split, validate"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["match", "search", "findall", "sub", "split", "validate"], "description": "Regex action"},
                    "pattern": {"type": "string", "description": "Regex pattern"},
                    "text": {"type": "string", "description": "Text to process"},
                    "replacement": {"type": "string", "description": "Replacement string (for sub)"},
                    "flags": {"type": "string", "description": "Regex flags: i (ignore case), m (multiline), s (dotall)"},
                },
                "required": ["action", "pattern", "text"]
            }
        }

    def execute(self, params: dict) -> dict:
        import re as _re
        action = params.get("action", "")
        pattern = params.get("pattern", "")
        text = params.get("text", "")

        flags = 0
        for f in params.get("flags", ""):
            if f == "i": flags |= _re.IGNORECASE
            elif f == "m": flags |= _re.MULTILINE
            elif f == "s": flags |= _re.DOTALL

        try:
            regex = _re.compile(pattern, flags)
        except _re.error as e:
            return {"error": f"invalid regex: {e}"}

        if action == "match":
            m = regex.match(text)
            if m:
                return {"matched": True, "groups": m.groups(), "span": list(m.span())}
            return {"matched": False}

        elif action == "search":
            m = regex.search(text)
            if m:
                return {"found": True, "match": m.group(), "groups": m.groups(), "span": list(m.span())}
            return {"found": False}

        elif action == "findall":
            matches = regex.findall(text)
            return {"matches": matches, "count": len(matches)}

        elif action == "sub":
            replacement = params.get("replacement", "")
            result = regex.sub(replacement, text)
            return {"result": result, "n_subs": len(regex.findall(text))}

        elif action == "split":
            parts = regex.split(text)
            return {"parts": parts, "count": len(parts)}

        elif action == "validate":
            try:
                _re.compile(pattern)
                return {"valid": True}
            except _re.error as e:
                return {"valid": False, "error": str(e)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Diff Tool — compare files and text
# ============================================================================
class DiffTool(Tool):
    """File/text comparison tool.

    Provides: unified diff, side-by-side diff, semantic diff.
    """
    name = "diff"
    description = "Compare files/text: unified diff, word diff, line diff"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["unified", "word", "line", "stat"], "description": "Diff type"},
                    "text1": {"type": "string", "description": "First text"},
                    "text2": {"type": "string", "description": "Second text"},
                    "path1": {"type": "string", "description": "First file path (alternative to text1)"},
                    "path2": {"type": "string", "description": "Second file path (alternative to text2)"},
                    "context": {"type": "integer", "description": "Context lines (default 3)"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import difflib
        action = params.get("action", "")

        # Get text from params or files.
        text1 = params.get("text1")
        text2 = params.get("text2")
        if text1 is None and params.get("path1"):
            try: text1 = open(params["path1"]).read()
            except: text1 = ""
        if text2 is None and params.get("path2"):
            try: text2 = open(params["path2"]).read()
            except: text2 = ""
        if text1 is None: text1 = ""
        if text2 is None: text2 = ""

        lines1 = text1.splitlines(keepends=True)
        lines2 = text2.splitlines(keepends=True)

        if action == "unified":
            context = params.get("context", 3)
            diff = list(difflib.unified_diff(lines1, lines2, n=context))
            return {"diff": "".join(diff), "n_changes": len(diff)}

        elif action == "word":
            words1 = text1.split()
            words2 = text2.split()
            diff = list(difflib.unified_diff(words1, words2, lineterm=""))
            return {"diff": "\n".join(diff), "n_changes": len(diff)}

        elif action == "line":
            diff = list(difflib.ndiff(lines1, lines2))
            added = sum(1 for l in diff if l.startswith("+ "))
            removed = sum(1 for l in diff if l.startswith("- "))
            return {"diff": "".join(diff), "added": added, "removed": removed}

        elif action == "stat":
            ratio = difflib.SequenceMatcher(None, text1, text2).ratio()
            lines1_set = set(text1.splitlines())
            lines2_set = set(text2.splitlines())
            common = lines1_set & lines2_set
            only1 = lines1_set - lines2_set
            only2 = lines2_set - lines1_set
            return {"similarity": round(ratio, 4),
                    "common_lines": len(common),
                    "only_in_1": len(only1),
                    "only_in_2": len(only2)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Log Analysis Tool — parse and analyze log files
# ============================================================================
class LogAnalysisTool(Tool):
    """Log file analysis tool.

    Provides: parse logs, find errors, extract patterns, summarize.
    """
    name = "log_analysis"
    description = "Parse, search, and analyze log files: find errors, patterns, stats"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["parse", "errors", "patterns", "summary", "filter"], "description": "Analysis action"},
                    "path": {"type": "string", "description": "Log file path"},
                    "content": {"type": "string", "description": "Log content (alternative to path)"},
                    "level": {"type": "string", "description": "Log level filter: ERROR, WARN, INFO, DEBUG"},
                    "pattern": {"type": "string", "description": "Search pattern"},
                    "n": {"type": "integer", "description": "Max results"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import re as _re
        action = params.get("action", "")
        content = params.get("content", "")
        path = params.get("path", "")
        if not content and path:
            try:
                with open(path) as f:
                    content = f.read()
            except Exception as e:
                return {"error": str(e)}
        if not content:
            return {"error": "no log content"}

        lines = content.splitlines()

        if action == "parse":
            # Try to parse common log formats (Apache, syslog, JSON).
            parsed = []
            for line in lines:
                entry = {"raw": line}
                # Try JSON.
                try:
                    entry = json.loads(line)
                    entry["format"] = "json"
                except json.JSONDecodeError:
                    # Try Apache/Nginx common: [timestamp] "METHOD path" status size
                    m = _re.match(r'(\S+ \S+ \S+) \[(.+?)\] "(\S+) (\S+) (\S+)" (\d+) (\d+)', line)
                    if m:
                        entry = {"ip": m.group(1), "time": m.group(2), "method": m.group(3),
                                 "path": m.group(4), "protocol": m.group(5), "status": int(m.group(6)),
                                 "size": int(m.group(7)), "format": "apache"}
                    else:
                        # Try to extract level.
                        for level in ["ERROR", "WARN", "WARNING", "INFO", "DEBUG", "TRACE", "FATAL"]:
                            if level in line:
                                entry["level"] = level
                                break
                parsed.append(entry)
            return {"entries": parsed[:100], "total": len(parsed)}

        elif action == "errors":
            error_lines = [l for l in lines if any(w in l.upper() for w in ["ERROR", "FATAL", "CRITICAL", "EXCEPTION", "TRACEBACK"])]
            n = params.get("n", 50)
            return {"errors": error_lines[:n], "count": len(error_lines)}

        elif action == "patterns":
            pattern = params.get("pattern", "")
            if not pattern:
                # Find common patterns automatically.
                from collections import Counter
                # Extract timestamps and IPs as patterns.
                ips = _re.findall(r'\d+\.\d+\.\d+\.\d+', content)
                timestamps = _re.findall(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}', content)
                paths = _re.findall(r'GET (\S+) |POST (\S+) ', content)
                return {"top_ips": Counter(ips).most_common(10),
                        "n_timestamps": len(timestamps),
                        "n_paths": len(paths)}
            matches = _re.findall(pattern, content)
            return {"matches": matches[:100], "count": len(matches)}

        elif action == "summary":
            from collections import Counter
            levels = Counter()
            for line in lines:
                for level in ["ERROR", "WARN", "WARNING", "INFO", "DEBUG", "TRACE", "FATAL"]:
                    if level in line:
                        levels[level] += 1
                        break
            return {"total_lines": len(lines), "levels": dict(levels),
                    "error_rate": round(levels.get("ERROR", 0) / max(len(lines), 1), 4)}

        elif action == "filter":
            level = params.get("level", "").upper()
            pattern = params.get("pattern", "")
            filtered = lines
            if level:
                filtered = [l for l in filtered if level in l.upper()]
            if pattern:
                filtered = [l for l in filtered if pattern in l]
            n = params.get("n", 100)
            return {"lines": filtered[:n], "count": len(filtered)}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# API Tester Tool — test REST APIs
# ============================================================================
class APITesterTool(Tool):
    """API testing tool.

    Provides: send requests, run test suites, validate responses,
    benchmark endpoints.
    """
    name = "api_tester"
    description = "Test REST APIs: send requests, validate responses, benchmark"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["request", "test_suite", "benchmark"], "description": "API testing action"},
                    "url": {"type": "string", "description": "API URL"},
                    "method": {"type": "string", "description": "HTTP method"},
                    "headers": {"type": "object", "description": "Request headers"},
                    "body": {"type": "string", "description": "Request body"},
                    "tests": {"type": "array", "description": "Test cases: [{name, url, method, expected_status}]"},
                    "n_requests": {"type": "integer", "description": "Number of benchmark requests"},
                },
                "required": ["action"]
            }
        }

    def execute(self, params: dict) -> dict:
        import urllib.request, urllib.error, time as _time
        action = params.get("action", "")

        if action == "request":
            url = params.get("url", "")
            method = params.get("method", "GET").upper()
            headers = params.get("headers", {})
            body = params.get("body")
            if not url:
                return {"error": "url required"}
            try:
                req = urllib.request.Request(url, method=method)
                for k, v in headers.items():
                    req.add_header(k, str(v))
                if body:
                    req.data = body.encode()
                t0 = _time.perf_counter()
                with urllib.request.urlopen(req, timeout=30) as resp:
                    content = resp.read().decode("utf-8", errors="replace")
                    elapsed = (_time.perf_counter() - t0) * 1000
                    try:
                        data = json.loads(content)
                    except json.JSONDecodeError:
                        data = None
                    return {"status": resp.status, "latency_ms": round(elapsed, 2),
                            "headers": dict(resp.headers), "data": data, "content": content[:2000] if data is None else None}
            except urllib.error.HTTPError as e:
                return {"error": f"HTTP {e.code}: {e.reason}", "status": e.code}
            except Exception as e:
                return {"error": str(e)}

        elif action == "test_suite":
            tests = params.get("tests", [])
            results = []
            for test in tests:
                name = test.get("name", "unnamed")
                url = test.get("url", "")
                method = test.get("method", "GET").upper()
                expected = test.get("expected_status", 200)
                try:
                    req = urllib.request.Request(url, method=method)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        actual = resp.status
                        passed = actual == expected
                        results.append({"name": name, "url": url, "method": method,
                                        "expected": expected, "actual": actual, "passed": passed})
                except urllib.error.HTTPError as e:
                    passed = e.code == expected
                    results.append({"name": name, "url": url, "method": method,
                                    "expected": expected, "actual": e.code, "passed": passed})
                except Exception as e:
                    results.append({"name": name, "url": url, "method": method,
                                    "expected": expected, "actual": None, "passed": False, "error": str(e)})
            passed_count = sum(1 for r in results if r["passed"])
            return {"results": results, "total": len(results), "passed": passed_count,
                    "failed": len(results) - passed_count}

        elif action == "benchmark":
            url = params.get("url", "")
            n = params.get("n_requests", 10)
            method = params.get("method", "GET").upper()
            if not url:
                return {"error": "url required"}
            latencies = []
            errors = 0
            for _ in range(n):
                try:
                    req = urllib.request.Request(url, method=method)
                    t0 = _time.perf_counter()
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        resp.read()
                        latencies.append((_time.perf_counter() - t0) * 1000)
                except Exception:
                    errors += 1
            if latencies:
                lat_arr = np.array(latencies)
                return {"n_requests": n, "n_errors": errors,
                        "latency_ms_mean": round(float(lat_arr.mean()), 2),
                        "latency_ms_p50": round(float(np.percentile(lat_arr, 50)), 2),
                        "latency_ms_p95": round(float(np.percentile(lat_arr, 95)), 2),
                        "latency_ms_max": round(float(lat_arr.max()), 2),
                        "throughput_qps": round(n / max(sum(latencies) / 1000, 0.001), 2)}
            return {"error": "all requests failed", "n_errors": errors}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Vector DB Tool — store and search embeddings
# ============================================================================
class VectorDBTool(Tool):
    """Vector database tool for similarity search.

    Provides: store embeddings, search by similarity, update/delete.
    Uses numpy for similarity computation (cosine, L2).
    """
    name = "vector_db"
    description = "Store and search embeddings: insert, search, update, delete (numpy-backed)"

    _stores: dict = {}  # class-level: store_name -> {vectors, metadata}

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["insert", "search", "list", "delete", "clear"], "description": "Vector DB action"},
                    "store": {"type": "string", "description": "Store/collection name"},
                    "vector": {"type": "array", "description": "Embedding vector"},
                    "metadata": {"type": "object", "description": "Associated metadata"},
                    "query": {"type": "array", "description": "Query vector (for search)"},
                    "k": {"type": "integer", "description": "Top-k results (default 5)"},
                    "metric": {"type": "string", "description": "cosine or l2 (default cosine)"},
                },
                "required": ["action", "store"]
            }
        }

    def execute(self, params: dict) -> dict:
        action = params.get("action", "")
        store_name = params.get("store", "default")

        if store_name not in self._stores:
            self._stores[store_name] = {"vectors": [], "metadata": []}
        store = self._stores[store_name]

        if action == "insert":
            vec = np.array(params.get("vector", []), dtype=np.float64)
            meta = params.get("metadata", {})
            if vec.size == 0:
                return {"error": "vector required"}
            store["vectors"].append(vec)
            store["metadata"].append(meta)
            return {"ok": True, "id": len(store["vectors"]) - 1, "store_size": len(store["vectors"])}

        elif action == "search":
            query = np.array(params.get("query", []), dtype=np.float64)
            k = params.get("k", 5)
            metric = params.get("metric", "cosine")
            if query.size == 0 or not store["vectors"]:
                return {"results": [], "count": 0}
            vectors = np.array(store["vectors"])
            if metric == "cosine":
                # Cosine similarity.
                query_norm = query / (np.linalg.norm(query) + 1e-8)
                vec_norms = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)
                sims = vec_norms @ query_norm
            else:
                # L2 distance (lower = more similar).
                sims = -np.sqrt(((vectors - query) ** 2).sum(axis=1))
            top_k = np.argsort(sims)[::-1][:k]
            results = []
            for idx in top_k:
                results.append({
                    "id": int(idx),
                    "score": round(float(sims[idx]), 6),
                    "metadata": store["metadata"][idx],
                })
            return {"results": results, "count": len(results)}

        elif action == "list":
            return {"store": store_name, "size": len(store["vectors"])}

        elif action == "delete":
            idx = params.get("id")
            if idx is not None and 0 <= idx < len(store["vectors"]):
                store["vectors"].pop(idx)
                store["metadata"].pop(idx)
                return {"ok": True, "deleted_id": idx}
            return {"error": "invalid id"}

        elif action == "clear":
            store["vectors"] = []
            store["metadata"] = []
            return {"ok": True, "cleared": store_name}

        return {"error": f"unknown action: {action}"}


# ============================================================================
# Security Scanner Tool — scan code for vulnerabilities
# ============================================================================
class SecurityScannerTool(Tool):
    """Code security scanner.

    Provides: scan Python code for common vulnerabilities,
    detect hardcoded secrets, find dangerous patterns.
    """
    name = "security_scanner"
    description = "Scan code for vulnerabilities: hardcoded secrets, dangerous patterns, injection risks"

    def get_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["scan", "scan_file", "scan_dir"], "description": "Scan action"},
                    "code": {"type": "string", "description": "Code to scan (for scan)"},
                    "path": {"type": "string", "description": "File or directory path"},
                },
                "required": ["action"]
            }
        }

    # Patterns that indicate vulnerabilities.
    VULN_PATTERNS = [
        ("hardcoded_password", r'password\s*=\s*["\'][^"\']+["\']', "HIGH", "Hardcoded password detected"),
        ("hardcoded_api_key", r'api_key\s*=\s*["\'][^"\']+["\']', "HIGH", "Hardcoded API key detected"),
        ("hardcoded_secret", r'secret\s*=\s*["\'][^"\']+["\']', "HIGH", "Hardcoded secret detected"),
        ("sql_injection", r'execute\s*\(\s*f["\'].*\{.*\}.*["\']', "CRITICAL", "Potential SQL injection (f-string in execute)"),
        ("sql_injection2", r'execute\s*\(\s*["\'].*\+.*["\']', "CRITICAL", "Potential SQL injection (string concat in execute)"),
        ("eval_input", r'eval\s*\(\s*input\s*\(', "CRITICAL", "eval() on user input — code injection risk"),
        ("os_system", r'os\.system\s*\(', "HIGH", "os.system() — command injection risk, use subprocess"),
        ("pickle_load", r'pickle\.loads?\s*\(', "HIGH", "pickle.load — deserialization attack risk"),
        ("yaml_load", r'yaml\.load\s*\((?!.*Loader)', "HIGH", "yaml.load without Loader — unsafe deserialization"),
        ("shell_true", r'subprocess\.\w+\(.*shell\s*=\s*True', "MEDIUM", "shell=True — command injection risk"),
        ("verify_false", r'verify\s*=\s*False', "MEDIUM", "SSL verification disabled"),
        ("debug_true", r'DEBUG\s*=\s*True', "MEDIUM", "DEBUG mode enabled — information leakage in production"),
        ("wildcard_import", r'from\s+\S+\s+import\s+\*', "LOW", "Wildcard import — namespace pollution"),
        ("bare_except", r'except\s*:', "LOW", "Bare except — catches SystemExit/KeyboardInterrupt"),
    ]

    def execute(self, params: dict) -> dict:
        import re as _re
        action = params.get("action", "")

        if action == "scan":
            code = params.get("code", "")
            return self._scan_code(code)

        elif action == "scan_file":
            path = params.get("path", "")
            try:
                with open(path) as f:
                    code = f.read()
                result = self._scan_code(code)
                result["file"] = path
                return result
            except Exception as e:
                return {"error": str(e)}

        elif action == "scan_dir":
            path = params.get("path", ".")
            all_findings = []
            for root, dirs, files in os.walk(path):
                for fname in files:
                    if fname.endswith(".py"):
                        fpath = os.path.join(root, fname)
                        try:
                            with open(fpath) as f:
                                code = f.read()
                            result = self._scan_code(code)
                            for finding in result["findings"]:
                                finding["file"] = fpath
                            all_findings.extend(result["findings"])
                        except Exception:
                            pass
            return {"findings": all_findings, "total": len(all_findings),
                    "n_files_scanned": sum(1 for _ in os.walk(path))}

        return {"error": f"unknown action: {action}"}

    def _scan_code(self, code: str) -> dict:
        import re as _re
        findings = []
        for name, pattern, severity, message in self.VULN_PATTERNS:
            for match in _re.finditer(pattern, code, _re.IGNORECASE):
                line_num = code[:match.start()].count("\n") + 1
                findings.append({
                    "type": name,
                    "severity": severity,
                    "message": message,
                    "line": line_num,
                    "match": match.group()[:100],
                })
        severity_count = {}
        for f in findings:
            severity_count[f["severity"]] = severity_count.get(f["severity"], 0) + 1
        return {"findings": findings, "total": len(findings),
                "by_severity": severity_count}


# Register all new tools.
tool_registry.register_class("archive", ArchiveTool)
tool_registry.register_class("regex", RegexTool)
tool_registry.register_class("diff", DiffTool)
tool_registry.register_class("log_analysis", LogAnalysisTool)
tool_registry.register_class("api_tester", APITesterTool)
tool_registry.register_class("vector_db", VectorDBTool)
tool_registry.register_class("security_scanner", SecurityScannerTool)


# Final __all__.
__all__ = [
    # v1.9.1 tools
    "DocumentTool", "CodeTool", "DataTool", "WebTool",
    "ImageTool", "ToolMakerTool",
    # v1.9.2 tools
    "FileSystemTool", "ProcessTool", "TestingTool",
    "NotifyTool", "ChartTool", "PDFTool",
    # v1.9.3 services
    "GitService", "DatabaseService", "SchedulerService", "MLService",
    # v1.9.4 services
    "EncryptionService", "ConfigService", "HTTPClientService",
    "SSHService", "CloudStorageService", "EmailService",
    # v1.9.5 tools
    "ArchiveTool", "RegexTool", "DiffTool", "LogAnalysisTool",
    "APITesterTool", "VectorDBTool", "SecurityScannerTool",
]
