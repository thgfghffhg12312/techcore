#!/usr/bin/env python3
"""TechCore-600M data preparation pipeline (FILTER_RULES.md v1).

Reads downloaded raw_data/ sources and writes:
  processed/pretrain.jsonl   - documents/articles for pretraining
  processed/sft_raw.jsonl    - Q&A/dialogue pairs for SFT (messages format)
  processed/quarantine.jsonl - Habr datasets (content rights unverified)
  processed/prep_stats.json  - counts per source and filter reasons

Supported inputs (if present in raw_data/):
  docs-* (git sparse: md/rst), qa-oasst2 (parquet), qa-ru-stackoverflow (jsonl.zst),
  se-* (7z -> Posts.xml via py7zr), qa-habr-* (parquet/zstd/zip -> quarantine).

Usage:
  python techcore_prep.py
  python techcore_prep.py --raw-dir raw_data --out-dir processed
  python techcore_prep.py --skip-habr-articles   # skip 3.7 GB zip for a quick run
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import py7zr
import pyarrow.parquet as pq
import zstandard as zstd
from bs4 import BeautifulSoup, NavigableString, Tag

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
SOURCES = {s["name"]: s for s in MANIFEST["sources"]}
RETRIEVED_AT = MANIFEST.get("generated", "2026-12-23")

SEEN_SHA: set[str] = set()
_seq = Counter()
STATS: dict[str, dict] = {}


def p(*args):
    print(*args, flush=True)


def stat(source: str, key: str, n: int = 1):
    d = STATS.setdefault(source, Counter())
    d[key] += n


# ----------------------------------------------------------------------------
# text cleaning / filters
# ----------------------------------------------------------------------------

RE_LICENSE = re.compile(
    r"(copyright|\(c\)|licensed under|license|permission is hereby granted|"
    r"all rights reserved|gnu general public|apache license|mit license|"
    r"creative commons|cc-by|without warranty|лицензи|авторские права|"
    r"распространяется на условиях)", re.I)
RE_SECRET = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{20,})")
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_IMAGE_MD = re.compile(r"!\[[^\]]*\]\([^)]+\)")
RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_CODE_TAG = re.compile(r"\[code\]\s*\n?(.*?)\[/code\]", re.S)
PUA_OPEN = "\ue000"
PUA_CLOSE = "\ue001"
RE_CODE_PLACEHOLDER = re.compile(PUA_OPEN + r"([BI]\d+)" + PUA_CLOSE)
RE_DIRECTIVE_IN_CODE = re.compile(r"\{\{#(?:rustdoc_)?include\s+([^{}]+?)\}\}")
RE_TLDR_PLACEHOLDER = re.compile(r"\{\{([^{}]+?)\}\}")
RE_MDN_MACRO = re.compile(r"\{\{(.*?)\}\}", re.S)
RE_HUGO_SINGLE = re.compile(r"(?<!\{)\{%\s*(.*?)\s*%\}(?!\})", re.S)
RE_HUGO_TAG = re.compile(r"\{\{[<%]\s*(.*?)\s*[>%]\}\}", re.S)


def clean_ctrl(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return RE_CTRL.sub("", text)


def normalize(text: str) -> str:
    text = clean_ctrl(text)
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def nonempty_lines(text: str) -> int:
    return sum(1 for ln in text.split("\n") if ln.strip())


def too_short(text: str, min_chars: int = 300, min_lines: int = 10) -> bool:
    return len(text.strip()) < min_chars or nonempty_lines(text) < min_lines


def license_only(text: str) -> bool:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return True
    hit = sum(1 for ln in lines if RE_LICENSE.search(ln))
    if hit / len(lines) >= 0.6:
        return True
    if len(text) < 600 and re.search(r"all rights reserved|license|лицензи", text, re.I):
        return True
    return False


def has_secret(text: str) -> bool:
    return bool(RE_SECRET.search(text))


def mask_pii(text: str) -> str:
    return RE_EMAIL.sub("[email]", text)


def is_minified(text: str) -> bool:
    """Detect minified source blobs, not Markdown prose with long paragraphs/tables."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines:
        return True
    long1000 = sum(1 for ln in lines if len(ln) > 1000) / len(lines)
    maxlen = max(len(ln) for ln in lines)
    if maxlen > 10000 or long1000 > 0.3:
        return True
    # A short document made almost entirely of very long lines (>300 chars) is minified;
    # ordinary markdown paragraphs/tables (often 200-1000 chars) are not.
    avg = sum(len(ln) for ln in lines) / len(lines)
    if len(lines) <= 8 and avg > 300 and maxlen > 2000:
        return True
    return False


def is_base64_blob(text: str) -> bool:
    """Only actual base64 payloads, not documentation that mentions base64."""
    if re.search(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/]{60,}", text):
        return True
    return bool(re.search(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{200,}={0,2}(?![A-Za-z0-9+/=])", text))


def strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        m = re.match(r"^---\s*\n.*?\n---\s*\n?", text, re.S)
        if m:
            return text[m.end():]
    return text


# ----------------------------------------------------------------------------
# Code protection (so cleanup never edits fenced or inline code semantics)
# ----------------------------------------------------------------------------

def protect_code(text: str):
    """Replace fenced blocks and inline code spans with private placeholders."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    blocks: list[str] = []
    i = 0
    plain: list[str] = []

    def flush_plain():
        if not plain:
            return
        chunk = "".join(plain)
        plain.clear()

        def repl_inline(m: re.Match) -> str:
            code = m.group(0)
            blocks.append(code)
            return f"{PUA_OPEN}B{len(blocks) - 1}{PUA_CLOSE}"

        chunk = re.sub(r"(`+)([^`\n]+?)\1", repl_inline, chunk)
        out.append(chunk)

    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s*(`{3,}|~{3,})", line)
        if m:
            flush_plain()
            seq = m.group(1)
            ch = seq[0]
            ln = len(seq)
            buf = [line]
            i += 1
            closed = False
            while i < len(lines):
                lnx = lines[i]
                buf.append(lnx)
                i += 1
                if re.match(r"^\s*" + re.escape(ch) + r"{" + str(ln) + r",}\s*$", lnx):
                    closed = True
                    break
            code = "".join(buf)
            # Preserve mdBook include directives instead of deleting them.
            code = RE_DIRECTIVE_IN_CODE.sub(
                lambda mm: "[include: " + mm.group(1).strip() + "]", code)
            blocks.append(code)
            out.append(f"{PUA_OPEN}B{len(blocks) - 1}{PUA_CLOSE}")
            if not closed:
                break
        else:
            plain.append(line)
            i += 1
    flush_plain()
    return "".join(out), blocks


def restore_code(text: str, blocks: list[str]) -> str:
    def repl(m: re.Match) -> str:
        idx = int(m.group(1)[1:])
        return blocks[idx] if 0 <= idx < len(blocks) else m.group(0)
    return RE_CODE_PLACEHOLDER.sub(repl, text)


# ----------------------------------------------------------------------------
# HTML -> Markdown
# ----------------------------------------------------------------------------

def _parse_attrs(s: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(r"([A-Za-z0-9_:-]+)\s*=\s*\"([^\"]*)\"|([A-Za-z0-9_:-]+)\s*=\s*'([^']*)'", s or ""):
        if m.group(1):
            out[m.group(1).lower()] = m.group(2)
        else:
            out[m.group(3).lower()] = m.group(4)
    return out


def _render_table(node) -> str:
    rows = []
    for tr in node.find_all("tr"):
        cells = []
        for c in tr.find_all(["th", "td"], recursive=False):
            txt = render_node(c).strip()
            txt = re.sub(r"\s*\n+\s*", " ", txt).strip()
            txt = txt.replace("|", "\\|")
            cells.append(txt)
        if cells:
            rows.append(cells)
    if not rows:
        return "\n" + node.get_text() + "\n"
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    cap = node.find("caption")
    cap_txt = render_node(cap).strip() if cap else ""
    lines = []
    if cap_txt:
        lines.append(f"**{cap_txt}**")
    lines.append("| " + " | ".join(rows[0]) + " |")
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n\n" + "\n".join(lines) + "\n\n"


def _render_list(node, ordered: bool, depth: int = 0) -> str:
    out = []
    idx = 0
    for li in node.find_all("li", recursive=False):
        idx += 1
        prefix = "  " * depth + (f"{idx}. " if ordered else "- ")
        parts = []
        for c in li.children:
            if isinstance(c, Tag) and (c.name or "").lower() in ("ul", "ol"):
                continue
            parts.append(render_node(c))
        text = "".join(parts).strip()
        out.append(prefix + text.replace("\n", "\n" + "  " * (depth + 1)))
        for sub in li.find_all(["ul", "ol"], recursive=False):
            out.append(_render_list(sub, (sub.name or "").lower() == "ol", depth + 1).strip("\n"))
    return "\n" + "\n".join(out) + "\n"


def _inline_children(node) -> str:
    return "".join(render_node(c) for c in node.children)


def render_node(node) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    name = (node.name or "").lower()
    if name in ("script", "style", "noscript"):
        return ""
    if name == "br":
        return "\n"
    if name == "hr":
        return "\n\n---\n\n"
    if name == "img":
        src = node.get("src") or ""
        alt = node.get("alt") or ""
        if src:
            return f"![{alt}]({src})"
        return alt
    if name == "table":
        return _render_table(node)
    if name in ("ul", "ol"):
        return _render_list(node, name == "ol")
    if name == "li":
        return "\n- " + _inline_children(node).strip() + "\n"
    ch = "".join(render_node(c) for c in node.children)
    if name in ("p", "div", "section", "article", "main", "header", "footer"):
        return "\n" + ch + "\n"
    if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
        lvl = int(name[1])
        return "\n\n" + "#" * lvl + " " + ch.strip() + "\n\n"
    if name in ("strong", "b"):
        return "**" + ch.strip() + "**"
    if name in ("em", "i"):
        return "*" + ch.strip() + "*"
    if name in ("code", "kbd", "tt", "samp"):
        txt = ch.strip()
        if "`" in txt:
            return "`` " + txt + " ``"
        return "`" + txt + "`"
    if name == "a":
        href = node.get("href") or ""
        txt = ch.strip() or href
        if href and not href.startswith("javascript:"):
            return f"[{txt}]({href})"
        return txt
    if name == "blockquote":
        lines = ["> " + ln for ln in ch.strip().split("\n")]
        return "\n" + "\n".join(lines) + "\n"
    if name in ("del", "s", "strike"):
        return "~~" + ch.strip() + "~~"
    if name == "sup":
        return "^" + ch.strip()
    if name == "sub":
        return "_" + ch.strip()
    if name == "details":
        summary = node.find("summary")
        sm = summary.get_text(" ", strip=True) if summary else "Details"
        if summary:
            summary.extract()
        body = "".join(render_node(c) for c in node.children).strip()
        return f"\n\n**{sm}**\n\n{body}\n\n"
    if name == "summary":
        return "\n**" + ch.strip() + "**\n"
    if name == "dt":
        return "\n**" + ch.strip() + "**\n"
    if name == "dd":
        return ": " + ch.strip() + "\n"
    if name == "tr":
        cells = [render_node(c).strip().replace("\n", " ") for c in node.children if isinstance(c, Tag)]
        return "\n| " + " | ".join(cells) + " |"
    if name in ("figure", "figcaption"):
        return "\n" + ch.strip() + "\n"
    return ch


def html_to_markdown(html: str) -> str:
    if not html:
        return ""
    if "<" not in html:
        txt = RE_HTML_COMMENT.sub("", html)
        txt = html_unescape_text(txt)
        return normalize(txt)
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    code_blocks: list[tuple[str, str]] = []
    for pre in list(soup.find_all("pre")):
        code_tag = pre.find("code")
        lang = ""
        for tag in (pre, code_tag):
            if tag is not None:
                for cls in (tag.get("class") or []):
                    m = re.match(r"(?:language|lang)-([\w+#.-]+)", cls)
                    if m:
                        lang = m.group(1)
                        break
            if lang:
                break
        code = pre.get_text()
        token = f"\n\n@@CODEBLOCK{len(code_blocks)}@@\n\n"
        code_blocks.append((lang, code))
        pre.replace_with(token)
    text = render_node(soup)
    text = normalize(text)
    for i, (lang, code) in enumerate(code_blocks):
        code = code.strip("\n")
        token = f"@@CODEBLOCK{i}@@"
        if token not in text:
            continue
        fence = f"```{lang}\n{code}\n```"
        lines = text.split("\n")
        for j, line in enumerate(lines):
            if token in line:
                if "|" in line:
                    flat = re.sub(r"\s*\n\s*", " ", code).replace("|", "\\|")
                    lines[j] = line.replace(token, "`" + flat + "`")
                else:
                    lines[j] = line.replace(token, fence)
        text = "\n".join(lines)
    return normalize(text)


def html_unescape_text(text: str) -> str:
    """Decode entities while keeping decoded angle-bracket snippets as code."""
    import html as _html
    # &lt;tag&gt; in prose is usually a literal tag mention; wrap it in backticks.
    text = re.sub(r"&lt;([^&\n]{1,80}?)&gt;",
                  lambda m: "`<" + _html.unescape(m.group(1)) + ">`", text)
    text = re.sub(r"&lt;([A-Za-z][A-Za-z0-9_-]*)>",
                  lambda m: "`<" + m.group(1) + ">`", text)
    text = _html.unescape(text)
    text = text.replace("\xa0", " ")
    return text


RE_HTML_BLOCK = re.compile(
    r"<(table|details|div|figure|p|pre|section|ul|ol|dl|blockquote|h[1-6])\b[^>]*>.*?</\1\s*>",
    re.I | re.S)


def _mask_code_for_html(text: str):
    """Mask fenced blocks and inline code spans so HTML cleanup cannot touch code."""
    fences: list[str] = []
    inline: list[str] = []

    def fence_repl(m: re.Match) -> str:
        fences.append(m.group(0))
        return f"\ue200{len(fences) - 1}\ue201"

    # Fenced blocks (opening to closing fence, including unclosed tail).
    text = re.sub(
        r"(?ms)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]{0,3}\1[ \t]*$|\Z)",
        fence_repl, text)

    def inline_repl(m: re.Match) -> str:
        inline.append(m.group(0))
        return f"\ue100{len(inline) - 1}\ue101"

    text = re.sub(r"(`+)([^`\n]+?)\1", inline_repl, text)
    return text, fences, inline


def _restore_code_for_html(text: str, fences: list[str], inline: list[str]) -> str:
    def frepl(m: re.Match) -> str:
        i = int(m.group(1))
        return fences[i] if 0 <= i < len(fences) else m.group(0)

    def irepl(m: re.Match) -> str:
        i = int(m.group(1))
        return inline[i] if 0 <= i < len(inline) else m.group(0)

    text = re.sub(r"\ue200(\d+)\ue201", frepl, text)
    text = re.sub(r"\ue100(\d+)\ue101", irepl, text)
    return text


def convert_html_fragments(text: str) -> str:
    """Convert HTML fragments embedded in Markdown (outside protected code)."""
    if "<" not in text:
        return text

    text, fences, inline = _mask_code_for_html(text)

    # mdBook <Listing ...> wrapper
    def listing_open(m: re.Match) -> str:
        attrs = _parse_attrs(m.group(1))
        num = attrs.get("number", "")
        fname = attrs.get("file-name", "")
        cap = attrs.get("caption", "")
        label = "Listing"
        if num:
            label += " " + num
        if fname:
            label += f" ({fname})"
        if cap:
            label += f": {cap}"
        return "\n\n*" + label + "*\n\n"

    text = re.sub(r"<Listing\b([^>]*)>", listing_open, text)
    text = re.sub(r"</Listing\s*>", "\n", text)

    # Block-level fragments: run twice for shallow nesting.
    for _ in range(2):
        def block_repl(m: re.Match) -> str:
            frag = m.group(0)
            try:
                return "\n\n" + html_to_markdown(frag) + "\n\n"
            except Exception:
                return frag

        new = RE_HTML_BLOCK.sub(block_repl, text)
        if new == text:
            break
        text = new
        text, f2, i2 = _mask_code_for_html(text)
        fences.extend(f2)
        inline.extend(i2)

    # Inline tags.
    def link_repl(m: re.Match) -> str:
        attrs = _parse_attrs(m.group(1))
        href = attrs.get("href", "")
        inner = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        if href and not href.startswith("javascript:"):
            return f"[{inner or href}]({href})"
        return inner

    text = re.sub(r"<a\b([^>]*)>(.*?)</a\s*>", link_repl, text, flags=re.I | re.S)

    def img_repl(m: re.Match) -> str:
        attrs = _parse_attrs(m.group(1))
        src = attrs.get("src", "")
        alt = attrs.get("alt", "")
        if src:
            return f"![{alt}]({src})"
        return alt

    text = re.sub(r"<img\b([^>]*?)/?>", img_repl, text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<hr\b[^>]*?/?>", "\n\n---\n\n", text, flags=re.I)
    text = re.sub(r"<(kbd|code|tt|samp)\b[^>]*>(.*?)</\1\s*>",
                  lambda m: ("" if "`" in m.group(2) else "`") + m.group(2).strip() + ("" if "`" in m.group(2) else "`"),
                  text, flags=re.I | re.S)
    text = re.sub(r"<span\b[^>]*class=[\"'][^\"']*filename[^\"']*[\"'][^>]*>(.*?)</span\s*>",
                  lambda m: "**" + m.group(1).strip() + "**", text, flags=re.I | re.S)
    inline_map = [
        ("strong", "**", "**"), ("b", "**", "**"), ("em", "*", "*"), ("i", "*", "*"),
        ("sup", "^", ""), ("sub", "_", ""), ("mark", "", ""), ("u", "", ""),
        ("del", "~~", "~~"), ("s", "~~", "~~"), ("span", "", ""),
        ("small", "", ""), ("abbr", "", ""), ("cite", "", ""),
    ]
    for tag, left, right in inline_map:
        text = re.sub(rf"<{tag}\b[^>]*>(.*?)</{tag}\s*>",
                      lambda m, l=left, r=right: l + m.group(1) + r,
                      text, flags=re.I | re.S)
    # Remaining known HTML tags (unmatched open/close): drop tag markup, keep text.
    known = ("a|abbr|b|blockquote|br|code|dd|del|details|div|dl|dt|em|figcaption|figure|"
             "h[1-6]|hr|i|img|kbd|li|mark|ol|p|pre|s|samp|section|small|span|strong|sub|"
             "summary|sup|table|tbody|td|tfoot|th|thead|tr|tt|u|ul|listing|Listing")
    text = re.sub(rf"</?(?:{known})\b[^>]*>", "", text)

    text = _restore_code_for_html(text, fences, inline)
    return text


# ----------------------------------------------------------------------------
# Source-specific template renderers
# ----------------------------------------------------------------------------

def _parse_template_args(argstr: str) -> list[tuple[str, str]]:
    args: list[tuple[str, str]] = []
    i = 0
    n = len(argstr or "")
    while i < n:
        while i < n and argstr[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        if argstr[i] in "\"'`":
            q = argstr[i]
            i += 1
            buf: list[str] = []
            while i < n and argstr[i] != q:
                if argstr[i] == "\\" and i + 1 < n:
                    buf.append(argstr[i + 1])
                    i += 2
                else:
                    buf.append(argstr[i])
                    i += 1
            if i < n:
                i += 1
            args.append(("".join(buf), q))
        else:
            j = i
            while j < n and argstr[j] != ",":
                j += 1
            tok = argstr[i:j].strip()
            if tok:
                args.append((tok, ""))
            i = j + 1
    return args


MDN_DROP = {
    "apiref", "compat", "specifications", "seecompattable", "defaultapissidebar",
    "cssref", "jsref", "svgref", "htmlsidebar", "glossarysidebar", "learnsidebar",
    "webextexamples", "csssyntax", "cssinfo", "svginfo", "inheritancediagram",
    "previousmenunext", "previousnext", "previousmenu", "nextmenu", "jssidebar",
    "embedlivesample", "embedghlivesample", "embedyoutube",
    "availablenotworkers", "experimental_inline", "deprecated_inline",
    "non-standard_inline", "non-standard_header", "securecontext_header",
    "securecontext_inline", "availableinworkers", "page", "inclusion", "glossary_definition",
}
MDN_BADGE = {
    "experimental_inline", "deprecated_inline", "non-standard_inline",
    "non-standard_header", "securecontext_header", "securecontext_inline",
    "availableinworkers", "readonlyinline", "optional_inline",
}
MDN_CODE_FIRST = {
    "domxref", "domxref", "jsxref", "cssxref", "cssxref", "svgattr",
    "httpheader", "httpmethod", "csp", "webextapiref", "domxref",
}
MDN_ELEMENT = {"htmlelement", "svgelement", "mathmlelement"}


def _mdn_code(val: str) -> str:
    val = val.strip()
    if not val:
        return ""
    if "`" in val:
        return "`` " + val + " ``"
    return "`" + val + "`"


def render_mdn_macros(text: str) -> str:
    def repl(m: re.Match) -> str:
        body = m.group(1).strip()
        if not body:
            return ""
        mm = re.match(r"^([A-Za-z0-9_-]+)\s*(?:\((.*)\))?\s*$", body, re.S)
        if not mm:
            return body
        name = mm.group(1)
        nl = name.lower()
        argstr = mm.group(2) if mm.group(2) is not None else ""
        parsed = _parse_template_args(argstr)
        vals = [v.strip() for v, _q in parsed if v.strip()]
        if nl.endswith("sidebar") or nl.startswith(("previous", "nextmenu")) or nl in MDN_DROP:
            return ""
        if nl == "optional_inline":
            return "(optional)"
        if nl == "readonlyinline":
            return "(read-only)"
        if nl == "js_property_attributes":
            if len(vals) >= 3:
                yn = {"1": "yes", "0": "no", "true": "yes", "false": "no"}
                w = yn.get(vals[0].lower(), vals[0])
                e = yn.get(vals[1].lower(), vals[1])
                c = yn.get(vals[2].lower(), vals[2])
                return f"(property attributes: writable={w}, enumerable={e}, configurable={c})"
            return "(property attributes)"
        if nl == "interactiveexample":
            return ("Interactive example: " + vals[0]) if vals else "Interactive example"
        if nl == "csssyntaxraw":
            return _mdn_code(vals[0]) if vals else ""
        if nl in MDN_ELEMENT:
            v = vals[0] if vals else ""
            if v and not v.startswith("<"):
                v = "<" + v + ">"
            return _mdn_code(v) if v else ""
        if nl in MDN_CODE_FIRST:
            if nl in ("domxref", "type") and len(vals) >= 2 and vals[1]:
                disp = vals[1]
            elif len(vals) >= 2 and vals[1] and nl in ("cssxref", "glossary"):
                disp = vals[1]
            else:
                disp = vals[0] if vals else ""
            return _mdn_code(disp) if disp else ""
        if nl == "glossary":
            disp = vals[1] if len(vals) >= 2 and vals[1] else (vals[0] if vals else "")
            return disp
        if nl in ("rfc",):
            return "RFC " + (vals[0] if vals else "")
        if nl in ("httpstatus",):
            return vals[0] if vals else ""
        if vals:
            # Unknown textual macro: keep its argument, preferring a display-like value.
            disp = vals[1] if len(vals) >= 2 and vals[1] else vals[0]
            if disp.startswith("<") and disp.endswith(">"):
                disp = f"`{disp}`"
            return disp
        # Unknown macro without arguments: keep a readable identifier, never empty.
        return name
    return RE_MDN_MACRO.sub(repl, text)


def render_tldr_placeholders(text: str) -> str:
    return RE_TLDR_PLACEHOLDER.sub(lambda m: "<" + m.group(1).strip() + ">", text)


_K8S_INDEX: dict[str, dict[str, list[Path]]] = {}


def _k8s_file_index(raw_root: Path) -> dict[str, list[Path]]:
    key = str(raw_root)
    if key not in _K8S_INDEX:
        idx: dict[str, list[Path]] = defaultdict(list)
        croot = raw_root / "content"
        if croot.is_dir():
            for f in croot.rglob("*.md"):
                idx[f.name].append(f)
        _K8S_INDEX[key] = dict(idx)
    return _K8S_INDEX[key]


def _resolve_include(inc: str, raw_root: Path, raw_path: Path | None, lang: str, source: str) -> Path | None:
    inc = inc.strip().lstrip("/")
    if not inc:
        return None
    cands: list[Path] = []
    if raw_path is not None:
        cands.append(raw_path.parent / inc)
    if source == "docs-kubernetes":
        c = raw_root / "content"
        cands += [c / lang / inc, c / lang / "docs" / inc, c / "en" / inc,
                  c / "en" / "docs" / inc, c / inc]
    else:
        c = raw_root / "content"
        cands += [raw_root / inc, c / inc, c / "en" / inc, c / "includes" / Path(inc).name]
    for cand in cands:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            pass
    if source == "docs-kubernetes":
        idx = _k8s_file_index(raw_root)
        hits = idx.get(Path(inc).name, [])
        if len(hits) == 1:
            return hits[0].resolve()
    return None


def _shortcode_attrs(body: str) -> tuple[str, dict[str, str], list[str]]:
    body = body.strip()
    m = re.match(r"([A-Za-z0-9_./-]+)(.*)$", body, re.S)
    if not m:
        return body, {}, []
    name = m.group(1).lower()
    rest = m.group(2) or ""
    attrs = _parse_attrs(rest)
    quoted = re.findall(r"[\"']([^\"']*)[\"']", rest)
    return name, attrs, quoted


def _heading_text(key: str) -> str:
    mapping = {
        "whatsnext": "What's next",
        "prerequisites": "Prerequisites",
        "synopsis": "Synopsis",
        "options": "Options",
        "seealso": "See also",
        "parentoptions": "Parent options",
        "examples": "Examples",
        "objectives": "Objectives",
        "cleanup": "Cleanup",
        "envvars": "Environment variables",
    }
    k = key.strip().strip("\"'").lower()
    if k in mapping:
        return mapping[k]
    return k.replace("-", " ").replace("_", " ").capitalize()


def _strip_quote(text: str) -> str:
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    return t


def _render_block(name: str, attrs: dict[str, str], body: str) -> str:
    b = body.strip()
    if name in ("note", "caution", "warning", "tip", "info", "danger", "success", "important"):
        label = name.capitalize()
        return f"\n\n**{label}:**\n\n{b}\n\n"
    if name == "alert":
        label = attrs.get("title") or attrs.get("color") or "Note"
        return f"\n\n**{label}:**\n\n{b}\n\n"
    if name in ("tab", "accordion", "question"):
        title = attrs.get("title") or attrs.get("name") or ""
        if title:
            return f"\n\n**{title}**\n\n{b}\n\n"
        return f"\n\n{b}\n\n"
    if name in ("tabs", "table", "example", "details", "figure", "step", "steps",
                "card", "columns", "column", "expand", "collapse", "grid"):
        caption = attrs.get("caption") or attrs.get("title") or ""
        pre = f"\n\n**{caption}**\n\n" if caption and name == "table" else "\n\n"
        return pre + b + "\n\n"
    if name == "mermaid":
        if b.startswith("```"):
            return "\n\n" + b + "\n\n"
        return "\n\n```mermaid\n" + b + "\n```\n\n"
    if name == "highlight":
        lang = attrs.get("lang") or attrs.get("language") or ""
        if not lang:
            m = re.match(r"\s*([A-Za-z0-9_+#.-]+)", body)
            lang = m.group(1) if m else ""
        if b.startswith("```"):
            return "\n\n" + b + "\n\n"
        return "\n\n```" + lang + "\n" + b + "\n```\n\n"
    if name == "comment":
        return "\n\n"
    return "\n\n" + b + "\n\n"


BLOCK_NAMES = [
    "tab", "question", "accordion", "note", "caution", "warning", "tip", "info",
    "danger", "success", "important", "alert", "table", "example", "details",
    "figure", "mermaid", "highlight", "step", "steps", "card", "columns", "column",
    "expand", "collapse", "grid", "tabs", "comment", "block", "experimental",
]


def _replace_paired_blocks(text: str, names: list[str], renderer) -> str:
    """Replace properly paired shortcode blocks, leaving self-closing/unpaired tags alone."""
    for name in names:
        open_pat = re.compile(r"\{\{[<%]\s*" + re.escape(name) + r"\b([^{}]*?)[>%]\}\}", re.S)
        close_pat = re.compile(r"\{\{[<%]\s*/\s*" + re.escape(name) + r"\s*[>%]\}\}", re.S)

        events = []
        for m in open_pat.finditer(text):
            # Self-closing tag (... /}} or ... / >}}): not a block opener.
            if m.group(1).rstrip().endswith("/"):
                continue
            events.append((m.start(), m.end(), "open", m))
        for m in close_pat.finditer(text):
            events.append((m.start(), m.end(), "close", m))
        if not events:
            continue
        events.sort(key=lambda e: e[0])

        stack = []
        pairs = []
        for ev in events:
            if ev[2] == "open":
                stack.append(ev)
            elif stack:
                pairs.append((stack.pop(), ev))
        if not pairs:
            continue

        pairs.sort(key=lambda pr: pr[0][0])
        root: list[dict] = []
        st: list[dict] = []
        for pr in pairs:
            node = {"op": pr[0], "cl": pr[1], "children": []}
            while st and node["op"][0] >= st[-1]["cl"][0]:
                st.pop()
            if st:
                st[-1]["children"].append(node)
            else:
                root.append(node)
            st.append(node)

        def render_pair(node: dict) -> str:
            parts = []
            pos = node["op"][1]
            for ch in node["children"]:
                parts.append(text[pos:ch["op"][0]])
                parts.append(render_pair(ch))
                pos = ch["cl"][1]
            parts.append(text[pos:node["cl"][0]])
            body = "".join(parts)
            attrs = _parse_attrs(node["op"][3].group(1))
            return renderer(name, attrs, body)

        out = []
        pos = 0
        for node in root:
            out.append(text[pos:node["op"][0]])
            out.append(render_pair(node))
            pos = node["cl"][1]
        out.append(text[pos:])
        text = "".join(out)
    return text

def _render_hugo_text(text: str, source: str, raw_path: Path | None, raw_root: Path,
                      lang: str, depth: int = 0) -> str:
    if depth > 3:
        return text
    # Normalize docker single-brace tags to {{% ... %}}.
    if source == "docs-docker":
        text = RE_HUGO_SINGLE.sub(lambda m: "{{% " + m.group(1).strip() + " %}}", text)

    # Escaped literal shortcode examples: protect them from rendering.
    literals: list[str] = []
    def esc_repl(m: re.Match) -> str:
        delim = m.group(1)
        inner = m.group(2).strip()
        if inner.endswith("*/"):
            inner = inner[:-2].rstrip()
        if inner.endswith(">"):
            # "{{</* tag ... >}}" malformed escape: keep the tag body once
            inner = inner[:-1].rstrip()
        if delim == "<":
            literals.append("{{< " + inner + " >}}")
        else:
            literals.append("{{% " + inner + " %}}")
        return f"{PUA_OPEN}X{len(literals) - 1}{PUA_CLOSE}"
    text = re.sub(r"\{\{([<%])/\*\s*(.*?)\s*([>%])\}\}", esc_repl, text, flags=re.S)

    text = _replace_paired_blocks(text, BLOCK_NAMES, _render_block)

    # Generic paired unknown shortcodes (e.g. docker *.inline templates, k8s tutorials).
    def custom_pair_repl(m: re.Match) -> str:
        nm = m.group(1)
        attrs = _parse_attrs(m.group(2) or "")
        body = m.group(3)
        if "." in nm:
            # build-time template shortcode: keep a marker, drop template code
            return f"\n\n[shortcode: {nm}]\n\n"
        if nm.startswith("tutorials/"):
            if body.strip():
                return "\n\n" + body.strip() + "\n\n"
            return ""
        label = attrs.get("title") or attrs.get("name") or ""
        if body.strip():
            return "\n\n" + (("**" + label + "**\n\n") if label else "") + body.strip() + "\n\n"
        return label or f"[shortcode: {nm}]"

    for _ in range(4):
        cpat = re.compile(
            r"\{\{[<%]\s*([A-Za-z0-9_.\-/]+)\b([^{}]*?)[>%]\}\}(.*?)"
            r"\{\{[<%]\s*/\s*\1\s*[>%]\}\}", re.S)
        # do not match names already handled as known blocks
        def _csub(m: re.Match) -> str:
            nm = m.group(1)
            if nm in BLOCK_NAMES:
                return m.group(0)
            return custom_pair_repl(m)
        new_text = cpat.sub(_csub, text)
        if new_text == text:
            break
        text = new_text

    # Remove stray paired markers left without body.
    text = re.sub(r"\{\{[<%]\s*/\s*[A-Za-z0-9_./-]+\s*[>%]\}\}", "", text)

    def include_repl(path: str, attrs: dict[str, str]) -> str:
        target = _resolve_include(path, raw_root, raw_path, lang, source)
        if target is not None:
            try:
                raw = target.read_text(encoding="utf-8", errors="replace")
                raw = strip_frontmatter(raw)
                inc_lang = "ru" if "/ru/" in target.as_posix() else lang
                if source == "docs-kubernetes":
                    inc_lang = "ru" if "/ru/" in target.as_posix() else ("en" if "/en/" in target.as_posix() else lang)
                    return clean_markdown(raw, source=source, raw_path=target, raw_root=raw_root,
                                          lang=inc_lang, depth=depth + 1)
                return clean_markdown(raw, source=source, raw_path=target, raw_root=raw_root,
                                      lang=lang, depth=depth + 1)
            except Exception:
                return f"\n\n[include: {path}]\n\n"
        return f"\n\n[include: {path}]\n\n"

    def code_sample_repl(attrs: dict[str, str], quoted: list[str]) -> str:
        fname = attrs.get("file") or (quoted[0] if quoted else "")
        langx = attrs.get("language") or attrs.get("lang") or ""
        if source == "docs-kubernetes":
            c = raw_root / "content"
            cands = [c / lang / "examples" / fname, c / "en" / "examples" / fname,
                     c / lang / fname, c / "en" / fname]
            for cand in cands:
                if cand.is_file():
                    try:
                        body = cand.read_text(encoding="utf-8", errors="replace").strip("\n")
                        if not langx:
                            ext = cand.suffix.lstrip(".")
                            langx = {"yaml": "yaml", "yml": "yaml", "sh": "bash", "json": "json"}.get(ext, ext)
                        return f"\n\n```{langx}\n{body}\n```\n\n"
                    except OSError:
                        pass
        if not fname:
            return ""
        return f"\n\n[code sample: {fname}]\n\n"

    def tag_repl(m: re.Match) -> str:
        body = m.group(1).strip()
        name, attrs, quoted = _shortcode_attrs(body)
        if not name:
            return ""
        if name.startswith("/"):
            return ""
        if name == "tutorials/modules" or name == "tutorials/carousel":
            return ""
        if name == "tutorials/module":
            title = attrs.get("title") or attrs.get("alt") or "tutorial"
            path = attrs.get("path") or ""
            return f"\n\n- [{title}]({path})\n\n" if path else f"\n\n- {title}\n\n"
        if name == "tutorials/carousel-item":
            alt = attrs.get("alt") or attrs.get("title") or ""
            img = attrs.get("image") or ""
            return f"![{alt}]({img})" if img else alt
        if name == "tab":
            title = attrs.get("name") or attrs.get("title") or ""
            inc = attrs.get("include") or ""
            if inc:
                body_md = include_repl(inc, attrs).strip()
                if title:
                    return f"\n\n**{title}**\n\n{body_md}\n\n"
                return "\n\n" + body_md + "\n\n"
            return f"\n\n**{title}**\n\n" if title else "\n\n"
        if name in ("include",):
            p = attrs.get("file") or attrs.get("path") or (quoted[0] if quoted else "")
            return include_repl(p, attrs) if p else "[include]"
        if name in ("code_sample", "code-sample"):
            return code_sample_repl(attrs, quoted)
        if name == "heading":
            return "\n\n## " + _heading_text(quoted[0] if quoted else attrs.get("title", "")) + "\n\n"
        if name in ("glossary_tooltip", "glossary-definition", "glossary_definition"):
            val = attrs.get("text") or attrs.get("term_id") or (quoted[0] if quoted else "")
            val = val.replace("_", " ").replace("-", " ").strip()
            return val or "[glossary]"
        if name == "glossary_tooltip_short":
            return attrs.get("text") or attrs.get("term_id") or "[glossary]"
        if name == "feature-state":
            parts = []
            if attrs.get("state"):
                parts.append(attrs["state"])
            if attrs.get("for_k8s_version"):
                parts.append(attrs["for_k8s_version"])
            if attrs.get("feature_gate_name"):
                parts.append("feature gate " + attrs["feature_gate_name"])
            label = ", ".join(parts) if parts else "feature state"
            return f"(feature state: {label})"
        if name == "skew":
            rest = body[len(name):].strip()
            return rest or "skew"
        if name in ("ref", "relref"):
            target = quoted[0] if quoted else (attrs.get("path") or "")
            if not target:
                return "[link]"
            if target.startswith("#"):
                label = target[1:].replace("-", " ").replace("_", " ")
                return f"[{label}](#{target[1:]})" if label else target
            frag = ""
            path_part = target
            if "#" in target:
                path_part, frag = target.split("#", 1)
            label = Path(path_part).name
            if label.endswith(".md"):
                label = label[:-3]
            label = label.replace("-", " ").replace("_", " ").strip() or target
            if frag:
                label = frag.replace("-", " ").replace("_", " ") or label
            href = target if target.startswith(("/", "http", "../", "./")) else "/" + target
            return f"[{label}]({href})"
        if name in ("param",):
            val = quoted[0] if quoted else (attrs.get("name") or "")
            return f"[param: {val}]" if val else "[param]"
        if name in ("api-reference",):
            page = attrs.get("page") or (quoted[0] if quoted else "")
            return f"[API reference: {page}]" if page else "[API reference]"
        if name in ("figure",):
            src = attrs.get("src") or ""
            alt = attrs.get("alt") or attrs.get("title") or ""
            cap = attrs.get("caption") or ""
            link = attrs.get("link") or ""
            img = f"![{alt}]({src})" if src else (alt or cap or "[figure]")
            if link and src:
                img = f"[{img}]({link})"
            if cap and src:
                img = img + f" — {cap}"
            return "\n\n" + img + "\n\n"
        if name in ("release-date",):
            return attrs.get("date") or (quoted[0] if quoted else "[release date]")
        if name in ("button",):
            text = attrs.get("text") or (quoted[0] if quoted else "button")
            url = attrs.get("url") or ""
            return f"[{text}]({url})" if url else text
        if name in ("badge",):
            return attrs.get("text") or (quoted[0] if quoted else "[badge]")
        if name in ("summary-bar", "version-check", "setting-metadata", "include-code",
                    "desktop-install-v2", "release-notes", "summary"):
            return attrs.get("text") or ""
        if name in ("code",):
            langx = attrs.get("language") or attrs.get("lang") or ""
            bodyc = quoted[0] if quoted else ""
            return f"`{bodyc}`" if bodyc else ""
        if name in ("youtube", "youtube-embed", "embed", "video"):
            q = quoted[0] if quoted else (attrs.get("id") or attrs.get("src") or "")
            return f"[video: {q}]" if q else "[video]"
        if name in ("inline-image",):
            src = attrs.get("src") or (quoted[0] if quoted else "")
            alt = attrs.get("alt") or attrs.get("title") or ""
            return f"![{alt}]({src})" if src else (alt or "")
        if name in ("grid",):
            return ""
        # Unknown shortcode: preserve meaningful attributes/quoted args, never empty.
        for key in ("text", "title", "caption", "alt", "name", "file", "src"):
            if attrs.get(key):
                return attrs[key]
        if quoted:
            return quoted[0]
        return f"[{name}]"

    text = RE_HUGO_TAG.sub(tag_repl, text)
    # Any leftover single-brace tags
    text = re.sub(r"\{%.*?%\}", "", text)
    if source == "docs-docker":
        # Hugo/Go template control blocks are build-time code, not documentation content.
        text = re.sub(r"\{\{-?.*?-?\}\}", "", text, flags=re.S)
    for i, lit in enumerate(literals):
        text = text.replace(f"{PUA_OPEN}X{i}{PUA_CLOSE}", lit)
    return text


def _clean_markdown_core(data: str, blocks: list[str], source: str | None,
                         raw_path: Path | None, raw_root: Path | None, lang: str,
                         depth: int) -> str:
    data = RE_HTML_COMMENT.sub("", data)
    if source == "docs-mdn-en" or source == "docs-mdn-ru":
        # Convert HTML first: MDN macros can emit backticked <tag> text that must
        # not be re-parsed as HTML tables/cells.
        data = convert_html_fragments(data)
        data = render_mdn_macros(data)
    elif source == "docs-kubernetes" or source == "docs-docker":
        if raw_root is None:
            raw_root = Path(".")
        data = _render_hugo_text(data, source, raw_path, raw_root, lang, depth)
        data = convert_html_fragments(data)
    elif source == "docs-rust-book":
        data = convert_html_fragments(data)
        data = RE_DIRECTIVE_IN_CODE.sub(lambda m: "[include: " + m.group(1).strip() + "]", data)
        # convert unknown {{...}} leftovers to readable text, never empty
        data = re.sub(r"\{\{(.*?)\}\}",
                      lambda m: "[" + m.group(1).strip() + "]" if m.group(1).strip() else "",
                      data, flags=re.S)
    elif source == "docs-cpython":
        pass
    elif source == "docs-tldr":
        pass
    else:
        data = convert_html_fragments(data)
        # generic unknown {{...}}: preserve readable content
        data = re.sub(r"\{\{(.*?)\}\}",
                      lambda m: "[" + m.group(1).strip() + "]" if m.group(1).strip() else "",
                      data, flags=re.S)
    data = html_unescape_text(data)
    # Remove lines that are only an empty heading (e.g. from source markup).
    # protect_code() removes the newline after a fenced block, so a heading that
    # immediately followed a code block can sit right after a block placeholder.
    _ph = PUA_OPEN + r"B\d+" + PUA_CLOSE
    data = re.sub(r"^(" + _ph + r")?[ \t]*#{1,6}[ \t]*$",
                  lambda m: m.group(1) or "", data, flags=re.M)
    # Drop trailing-only spaces around heading markers
    data = re.sub(r"^(#{1,6})[ \t]+", r"\1 ", data, flags=re.M)
    return data


def clean_markdown(text: str, *, source: str | None = None, raw_path: Path | None = None,
                   raw_root: Path | None = None, lang: str = "en", depth: int = 0) -> str:
    text = clean_ctrl(text)
    if source == "docs-tldr":
        text = render_tldr_placeholders(text)
    protected, blocks = protect_code(text)
    protected = _clean_markdown_core(protected, blocks, source, raw_path, raw_root, lang, depth)
    text = restore_code(protected, blocks)
    # Preserve image markdown (alt text and URL) instead of deleting it.
    return normalize(text)


def clean_rst(text: str) -> str:
    text = clean_ctrl(text)
    # Drop Sphinx ".. raw:: html" blocks (anchors/comments only, no prose).
    out = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^\s*\.\.\s+raw::\s+html\s*$", ln):
            base_indent = len(ln) - len(ln.lstrip())
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() and (len(nxt) - len(nxt.lstrip())) <= base_indent:
                    break
                i += 1
            continue
        out.append(ln)
        i += 1
    text = "\n".join(out)

    # Remove directive lines but keep their content.
    out = []
    for ln in text.split("\n"):
        s_ = ln.strip()
        if s_.startswith(".. "):
            continue
        out.append(ln)
    text = "\n".join(out)

    # Remove HTML comments and bare anchor spans left in RST.
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<span\b[^>]*>\s*</span\s*>", "", text, flags=re.I)

    # Convert RST roles: :class:`Name` -> Name; :ref:`Text <target>` -> Text.
    def role_repl(m: re.Match) -> str:
        inner = m.group(1)
        mm = re.match(r"^(.*?)\s*<[^<>]+>\s*$", inner)
        if mm and mm.group(1).strip():
            inner = mm.group(1).strip()
        return inner

    text = re.sub(r":[a-zA-Z0-9_:]+:`([^`]+)`", role_repl, text)

    # Field lists: :param x: desc / :type x: type / :returns: ...
    def field_repl(m: re.Match) -> str:
        key = m.group(1).strip()
        val = m.group(2).strip()
        if key in ("param", "parameter", "arg", "argument"):
            name = m.group(3).strip()
            return f"**{name}**: {val}" if val else f"**{name}**:"
        if key in ("type", "vartype"):
            name = m.group(3).strip()
            return f"*{name}* ({val})" if val else f"*{name}*"
        if key in ("returns", "return", "rtype"):
            label = "Returns" if key != "rtype" else "Return type"
            return f"**{label}:** {val}" if val else f"**{label}:**"
        return (f"**{key}:** {val}" if val else f"**{key}:**")

    text = re.sub(r"^\s*:(param|parameter|arg|argument|type|vartype)\s+([^:]+):\s*(.*)$",
                  lambda m: field_repl_name(m), text, flags=re.M)
    text = re.sub(r"^\s*:(returns|return|rtype):\s*(.*)$",
                  lambda m: field_repl(m), text, flags=re.M)

    # Remove directive options / labels and RST underlines.
    text = re.sub(r"^\s*:[a-zA-Z0-9_-]+:.*$", "", text, flags=re.M)
    text = re.sub(r"^\s*\.\.\s+.*$", "", text, flags=re.M)
    text = re.sub(r"^[=\-~^\"'`#*_+]{3,}\s*$", "", text, flags=re.M)
    return normalize(text)


def field_repl_name(m: re.Match) -> str:
    key = m.group(1).strip()
    name = m.group(2).strip()
    val = m.group(3).strip()
    if key in ("param", "parameter", "arg", "argument"):
        return f"**{name}**: {val}" if val else f"**{name}**:"
    return f"*{name}* ({val})" if val else f"*{name}*"

def normalize_code_tags(text: str) -> str:
    """IlyaGusev/ru_stackoverflow markdown uses [code]...[/code]; convert to fences."""
    def repl(m: re.Match) -> str:
        code = m.group(1).strip("\n")
        return "```\n" + code + "\n```"
    return RE_CODE_TAG.sub(repl, text)


def prepare_text(text: str, *, html: bool = False, markdown_clean: bool = True) -> str:
    if html:
        text = html_to_markdown(text)
    elif markdown_clean:
        text = clean_markdown(text)
    else:
        text = normalize(text)
    text = mask_pii(text)
    return text


def make_id(source: str) -> str:
    _seq[source] += 1
    return f"{source}:{_seq[source]}"


def dedup_sha(text: str) -> str | None:
    h = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
    if h in SEEN_SHA:
        return None
    SEEN_SHA.add(h)
    return h


def token_est(text: str) -> int:
    return max(1, int(len(text) / 3.6))


class Writer:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "w", encoding="utf-8", buffering=1024 * 1024)
        self.count = 0

    def write(self, obj: dict):
        self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self):
        self.f.close()


def base_record(source: str, lang: str, text: str, stage: str, sha: str, **extra) -> dict:
    s = SOURCES.get(source, {})
    rec = {
        "id": make_id(source),
        "source": source,
        "source_url": extra.pop("source_url", s.get("repo") or s.get("dataset") or s.get("url") or ""),
        "license": extra.pop("license", s.get("license", "")),
        "license_verified": bool(extra.pop("license_verified", s.get("license_verified", False))),
        "retrieved_at": RETRIEVED_AT,
        "stage": stage,
        "lang": lang,
        "text": text,
        "sha256": sha,
        "token_count": None,
        "token_est": token_est(text),
        "filter_flags": extra.pop("filter_flags", []),
    }
    rec.update(extra)
    return rec


# ----------------------------------------------------------------------------
# docs
# ----------------------------------------------------------------------------

DOC_CONFIG = {
    "docs-rust-book": ("src", {".md"}, "en"),
    "docs-cpython": ("Doc", {".rst", ".md"}, "en"),
    "docs-mdn-en": ("files", {".md"}, "en"),
    "docs-mdn-ru": ("files/ru", {".md"}, "ru"),
    "docs-kubernetes": ("content", {".md"}, "auto"),
    "docs-docker": ("content", {".md"}, "en"),
    "docs-tldr": ("pages", {".md"}, "en"),
}


def docs_lang(source: str, rel: str) -> str:
    if source == "docs-mdn-ru":
        return "ru"
    if source == "docs-kubernetes":
        parts = [x.lower() for x in Path(rel).parts]
        return "ru" if "ru" in parts else "en"
    return "en"


def process_docs(source: str, raw_dir: Path, writer: Writer):
    cfg = DOC_CONFIG.get(source)
    if not cfg:
        return
    sub, exts, _ = cfg
    base = raw_dir / source / sub
    if not base.is_dir():
        p(f"[docs] {source}: нет каталога {base}, пропуск")
        return
    t0 = time.time()
    for root, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "vendor", "dist", "build")]
        for fn in files:
            path = Path(root) / fn
            if path.suffix.lower() not in exts:
                continue
            try:
                rel = str(path.relative_to(raw_dir / source))
            except ValueError:
                rel = fn
            if source == "docs-kubernetes" and "/docs/" not in rel.replace("\\", "/"):
                stat(source, "drop_not_docs_path")
                continue
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                stat(source, "drop_unreadable")
                continue
            stat(source, "total_files")
            if raw.count("\ufffd") / max(1, len(raw)) > 0.01:
                stat(source, "drop_bad_encoding")
                continue
            lang = docs_lang(source, rel)
            text = strip_frontmatter(raw)
            if path.suffix.lower() == ".rst":
                text = clean_rst(text)
            else:
                text = clean_markdown(text, source=source, raw_path=path, raw_root=raw_dir, lang=lang)
            text = mask_pii(text)
            title = ""
            m = re.search(r"^#\s+(.+)$", text, re.M)
            if m:
                title = m.group(1).strip()
            else:
                title = path.stem.replace("-", " ").replace("_", " ")
            if too_short(text, 300, 10):
                stat(source, "drop_too_short")
                continue
            if license_only(text):
                stat(source, "drop_license_only")
                continue
            if has_secret(text):
                stat(source, "drop_secret")
                continue
            if is_minified(text) or is_base64_blob(text):
                stat(source, "drop_minified_or_base64")
                continue
            sha = dedup_sha(text)
            if sha is None:
                stat(source, "drop_duplicate")
                continue
            repo = SOURCES[source].get("repo", "").replace(".git", "")
            url = f"{repo}/blob/main/{rel.replace(os.sep, '/')}"
            writer.write(base_record(source, lang, text, "pretrain", sha, source_url=url, title=title,
                                     meta={"path": rel.replace(os.sep, "/")}))
            stat(source, "kept_pretrain")
    p(f"[docs] {source}: kept={STATS.get(source, {}).get('kept_pretrain', 0)} "
      f"in {time.time()-t0:.1f}s")


# ----------------------------------------------------------------------------
# OASST2
# ----------------------------------------------------------------------------

def _label(labels, name: str):
    if not labels:
        return None
    try:
        d = labels if isinstance(labels, dict) else ast.literal_eval(labels)
        names = d.get("name") or []
        vals = d.get("value") or []
        if name in names:
            return vals[names.index(name)]
    except Exception:
        return None
    return None


def process_oasst2(raw_dir: Path, writer: Writer):
    source = "qa-oasst2"
    files = sorted((raw_dir / source).glob("data/*.parquet"))
    if not files:
        p(f"[oasst2] нет parquet в {raw_dir/source}/data")
        return
    t0 = time.time()
    rows = []
    for f in files:
        rows.extend(pq.read_table(f).to_pylist())
    stat(source, "total_rows", len(rows))
    by_id = {r["message_id"]: r for r in rows}
    for r in rows:
        if r.get("role") != "assistant":
            continue
        stat(source, "assistant_rows")
        if r.get("lang") not in ("ru", "en"):
            stat(source, "drop_lang")
            continue
        if r.get("rank") not in (0, "0"):
            stat(source, "drop_not_best_rank")
            continue
        if str(r.get("deleted")) == "True" or str(r.get("review_result")) != "True":
            stat(source, "drop_deleted_or_unreviewed")
            continue
        if r.get("tree_state") != "ready_for_export":
            stat(source, "drop_tree_state")
            continue
        if str(r.get("synthetic")) == "True":
            stat(source, "drop_synthetic")
            continue
        spam = _label(r.get("labels", ""), "spam")
        quality = _label(r.get("labels", ""), "quality")
        pii = _label(r.get("labels", ""), "pii")
        if spam is not None and spam > 0.5:
            stat(source, "drop_spam")
            continue
        if pii is not None and pii > 0.5:
            stat(source, "drop_pii")
            continue
        if quality is not None and quality < 0.4:
            stat(source, "drop_low_quality")
            continue
        parent = by_id.get(r.get("parent_id"))
        if not parent or parent.get("role") != "prompter":
            stat(source, "drop_no_parent")
            continue
        user = normalize(parent.get("text") or "")
        assistant = normalize(r.get("text") or "")
        if len(user) < 20 or len(assistant) < 20:
            stat(source, "drop_too_short")
            continue
        if has_secret(user + "\n" + assistant):
            stat(source, "drop_secret")
            continue
        if len(user) + len(assistant) > 16000:  # >~4096 tokens
            stat(source, "drop_over_4096")
            continue
        full = user + "\n\n" + assistant
        sha = dedup_sha(full)
        if sha is None:
            stat(source, "drop_duplicate")
            continue
        rec = base_record(
            source, r["lang"], full, "sft", sha,
            messages=[{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
            source_url="https://huggingface.co/datasets/OpenAssistant/oasst2",
            meta={"message_tree_id": r.get("message_tree_id")},
        )
        writer.write(rec)
        stat(source, "kept_sft")
    p(f"[oasst2] rows={len(rows)} kept={STATS.get(source,{}).get('kept_sft',0)} in {time.time()-t0:.1f}s")


# ----------------------------------------------------------------------------
# ru_stackoverflow (IlyaGusev)
# ----------------------------------------------------------------------------

def process_ru_stackoverflow(raw_dir: Path, writer: Writer):
    source = "qa-ru-stackoverflow"
    path = raw_dir / source / "ru_stackoverflow.jsonl.zst"
    if not path.is_file():
        p(f"[ru_so] нет {path}")
        return
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for line in stream:
            try:
                obj = json.loads(line)
            except Exception:
                stat(source, "drop_bad_json")
                continue
            stat(source, "total_rows")
            try:
                qscore = int(obj.get("score") or 0)
            except Exception:
                qscore = 0
            if qscore < 5:
                stat(source, "drop_question_score_lt5")
                continue
            answers = obj.get("answers") or []
            accepted = [a for a in answers if a.get("is_accepted") in (1, True, "1")]
            if not accepted:
                stat(source, "drop_no_accepted_answer")
                continue
            acc = max(accepted, key=lambda a: int(a.get("score") or 0))
            q_md = obj.get("text_markdown") or ""
            a_md = acc.get("text_markdown") or ""
            if not q_md.strip():
                q_md = html_to_markdown(obj.get("text_html") or "")
            if not a_md.strip():
                a_md = html_to_markdown(acc.get("text_html") or "")
            title = normalize(obj.get("title") or "")
            q_md = normalize(normalize_code_tags(mask_pii(q_md)))
            a_md = normalize(normalize_code_tags(mask_pii(a_md)))
            user = (title + "\n\n" + q_md).strip() if title else q_md
            if len(user) < 30 or len(a_md) < 40:
                stat(source, "drop_too_short")
                continue
            if has_secret(user + "\n" + a_md):
                stat(source, "drop_secret")
                continue
            if len(user) + len(a_md) > 16000:
                stat(source, "drop_over_4096")
                continue
            full = user + "\n\n" + a_md
            sha = dedup_sha(full)
            if sha is None:
                stat(source, "drop_duplicate")
                continue
            rec = base_record(
                source, "ru", full, "sft", sha,
                messages=[{"role": "user", "content": user}, {"role": "assistant", "content": a_md}],
                source_url=obj.get("url") or "https://huggingface.co/datasets/IlyaGusev/ru_stackoverflow",
                meta={"question_id": obj.get("question_id"), "question_score": qscore,
                      "answer_score": int(acc.get("score") or 0), "tags": obj.get("tags") or []},
            )
            writer.write(rec)
            stat(source, "kept_sft")
    p(f"[ru_so] kept={STATS.get(source,{}).get('kept_sft',0)} in {time.time()-t0:.1f}s")


# ----------------------------------------------------------------------------
# StackExchange dumps (7z -> Posts.xml via py7zr)
# ----------------------------------------------------------------------------

def process_se(source: str, raw_dir: Path, writer: Writer, work_dir: Path):
    src_dir = raw_dir / source
    archives = sorted(src_dir.glob("*.7z")) if src_dir.is_dir() else []
    if not archives:
        p(f"[se] {source}: no .7z")
        return
    archive = archives[0]
    t0 = time.time()
    tmpdir = work_dir / f"_se_{source}"
    if tmpdir.exists():
        shutil.rmtree(tmpdir)
    tmpdir.mkdir(parents=True)
    try:
        with py7zr.SevenZipFile(archive) as z:
            names = z.getnames()
            if "Posts.xml" not in names:
                p(f"[se] {source}: Posts.xml не найден в {archive.name}")
                return
            z.extract(path=tmpdir, targets=["Posts.xml"])
        xml_path = tmpdir / "Posts.xml"
        p(f"[se] {source}: extracted Posts.xml {xml_path.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s")
        site = archive.stem
        lang = "ru" if site.startswith("ru.") else "en"
        questions: dict[str, dict] = {}
        answers: dict[str, list[dict]] = defaultdict(list)
        t1 = time.time()
        root = None
        nrows = 0
        for event, el in ET.iterparse(xml_path, events=("start", "end")):
            if event == "start":
                if root is None:
                    root = el
                continue
            if not el.tag.endswith("row"):
                continue
            a = el.attrib
            ptype = a.get("PostTypeId")
            if ptype == "1":
                stat(source, "total_questions")
                try:
                    score = int(a.get("Score") or 0)
                except Exception:
                    score = 0
                accepted = a.get("AcceptedAnswerId")
                if score >= 5 and accepted:
                    questions[a["Id"]] = {
                        "id": a["Id"], "score": score, "accepted": accepted,
                        "title": a.get("Title") or "", "body": a.get("Body") or "",
                        "license": a.get("ContentLicense") or "",
                        "tags": a.get("Tags") or "", "date": a.get("CreationDate") or "",
                    }
                else:
                    stat(source, "drop_question_low_or_no_accepted")
            elif ptype == "2":
                stat(source, "total_answers")
                parent = a.get("ParentId")
                if parent in questions:
                    try:
                        score = int(a.get("Score") or 0)
                    except Exception:
                        score = 0
                    if score >= 5 or a.get("Id") == questions[parent]["accepted"]:
                        answers[parent].append({
                            "id": a.get("Id"), "score": score,
                            "body": a.get("Body") or "",
                            "license": a.get("ContentLicense") or "",
                        })
            el.clear()
            nrows += 1
            if root is not None and nrows % 50000 == 0:
                root.clear()
        p(f"[se] {source}: parsed XML in {time.time()-t1:.1f}s: rows={nrows} questions(score>=5+accepted)={len(questions)}")
        t2 = time.time()
        for qid, q in questions.items():
            acc_id = q["accepted"]
            acc = None
            for ans in answers.get(qid, []):
                if ans["id"] == acc_id:
                    acc = ans
                    break
            if acc is None:
                stat(source, "drop_accepted_answer_missing")
                continue
            q_body = html_to_markdown(q["body"])
            a_body = html_to_markdown(acc["body"])
            title = normalize(q["title"])
            user = (title + "\n\n" + q_body).strip() if title else q_body
            user = mask_pii(user)
            a_body = mask_pii(a_body)
            if len(user) < 30 or len(a_body) < 60 or nonempty_lines(a_body) < 2:
                stat(source, "drop_too_short")
                continue
            if has_secret(user + "\n" + a_body):
                stat(source, "drop_secret")
                continue
            if len(user) + len(a_body) > 16000:
                stat(source, "drop_over_4096")
                continue
            full = user + "\n\n" + a_body
            sha = dedup_sha(full)
            if sha is None:
                stat(source, "drop_duplicate")
                continue
            lic = q["license"] or acc["license"]
            if lic:
                lic = lic.replace("CC BY-SA", "CC-BY-SA")
            else:
                lic = SOURCES[source]["license"]
            rec = base_record(
                source, lang, full, "sft", sha,
                messages=[{"role": "user", "content": user}, {"role": "assistant", "content": a_body}],
                source_url=f"https://{site}/questions/{qid}",
                license=lic, license_verified=True,
                meta={"question_id": qid, "question_score": q["score"],
                      "answer_score": acc["score"], "tags": q["tags"].strip("|").split("|") if q["tags"] else [],
                      "created": q["date"]},
            )
            writer.write(rec)
            stat(source, "kept_sft")
        p(f"[se] {source}: kept={STATS.get(source,{}).get('kept_sft',0)} in {time.time()-t2:.1f}s")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ----------------------------------------------------------------------------
# Habr -> quarantine (content rights unverified)
# ----------------------------------------------------------------------------

def quarantine_record(source: str, lang: str, text: str, sha: str, intended_stage: str,
                      **extra) -> dict:
    extra["license_verified"] = False
    rec = base_record(source, lang, text, "quarantine", sha,
                      quarantine_reason="Habr content rights unverified (FILTER_RULES.md §1)",
                      intended_stage=intended_stage, filter_flags=["quarantine:habr_rights_unverified"],
                      **extra)
    return rec


def process_habr_vikhrmodels(raw_dir: Path, qwriter: Writer):
    source = "qa-habr-vikhrmodels"
    files = sorted((raw_dir / source).glob("data/*.parquet"))
    if not files:
        return
    t0 = time.time()
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=4096):
            d = batch.to_pydict()
            for q, best in zip(d.get("question") or [], d.get("best") or []):
                stat(source, "total_rows")
                user = normalize(mask_pii(q or ""))
                asst = normalize(best or "")
                if len(user) < 10 or len(asst) < 50:
                    stat(source, "drop_too_short")
                    continue
                if has_secret(user + "\n" + asst):
                    stat(source, "drop_secret")
                    continue
                if len(user) + len(asst) > 16000:
                    stat(source, "drop_over_4096")
                    continue
                full = user + "\n\n" + asst
                sha = dedup_sha(full)
                if sha is None:
                    stat(source, "drop_duplicate")
                    continue
                rec = quarantine_record(
                    source, "ru", full, sha, "sft",
                    messages=[{"role": "user", "content": user}, {"role": "assistant", "content": asst}],
                    source_url="https://huggingface.co/datasets/Vikhrmodels/habr_qa_sbs",
                )
                qwriter.write(rec)
                stat(source, "kept_quarantine")
    p(f"[habr-vikhrmodels] kept_quarantine={STATS.get(source,{}).get('kept_quarantine',0)} in {time.time()-t0:.1f}s")


def process_habr_its5q(raw_dir: Path, qwriter: Writer):
    source = "qa-habr-its5q"
    path = raw_dir / source / "questions.jsonl.zst"
    if not path.is_file():
        return
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for line in stream:
            try:
                obj = json.loads(line)
            except Exception:
                stat(source, "drop_bad_json")
                continue
            stat(source, "total_rows")
            answers = obj.get("answers") or []
            if not answers:
                stat(source, "drop_no_answers")
                continue
            accepted = [a for a in answers if a.get("accepted")]
            pool = accepted if accepted else answers
            ans = max(pool, key=lambda a: int(a.get("upvote_count") or 0))
            q_html = obj.get("description") or ""
            a_html = ans.get("body") or ""
            q_md = html_to_markdown(q_html)
            a_md = html_to_markdown(a_html)
            title = normalize(obj.get("title") or "")
            user = (title + "\n\n" + q_md).strip() if title else q_md
            user = mask_pii(user)
            a_md = mask_pii(a_md)
            if len(user) < 20 or len(a_md) < 40:
                stat(source, "drop_too_short")
                continue
            if has_secret(user + "\n" + a_md):
                stat(source, "drop_secret")
                continue
            if len(user) + len(a_md) > 16000:
                stat(source, "drop_over_4096")
                continue
            full = user + "\n\n" + a_md
            sha = dedup_sha(full)
            if sha is None:
                stat(source, "drop_duplicate")
                continue
            rec = quarantine_record(
                source, "ru", full, sha, "sft",
                messages=[{"role": "user", "content": user}, {"role": "assistant", "content": a_md}],
                source_url="https://huggingface.co/datasets/its5Q/habr_qna",
                meta={"question_id": obj.get("id"), "accepted": bool(ans.get("accepted")),
                      "upvotes": int(ans.get("upvote_count") or 0)},
            )
            qwriter.write(rec)
            stat(source, "kept_quarantine")
    p(f"[habr-its5q] kept_quarantine={STATS.get(source,{}).get('kept_quarantine',0)} in {time.time()-t0:.1f}s")


def process_habr_articles(raw_dir: Path, qwriter: Writer, max_records: int = 0):
    source = "qa-habr-georgiyozhegov"
    zp = raw_dir / source / "habr.zip"
    if not zp.is_file():
        return
    t0 = time.time()
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.endswith(".jsonl")]
        if not names:
            p("[habr-articles] в zip нет jsonl")
            return
        with z.open(names[0]) as rawf:
            stream = io.TextIOWrapper(rawf, encoding="utf-8", errors="replace")
            for line in stream:
                if max_records and STATS.get(source, Counter())["kept_quarantine"] >= max_records:
                    break
                stat(source, "total_rows")
                try:
                    obj = json.loads(line)
                except Exception:
                    stat(source, "drop_bad_json")
                    continue
                text = normalize(obj.get("text") or "")
                if too_short(text, 300, 10):
                    stat(source, "drop_too_short")
                    continue
                if license_only(text):
                    stat(source, "drop_license_only")
                    continue
                if has_secret(text):
                    stat(source, "drop_secret")
                    continue
                if is_minified(text) or is_base64_blob(text):
                    stat(source, "drop_minified_or_base64")
                    continue
                text = mask_pii(text)
                title = normalize(obj.get("title") or "")
                full = (title + "\n\n" + text).strip() if title else text
                sha = dedup_sha(full)
                if sha is None:
                    stat(source, "drop_duplicate")
                    continue
                rec = quarantine_record(
                    source, "ru", full, sha, "pretrain",
                    source_url=f"https://huggingface.co/datasets/georgiyozhegov/habr#id={obj.get('id')}",
                    title=title,
                    meta={"habr_id": obj.get("id"), "date": obj.get("date"), "score": obj.get("score")},
                )
                qwriter.write(rec)
                stat(source, "kept_quarantine")
    p(f"[habr-articles] kept_quarantine={STATS.get(source,{}).get('kept_quarantine',0)} in {time.time()-t0:.1f}s")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(HERE / "raw_data"))
    ap.add_argument("--out-dir", default=str(HERE / "processed"))
    ap.add_argument("--skip-habr-articles", action="store_true")
    ap.add_argument("--habr-articles-limit", type=int, default=0, help="0 = все статьи")
    ap.add_argument("--only", action="append", default=[], help="ограничить источники (docs, oasst2, ru_so, se, habr)")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_tmp"
    work_dir.mkdir(exist_ok=True)
    only = set(args.only) if args.only else {"docs", "oasst2", "ru_so", "se", "habr"}

    pw = Writer(out_dir / "pretrain.jsonl")
    sw = Writer(out_dir / "sft_raw.jsonl")
    qw = Writer(out_dir / "quarantine.jsonl")
    t0 = time.time()
    try:
        if "docs" in only:
            for src in DOC_CONFIG:
                process_docs(src, raw_dir, pw)
        if "oasst2" in only:
            process_oasst2(raw_dir, sw)
        if "ru_so" in only:
            process_ru_stackoverflow(raw_dir, sw)
        if "se" in only:
            for src in ("se-softwareengineering", "se-unix", "se-ru-stackoverflow",
                        "se-superuser", "se-askubuntu", "se-serverfault",
                        "se-stackoverflow-posts"):
                if (raw_dir / src).is_dir():
                    process_se(src, raw_dir, sw, work_dir)
        if "habr" in only:
            process_habr_vikhrmodels(raw_dir, qw)
            process_habr_its5q(raw_dir, qw)
            if not args.skip_habr_articles:
                process_habr_articles(raw_dir, qw, max_records=args.habr_articles_limit)
    finally:
        pw.close()
        sw.close()
        qw.close()
        shutil.rmtree(work_dir, ignore_errors=True)

    stats_out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "dedup_unique_sha256": len(SEEN_SHA),
        "outputs": {
            "pretrain.jsonl": {"records": pw.count, "bytes": (out_dir / "pretrain.jsonl").stat().st_size},
            "sft_raw.jsonl": {"records": sw.count, "bytes": (out_dir / "sft_raw.jsonl").stat().st_size},
            "quarantine.jsonl": {"records": qw.count, "bytes": (out_dir / "quarantine.jsonl").stat().st_size},
        },
        "sources": {k: dict(v) for k, v in sorted(STATS.items())},
        "notes": [
            "token_count is null: exact tokenizer is not available in raw_data; token_est = len(text)/3.6 is a heuristic.",
            "Habr datasets are written to quarantine.jsonl per FILTER_RULES.md §1 (content rights unverified).",
            "The Stack/StarCoder are not present (gated, HF_TOKEN absent); no code source was processed.",
        ],
    }
    (out_dir / "prep_stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2), encoding="utf-8")
    p("\n=== PREP SUMMARY ===")
    p(json.dumps({"elapsed_sec": stats_out["elapsed_sec"], "outputs": stats_out["outputs"],
                  "dedup_unique": len(SEEN_SHA)}, ensure_ascii=False, indent=2))
    p("stats:", out_dir / "prep_stats.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
