"""中文分词：ASCII/标识符整段保留，中文段交给 jieba。

为什么不是纯 jieba：jieba 会把 ERR_5003 切成 ERR / _ / 5003，错误码精确召回会失效。

索引侧用 cut_for_search（额外吐出子词，如 连接池 → 连接/连接池），查询侧同样处理；
FTS 查询用 OR 连接各 token，靠 bm25 排序 + RRF 融合控精度。
"""
import re

import jieba

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\-]+")
_HAS_WORD_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")
_STOPWORDS = {
    "的", "了", "是", "在", "和", "为", "与", "及", "也", "就", "都", "而",
    "之", "中", "对", "从", "到", "把", "被", "让", "给", "吗", "呢", "吧",
    "啊", "这", "那", "有", "会", "要", "用", "上", "下",
}


def segment(text: str, *, search_mode: bool = True) -> list[str]:
    """把文本切成 FTS 用的 token 列表（去标点/停用词）。"""
    cut = jieba.cut_for_search if search_mode else jieba.cut
    tokens: list[str] = []
    pos = 0
    for m in _TOKEN_RE.finditer(text):
        tokens.extend(w for w in cut(text[pos : m.start()]) if w.strip())
        tokens.append(m.group(0))
        pos = m.end()
    tokens.extend(w for w in cut(text[pos:]) if w.strip())

    out: list[str] = []
    for t in tokens:
        t = t.strip()
        if not t or not _HAS_WORD_RE.search(t) or t in _STOPWORDS:
            continue
        out.append(t)
    return out


def seg_text(text: str) -> str:
    """返回以空格分隔的分词结果，写进 FTS5 列。"""
    return " ".join(segment(text))


def fts_query(text: str) -> str:
    """把用户查询转成 FTS5 MATCH 表达式（各 token OR，bm25 负责排序）。"""
    toks = [t.replace('"', '""') for t in segment(text)]
    return " OR ".join(f'"{t}"' for t in toks) if toks else '""'
