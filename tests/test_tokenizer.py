"""Tests for HybridTokenizer across Chinese, stopwords, AND queries, trigram splitting, and hot reload."""

from __future__ import annotations

import os
from pathlib import Path

from opencode_kb.tokenizer import HybridTokenizer


def test_tokenizer_cjk_and_custom_dict_hot_reload(tmp_path: Path) -> None:
    dict_path = tmp_path / "custom_dict.txt"
    dict_path.write_text("# comment\n热解耦结构\n微通道\n", encoding="utf-8")

    tok = HybridTokenizer(custom_dict_path=dict_path)
    tokens = tok.tokenize("基于微通道与热解耦结构的容器内存溢出排查")

    assert "微通道" in tokens
    assert "热解耦结构" in tokens
    assert "内存" in tokens
    assert "溢出" in tokens

    # Append a new term via add_terms and verify hot reload works
    added = tok.add_terms(["热解耦结构", "热波导"])
    assert added == ["热波导"]
    assert "热波导" in tok.tokenize("面内热波导设计")

    # Simulate external disk edit with bumped mtime
    dict_path.write_text("热解耦结构\n微通道\n热波导\n微隔热岛\n", encoding="utf-8")
    stat = dict_path.stat()
    os.utime(dict_path, (stat.st_atime + 2, stat.st_mtime + 2))
    assert tok.reload_if_changed() is True
    assert "微隔热岛" in tok.tokenize("局部微隔热岛")


def test_tokenizer_splits_camelcase_and_delimiters() -> None:
    tok = HybridTokenizer()
    tokens = tok.tokenize("DeepSeek-V4.1-Flash-1017 vm.max_map_count maxMapCount ERR_NET_9042")

    assert "deepseek-v4.1-flash-1017" in tokens
    assert "deepseek" in tokens
    assert "vm.max_map_count" in tokens
    assert "max" in tokens
    assert "map" in tokens
    assert "count" in tokens
    assert "err_net_9042" in tokens
    assert "9042" in tokens


def test_stopword_filtering_and_and_query_and_trigram_boundaries() -> None:
    tok = HybridTokenizer()

    # Filler words stripped when meaningful words exist
    fts_or = tok.build_fts5_match_query("请问容器内存溢出怎么办", extra_terms=["OOM"])
    assert '"怎么"' not in fts_or
    assert '"请问"' not in fts_or
    assert '"内存"' in fts_or
    assert '"oom"' in fts_or

    # AND query requires multiple core concepts
    fts_and = tok.build_fts5_and_query("K8s Pod 内存溢出 怎么办")
    assert " AND " in fts_and
    assert '"k8s"' in fts_and
    assert '"pod"' in fts_and
    assert '"内存"' in fts_and
    assert '"溢出"' in fts_and

    # Single-concept query should NOT emit an AND query
    assert tok.build_fts5_and_query("内存") == ""

    # Mixed CJK + ASCII trigram splits boundaries cleanly
    tri_mixed = tok.build_trigram_query("K8s内存溢出怎么办")
    assert '"K8s"' in tri_mixed
    assert '"内存溢出"' in tri_mixed

    # Special FTS5 characters escaped safely
    fts_esc = tok.build_fts5_match_query('DeepSeek-V4.1: "OOM" OR NOT (foo)')
    assert '""' not in fts_esc
    assert " OR " in fts_esc


def test_tokenizer_cpp_csharp_dotnet_and_zero_bleed_cjk_query() -> None:
    tok = HybridTokenizer()
    tokens = tok.tokenize("精通 C++、C# 与 .NET 服务端性能调优")
    assert "c++" in tokens
    assert "c#" in tokens
    assert ".net" in tokens
    assert "net" in tokens

    and_q = tok.build_fts5_and_query("C++ .NET 内存")
    assert '"c++"' in and_q
    assert '".net"' in and_q

    # Verify CJK query filler stripping avoids stopword-boundary bigrams even without jieba
    tok._jieba = None
    fts_or = tok.build_fts5_match_query("请问容器内存溢出怎么办")
    assert '"问容"' not in fts_or
    assert '"出怎"' not in fts_or
    assert '"么办"' not in fts_or
    assert '"内存"' in fts_or
    assert '"溢出"' in fts_or


def test_fullwidth_ascii_and_chinese_punctuation_normalization() -> None:
    tok = HybridTokenizer()
    tokens = tok.tokenize("“Ｋ８ｓ”与【ＥＲＲ＿９０４２】‘Ｔｉｍｅｏｕｔ’、ＡＢＣ《文档》")

    assert "k8s" in tokens
    assert "err_9042" in tokens
    assert "err" in tokens
    assert "9042" in tokens
    assert "timeout" in tokens
    assert "abc" in tokens

    fts_or = tok.build_fts5_match_query("Ｋ８ｓ内存溢出")
    assert '"k8s"' in fts_or

    fts_and = tok.build_fts5_and_query("Ｋ８ｓ　ＥＲＲ＿９０４２")
    assert '"k8s"' in fts_and
    assert '"err_9042"' in fts_and

    tri = tok.build_trigram_query("Ｋ８ｓ“内存溢出”")
    assert '"K8s"' in tri
    assert '"内存溢出"' in tri
