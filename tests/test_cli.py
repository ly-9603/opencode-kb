"""Tests for the opencode-kb CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opencode_kb import __version__
from opencode_kb.cli import main


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out.strip()
    assert out == f"opencode-kb {__version__}"


def test_cli_lifecycle_and_gb18030_note_file(tmp_path: Path, capsys) -> None:
    kb_root = tmp_path / "cli-kb"
    kb_args = ["--kb-root", str(kb_root)]

    assert main(["init", *kb_args]) == 0
    init_data = json.loads(capsys.readouterr().out)
    assert Path(init_data["wiki_index"]).is_file()

    # Ingest a raw markdown file offline (--no-llm)
    raw_doc = Path(init_data["raw_dir"]) / "guide.md"
    raw_doc.write_text("# CLI 运维手册\n\n## 检查步骤\n执行健康检查。", encoding="utf-8")
    assert main(["ingest", *kb_args, "--no-llm"]) == 0
    ingest_data = json.loads(capsys.readouterr().out)
    assert ingest_data["ingested"] == 1
    doc_id = ingest_data["ingested_doc_ids"][0]

    # save-note from GB18030 encoded --file with explicit topic, then --append without --topic
    note_file = tmp_path / "gb_note.txt"
    note_file.write_bytes("中文内网 GB18030 编码排障记录。".encode("gb18030"))
    assert (
        main(
            [
                "save-note",
                *kb_args,
                "--title",
                "编码排障笔记",
                "--topic",
                "数据库运维",
                "--tags",
                "gbk,cli",
                "--file",
                str(note_file),
                "--no-llm",
            ]
        )
        == 0
    )
    note_data = json.loads(capsys.readouterr().out)
    assert note_data["topic"] == "数据库运维"

    assert (
        main(
            [
                "save-note",
                *kb_args,
                "--title",
                "编码排障笔记",
                "--content",
                "追加的第二条排查结论。",
                "--append",
                "--no-llm",
            ]
        )
        == 0
    )
    appended_data = json.loads(capsys.readouterr().out)
    assert appended_data["topic"] == "数据库运维"
    assert appended_data["mode"] == "append"

    # search / read / list / tags / wiki / status
    assert main(["search", *kb_args, "GB18030", "--no-rerank"]) == 0
    search_data = json.loads(capsys.readouterr().out)
    assert search_data["total_hits"] >= 1

    assert main(["read", *kb_args, note_data["doc_id"]]) == 0
    read_data = json.loads(capsys.readouterr().out)
    assert "GB18030" in read_data["content"]
    assert "追加的第二条排查结论" in read_data["content"]

    assert main(["list", *kb_args, "--notes-only"]) == 0
    list_data = json.loads(capsys.readouterr().out)
    assert list_data["total"] == 1

    assert main(["tags", *kb_args]) == 0
    tags_data = json.loads(capsys.readouterr().out)
    assert tags_data["total"] >= 2

    assert main(["wiki", *kb_args]) == 0
    wiki_out = capsys.readouterr().out
    assert "个人知识库总览" in wiki_out

    assert main(["add-term", *kb_args, "OpenCodeCLI"]) == 0
    term_data = json.loads(capsys.readouterr().out)
    assert term_data["added_count"] == 1

    assert main(["status", *kb_args]) == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["total_entries"] == 2

    assert main(["doctor", *kb_args]) == 0
    doc_diag = json.loads(capsys.readouterr().out)
    assert doc_diag["db_integrity_ok"] is True

    assert main(["delete", *kb_args, doc_id, "--delete-files"]) == 0
    del_data = json.loads(capsys.readouterr().out)
    assert del_data["deleted"] is True

    assert main(["rebuild", *kb_args]) == 0
    rebuild_data = json.loads(capsys.readouterr().out)
    assert rebuild_data["rebuilt_entries"] == 1


def test_cli_v22_workflow_commands(tmp_path: Path, capsys) -> None:
    kb_root = tmp_path / "cli-v22-kb"
    project_dir = tmp_path / "sample-proj"
    kb_args = ["--kb-root", str(kb_root)]

    assert main(["init", *kb_args]) == 0
    capsys.readouterr()

    raw_file = kb_root / "raw" / "runbook.txt"
    raw_file.write_text("排查 ErrNet502 网关重置步骤。", encoding="utf-8")

    # watch --once ingests raw/ automatically
    assert main(["watch", *kb_args, "--no-llm", "--once"]) == 0
    watch_data = json.loads(capsys.readouterr().out)
    assert watch_data["cycles"] == 1
    assert watch_data["ingested"] == 1

    # update-doc updates topic and tags
    assert main(["list", *kb_args]) == 0
    doc_id = json.loads(capsys.readouterr().out)["items"][0]["doc_id"]
    assert (
        main(
            [
                "update-doc",
                *kb_args,
                doc_id,
                "--topic",
                "网络排障",
                "--tags",
                "gateway,502",
                "--summary",
                "人工精炼摘要",
            ]
        )
        == 0
    )
    upd = json.loads(capsys.readouterr().out)
    assert upd["updated"] is True
    assert upd["topic"] == "网络排障"
    assert upd["tags"] == ["gateway", "502"]

    # lint reports missing semantic enrichment cleanly as info (ok=True)
    assert main(["lint", *kb_args]) == 0
    lint_data = json.loads(capsys.readouterr().out)
    assert lint_data["ok"] is True
    assert lint_data["summary"]["fallback_entries"] == 1

    # enrich without configured LLM returns structured status without failing
    assert main(["enrich", *kb_args]) == 0
    enrich_data = json.loads(capsys.readouterr().out)
    assert enrich_data["llm_available"] is False
    assert enrich_data["enriched"] == 0

    # init-opencode generates ready opencode.json and AGENTS.md
    assert main(["init-opencode", *kb_args, "--project-dir", str(project_dir)]) == 0
    oc_res = json.loads(capsys.readouterr().out)
    oc_cfg = json.loads(Path(oc_res["opencode_json"]).read_text(encoding="utf-8"))
    assert "opencode-kb" in oc_cfg["mcp"]
    assert Path(oc_res["agents_md"]).read_text(encoding="utf-8").count("kb_read_asset") >= 1
