import hashlib
import sqlite3
import sys
from types import SimpleNamespace

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import check_test_leakage as scanner
from scripts import pretokenize
from nanollm.leakage_index import file_identity, load_index
from tasks.pretrain import core


BENCHMARK = {"task": [{"query": "Which of these choices is the only even number?",
                       "choices": ["2", "3"], "gold": 0}]}


def write_input(path, *texts):
    path.write_bytes(b"".join(orjson.dumps({"text": text}) + b"\n" for text in texts))
    return str(path)


def fail_if_loaded():
    pytest.fail("An incremental run with no new inputs loaded the benchmark")


def test_scanner_reuses_entries_and_prunes_removed_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "load_core_data", lambda: BENCHMARK)
    monkeypatch.setattr(scanner, "RANGE_BYTES", 32)
    unchanged = write_input(tmp_path / "unchanged.jsonl", BENCHMARK["task"][0]["query"])
    edited = write_input(tmp_path / "edited.jsonl", "original")
    removed = write_input(tmp_path / "removed.jsonl", "removed")
    output = tmp_path / "index.json"
    opts = {"dataset": "test/core", "revision": "test"}
    cached = scanner.refresh_index(output, "pretrain", [unchanged, edited, removed], 2,
                                   cached=None, **opts)
    assert [hit["offset"] for hit in cached["files"][unchanged]["matches"]] == [0]

    (tmp_path / "removed.jsonl").unlink()
    write_input(tmp_path / "edited.jsonl", "edited to have a different size")
    added = write_input(tmp_path / "added.jsonl", "added")
    real_scan = scanner.scan_files

    def scan_only_updates(entries, *args):
        assert set(entries) == {edited, added}
        return real_scan(entries, *args)

    monkeypatch.setattr(scanner, "scan_files", scan_only_updates)
    updated = scanner.refresh_index(output, "pretrain", [unchanged, edited, added], 2,
                                    cached=cached, **opts)
    assert updated["files"][unchanged] == cached["files"][unchanged]
    assert set(updated["files"]) == {unchanged, edited, added}
    assert load_index(output)[0] == updated

    monkeypatch.setattr(core, "load_core_data", fail_if_loaded)
    pruned = scanner.refresh_index(output, "pretrain", [unchanged], 2, cached=updated, **opts)
    assert pruned["files"] == {unchanged: updated["files"][unchanged]}
    before = output.stat().st_mtime_ns
    scanner.refresh_index(output, "pretrain", [unchanged], 2, cached=pruned, **opts)
    assert output.stat().st_mtime_ns == before


def test_pretokenize_migrates_original_index_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "load_core_data", lambda: BENCHMARK)
    kept = write_input(tmp_path / "kept.jsonl", "kept")
    removed = write_input(tmp_path / "removed.jsonl", "removed")
    index_path = tmp_path / "index.json"
    original = scanner.refresh_index(index_path, "pretrain", [kept, removed], 1,
                                     cached=None, dataset="test/core", revision="test")
    old_digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    out = tmp_path / "parquet"
    out.mkdir()
    db = out / "chunk_state.db"
    pretokenize.init_db(db)
    for filename in (kept, removed):
        pretokenize.register_chunks(db, filename, file_identity(filename)["size"], 1, indexed=True)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE leakage_config (digest TEXT NOT NULL)")
        conn.execute("INSERT INTO leakage_config VALUES (?)", (old_digest,))
        conn.execute("UPDATE chunks SET status = 'DONE'")

    old_leftovers = out / "aggregated_master_leftovers.parquet"
    pq.write_table(pa.table({"input_ids": [[91, 92, 93, 94]]}), old_leftovers)
    (tmp_path / "removed.jsonl").unlink()
    first = write_input(tmp_path / "first.jsonl", "first", BENCHMARK["task"][0]["query"])
    second = write_input(tmp_path / "second.jsonl", "second")

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            token = {"first": 1, "second": 2, BENCHMARK["task"][0]["query"]: 9}[text]
            return SimpleNamespace(input_ids=[token, token])

    monkeypatch.setattr(pretokenize.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    real_scan = scanner.scan_files

    def scan_only_new(entries, *args):
        assert set(entries) == {first, second}
        return real_scan(entries, *args)

    monkeypatch.setattr(scanner, "scan_files", scan_only_new)
    monkeypatch.setattr(sys, "argv", [
        "pretokenize", "--input-dir", str(tmp_path / "*.jsonl"), "--output-dir", str(out),
        "--leakage-index", str(index_path), "--tokenizer", "test", "--chunk-size", "4",
        "--cpu-count", "1",
    ])
    pretokenize.main()

    updated, _ = load_index(index_path)
    assert set(updated["files"]) == {kept, first, second}
    assert updated["files"][kept] == original["files"][kept]
    assert len(updated["files"][first]["matches"]) == 1
    with sqlite3.connect(db) as conn:
        assert dict(conn.execute("SELECT filename, status FROM chunks")) == {
            filename: "DONE" for filename in (kept, removed, first, second)
        }
    assert pq.read_table(old_leftovers)["input_ids"].to_pylist() == [[91, 92, 93, 94]]
    new_tokens = pq.read_table(out / "aggregated_master_leftovers_1.parquet")["input_ids"]
    assert new_tokens.to_pylist() == [[1, 1, 0, 2]]

    monkeypatch.setattr(core, "load_core_data", fail_if_loaded)
    pretokenize.main()
    assert len(list(out.glob("*.parquet"))) == 2
    for path in tmp_path.glob("*.jsonl"):
        path.unlink()
    pretokenize.main()
    assert load_index(index_path)[0]["files"] == {}
    assert len(list(out.glob("*.parquet"))) == 2

    # Pruning the leakage cache must not clear the output's binding for a deleted file.
    write_input(tmp_path / "removed.jsonl", "replacement with different content")
    monkeypatch.setattr(core, "load_core_data", lambda: BENCHMARK)
    monkeypatch.setattr(scanner, "scan_files", real_scan)
    with pytest.raises(ValueError, match="Indexed input changed after registration"):
        pretokenize.main()
    assert len(list(out.glob("*.parquet"))) == 2


def test_same_named_files_and_failed_chunk_retry(tmp_path):
    db = tmp_path / "chunks.db"
    pretokenize.init_db(db)
    first, second = ("train/data.jsonl", "extra/data.jsonl")
    for name in (first, second):
        pretokenize.register_chunks(db, name, 100, 1)
    chunk = pretokenize.get_pending_chunks(db, first)[0][0]
    other = pretokenize.get_pending_chunks(db, second)[0][0]
    assert chunk != other
    pretokenize.update_chunk_status(db, chunk, "DONE")
    pretokenize.update_chunk_status(db, other, "ERROR")
    assert pretokenize.get_pending_chunks(db, first) == []
    assert pretokenize.get_pending_chunks(db, second) == [(other, 0, 100)]
