from campus_ai_algorithm.campus_qa.env_loader import load_local_env


def test_env_loader_reads_file_without_overriding_shell(monkeypatch, tmp_path):
    path = tmp_path / ".env"
    path.write_text("FIRST=value\nSECOND=from-file\n", encoding="utf-8")
    monkeypatch.delenv("FIRST", raising=False)
    monkeypatch.setenv("SECOND", "from-shell")
    load_local_env(path)
    assert __import__("os").environ["FIRST"] == "value"
    assert __import__("os").environ["SECOND"] == "from-shell"
