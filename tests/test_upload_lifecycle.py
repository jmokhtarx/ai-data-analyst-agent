import tempfile
from pathlib import Path

import pytest

from backend import agent, session
from tools import dataset_loader
from tools.dataset_loader import DatasetLoadError, load_dataset_with_quality


@pytest.fixture
def isolated_upload_config(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("DATASET_MAX_UPLOAD_MB", "1")
    return 1024 * 1024


@pytest.fixture
def tracked_temp_directories(tmp_path, monkeypatch):
    real_temporary_directory = tempfile.TemporaryDirectory
    created = []

    def temporary_directory(*args, **kwargs):
        kwargs["dir"] = tmp_path
        directory = real_temporary_directory(*args, **kwargs)
        created.append(directory)
        return directory

    monkeypatch.setattr(agent.tempfile, "TemporaryDirectory", temporary_directory)
    return created


def _valid_csv_bytes():
    return b"Amount,Label\n10,alpha\n20,beta\n"


def _assert_directories_removed(directories):
    assert directories
    assert all(not Path(directory.name).exists() for directory in directories)


def test_default_limit_is_sensible_and_configurable(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DATASET_MAX_UPLOAD_MB", raising=False)
    assert dataset_loader.max_dataset_upload_size_bytes() == 200 * 1024 * 1024

    monkeypatch.setenv("DATASET_MAX_UPLOAD_MB", "37")
    assert dataset_loader.max_dataset_upload_size_bytes() == 37 * 1024 * 1024


def test_project_dotenv_config_loads_without_overriding_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("DATASET_MAX_UPLOAD_MB=3\n", encoding="utf-8")
    monkeypatch.setattr(dataset_loader, "ENV_FILE", env_file)
    monkeypatch.delenv("DATASET_MAX_UPLOAD_MB", raising=False)

    assert dataset_loader.max_dataset_upload_size_bytes() == 3 * 1024 * 1024
    monkeypatch.setenv("DATASET_MAX_UPLOAD_MB", "4")
    assert dataset_loader.max_dataset_upload_size_bytes() == 4 * 1024 * 1024


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_invalid_upload_limit_has_structured_error(tmp_path, monkeypatch, value):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("DATASET_MAX_UPLOAD_MB", value)

    with pytest.raises(DatasetLoadError) as caught:
        dataset_loader.max_dataset_upload_size_bytes()

    assert caught.value.code == "invalid_upload_limit"
    assert "DATASET_MAX_UPLOAD_MB" in str(caught.value)


def test_files_below_and_exactly_at_limit_are_accepted(tmp_path, monkeypatch, isolated_upload_config):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    below = tmp_path / "below.csv"
    below.write_bytes(_valid_csv_bytes())
    assert len(below.read_bytes()) < isolated_upload_config
    assert load_dataset_with_quality(below).data["Amount"].sum() == 30

    exact = tmp_path / "exact.csv"
    header = b"Value\n"
    row_length = (isolated_upload_config - len(header) - 10) // 10
    rows = [(b"x" * row_length) + b"\n" for _ in range(10)]
    exact.write_bytes(header + b"".join(rows))
    assert exact.stat().st_size == isolated_upload_config
    assert load_dataset_with_quality(exact).quality.valid_data_rows == 10


def test_oversized_file_is_rejected_before_csv_parsing(tmp_path, monkeypatch, isolated_upload_config):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    path = tmp_path / "oversized.csv"
    path.write_bytes(b"malformed" * (isolated_upload_config // 4))

    with pytest.raises(DatasetLoadError) as caught:
        load_dataset_with_quality(path)

    assert caught.value.code == "upload_too_large"
    assert "upload a smaller file" in str(caught.value)
    assert path.exists()  # The loader never deletes a caller-owned source file.


def test_backend_checks_actual_bytes_before_allocating_temp_storage(
    tmp_path, monkeypatch, isolated_upload_config
):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")

    def unexpected_temp_creation(*args, **kwargs):
        pytest.fail("Oversized bytes must be rejected before temporary storage is created")

    monkeypatch.setattr(agent.tempfile, "TemporaryDirectory", unexpected_temp_creation)
    with pytest.raises(DatasetLoadError) as caught:
        agent.load_dataset_into_chat(session.new_chat(), "too-large.csv", b"x" * (isolated_upload_config + 1))

    assert caught.value.code == "upload_too_large"


def test_cleanup_after_validation_failure_inside_loader(
    tmp_path, monkeypatch, tracked_temp_directories
):
    monkeypatch.setattr(agent, "validate_dataset_upload_size", lambda *args: None)

    def reject_loader_file(*args):
        raise DatasetLoadError("Too large", code="upload_too_large")

    monkeypatch.setattr(dataset_loader, "validate_dataset_upload_size", reject_loader_file)
    with pytest.raises(DatasetLoadError) as caught:
        agent.load_dataset_into_chat(session.new_chat(), "sales.csv", _valid_csv_bytes())

    assert caught.value.code == "upload_too_large"
    _assert_directories_removed(tracked_temp_directories)


def test_temporary_storage_creation_failure_is_classified(monkeypatch):
    def fail_creation(*args, **kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(agent.tempfile, "TemporaryDirectory", fail_creation)
    with pytest.raises(DatasetLoadError) as caught:
        agent.load_dataset_into_chat(session.new_chat(), "sales.csv", _valid_csv_bytes())

    assert caught.value.code == "temporary_file_create_failed"


def test_cleanup_after_success_preserves_source_and_canonical_frames(
    tmp_path, monkeypatch, tracked_temp_directories
):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    chat = session.new_chat()
    agent.load_dataset_into_chat(chat, "sales.csv", _valid_csv_bytes())

    _assert_directories_removed(tracked_temp_directories)
    assert chat["df"]["Amount"].tolist() == [10, 20]
    assert chat["source_df"].shape == chat["df"].shape
    assert chat["quality"].valid_data_rows == 2


@pytest.mark.parametrize(
    ("file_name", "content", "code"),
    [
        ("malformed.csv", b"A,B\n1,2,3\n", "malformed_file"),
        ("unreadable.xlsx", b"not a workbook", "malformed_file"),
        ("unsupported.txt", b"some content", "unsupported_format"),
    ],
)
def test_cleanup_after_loader_failures(tmp_path, monkeypatch, tracked_temp_directories,
                                       file_name, content, code):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")

    with pytest.raises(DatasetLoadError) as caught:
        agent.load_dataset_into_chat(session.new_chat(), file_name, content)

    assert caught.value.code == code
    _assert_directories_removed(tracked_temp_directories)


def test_cleanup_after_unexpected_analysis_exception(tmp_path, monkeypatch, tracked_temp_directories):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(agent, "analyze_dataset", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        agent.load_dataset_into_chat(session.new_chat(), "sales.csv", _valid_csv_bytes())

    _assert_directories_removed(tracked_temp_directories)


def test_cleanup_helper_is_safe_to_call_repeatedly(tmp_path):
    directory = tempfile.TemporaryDirectory(dir=tmp_path)
    path = Path(directory.name)
    assert path.exists()

    agent.cleanup_temporary_upload_directory(directory)
    agent.cleanup_temporary_upload_directory(directory)

    assert not path.exists()


def test_upload_replacement_and_session_reset_leave_no_temp_files(
    tmp_path, monkeypatch, tracked_temp_directories
):
    monkeypatch.setattr(dataset_loader, "ENV_FILE", tmp_path / "missing.env")
    chat = session.new_chat()
    agent.load_dataset_into_chat(chat, "first.csv", _valid_csv_bytes())
    agent.load_dataset_into_chat(chat, "replacement.csv", b"Amount\n99\n")

    _assert_directories_removed(tracked_temp_directories)
    assert chat["dataset_name"] == "replacement.csv"
    assert chat["df"]["Amount"].tolist() == [99]

    session.reset_dataset(chat)
    assert chat["df"] is None
    assert chat["canonical_df"] is None
    assert chat["source_df"] is None
    assert chat["quality"] is None
    _assert_directories_removed(tracked_temp_directories)
