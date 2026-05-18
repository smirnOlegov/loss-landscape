import importlib.util
from pathlib import Path


def load_main_module():
    path = Path(__file__).resolve().parents[1] / "cifar10" / "main.py"
    spec = importlib.util.spec_from_file_location("cifar10_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_open_log_uses_text_line_buffering(tmp_path):
    main = load_main_module()
    path = tmp_path / "log.out"

    with main.open_log(path) as handle:
        handle.write("ready\n")

    assert path.read_text() == "ready\n"


def test_describe_cuda_devices_reports_cpu_without_cuda(monkeypatch):
    main = load_main_module()
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)

    assert main.describe_cuda_devices() == ("CPU", 0)
