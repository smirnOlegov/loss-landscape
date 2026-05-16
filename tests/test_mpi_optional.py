import importlib
import sys


def test_mpi_helpers_import_without_mpi4py(monkeypatch):
    class BlockMpi4py:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "mpi4py" or fullname.startswith("mpi4py."):
                raise ImportError("mpi4py intentionally unavailable")
            return None

    sys.modules.pop("mpi4py", None)
    sys.modules.pop("mpi4pytorch", None)
    monkeypatch.syspath_prepend(".")
    sys.meta_path.insert(0, BlockMpi4py())
    try:
        module = importlib.import_module("mpi4pytorch")
    finally:
        sys.meta_path.pop(0)

    assert module.setup_MPI() is None
    assert module.get_mpi_info() == "none"
