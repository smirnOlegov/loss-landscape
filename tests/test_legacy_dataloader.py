from types import SimpleNamespace

import dataloader


def test_load_dataset_respects_threads_for_full_cifar(monkeypatch):
    calls = []

    class FakeDataset:
        def __init__(self, root, train, download, transform):
            self.train = train

        def __len__(self):
            return 4

        def __getitem__(self, index):
            return index, index

    class FakeDataLoader:
        def __init__(self, dataset, batch_size, shuffle=False, **kwargs):
            calls.append((dataset.train, batch_size, shuffle, kwargs))

    monkeypatch.setattr(dataloader.torchvision.datasets, "CIFAR10", FakeDataset)
    monkeypatch.setattr(dataloader.torch.utils.data, "DataLoader", FakeDataLoader)
    monkeypatch.setattr(dataloader.torch.cuda, "is_available", lambda: False)

    dataloader.load_dataset(
        dataset="cifar10",
        datapath="data",
        batch_size=2,
        threads=0,
        raw_data=False,
        data_split=1,
        split_idx=0,
    )

    train_call = calls[0]
    assert train_call == (True, 2, False, {"num_workers": 0, "pin_memory": False})
