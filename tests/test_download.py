from src.data import download as dl


def test_filters_handle_legacy_and_v2(monkeypatch):
    remote = [
        "depth/binance/BTCUSDT/2026-07.parquet",
        "v2/depth/binance_futures/BTCUSDT/2026-12-12.parquet",
        "v2/trades/binance_futures/BTCUSDT/2026-12-12.parquet",
        "v2/snapshots/binance_futures/BTCUSDT/2026-12-12.parquet",
        "v2/depth/binance_futures/ETHUSDT/2026-12-12.parquet",
        "v2/coverage/2026-12-12.csv",
    ]

    class FakeApi:
        def list_repo_files(self, *a, **k):
            return remote

    monkeypatch.setattr(dl, "HfApi", FakeApi)
    fut = dl.list_remote_files("binance_futures", "BTCUSDT")
    assert len(fut) == 3 and all("binance_futures/BTCUSDT" in f for f in fut)
    assert dl.select_dates(fut, ["2026-12"]) == fut
    assert dl.select_dates(fut, ["2026-12-11"]) == []
    assert dl.list_remote_files("binance", "BTCUSDT") == ["depth/binance/BTCUSDT/2026-07.parquet"]
    p = dl.local_path("v2/depth/binance_futures/BTCUSDT/2026-12-12.parquet")
    assert p.parts[-4:] == ("depth", "binance_futures", "BTCUSDT", "2026-12-12.parquet")
