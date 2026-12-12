"""The standardisation statistics are computed once, and samples keep
their values.

With lazy (dask) statistics every sample compares their coordinates through
dask; that was half of the loading time on the 1 degree sample data.
"""

# Third-party
import numpy as np
import pytest
import torch

pytest.importorskip("pytorch_lightning")

# First-party
from neural_lam.weather_dataset import WeatherDataset  # noqa: E402
from tests.dummy_datastore import DummyDatastore  # noqa: E402

STATISTICS = (
    "da_state_mean",
    "da_state_std",
    "da_forcing_mean",
    "da_forcing_std",
)


def lazy(variable):
    return getattr(variable, "chunks", None) is not None


class Datastore(DummyDatastore):
    """The dummy datastore with the masks the dataset asks for: every grid
    node is part of the surface grid and none is land."""

    def get_mask(self, surface, stacked, invert):
        if surface:
            return np.ones(self.num_grid_points, dtype=bool)
        ocean = np.ones(
            (self.num_grid_points, self.get_num_data_vars("state")),
            dtype=bool,
        )
        return ~ocean if invert else ocean


def make(datastore):
    return WeatherDataset(
        datastore=datastore,
        datastore_boundary=None,
        datastore_atmosphere=None,
        split="train",
        ar_steps=2,
        num_past_forcing_steps=1,
        num_future_forcing_steps=1,
    )


def with_lazy_statistics(datastore):
    """The datastore's statistics as a store on disk returns them: lazy,
    with lazy coordinates."""
    original = datastore.get_standardization_dataarray

    def chunked(category):
        dataset = original(category).chunk()
        return dataset.assign_coords(
            {
                name: coordinate.chunk()
                for name, coordinate in dataset.coords.items()
                if name not in dataset.indexes
            }
        )

    datastore.get_standardization_dataarray = chunked
    return datastore


def test_statistics_are_in_memory_also_from_a_lazy_store():
    datastore = with_lazy_statistics(
        Datastore(n_grid_points=100, n_timesteps=10)
    )
    assert lazy(datastore.get_standardization_dataarray("state").state_mean)
    dataset = make(datastore)
    for name in STATISTICS:
        statistic = getattr(dataset, name)
        assert not lazy(statistic), name
        assert not any(lazy(c) for c in statistic.coords.values()), name


def test_samples_equal_those_with_lazy_statistics():
    dataset = make(
        with_lazy_statistics(Datastore(n_grid_points=100, n_timesteps=10))
    )
    expected = [dataset[index] for index in range(len(dataset))]
    # as before the change: the statistics stay lazy
    for name in STATISTICS:
        setattr(dataset, name, getattr(dataset, name).chunk())
        assert lazy(getattr(dataset, name))
    for index, sample in enumerate(expected):
        for new, old in zip(sample, dataset[index]):
            assert new.dtype == old.dtype and new.shape == old.shape
            assert torch.equal(
                torch.nan_to_num(new.double(), nan=-9e99),
                torch.nan_to_num(old.double(), nan=-9e99),
            )


def test_windows_equal_those_of_the_default_concatenation(monkeypatch):
    """`_concat_steps` skips the comparison of coordinates; the windows
    must be identical to those of a plain `xr.concat`, coordinates and all.
    """
    # Third-party
    import xarray as xr

    # First-party
    import neural_lam.weather_dataset as weather_dataset

    dataset = make(Datastore(n_grid_points=100, n_timesteps=10))
    new = dataset._slice_forcing_time(dataset.da_forcing, idx=1, n_steps=2)
    sample = dataset[1]

    calls = []

    def plain(da_list):
        calls.append(len(da_list))
        return xr.concat(da_list, dim="time")

    monkeypatch.setattr(
        weather_dataset.WeatherDataset, "_concat_steps", staticmethod(plain)
    )
    old = dataset._slice_forcing_time(dataset.da_forcing, idx=1, n_steps=2)
    assert calls == [2]
    xr.testing.assert_identical(new, old)
    assert list(new.coords) == list(old.coords)
    for a, b in zip(sample, dataset[1]):
        assert torch.equal(a, b)
