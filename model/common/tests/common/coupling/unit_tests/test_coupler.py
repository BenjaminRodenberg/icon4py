# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Unit tests for the YAC adapter (``icon4py.model.common.coupling.coupler``).

The tests that exchange data run on one process with YAC, the atmosphere and a
consumer component on the same R01B01 grid; they are skipped without YAC. YAC
keeps the grids of a process past the cleanup of an instance, so every such
test defines its grid under a name of its own.
"""

from __future__ import annotations

import datetime
import itertools
import json
import pathlib
import subprocess
import sys
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pytest

from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.common.grid import grid_manager as gm
from icon4py.model.testing import definitions as test_defs, grid_utils


_START = datetime.datetime(2026, 1, 1)
_STEP = datetime.timedelta(minutes=10)
_NUM_LEVELS = 2

_GRID_NUMBERS = itertools.count()

_COUPLING_YAML = """\
timestep_unit: second
calendar: proleptic-gregorian
coupling:
  - source:
      component: atmo
      grid: {grid_name}
    target:
      component: consumer
      grid: {grid_name}
    field: air_density
    coupling_period: 600
    time_reduction: none
    src_lag: 0
    tgt_lag: 0
    interpolation:
      - nnn:
          n: 1
"""


def test_importing_the_coupler_does_not_import_yac() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import icon4py.model.common.coupling.coupler; "
            "assert 'yac' not in sys.modules",
        ],
        check=True,
    )


def test_coupler_without_yac_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yac", None)  # makes `import yac` raise ImportError
    with pytest.raises(cpl.CouplingError, match="'coupling' extra"):
        cpl.Coupler("atmo", pathlib.Path("coupling.yaml"))


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (datetime.timedelta(minutes=10), ("600", "SECOND")),
        (datetime.timedelta(milliseconds=1500), ("1500", "MILLISECOND")),
    ],
)
def test_yac_timestep(step: datetime.timedelta, expected: tuple[str, str]) -> None:
    assert cpl._yac_timestep(step) == expected


@pytest.mark.parametrize("step", [datetime.timedelta(0), datetime.timedelta(microseconds=10)])
def test_yac_timestep_rejects_steps_yac_cannot_represent(step: datetime.timedelta) -> None:
    with pytest.raises(cpl.CouplingError):
        cpl._yac_timestep(step)


def test_yac_datetime_is_utc_without_time_zone() -> None:
    cet = datetime.timezone(datetime.timedelta(hours=1))
    assert cpl._yac_datetime(datetime.datetime(2026, 1, 1, 1, tzinfo=cet)) == "2026-01-01T00:00:00"
    assert cpl._yac_datetime(datetime.datetime(2026, 1, 1)) == "2026-01-01T00:00:00"


def test_cf_metadata_has_icons_layout() -> None:
    metadata = json.loads(cpl.cf_metadata("air_density", "kg m-3", None))
    assert metadata == {"cf": {"standard_name": "air_density", "units": "kg m-3", "long_name": ""}}


@pytest.fixture(scope="module")
def grid_manager() -> gm.GridManager:
    return grid_utils.get_grid_manager_from_identifier(
        test_defs.Grids.R01B01_GLOBAL,
        num_levels=_NUM_LEVELS,
        keep_skip_values=True,
        allocator=None,  # type: ignore[arg-type]  # None selects the embedded backend
    )


class Coupled(NamedTuple):
    """The atmosphere and a consumer on one process, `air_density` coupled from one to the other."""

    coupler: cpl.Coupler
    grid_name: str
    source: cpl.CouplingField
    target: cpl.CouplingField


@pytest.fixture
def coupled(tmp_path: pathlib.Path, grid_manager: gm.GridManager) -> Iterator[Coupled]:
    pytest.importorskip("yac")
    grid_name = f"icon_atmos_grid_{next(_GRID_NUMBERS)}"
    config_file = tmp_path / "coupling.yaml"
    config_file.write_text(_COUPLING_YAML.format(grid_name=grid_name))
    with cpl.Coupler("atmo", config_file) as coupler:
        coupler.predef_comp("consumer")
        coupler.def_comp()
        coupler.def_time(_START, _START + 2 * _STEP)
        coupler.def_grid(
            grid_name, grid_manager.grid, grid_manager.decomposition_info, grid_manager.coordinates
        )
        metadata = cpl.cf_metadata("air_density", "kg m-3", None)
        source = coupler.def_field("air_density", _NUM_LEVELS, _STEP, metadata)
        target = coupler.def_field("air_density", _NUM_LEVELS, _STEP, comp_name="consumer")
        coupler.sync_def()
        coupler.enddef()
        yield Coupled(coupler, grid_name, source, target)


def test_coupler_describes_the_roles_and_metadata_of_fields(coupled: Coupled) -> None:
    coupler, grid_name, source, target = coupled
    assert coupler.is_source(source) and not coupler.is_target(source)
    assert coupler.is_target(target) and not coupler.is_source(target)
    assert coupler.field_exists("atmo", grid_name, "air_density")
    assert not coupler.field_exists("atmo", grid_name, "precipitation_flux")
    assert coupler.field_collection_size("atmo", grid_name, "air_density") == _NUM_LEVELS
    cf = json.loads(coupler.field_metadata("atmo", grid_name, "air_density"))["cf"]
    assert cf["units"] == "kg m-3"
    assert coupler.field_datetime(source) == _START.replace(tzinfo=datetime.UTC)


def test_coupler_exchanges_a_cell_field(coupled: Coupled, grid_manager: gm.GridManager) -> None:
    coupler, _, source, target = coupled
    num_cells = grid_manager.grid.num_cells
    sent = np.arange(num_cells * _NUM_LEVELS, dtype=np.float64).reshape(num_cells, _NUM_LEVELS)
    received = np.zeros_like(sent)

    assert coupler.put(source, sent)
    assert coupler.get(target, received)
    np.testing.assert_array_equal(received, sent)
    assert coupler.field_datetime(source) == (_START + _STEP).replace(tzinfo=datetime.UTC)


def test_coupler_rejects_a_put_past_the_end_of_the_run(
    coupled: Coupled, grid_manager: gm.GridManager
) -> None:
    coupler, _, source, target = coupled
    values = np.zeros((grid_manager.grid.num_cells, _NUM_LEVELS))
    for _ in range(3):  # the start, the step and the end of the run
        coupler.put(source, values)
        coupler.get(target, values)
    with pytest.raises(cpl.CouplingError, match="past the end of the run"):
        coupler.put(source, values)


def test_coupler_ends_normally_on_a_successful_sys_exit(tmp_path: pathlib.Path) -> None:
    """`sys.exit(0)` inside the block cleans up; any other exception would abort the process."""
    pytest.importorskip("yac")
    config_file = tmp_path / "coupling.yaml"
    config_file.write_text("timestep_unit: second\ncalendar: proleptic-gregorian\n")
    with pytest.raises(SystemExit) as exit_info, cpl.Coupler("atmo", config_file) as coupler:
        coupler.def_comp()
        sys.exit(0)
    assert exit_info.value.code == 0
