# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Unit tests for the coupling layer of the driver (``icon4py.model.driver.coupling``).

Data-free and without YAC: the partners and ``Coupling`` run against a
``FakeCoupler`` that records what is defined and exchanged.
"""

from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any, ClassVar, NoReturn

import numpy as np
import pytest

from icon4py.model.common import state, states
from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import simple
from icon4py.model.driver import config as driver_config, driver_output_sources
from icon4py.model.driver.coupling import coupling, output, partner


_START = datetime.datetime(2026, 1, 1)
_STEP = datetime.timedelta(minutes=10)


class FakeCoupler:
    """The methods of `Coupler` the coupling layer calls, recording the calls."""

    #: every fake created, for a test whose constructor under test does not return
    instances: ClassVar[list[FakeCoupler]] = []

    def __init__(
        self, comp_name: str, config_file: pathlib.Path, sources: frozenset[str] = frozenset()
    ):
        self.comp_name = comp_name
        self.config_file = config_file
        #: field names some couple takes, as the coupling configuration would say
        self.sources = set(sources)
        self.calls: list[str] = []
        self.fields: dict[str, tuple[int, str | None, str | None]] = {}
        self.puts: dict[str, np.ndarray] = {}
        self.aborted: BaseException | None = None
        self.rank = 0
        self.comm = "component communicator"
        FakeCoupler.instances.append(self)

    def predef_comp(self, comp_name: str) -> None:
        self.calls.append(f"predef_comp {comp_name}")

    def def_comp(self) -> None:
        self.calls.append("def_comp")

    def def_time(self, start: datetime.datetime, end: datetime.datetime) -> None:
        self.calls.append("def_time")

    def def_grid(self, grid_name: str, *args: Any) -> None:
        self.calls.append(f"def_grid {grid_name}")

    def def_field(
        self,
        field_name: str,
        collection_size: int,
        timestep: datetime.timedelta,
        metadata: str | None = None,
        comp_name: str | None = None,
    ) -> cpl.CouplingField:
        self.fields[field_name] = (collection_size, metadata, comp_name)
        return cpl.CouplingField(field_name, collection_size, None)

    def sync_def(self) -> None:
        self.calls.append("sync_def")

    def enddef(self) -> None:
        self.calls.append("enddef")

    def is_source(self, field: cpl.CouplingField) -> bool:
        return field.name in self.sources

    def put(self, field: cpl.CouplingField, values: Any) -> bool:
        self.puts[field.name] = np.asarray(values)
        return True

    def __enter__(self) -> FakeCoupler:
        return self

    def __exit__(self, exc_type: Any, exc_value: BaseException | None, traceback: Any) -> None:
        # as YAC's context manager: clean up after a normal end, abort after an exception
        if exc_value is None:
            self.calls.append("cleanup")
        else:
            self.abort(exc_value)

    def abort(self, error: BaseException) -> NoReturn:
        self.aborted = error
        raise SystemExit(1)

    def log(self, message: str) -> None:
        pass

    def error(self, message: str) -> cpl.CouplingError:
        return cpl.CouplingError(message)


class RecordingPartner(partner.Partner):
    """A partner that records the stages it is called in."""

    def define(self, setup: partner.Setup) -> None:
        self.coupler.calls.append("define")

    def define_post_sync(self, setup: partner.Setup) -> None:
        self.coupler.calls.append("define_post_sync")

    def check(self) -> None:
        self.coupler.calls.append("check")


@pytest.fixture
def prognostic_state() -> states.PrognosticState:
    return state.allocate(states.PrognosticState, simple.simple_grid(), None)


def _setup(prognostic_state: states.PrognosticState) -> partner.Setup:
    grid = simple.simple_grid()
    return partner.Setup(
        grid=grid,
        decomposition_info=decomposition.DecompositionInfo(),
        coordinates={},
        start=_START,
        end=_START + 3 * _STEP,
        timestep=_STEP,
        offered_variables=driver_output_sources.by_standard_name(prognostic_state),
    )


def test_coupling_config_has_no_partner_by_default() -> None:
    config = coupling.CouplingConfig()
    assert not config.is_coupled_run
    assert config.component_name == "atmo"
    assert config.grid_name == "icon_atmos_grid"


def test_coupling_config_is_read_from_the_experiment_yaml(tmp_path: pathlib.Path) -> None:
    test_config = pathlib.Path(__file__).parent / "data" / "test_config.yml"
    config_file = tmp_path / "config.yml"
    config_file.write_text(
        test_config.read_text().replace(
            "\ncoupling:\n",
            "\ncoupling:\n  coupled_to_output: true\n  config_file: my_coupling.yaml\n",
        )
    )
    config = driver_config.read_experiment_config_from_yaml(config_file)
    assert config.coupling == coupling.CouplingConfig(
        coupled_to_output=True, config_file=pathlib.Path("my_coupling.yaml")
    )
    assert config.coupling.is_coupled_run


def test_partners_present_skips_absent_partners() -> None:
    assert coupling.Partners().present() == []
    output_partner = output.Output(FakeCoupler("atmo", pathlib.Path()))  # type: ignore[arg-type]
    assert coupling.Partners(output=output_partner).present() == [output_partner]


def test_output_registers_its_component_when_created() -> None:
    fake = FakeCoupler("atmo", pathlib.Path())
    output_partner = output.Output(fake)  # type: ignore[arg-type]
    assert output_partner.comp_name == "atmo_output"
    assert fake.calls == ["predef_comp atmo_output"]


def test_output_offers_the_cell_variables_with_their_metadata(
    prognostic_state: states.PrognosticState,
) -> None:
    fake = FakeCoupler("atmo", pathlib.Path())
    output.Output(fake).define(_setup(prognostic_state))  # type: ignore[arg-type]

    num_levels = simple.simple_grid().num_levels
    assert set(fake.fields) == {
        "air_density",
        "dimensionless_exner_function",
        "virtual_potential_temperature",
        "upward_air_velocity",
    }, "the edge variable 'normal_velocity' is not offered"
    collection_size, metadata, comp_name = fake.fields["air_density"]
    assert collection_size == num_levels
    assert comp_name == "atmo_output"
    assert metadata is not None
    cf = json.loads(metadata)["cf"]
    assert (cf["standard_name"], cf["units"]) == ("air_density", "kg m-3")
    assert fake.fields["upward_air_velocity"][0] == num_levels + 1


def test_output_sends_only_the_requested_variables(
    prognostic_state: states.PrognosticState,
) -> None:
    fake = FakeCoupler("atmo", pathlib.Path(), sources=frozenset({"air_density"}))
    output_partner = output.Output(fake)  # type: ignore[arg-type]
    output_partner.define(_setup(prognostic_state))
    output_partner.check()
    assert output_partner.requested == ("air_density",)

    prognostic_state.rho.ndarray[...] = 1.5  # type: ignore[index]  # NDArrayObject declares no __setitem__
    output_partner.send(driver_output_sources.by_standard_name(prognostic_state))
    assert list(fake.puts) == ["air_density"]
    np.testing.assert_array_equal(fake.puts["air_density"], 1.5)


def test_coupling_runs_the_definition_stages_in_order(
    monkeypatch: pytest.MonkeyPatch, prognostic_state: states.PrognosticState
) -> None:
    monkeypatch.setattr(cpl, "Coupler", FakeCoupler)
    config = coupling.CouplingConfig(coupled_to_output=True)
    with coupling.Coupling(config) as coupling_:
        fake = coupling_._coupler
        coupling_._partners = coupling.Partners(output=RecordingPartner(fake))  # type: ignore[arg-type]
        partners = coupling_.setup(_setup(prognostic_state))
    assert isinstance(partners.output, RecordingPartner)
    assert fake.calls == [
        "predef_comp atmo_output",
        "def_comp",
        "def_time",
        "def_grid icon_atmos_grid",
        "define",
        "sync_def",
        "define_post_sync",
        "enddef",
        "check",
        "cleanup",
    ]


def test_coupling_registers_the_partner_components_before_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpl, "Coupler", FakeCoupler)
    coupling_ = coupling.Coupling(coupling.CouplingConfig(coupled_to_output=True))
    assert coupling_._coupler.calls == ["predef_comp atmo_output", "def_comp"]
    assert coupling_.comm == "component communicator"


def test_coupling_aborts_instead_of_finalizing_after_an_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpl, "Coupler", FakeCoupler)
    error = RuntimeError("the model failed")
    with (
        pytest.raises(SystemExit),
        coupling.Coupling(coupling.CouplingConfig(coupled_to_output=True)) as coupling_,
    ):
        raise error
    fake = coupling_._coupler
    assert fake.aborted is error
    assert "cleanup" not in fake.calls


def test_coupling_to_the_ocean_aborts_the_coupled_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpl, "Coupler", FakeCoupler)
    config = coupling.CouplingConfig(coupled_to_ocean=True)
    assert config.is_coupled_run
    with pytest.raises(SystemExit):
        coupling.Coupling(config)
    fake = FakeCoupler.instances[-1]
    assert isinstance(fake.aborted, cpl.CouplingError)
    assert "def_comp" not in fake.calls
