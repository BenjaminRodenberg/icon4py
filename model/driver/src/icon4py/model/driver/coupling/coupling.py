# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The atmosphere's basic coupling module.

`Coupling` is the coupling layer as the driver sees it: a context manager. On
entry it brings YAC up and registers the components. `setup` describes the grid
and runs the definition phase over the partners of the run. On exit it shuts
the coupling down, or aborts the whole coupled run if the block raised. It
holds no field name; the fields are in the partners. The counterpart of ICON's
`mo_atmo_coupling_frame`.

Which partners a run has is the model's setting (`CouplingConfig`, ICON's
`coupling_mode_nml`), never the coupling configuration file's: it decides
which fields exist at all. A run without any partner never creates a
`Coupling`.
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
import types
import typing
from typing import NamedTuple, NoReturn, Self

from icon4py.model.common.config import options as common_conf_opt
from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.driver.coupling import ocean, output, partner


log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CouplingConfig:
    """
    Which coupling partners the run has, and how the atmosphere is known to them.

    The switches carry the names of ICON's `coupling_mode_nml`.
    """

    coupled_to_output: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description=(
                "Offer the model variables on the cells to be written out by an output "
                "component, through a component of their own, '<component_name>_output'."
            ),
        ),
    ] = False
    coupled_to_ocean: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Couple to an ocean component (not implemented yet).",
        ),
    ] = False
    config_file: typing.Annotated[
        pathlib.Path,
        common_conf_opt.ConfigOption(
            description=(
                "YAC coupling configuration file (YAML), relative to the working directory."
            ),
        ),
    ] = pathlib.Path("coupling.yaml")
    component_name: typing.Annotated[
        str,
        common_conf_opt.ConfigOption(
            description="Name of the atmosphere component in the coupled run.",
        ),
    ] = "atmo"
    grid_name: typing.Annotated[
        str,
        common_conf_opt.ConfigOption(
            description="Name of the grid of the atmosphere in the coupled run.",
        ),
    ] = "icon_atmos_grid"

    @property
    def is_coupled_run(self) -> bool:
        """Whether the run has any coupling partner."""
        return self.coupled_to_output or self.coupled_to_ocean


class Partners(NamedTuple):
    """The partners of this run; a partner the run does not have is `None`."""

    output: output.Output | None = None
    ocean: ocean.Ocean | None = None

    def present(self) -> list[partner.Partner]:
        """Every partner the run has."""
        return [partner_ for partner_ in self if partner_ is not None]


class Coupling:
    """
    The coupling of the atmosphere, for the duration of a run.

    Created before the grid is decomposed: YAC decides which processes are the
    atmosphere, and the grid is decomposed over the communicator `comm`. The
    definition phase is therefore a method of its own, `setup`. A partner with a
    component of its own registers it when it is created, here, before the
    atmosphere ends the registration of components.
    """

    def __init__(self, config: CouplingConfig):
        self._config = config
        self._coupler = cpl.Coupler(config.component_name, config.config_file)
        # not yet inside the `with` block: `__exit__` would not abort
        try:
            self._partners = Partners(
                output=output.Output(self._coupler) if config.coupled_to_output else None,
                ocean=ocean.Ocean(self._coupler) if config.coupled_to_ocean else None,
            )
            self._coupler.def_comp()
        except BaseException as error:
            self._coupler.abort(error)

    @property
    def comm(self) -> typing.Any:
        """The communicator of the atmosphere, an `mpi4py.MPI.Comm`."""
        return self._coupler.comm

    def setup(self, setup: partner.Setup) -> Partners:
        """
        State the run period, describe the grid, then let every partner define its fields.

        Returns the partners, through which the driver exchanges.
        """
        coupler = self._coupler
        coupler.def_time(setup.start, setup.end)
        coupler.def_grid(
            self._config.grid_name, setup.grid, setup.decomposition_info, setup.coordinates
        )
        partners = self._partners.present()
        for partner_ in partners:
            partner_.define(setup)
        # before this, other components may still be defining; after it, their
        # definitions can be read
        coupler.sync_def()
        for partner_ in partners:
            partner_.define_post_sync(setup)
        coupler.enddef()
        coupler.log("interpolation weights computed")
        for partner_ in partners:
            partner_.check()
        return self._partners

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """
        Shut the coupling down after a run that ended normally, abort it after an exception.

        Shutting down waits for every other process of the run; after an
        exception on this process it would wait forever.
        """
        if exc_value is None:
            self._coupler.finalize()
            return
        self._abort(exc_value)

    def _abort(self, error: BaseException) -> NoReturn:
        self._coupler.abort(error)
