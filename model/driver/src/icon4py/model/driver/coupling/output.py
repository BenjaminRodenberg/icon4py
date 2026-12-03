# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
What the atmosphere offers to be written out.

The counterpart of ICON's `mo_output_coupling`. It names no consumer and no
variable: the variables come from the model, each with the CF metadata of its
quantity, in ICON's JSON layout. They are offered as fields of a component of
their own, `<component>_output` (`atmo_output` by default). Whoever wants them
asks that component and defines the couples itself; this partner puts only
what somebody asked for.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from icon4py.model.common import dimension as dims, field
from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.driver.coupling import partner


log = logging.getLogger(__name__)


def _num_levels(field_: field.Field) -> int:
    return 1 if field_.ndarray.ndim == 1 else field_.ndarray.shape[1]


class Output(partner.Partner):
    """Whoever writes out the variables of the atmosphere."""

    def __init__(self, coupler: cpl.Coupler):
        super().__init__(coupler)
        self.comp_name = f"{coupler.comp_name}_output"
        coupler.predef_comp(self.comp_name)
        self._offered: dict[str, cpl.CouplingField] = {}
        self._requested: dict[str, cpl.CouplingField] = {}

    @property
    def requested(self) -> tuple[str, ...]:
        """The variables some couple takes. After `check`."""
        return tuple(self._requested)

    def define(self, setup: partner.Setup) -> None:
        """
        One field per variable on the cells, before the synchronisation.

        An output component finds the fields by asking at its own
        synchronisation. Variables on edges or vertices are not offered.
        """
        for name, field_ in setup.offered_variables.items():
            if field_.domain.dims[0] != dims.CellDim:
                continue
            quantity = field_.quantity
            self._offered[name] = self.coupler.def_field(
                name,
                _num_levels(field_),
                setup.timestep,
                cpl.cf_metadata(quantity.standard_name, quantity.units, quantity.long_name),
                comp_name=self.comp_name,
            )
        self.coupler.log(f"output: offering {len(self._offered)} variables as {self.comp_name}")

    def define_post_sync(self, setup: partner.Setup) -> None:
        """Nothing; see `define`."""

    def check(self) -> None:
        """
        Which variables somebody asked for.

        If nobody asked for any, that is not an error: the run then writes
        nothing of this component.
        """
        self._requested = {
            name: coupling_field
            for name, coupling_field in self._offered.items()
            if self.coupler.is_source(coupling_field)
        }
        self.coupler.log(
            f"output: {len(self._requested)} of {len(self._offered)} offered variables "
            f"requested: {', '.join(self._requested) or '-'}"
        )

    def send(self, variables: Mapping[str, field.Field]) -> None:
        """Offer the requested variables at the current model time."""
        for name, coupling_field in self._requested.items():
            self.coupler.put(coupling_field, variables[name].ndarray)
