# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Everything the atmosphere exchanges with the ocean.

The counterpart of ICON's `mo_atmo_ocean_coupling`. Not implemented yet: it
needs the surface fluxes the surface scheme does not provide yet. A run
switched to couple to the ocean raises `CouplingError` when the partner is
created, after YAC is up, so the whole coupled run ends instead of the other
components waiting for the atmosphere.
"""

from __future__ import annotations

from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.driver.coupling import partner


class Ocean(partner.Partner):
    """The ocean, as the atmosphere is coupled to it."""

    def __init__(self, coupler: cpl.Coupler):
        super().__init__(coupler)
        raise coupler.error("coupling to the ocean is not implemented yet.")

    def define(self, setup: partner.Setup) -> None:
        raise NotImplementedError

    def define_post_sync(self, setup: partner.Setup) -> None:
        raise NotImplementedError

    def check(self) -> None:
        raise NotImplementedError
