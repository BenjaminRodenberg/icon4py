# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
What a partner-specific coupling module is to the atmosphere.

A partner is an object with one method per stage of the definition phase.
`coupling.Coupling` calls each stage on every partner of the run, in order:
`define` before the definitions are synchronised, `define_post_sync` after,
`check` after the end of the definition phase. These are the stages of ICON's
`construct_atmo_<partner>_coupling`, `..._post_sync` and `..._finalize`.

A partner holds the names of its partner's component, grid and fields, the
handles of the fields it defines, and the methods the driver calls in the time
loop. A partner that needs a component of its own registers it in its
constructor.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Mapping

from icon4py.model.common import field, time
from icon4py.model.common.coupling import coupler as cpl
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base as base_grid, grid_manager


@dataclasses.dataclass(frozen=True)
class Setup:
    """What the model describes about itself at setup, for every partner."""

    grid: base_grid.Grid
    decomposition_info: decomposition.DecompositionInfo
    #: Cell and vertex coordinates in radians, by dimension and "lat"/"lon"
    coordinates: grid_manager.CoordinateDict
    start: time.AbsoluteTime
    end: time.AbsoluteTime
    timestep: time.RelativeTime
    #: The variables the model can offer, by standard name
    offered_variables: Mapping[str, field.Field]


class Partner(abc.ABC):
    """A coupling partner of the atmosphere."""

    def __init__(self, coupler: cpl.Coupler):
        self.coupler = coupler

    @abc.abstractmethod
    def define(self, setup: Setup) -> None:
        """Before the synchronisation: definitions that depend on no other component."""

    @abc.abstractmethod
    def define_post_sync(self, setup: Setup) -> None:
        """After the synchronisation: definitions derived from other components."""

    @abc.abstractmethod
    def check(self) -> None:
        """After the definition phase: checks of the couples a field is part of."""
