# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
An output component for the coupled driver test, run as a script under `mpirun`.

    python coupling_consumer.py <variable> <number of exchanges> <result file>

It is told nothing about the atmosphere but the variable to take: it asks
`atmo_output` for the variable's levels and time step, defines the couple
itself onto a 10-degree longitude-latitude grid, receives the given number of
exchanges and saves them to `<result file>` (`.npy`, shaped
`(exchanges, levels, cells)`).
"""

from __future__ import annotations

import sys

import numpy as np
import yac  # type: ignore[import-not-found]


SOURCE_COMPONENT = "atmo_output"
SOURCE_GRID = "icon_atmos_grid"
NUM_LON, NUM_LAT = 36, 18


def main(variable: str, num_exchanges: int, result_file: str) -> None:
    instance = yac.YAC()
    component = instance.def_comp("consumer")

    lon_edges = np.linspace(-np.pi, np.pi, NUM_LON + 1)
    lat_edges = np.linspace(-0.5 * np.pi, 0.5 * np.pi, NUM_LAT + 1)
    # cyclic in longitude: the last longitude edge is the first one
    grid = yac.Reg2dGrid("consumer_grid", lon_edges[:-1], lat_edges, cyclic=[True, False])
    cells = grid.def_points(
        yac.Location.CELL,
        0.5 * (lon_edges[:-1] + lon_edges[1:]),
        0.5 * (lat_edges[:-1] + lat_edges[1:]),
    )

    instance.sync_def()
    levels = instance.get_field_collection_size(SOURCE_COMPONENT, SOURCE_GRID, variable)
    timestep = instance.get_field_timestep(SOURCE_COMPONENT, SOURCE_GRID, variable)
    field = yac.Field.create(variable, component, cells, levels, timestep, yac.TimeUnit.ISO_FORMAT)
    interpolation = yac.InterpolationStack()
    interpolation.add_nnn(n=1)
    instance.def_couple(
        SOURCE_COMPONENT,
        SOURCE_GRID,
        variable,
        "consumer",
        "consumer_grid",
        variable,
        timestep,
        yac.TimeUnit.ISO_FORMAT,
        yac.Reduction.TIME_NONE,
        interpolation,
    )
    instance.enddef()

    received = []
    for _ in range(num_exchanges):
        data, _ = field.get()
        received.append(np.array(data, copy=True))
    instance.cleanup()
    np.save(result_file, np.array(received))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
