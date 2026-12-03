# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The coupler: ICON4Py's adapter over the coupling library YAC.

`Coupler` is the only place in ICON4Py where `yac` appears. It is imported in
the constructor, so importing this module never loads YAC: a run that does not
couple never creates a `Coupler` and never imports `yac`. YAC is installed with
the `coupling` extra (`pip install icon4py[coupling]`).

The coupler describes an ICON grid and its decomposition to YAC, defines fields
on the cell centres and exchanges them. It names no model field; that is the
business of the partner modules of the component that uses it.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import pathlib
import types
from typing import Any, NoReturn, Self

import numpy as np

from icon4py.model.common import dimension as dims, time
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base as base_grid, grid_manager
from icon4py.model.common.utils import data_allocation as data_alloc


log = logging.getLogger(__name__)

#: Number of vertices of an ICON cell.
_VERTICES_PER_CELL = 3


class CouplingError(Exception):
    """The coupled system cannot run as configured."""


@dataclasses.dataclass(frozen=True)
class CouplingField:
    """
    A field defined with `Coupler.def_field`.

    Opaque outside `Coupler`: a partner stores it and passes it back.
    """

    name: str
    collection_size: int
    _handle: Any = dataclasses.field(repr=False)


def cf_metadata(standard_name: str | None, units: str, long_name: str | None) -> str:
    """The field metadata ICON attaches to a field it offers, in its JSON layout."""
    cf = {"standard_name": standard_name or "", "units": units, "long_name": long_name or ""}
    return json.dumps({"cf": cf})


def _yac_datetime(value: time.AbsoluteTime) -> str:
    """`value` as the ISO 8601 string YAC takes, in UTC without a time zone."""
    if value.tzinfo is not None:
        value = value.astimezone(datetime.UTC).replace(tzinfo=None)
    return value.isoformat()


def _yac_timestep(step: time.RelativeTime) -> tuple[str, str]:
    """`step` as a YAC time step: its value and the name of its `yac.TimeUnit`."""
    milliseconds = step / datetime.timedelta(milliseconds=1)
    if milliseconds <= 0 or milliseconds != int(milliseconds):
        raise CouplingError(
            f"Invalid field time step '{step}': should be a positive whole number of milliseconds."
        )
    if milliseconds % 1000 == 0:
        return str(int(milliseconds // 1000)), "SECOND"
    return str(int(milliseconds)), "MILLISECOND"


class Coupler:
    """
    YAC, as ICON4Py uses it.

    Created once per process, for a coupled run only. The constructor brings
    YAC up, which splits `MPI_COMM_WORLD` into the components of the coupled
    run, and reads the coupling configuration file. `predef_comp` registers a
    component of a partner's own on the processes of this one; `def_comp`
    registers this component and ends the registration of components.
    """

    def __init__(self, comp_name: str, config_file: pathlib.Path):
        try:
            import yac  # type: ignore[import-not-found]  # noqa: PLC0415 [import-outside-top-level]
        except ImportError as error:
            raise CouplingError(
                f"Component '{comp_name}' is configured to couple, but 'yac' cannot be "
                "imported; install the 'coupling' extra, e.g. 'pip install icon4py[coupling]'."
            ) from error
        self._yac = yac
        self.comp_name = comp_name
        self._instance = yac.YAC()
        self._instance.read_config_yaml(str(config_file))
        self._components: dict[str, Any] = {}
        self._grid_name: str | None = None
        self._cells: Any = None
        self._num_cells = 0

    # -- registration --

    def predef_comp(self, comp_name: str) -> None:
        """Register a component of a partner's own, before `def_comp`."""
        self._components[comp_name] = self._instance.predef_comp(comp_name)

    def def_comp(self) -> None:
        """Register this component. Ends the registration of components."""
        self._components[self.comp_name] = self._instance.def_comp(self.comp_name)

    @property
    def comm(self) -> Any:
        """The communicator of this component, an `mpi4py.MPI.Comm`. After `def_comp`."""
        return self._components[self.comp_name].comp_comm

    @property
    def rank(self) -> int:
        """Position of this process within the component. After `def_comp`."""
        return self._components[self.comp_name].rank

    # -- definition phase --

    def def_time(self, start: time.AbsoluteTime, end: time.AbsoluteTime) -> None:
        """State the period this component runs."""
        self._instance.def_datetime(_yac_datetime(start), _yac_datetime(end))

    def def_grid(
        self,
        grid_name: str,
        grid: base_grid.Grid,
        decomposition_info: decomposition.DecompositionInfo,
        coordinates: grid_manager.CoordinateDict,
    ) -> None:
        """
        Describe the cells this process holds, halos included, and their centres.

        Every field lives on the cell centres. The halo cells are excluded
        through the core mask, so YAC ignores their values on a put and leaves
        them untouched on a get. Coordinates are in radians.
        """
        yac = self._yac
        cell_to_vertex = data_alloc.as_numpy(grid.get_connectivity(dims.C2V).ndarray)
        num_cells = cell_to_vertex.shape[0]
        yac_grid = yac.UnstructuredGrid(
            grid_name,
            np.full(num_cells, _VERTICES_PER_CELL),
            data_alloc.as_numpy(coordinates[dims.VertexDim]["lon"]),
            data_alloc.as_numpy(coordinates[dims.VertexDim]["lat"]),
            cell_to_vertex.ravel(),
        )
        yac_grid.set_global_index(
            data_alloc.as_numpy(decomposition_info.global_index(dims.CellDim)),
            yac.Location.CELL,
        )
        yac_grid.set_global_index(
            data_alloc.as_numpy(decomposition_info.global_index(dims.VertexDim)),
            yac.Location.CORNER,
        )
        yac_grid.set_core_mask(
            data_alloc.as_numpy(decomposition_info.owner_mask(dims.CellDim)),
            yac.Location.CELL,
        )
        self._cells = yac_grid.def_points(
            yac.Location.CELL,
            data_alloc.as_numpy(coordinates[dims.CellDim]["lon"]),
            data_alloc.as_numpy(coordinates[dims.CellDim]["lat"]),
        )
        self._grid_name = grid_name
        self._num_cells = num_cells

    def def_field(
        self,
        field_name: str,
        collection_size: int,
        timestep: time.RelativeTime,
        metadata: str | None = None,
        comp_name: str | None = None,
    ) -> CouplingField:
        """
        Declare one field on the cell centres, after `def_grid`.

        `collection_size` is the number of levels. The field belongs to this
        component, or to `comp_name`, a component registered with
        `predef_comp`.
        """
        if self._grid_name is None:
            raise CouplingError(f"Field '{field_name}' is defined before the grid.")
        owner = comp_name or self.comp_name
        value, unit = _yac_timestep(timestep)
        handle = self._yac.Field.create(
            field_name,
            self._components[owner],
            self._cells,
            collection_size,
            value,
            getattr(self._yac.TimeUnit, unit),
        )
        if metadata is not None:
            self._instance.def_field_metadata(owner, self._grid_name, field_name, metadata.encode())
        return CouplingField(field_name, collection_size, handle)

    def sync_def(self) -> None:
        """Distribute the definitions so far, without ending the definition phase."""
        self._instance.sync_def()

    def enddef(self) -> None:
        """End the definition phase and compute the interpolation weights."""
        self._instance.enddef()

    # -- queries --

    def field_exists(self, comp_name: str, grid_name: str, field_name: str) -> bool:
        """Whether a component defines this field. After `sync_def`."""
        instance = self._instance
        return (
            comp_name in instance.component_names
            and grid_name in instance.get_comp_grid_names(comp_name)
            and field_name in instance.get_field_names(comp_name, grid_name)
        )

    def field_collection_size(self, comp_name: str, grid_name: str, field_name: str) -> int:
        """Number of levels a component declared for a field. After `sync_def`."""
        return self._instance.get_field_collection_size(comp_name, grid_name, field_name)

    def field_metadata(self, comp_name: str, grid_name: str, field_name: str) -> str:
        """The metadata a component attached to a field, empty if none. After `sync_def`."""
        metadata = self._instance.get_field_metadata(comp_name, grid_name, field_name)
        if isinstance(metadata, bytes):
            metadata = metadata.decode()
        return metadata or ""

    def is_source(self, field: CouplingField) -> bool:
        """Whether some couple takes this field. After `enddef`."""
        return field._handle.role == self._yac.ExchangeType.SOURCE

    def is_target(self, field: CouplingField) -> bool:
        """Whether some couple provides this field. After `enddef`."""
        return field._handle.role == self._yac.ExchangeType.TARGET

    def field_datetime(self, field: CouplingField) -> datetime.datetime:
        """
        The time the next exchange of this field belongs to, in UTC.

        Read before the exchange it labels: every exchange advances the clock
        of the field.
        """
        return datetime.datetime.fromisoformat(field._handle.datetime).replace(tzinfo=datetime.UTC)

    # -- exchange --

    def put(self, field: CouplingField, values: data_alloc.NDArray) -> bool:
        """
        Offer one field, shaped `(cells,)` or `(cells, levels)`, on host or device.

        Returns whether data left. A put past the end of the run raises
        `CouplingError`.
        """
        host = data_alloc.as_numpy(values).reshape(self._num_cells, field.collection_size)
        action = field._handle.put(np.ascontiguousarray(host.T, dtype=np.float64))
        if action.out_of_bound:
            # YAC only warns about this, and the warning is easily missed in a coupled run.
            raise CouplingError(
                f"Field '{field.name}' was put past the end of the run; this component "
                "and the configured end date disagree."
            )
        return action in (self._yac.Action.COUPLING, self._yac.Action.PUT_FOR_RESTART)

    def get(self, field: CouplingField, values: data_alloc.NDArray) -> bool:
        """
        Accept one field into `values`, shaped `(cells,)` or `(cells, levels)`.

        Returns whether new data arrived; `values` is untouched where nothing
        did, and on the halo cells.
        """
        host = np.ascontiguousarray(
            data_alloc.as_numpy(values).reshape(self._num_cells, field.collection_size).T,
            dtype=np.float64,
        )
        received, _ = field._handle.get(host)
        if received is None:
            return False
        array_ns = data_alloc.array_namespace(values)
        values[...] = array_ns.asarray(received.T.reshape(values.shape))  # type: ignore[index]  # NDArray declares no __setitem__
        return True

    # -- end of run --

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """
        End the coupling, as YAC's own context manager does.

        After a block that ended normally, or through `sys.exit` with a success
        status, YAC cleans up. After any other exception it prints the
        traceback and ends every process of the coupled run: the others may be
        waiting for this one in an exchange and would wait forever.
        """
        self._instance.__exit__(exc_type, exc_value, traceback)

    def abort(self, error: BaseException) -> NoReturn:
        """
        End every process of the coupled run because of `error`, outside a `with` block.

        YAC reports the type and text of `error`; the traceback is logged here.
        """
        log.error("aborting the coupled run", exc_info=error)
        self._yac.abort(error)
        raise AssertionError("'yac.abort' returned.")  # pragma: no cover

    # -- checks for partners --

    def error(self, message: str) -> CouplingError:
        """A configuration error of this component, ready to be raised."""
        return CouplingError(f"[{self.comp_name}] configuration: {message}")

    def log(self, message: str) -> None:
        """Report something once for the component rather than once per process."""
        if self.rank == 0:
            log.info(f"[{self.comp_name}] {message}")

    def require_target(self, field: CouplingField, expected_source: str) -> None:
        """Raise unless some couple provides this field. After `enddef`."""
        if not self.is_target(field):
            raise self.error(
                f"no couple provides '{field.name}'; this component requires it from "
                f"{expected_source}."
            )

    def warn_if_not_source(self, field: CouplingField) -> None:
        """Log if no couple takes this field. After `enddef`."""
        if not self.is_source(field):
            self.log(f"'{field.name}' is the source of no couple; nobody receives it.")
