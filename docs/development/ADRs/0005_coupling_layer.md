---
tags: [coupling, yac, driver, distributed, icon]
---

# Coupling layer

- **Status**: proposed
- **Authors**: Benjamin Rodenberg
- **Created**: 2026-12-02
- **Updated**: 2026-12-02

In the context of running the ICON4Py atmosphere as a component of a coupled system (with ICON-O, a wave model, an
output server, ...), facing the need to keep the model free of coupling-library code while staying interoperable with
the coupled setups of Fortran ICON, we decided for a three-part coupling layer (a YAC adapter, a basic coupling module,
partner modules) following the YAC [_Coupling Interface Design_][yac-guide] and the structure of ICON's
[`src/coupling/`][icon-coupling], with standalone runs guarded by a plain `if`, and neglected an abstract coupler with
interchangeable implementations, a direct port of `mo_coupling_utils` and coupling calls inside the granules, to achieve
a model that knows about coupling only through one config section and one object per partner, accepting that ICON4Py is
tied to YAC and a host copy per exchange on GPU.

## Context

ICON4Py has no coupling support. The driver (`icon4py.model.driver`) owns the time loop, takes its MPI communicator from
`MPI_COMM_WORLD` in `main.py`, and decomposes the grid with it.

Two references define the target:

- **YAC [`examples/coupling_layer`][yac-example]** (YAC 3.22) and the guide it illustrates,
  [`coupling_interface_design.dox`][yac-guide]. Its Python component, [`radiation/`][yac-example-radiation], already
  expresses the design in Python idioms: a `Coupling` context manager as the basic module, one `Partner` subclass per
  coupling partner with one method per stage of the definition phase, and a `Partners` named tuple handed to the model.
  Its coupler is an abstract class with a YAC and a `none` implementation; the river (C) shows the single-library form,
  a YAC-only [`coupler.[ch]`][yac-example-river] with nothing above it, and the atmosphere (Fortran) shows the guard of
  a standalone run: `IF (is_coupled_run)` around init, setup and finalise, and `IF (coupling_config%with_<partner>)`
  around each partner call ([`atmosphere/model/model.F90`][yac-example-atm-model]).

- **Fortran ICON** ([`src/coupling/`][icon-coupling], release 2026.10). The same three parts exist there under other
  names:

  | YAC design               | Fortran ICON                                                                            |
  | ------------------------ | --------------------------------------------------------------------------------------- |
  | coupler module           | `mo_coupling_utils` (`cpl_*` wrappers, `#ifdef YAC_coupling`)                           |
  | basic coupling module    | `mo_atmo_coupling_frame` (`construct_atmo_coupling`, `destruct_atmo_coupling`)          |
  | partner-specific module  | `mo_atmo_ocean_coupling`, `mo_atmo_wave_coupling`, `mo_output_coupling`, ...            |
  | which partners a run has | `coupling_mode_nml` -> `mo_coupling_config` (`is_coupled_to_ocean()`, ...)              |
  | definition stages        | `construct_atmo_<partner>_coupling`, `..._post_sync`, `..._finalize`                    |
  | grid description         | `def_patch`: unstructured grid, global indices, core mask = owner mask (halos excluded) |
  | field metadata (output)  | JSON `{"cf": {"standard_name", "units", "short_name", "long_name"}, "grib2": {...}}`    |

ICON4Py differs from Fortran ICON in ways that make a simpler layer possible: one horizontal domain (no nests, no
combined patch grid), flat arrays (no `nproma` blocking), run-time rather than build-time selection of optional
libraries, typed fields that carry their CF metadata (`field.Field[Q]`, `quantity.Quantity`), and typed `State` classes
for what a component reads and writes (ADR 0004).

**Concerns**

- The model must contain no symbol of the coupling library, and a standalone run must neither initialise it nor need it
  installed.
- ICON4Py is expected to couple through YAC only. The YAC example shows how to support further coupling libraries (an
  abstract coupler with one implementation per library, selected at run time). ICON4Py does not need this, so it is left
  out; see [Alternatives Considered](#abstract-coupler-with-a-yac-and-a-none-implementation).
- The coupling library splits the MPI processes into components, so it must be initialised **before** the grid is
  decomposed.
- A coupled ICON4Py atmosphere should work with the coupling configuration files, partner components and output servers
  that work with Fortran ICON.
- Arrays may live on the device (CuPy); YAC exchanges host arrays. A GPU implementation of YAC is planned
  ([YAC-dev#169][yac-gpu]) but not available at the time of writing.
- An exception on one process does not end the other processes of the coupled run, which may be waiting for it in an
  exchange, and a normal shutdown of the coupling is collective and waits for all of them. After an exception the
  coupling must therefore abort the whole run instead of shutting down. YAC's context manager (`with yac.YAC()`, YAC
  3.22) does this, and `Coupling` delegates to it (see below).
- Code must follow the placement rule of `CODING_GUIDELINES.md`: generic code in `model/common`, code naming model
  fields in the component that owns them.

## Decision

### Overview

```text
model/common/src/icon4py/model/common/coupling/      # generic: grid entities only
    __init__.py
    coupler.py          # Coupler (YAC adapter), CouplingField,         ~ river/coupling/coupler.[ch],
                        # CouplingError; `yac` only inside `Coupler`    ~ mo_coupling_utils

model/driver/src/icon4py/model/driver/coupling/      # the atmosphere's layer: names fields
    __init__.py
    coupling.py         # CouplingConfig, Coupling, Partners           ~ mo_atmo_coupling_frame, mo_coupling_config
    partner.py          # Partner (ABC), Setup                          ~ partner_base.py
    output.py           # partner: the `atmo_output` offer              ~ mo_output_coupling
    ocean.py            # partner: ICON-O (later)                       ~ mo_atmo_ocean_coupling
```

The model side of the driver (`driver.py`, the granules) imports neither `coupler` nor `yac`. What it sees is a
`Partners` named tuple.

### 1. Coupler (`icon4py.model.common.coupling.coupler`)

`Coupler` is a thin adapter over YAC, and the only place where `yac` appears. There is one implementation and no
abstract class above it, like the river's [`coupler.[ch]`][yac-example-river] in the YAC example. It describes the grid
and its decomposition to YAC and exchanges cell fields, and names no model field. By the placement rule of
`CODING_GUIDELINES.md` it therefore lives in `model/common`, where a future ICON4Py component other than the atmosphere
can use it too.

`yac` is imported in `Coupler.__init__`, not at module level, as `decomposer.py` imports `pymetis`. Importing
`coupler.py` therefore never loads YAC: a standalone run never creates a `Coupler` and never imports `yac`, and a
coupled run without the `coupling` extra fails with `CouplingError` when the coupling starts. The constructor keeps the
module as `self._yac`; the other methods reach YAC only through it.

```python
class CouplingError(Exception):
    """The coupled system cannot run as configured."""


@dataclasses.dataclass(frozen=True)
class CouplingField:
    """A field defined with `Coupler.def_field`. Opaque outside `Coupler`."""

    name: str
    _handle: Any  # the YAC field object


class Coupler:
    """YAC, as ICON4Py uses it. Created once per process, for a coupled run only."""

    def __init__(self, comp_name: str, config_file: pathlib.Path):
        try:
            import yac  # type: ignore[import-not-found]  # noqa: PLC0415 [import-outside-top-level]
        except ImportError as error:
            raise CouplingError(
                f"Component '{comp_name}' is configured to couple, but 'yac' cannot be "
                "imported; install the 'coupling' extra, e.g. 'pip install icon4py[coupling]'."
            ) from error
        self._yac = yac
        self._instance = yac.YAC()  # splits MPI_COMM_WORLD
        self._instance.read_config_yaml(str(config_file))
        ...

    # registration
    def predef_comp(self, comp_name: str) -> None: ...
    def def_comp(self) -> None: ...
    @property
    def comm(self) -> mpi4py.MPI.Comm: ...  # the component communicator, after def_comp

    # definition phase
    def def_time(self, start: time.AbsoluteTime, end: time.AbsoluteTime) -> None: ...
    def def_grid(
        self,
        grid_name: str,
        grid: base.Grid,
        decomposition_info: decomposition.DecompositionInfo,
        coordinates: grid_manager.CoordinateDict,
    ) -> None: ...
    def def_field(
        self,
        field_name: str,
        collection_size: int,
        timestep: time.RelativeTime,
        metadata: str | None = None,
        comp_name: str | None = None,
    ) -> CouplingField: ...
    def sync_def(self) -> None: ...
    def enddef(self) -> None: ...

    # queries (after sync_def / enddef)
    def field_exists(self, comp_name, grid_name, field_name) -> bool: ...
    def field_collection_size(self, comp_name, grid_name, field_name) -> int: ...
    def field_metadata(self, comp_name, grid_name, field_name) -> str: ...
    def is_source(self, field: CouplingField) -> bool: ...
    def is_target(self, field: CouplingField) -> bool: ...
    def field_datetime(self, field: CouplingField) -> time.AbsoluteTime: ...

    # exchange: `values` is shaped (cells,) or (cells, levels), on host or device
    def put(self, field: CouplingField, values: data_alloc.NDArray) -> bool: ...
    def get(self, field: CouplingField, values: data_alloc.NDArray) -> bool: ...

    # end of run: YAC's context manager, and an abort for errors outside the `with` block
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type, exc_value, traceback) -> None: ...
    def abort(self, error: BaseException) -> NoReturn: ...

    # checks for partners
    def error(self, message: str) -> CouplingError: ...
    def require_target(self, field: CouplingField, expected_source: str) -> None: ...
    def warn_if_not_source(self, field: CouplingField) -> None: ...
```

`def_field` wraps the YAC field object in a `CouplingField`. Partners store these handles, annotate them as
`coupler.CouplingField`, and pass them back to the `Coupler`; no partner module names a YAC type.

**Grid description** (`Coupler.def_grid`) is the counterpart of ICON's `def_patch`, without the `nproma` packing:

| YAC call                                     | ICON4Py source                                                      |
| -------------------------------------------- | ------------------------------------------------------------------- |
| `yac.UnstructuredGrid(name, 3, lon, lat, c)` | vertex `lon`/`lat` from `coordinates[VertexDim]`, `c` = `C2V` table |
| `set_global_index(..., CELL / CORNER)`       | `decomposition_info.global_index(CellDim / VertexDim)`              |
| `set_core_mask(..., CELL)`                   | `decomposition_info.owner_mask(CellDim)`: halo cells are excluded   |
| `def_points(CELL, lon, lat)`                 | `coordinates[CellDim]`                                              |

Every field lives on the cell centres, as in ICON. Fields are put and got over all local cells including halos; the core
mask makes YAC ignore halo values on put and leave them untouched on get.

**Exchange.** ICON4Py fields are `(cells, levels)`; YAC takes `(collection, points)` on host. `Coupler.put` converts
with `data_alloc.as_numpy` and a transpose; `get` receives into a host buffer the coupler owns and copies it into
`values`. The result of every put and get is reduced to "was anything exchanged" (`bool`), as in the YAC example and as
ICON's `received_data`. A put past the end date (`OUT_OF_BOUND`) raises `CouplingError`.

**Errors.** `CouplingError` is raised for configuration errors and never caught by the layer. `Coupler.__exit__`
forwards to YAC's context manager: after a block that ended normally, or through `sys.exit` with a success status, YAC
cleans up; after any other exception it prints the traceback and ends every process of the coupled run. An error before
the `with` block is entered goes to `abort`, which logs the traceback and calls `yac.abort`.

### 2. Basic coupling module (`icon4py.model.driver.coupling.coupling`)

**`CouplingConfig`** is a new optional section of `ExperimentConfig` (`coupling: CouplingConfig | None = None`), written
as an ADR 0002 configuration class. Its switches carry the names of ICON's `coupling_mode_nml`, so the Fortran namelist
converter can map them one to one:

```python
@dataclasses.dataclass(frozen=True, kw_only=True)
class CouplingConfig:
    coupled_to_output: bool = False  # coupling_mode_nml:coupled_to_output
    coupled_to_ocean: bool = False  # coupling_mode_nml:coupled_to_ocean
    config_file: pathlib.Path = pathlib.Path("coupling.yaml")
    component_name: str = "atmo"  # ICON's get_my_process_name()
    grid_name: str = "icon_atmos_grid"

    @property
    def is_coupled_run(self) -> bool:  # ICON's is_coupled_run()
        return self.coupled_to_output or self.coupled_to_ocean
```

Which partners a run has is the model's setting, never read from `coupling.yaml`: it decides which fields exist at all.

**`Coupling`** is the basic module as a context manager:

```python
class Coupling:
    def __init__(self, config: CouplingConfig):
        cpl = coupler.Coupler(config.component_name, config.config_file)
        self._config = config
        self._coupler = cpl
        try:
            # a partner with a component of its own predefines it in its constructor
            self._partners = Partners(
                output=output.Output(cpl) if config.coupled_to_output else None,
                ocean=ocean.Ocean(cpl) if config.coupled_to_ocean else None,
            )
            cpl.def_comp()
        except BaseException as error:
            self._coupler.abort(error)  # not yet inside the `with` block

    @property
    def comm(self) -> mpi4py.MPI.Comm:
        return self._coupler.comm

    def setup(self, setup: partner.Setup) -> Partners:
        cpl = self._coupler
        cpl.def_time(setup.start, setup.end)
        cpl.def_grid(
            self._config.grid_name, setup.grid, setup.decomposition_info, setup.coordinates
        )
        partners = self._partners.present()
        for p in partners:
            p.define(setup)  # ~ construct_atmo_<partner>_coupling
        cpl.sync_def()
        for p in partners:
            p.define_post_sync(setup)  # ~ construct_atmo_<partner>_coupling_post_sync
        cpl.enddef()
        for p in partners:
            p.check()  # ~ construct_atmo_<partner>_coupling_finalize
        return self._partners

    def __enter__(self) -> Self:
        self._coupler.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        # YAC cleans up after a normal end and aborts the whole run after an exception
        self._coupler.__exit__(exc_type, exc_value, traceback)
```

`Partners` is a named tuple with one optional entry per partner. A partner the run does not have is `None`; the driver
tests for `None` only where it would call the partner. A named tuple rather than a dictionary makes a misspelt partner
fail at once and lets mypy check that every optional partner is tested before use.

### 3. Partner modules

```python
@dataclasses.dataclass(frozen=True)
class Setup:
    """What the model describes about itself, for every partner."""

    grid: base.Grid
    decomposition_info: decomposition.DecompositionInfo
    coordinates: grid_manager.CoordinateDict
    start: time.AbsoluteTime
    end: time.AbsoluteTime
    timestep: time.RelativeTime
    offered_variables: Mapping[str, field.Field]  # by standard name, for `Output`


class Partner(abc.ABC):
    def __init__(self, coupler: coupler.Coupler): ...
    @abc.abstractmethod
    def define(self, setup: Setup) -> None: ...
    @abc.abstractmethod
    def define_post_sync(self, setup: Setup) -> None: ...
    @abc.abstractmethod
    def check(self) -> None: ...
```

Each partner module holds the names of its partner's component, grid and fields, the field handles, and the methods the
driver calls in the time loop.

**`Output`** (first partner, counterpart of `mo_output_coupling`) registers a component of its own, `atmo_output`, in
its constructor (`predef_comp`). In `define` it offers every variable in `setup.offered_variables` as a field of
`atmo_output`, with `collection_size = num_levels` and the ICON metadata JSON built from the field's `Quantity`:

```json
{"cf": {"standard_name": "air_temperature", "units": "K", "long_name": "..."}}
```

In `check` it keeps only the fields some couple takes (`is_source`), and `send()` puts those. The offered variables are
the ones `driver_output_sources` already lists (prognostic state, active tracers, physics diagnostics), so the partner
names no field itself. It needs no model physics that ICON4Py does not have yet, which makes it the partner that can
exercise the whole layer first.

**`Ocean`** (counterpart of `mo_atmo_ocean_coupling`) is a stub until the surface scheme provides the fluxes:
`coupled_to_ocean` exists, and switching it on raises `CouplingError` when the partner is created. That happens after
YAC is up, so `Coupling` aborts the whole coupled run instead of leaving the other components waiting. Once implemented,
the partner uses ICON's field names unchanged (`sea_surface_temperature`, `ocean_sea_ice_bundle`,
`surface_velocity_bundle`, `total_heat_flux`, `surface_fresh_water_flux`, ...), so the `coupling.yaml` of an
ICON-A/ICON-O setup applies to ICON4Py as it is. Its `receive(when)` compares `field_datetime` with the model time and
raises `CouplingError` on a mismatch (a lag or coupling period that disagrees with `dtime`), then returns a typed state:

```python
class OceanState(state.State):
    sea_surface_temperature: field.Field[qty.SeaSurfaceTemperatureOnCell]
    ...


def receive(self, when: time.AbsoluteTime) -> tuple[bool, OceanState]: ...
def send(self, fluxes: SurfaceFluxState) -> None: ...
```

The received arrays belong to the partner and are filled before the first exchange, so a step that receives nothing
reuses the previous values. A partner that receives a field the model reads with neighbour access exchanges its halos
after `get`.

Whether a field is required is the partner's knowledge: `check` calls `require_target` for each field the model cannot
run without and `warn_if_not_source` for each field it offers.

### 4. Driver integration

A standalone run is guarded by plain `if`s, as in the Fortran atmosphere of the YAC example
([`atmosphere/model/model.F90`][yac-example-atm-model]): one in `main.py` around the whole coupling, one in the time
loop around each partner call. With no partner switched on, `Coupling` is never created and `yac` is never imported.

**`main.py`** initialises the coupling before the grid exists, because the component communicator decides the
decomposition. `decomposition_defs.get_process_properties` already accepts a communicator:

```python
config = driver_config.read_experiment_config_from_yaml(config_file_path)


def run(process_props, open_partners):
    grid_manager = driver_utils.create_grid_manager(..., process_props=process_props)
    partners = open_partners(grid_manager)
    driver.run_driver(
        config=config,
        grid_manager=grid_manager,
        process_props=process_props,
        backend=backend,
        partners=partners,
    )


if config.coupling is None or not config.coupling.is_coupled_run:
    run(decomposition_defs.get_process_properties(runtype), lambda _: coupling.Partners())
else:
    with coupling.Coupling(config.coupling) as cpl:
        process_props = decomposition_defs.get_process_properties(runtype, comm_id=cpl.comm)
        run(process_props, lambda gm: cpl.setup(coupling.make_setup(config, gm)))
```

YAC splits `MPI_COMM_WORLD` itself (`yac.YAC()` without a communicator). The driver has no other reason to split it.
Without coupling, the driver runs on `MPI_COMM_WORLD` as before. The model uses `MPI_COMM_WORLD` only as the default of
`get_process_properties`; the halo exchange, the global reductions, the decomposition, logging and IO take the
communicator from `ProcessProperties`. The Fortran bindings rely on the same, passing the communicator of ICON.

**`driver.py`**: `Icon4pyDriver` takes `partners: coupling.Partners` (default: all `None`). The exchanges sit in
`time_integration`, after `_integrate_one_time_step`, next to `_store_output`, at the date the step ends:

```python
self._integrate_one_time_step(...)
...
if self.partners.ocean is not None:
    self.partners.ocean.send(surface_fluxes)
    received, ocean_state = self.partners.ocean.receive(now)  # used by the next step
if self.partners.output is not None:
    self.partners.output.send()
```

The granules know nothing of the coupling. This differs from Fortran ICON, where `nwp_couple_ocean` and
`couple_atmo_to_wave` are called from inside the physics interfaces.

### Simplifications relative to Fortran ICON

| Fortran ICON                                                 | ICON4Py                                  |
| ------------------------------------------------------------ | ---------------------------------------- |
| `#ifdef YAC_coupling` around every `cpl_*` routine           | `import yac` in `Coupler.__init__` only  |
| integer ids in module variables                              | field handles held by the partner object |
| `n_dom` grids plus a combined grid                           | one grid                                 |
| `nproma` packing in `def_patch`, put and get                 | flat arrays, a transpose                 |
| 24 `cpl_put_field`/`cpl_get_field` overloads (sp/dp, shapes) | one `put` and one `get`                  |
| `IF (is_coupled_to_x()) CALL ...` in the frame               | a loop over `Partners.present()`         |
| coupling calls inside physics interfaces                     | calls in the driver's time loop          |
| `finish()` and `destruct_*`                                  | `CouplingError` and the context manager  |
| ComIn entry points around `def_comp`/`sync_def`/`enddef`     | none (ICON4Py has no ComIn)              |

Kept from Fortran ICON: component name `atmo`, grid name `icon_atmos_grid`, the output component `atmo_output`, partner
field names, the metadata JSON, the core mask on owned cells, and the names of the `coupling_mode_nml` switches.

### Dependencies

`yac` is the YAC package on PyPI (`pip install yac`), version 3.22 or newer, which ships the Python bindings. It is an
optional dependency, declared as an extra:

```toml
# model/common/pyproject.toml
[project.optional-dependencies]
all = ["icon4py-common[coupling,distributed,io]"]
coupling = ["icon4py-common[distributed]", "yac>=3.22"]

# pyproject.toml
[project.optional-dependencies]
all = ["icon4py[coupling,distributed,fortran,io,testing,profiling]"]
coupling = ["icon4py-common[coupling]"]
```

- `coupling` includes `distributed`, because a coupled run needs `mpi4py`.
- A coupled run is installed with `pip install icon4py[coupling]` or `uv sync --extra coupling`; `--extra all` includes
  it. `uv.lock` is regenerated with the change.
- `coupling` is part of `all`, so the nox sessions, which install `all`, run the coupling tests.
- Only a coupled run needs the extra. Installing, type-checking, testing and running ICON4Py standalone work without it.
  - `yac` is imported only in `Coupler.__init__`, so no import of an ICON4Py module loads it.
  - The mypy hook runs in an isolated environment without extras (`--group typing-distributed`). The import therefore
    carries `# type: ignore[import-not-found]`, as `ghex` does.
  - `yac` is listed under `[external] exclude` in `tach.toml`, like `ghex`.
  - Every test that needs it is skipped when it is not importable.
- PyPI has `yac` wheels for Linux x86_64. They link the system's OpenMPI (`libmpi.so.40`) and load only where it is
  installed. Elsewhere, aarch64 and MPICH-based systems included, `pip` builds the sdist
  (`pip install --no-binary yac yac` where a wheel exists but does not fit), which needs a C compiler, CMake and MPI,
  the same as `ghex` in `distributed`. The wheels ship the Python bindings only; YAC's C and Fortran libraries still
  need a source build where other components use them.
- `model/common/coupling` depends on `common` only; `driver/coupling` on `common` and the driver. No change to the
  package graph.

### Testing

- **Standalone** is the existing test suite: with no `coupling` section the layer is never entered. It keeps running in
  environments without YAC.
- **Unit tests** of the partners and of `Coupling` run against a `FakeCoupler`, a test double with the methods of
  `Coupler` that records definitions and exchanges and returns scripted roles. A real exchange needs YAC, MPI and a
  second component to exchange with; the fake keeps these tests in the fast unit-test suite and running where the
  `coupling` extra is not installed. They check the order of the definition stages, which variables `Output` offers and
  puts, that a partner component is registered before the atmosphere, that an exception aborts instead of cleaning up,
  and that switching on the ocean stub aborts the run.
- **Unit tests** of `Coupler` check that importing it does not import `yac` and that a missing `yac` raises
  `CouplingError` naming the extra. With `yac` (skipped without it), the atmosphere and a consumer component run on one
  process on the same grid: they check the roles and metadata of fields, an exchange of a field with levels, and that a
  put past the end of the run raises `CouplingError`. Another checks that `sys.exit(0)` inside the `with` block ends
  normally instead of aborting.
- **Integration test** (`test_coupled_driver.py`, skipped without `yac` or `mpirun`), also the example of a coupled run:
  one `mpirun` job runs the driver CLI on 2 ranks with the output partner and a small Python consumer on 1 rank, which
  defines the couple from `atmo_output` itself, as an output component does. The experiment is the analytic
  Jablonowski-Williamson state without a dynamical core on the R02B04 grid, so no experiment data is needed. The test
  checks that the consumer receives `air_density` for the initial state and every step, with plausible values everywhere
  on its grid. It launches its own `mpirun` job, so it is not an `mpi_tests` test. It is marked `embedded_remap_error`:
  the embedded backend cannot compute a metric the driver sets up. A second run of the same job switches on the ocean
  stub instead: the atmosphere raises while the consumer waits in YAC, and the test checks that the job ends with the
  error instead of waiting.
- **CI**: every test that needs `yac` skips where it cannot be imported, which includes an installed wheel without its
  OpenMPI. The `test_coupling` nox session runs the coupling tests and fails if `yac` cannot be imported. The GitHub
  workflow `icon4py-test-coupling.yml` runs it on `gtfn_cpu` with OpenMPI installed.

### Implementation steps

1. `common/coupling`: `Coupler` with `def_grid`, put/get, and their unit tests.
2. `driver/coupling`: `CouplingConfig`, `Coupling`, `Partner`, `Partners`; `main.py` and `driver.py` changes;
   `FakeCoupler` tests.
3. `Output` partner and the MPI integration test.
4. `Ocean` partner, once the surface scheme supplies the fluxes ICON-O needs.

## Consequences

- The driver's time loop gains one `if partners.x is not None` per partner and nothing else; granules and states are
  unchanged.
- An ICON4Py atmosphere can take the place of Fortran ICON-A in an existing coupled setup, given the same field names
  and the same `coupling.yaml`. Until ICON4Py has an ocean of its own, coupling to Fortran ICON-O is how ICON4Py runs in
  an atmosphere-ocean setup; this needs the `Ocean` partner, which is still a stub. ICON is then built against an
  external YAC 3.22 (`--with-external-yac`), so that both components run the same YAC version, until the YAC bundled
  with ICON is 3.22 or newer.
- Coupling forces the order "coupling, then grid" in `main.py`. A coupled run cannot reuse a grid manager built before
  the coupling started.
- On GPU every exchange copies through host memory. With exchanges at most once per time step on surface fields, this is
  expected to be small against a time step; offered 3D output variables cost one device-to-host copy per put.
- A new partner is a partner module, a `coupled_to_<partner>` switch in `CouplingConfig`, an entry in `Partners` with
  its construction in `Coupling.__init__`, and its calls in the driver's time loop.
- The `yac` wheel runs only with OpenMPI. On the CSCS systems, which use Cray MPICH, `yac` has to be built from the
  sdist against the MPI that `mpi4py` and `ghex` use; this is to be set up there before the coupling tests can run.
- Out of scope for now and left to later ADRs: restart handling (ICON's `CouplingSettings` broadcast of `*_restart`),
  fractional masks, nests, the YAC `mpi_handshake` path for a run that must split `MPI_COMM_WORLD` itself, and direct
  GPU buffers.

## Alternatives Considered

### Abstract coupler with a YAC and a `none` implementation

The form of the radiation and ocean in the YAC example: an abstract `Coupler`, a subclass per coupling library, a
factory selecting one at run time.

- Good, because a second coupling library would be a second subclass.
- Bad, because ICON4Py is expected to use YAC alone, so the abstraction has one real implementation. The `none`
  implementation only refuses every call, which the guarded import and the `if` in `main.py` already give.

### Port `mo_coupling_utils` and `mo_atmo_coupling_frame` as module-level functions

- Good, because the code maps line by line onto Fortran ICON.
- Bad, because module-level state (ids, buffers, the `yac_is_initialised` flag) is hard to test and to reset between
  tests, and the shape/precision overloads have no purpose in Python.

### Call partners from inside the granules (as ICON's physics interfaces do)

- Good, because the exchange happens exactly where the physics computes the fluxes.
- Bad, because the granules would depend on the coupling layer, and ADR 0004 components would gain side effects outside
  `run(input, output)`.

### Put the whole layer in the driver package

- Good, because there is a single user today.
- Bad, because the coupler is generic by the `CODING_GUIDELINES.md` test (grid entities only), and moving it later means
  moving its tests too. The partners, which name model fields, stay in the driver.

### One configurable "field list" partner instead of partner classes

The fields to exchange would be listed in the experiment YAML.

- Good, because no code is needed for a new field.
- Bad, because whether a field is required, its units, its lag check and how the model uses a received value are the
  model's knowledge, not the configuration's; the [YAC guide's][yac-guide] _What belongs in the configuration file_
  rules this out. The `Output` partner covers the one case where a generic list is right.

### Let the driver split `MPI_COMM_WORLD` (MPI handshake) and pass the communicator to YAC

- Good, because it is what Fortran ICON does (`p_comm_yac`), as ICON also serves ComIn.
- Bad, because ICON4Py has no second reason to split, and the YAC split needs no code. Switching later is local to
  `Coupler.__init__` and `main.py`.

## References

- YAC 3.22, [`examples/coupling_layer`][yac-example]: [`DESIGN.md`][yac-example-design],
  [`radiation/coupling/`][yac-example-radiation], [`river/coupling/`][yac-example-river],
  [`atmosphere/model/model.F90`][yac-example-atm-model]
- YAC 3.22, [`doc/src/coupling_interface_design.dox`][yac-guide]
- YAC-dev, [GPU support (work item 169)][yac-gpu]
- ICON 2026.10, [`src/coupling/`][icon-coupling]: [`mo_atmo_coupling_frame.f90`][icon-frame],
  [`mo_coupling_utils.f90`][icon-utils], [`mo_atmo_ocean_coupling_common.f90`][icon-ocean-common],
  [`mo_atmo_wave_coupling.f90`][icon-wave], [`mo_output_coupling.f90`][icon-output],
  [`src/configure_model/mo_coupling_config.f90`][icon-config]
- [ADR 0002: Configuration Classes](0002_configuration_classes.md)
- [ADR 0004: Typed States and Components](0004_typed_states_and_components.md)

[icon-config]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/configure_model/mo_coupling_config.f90?ref_type=tags
[icon-coupling]: https://gitlab.dkrz.de/icon/icon-model/-/tree/icon-2026.10-public/src/coupling?ref_type=tags
[icon-frame]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/coupling/mo_atmo_coupling_frame.f90?ref_type=tags
[icon-ocean-common]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/coupling/mo_atmo_ocean_coupling_common.f90?ref_type=tags
[icon-output]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/coupling/mo_output_coupling.f90?ref_type=tags
[icon-utils]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/coupling/mo_coupling_utils.f90?ref_type=tags
[icon-wave]: https://gitlab.dkrz.de/icon/icon-model/-/blob/icon-2026.10-public/src/coupling/mo_atmo_wave_coupling.f90?ref_type=tags
[yac-example]: https://gitlab.dkrz.de/dkrz-sw/yac/-/tree/v3.22.0/examples/coupling_layer?ref_type=tags
[yac-example-atm-model]: https://gitlab.dkrz.de/dkrz-sw/yac/-/blob/v3.22.0/examples/coupling_layer/atmosphere/model/model.F90?ref_type=tags
[yac-example-design]: https://gitlab.dkrz.de/dkrz-sw/yac/-/blob/v3.22.0/examples/coupling_layer/DESIGN.md?ref_type=tags
[yac-example-radiation]: https://gitlab.dkrz.de/dkrz-sw/yac/-/tree/v3.22.0/examples/coupling_layer/radiation/coupling?ref_type=tags
[yac-example-river]: https://gitlab.dkrz.de/dkrz-sw/yac/-/tree/v3.22.0/examples/coupling_layer/river/coupling?ref_type=tags
[yac-gpu]: https://gitlab.dkrz.de/YAC/YAC-dev/-/work_items/169
[yac-guide]: https://gitlab.dkrz.de/dkrz-sw/yac/-/blob/v3.22.0/doc/src/coupling_interface_design.dox?ref_type=tags
