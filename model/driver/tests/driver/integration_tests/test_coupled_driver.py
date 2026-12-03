# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Integration tests of the driver coupled through YAC, and an example of a coupled run.

The driver CLI runs on two processes with the output partner switched on;
`coupling_consumer.py` runs as a third process, a component that finds the
variables `atmo_output` offers and defines the couple itself, as an output
component does. Both start as one MPMD job with `mpirun`:

    mpirun -np 2 python -m icon4py.model.driver.main --config-file-path config.yml ... \
         : -np 1 python coupling_consumer.py air_density 3 received.npy

The experiment is `minimal_config.yml` of the unit tests, the analytic
Jablonowski-Williamson state without a dynamical core, so the tests need no
experiment data: only YAC, MPI and the R02B04 grid.
"""

import pathlib
import shutil
import subprocess
import sys

import gt4py.next.typing as gtx_typing
import numpy as np
import pytest

from icon4py.model.common import model_backends, time
from icon4py.model.common.config import config_io
from icon4py.model.driver import config as driver_config
from icon4py.model.driver.coupling import coupling
from icon4py.model.testing import definitions as test_defs, grid_utils
from icon4py.model.testing.fixtures import backend, backend_like


_NUM_STEPS = 2
_NUM_EXCHANGES = _NUM_STEPS + 1  # the initial state and every step
_ATMOSPHERE_PROCESSES = 2
_HERE = pathlib.Path(__file__).parent
_CONSUMER = _HERE / "coupling_consumer.py"
_EXPERIMENT = _HERE.parent / "unit_tests" / "data" / "minimal_config.yml"
#: The consumer defines the couple; the file only sets what YAC needs before that.
_COUPLING_YAML = "timestep_unit: second\ncalendar: proleptic-gregorian\n"


def _coupled_run(
    tmp_path: pathlib.Path,
    pytestconfig: pytest.Config,
    *,
    timeout: float,
    coupled_to_output: bool = False,
    coupled_to_ocean: bool = False,
) -> subprocess.CompletedProcess[str]:
    """
    Run the driver and the consumer as one `mpirun` job.

    The consumer saves what it receives to 'received.npy'.
    """
    pytest.importorskip("yac")
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("The coupled driver tests need 'mpirun'.")

    coupling_file = tmp_path / "coupling.yaml"
    coupling_file.write_text(_COUPLING_YAML)
    config = driver_config.read_experiment_config_from_yaml(_EXPERIMENT).with_overrides(
        driver={"end_of_simulation": time.NumTimeSteps(_NUM_STEPS)},
        coupling=coupling.CouplingConfig(
            coupled_to_output=coupled_to_output,
            coupled_to_ocean=coupled_to_ocean,
            config_file=coupling_file,
        ),
    )
    config_file = tmp_path / "config.yml"
    config_file.write_text(config_io.write_yaml_str(config))

    command = [
        mpirun,
        "-np",
        str(_ATMOSPHERE_PROCESSES),
        sys.executable,
        "-m",
        "icon4py.model.driver.main",
        "--grid-file-path",
        str(grid_utils._download_grid_file(test_defs.Grids.R02B04_GLOBAL)),
        "--config-file-path",
        str(config_file),
        "--icon4py-backend",
        pytestconfig.getoption("backend", model_backends.DEFAULT_BACKEND),
        ":",
        "-np",
        "1",
        sys.executable,
        str(_CONSUMER),
        "air_density",
        str(_NUM_EXCHANGES),
        str(tmp_path / "received.npy"),
    ]
    return subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=timeout, check=False
    )


@pytest.mark.level("integration")
@pytest.mark.embedded_remap_error
def test_driver_offers_variables_to_an_output_component(
    backend: gtx_typing.Backend | None, tmp_path: pathlib.Path, pytestconfig: pytest.Config
) -> None:
    result = _coupled_run(tmp_path, pytestconfig, timeout=1800, coupled_to_output=True)
    assert result.returncode == 0, result.stdout + result.stderr

    received = np.load(tmp_path / "received.npy")
    num_levels = driver_config.read_experiment_config_from_yaml(
        _EXPERIMENT
    ).vertical_grid.num_levels
    assert received.shape[:2] == (_NUM_EXCHANGES, num_levels)
    # every cell of the consumer's grid is covered, by a physically plausible density
    assert np.all(np.isfinite(received))
    assert np.all((received > 0.0) & (received < 2.0))
    # without a dynamical core the state does not change: every exchange carries it
    for exchange in received[1:]:
        np.testing.assert_array_equal(exchange, received[0])


@pytest.mark.level("integration")
def test_an_error_in_the_atmosphere_ends_the_coupled_run(
    tmp_path: pathlib.Path, pytestconfig: pytest.Config
) -> None:
    """
    The ocean stub raises when the coupling starts; the consumer then waits in YAC.

    The run has to end with the error instead of the consumer waiting forever.
    """
    result = _coupled_run(tmp_path, pytestconfig, timeout=300, coupled_to_ocean=True)
    assert result.returncode != 0
    assert "coupling to the ocean is not implemented yet" in result.stdout + result.stderr
    assert not (tmp_path / "received.npy").exists()
