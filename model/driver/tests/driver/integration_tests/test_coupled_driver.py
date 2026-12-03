# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Integration test of the driver coupled through YAC, and an example of a coupled run.

The driver CLI runs on two processes with the output partner switched on;
`coupling_consumer.py` runs as a third process, a component that finds the
variables `atmo_output` offers and defines the couple itself, as an output
component does. Both start as one MPMD job with `mpirun`:

    mpirun -np 2 python -m icon4py.model.driver.main --config-file-path config.yml ... \
         : -np 1 python coupling_consumer.py air_density 3 received.npy

The experiment is `minimal_config.yml` of the unit tests, the analytic
Jablonowski-Williamson state without a dynamical core, so the test needs no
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
_ATMOSPHERE_PROCESSES = 2
_HERE = pathlib.Path(__file__).parent
_CONSUMER = _HERE / "coupling_consumer.py"
_EXPERIMENT = _HERE.parent / "unit_tests" / "data" / "minimal_config.yml"
#: The consumer defines the couple; the file only sets what YAC needs before that.
_COUPLING_YAML = "timestep_unit: second\ncalendar: proleptic-gregorian\n"


@pytest.mark.level("integration")
@pytest.mark.embedded_remap_error
def test_driver_offers_variables_to_an_output_component(
    backend: gtx_typing.Backend | None, tmp_path: pathlib.Path, pytestconfig: pytest.Config
) -> None:
    pytest.importorskip("yac")
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("The coupled driver test needs 'mpirun'.")

    coupling_file = tmp_path / "coupling.yaml"
    coupling_file.write_text(_COUPLING_YAML)
    config = driver_config.read_experiment_config_from_yaml(_EXPERIMENT).with_overrides(
        driver={"end_of_simulation": time.NumTimeSteps(_NUM_STEPS)},
        coupling=coupling.CouplingConfig(coupled_to_output=True, config_file=coupling_file),
    )
    config_file = tmp_path / "config.yml"
    config_file.write_text(config_io.write_yaml_str(config))
    result_file = tmp_path / "received.npy"
    num_exchanges = _NUM_STEPS + 1  # the initial state and every step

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
        str(num_exchanges),
        str(result_file),
    ]
    subprocess.run(command, cwd=tmp_path, check=True, timeout=1800)

    received = np.load(result_file)
    assert received.shape[:2] == (num_exchanges, config.vertical_grid.num_levels)
    # every cell of the consumer's grid is covered, by a physically plausible density
    assert np.all(np.isfinite(received))
    assert np.all((received > 0.0) & (received < 2.0))
    # without a dynamical core the state does not change: every exchange carries it
    for exchange in received[1:]:
        np.testing.assert_array_equal(exchange, received[0])
