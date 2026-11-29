"""Un serveur Prefect temporaire pour toute la session de tests."""

import pytest
from prefect.testing.utilities import prefect_test_harness


@pytest.fixture(autouse=True, scope="session")
def prefect_server():
    with prefect_test_harness():
        yield
