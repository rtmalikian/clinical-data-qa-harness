import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from clinical_data_qa.etl import generate_source, load_warehouse, open_warehouse  # noqa: E402


@pytest.fixture(scope="module")
def defected():
    con = open_warehouse()
    defects = load_warehouse(con, generate_source(), inject_defects=True)
    return con, defects


@pytest.fixture(scope="module")
def clean():
    con = open_warehouse()
    defects = load_warehouse(con, generate_source(), inject_defects=False)
    return con, defects
