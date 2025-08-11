
from src.utils.io import project_root

def test_project_root_exists():
    assert project_root().exists()
