"""conftest.py - Pytest configuration and shared fixtures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def pytest_configure(config):
    """Train model and pre-load it before any tests run."""
    import subprocess

    if not Path("model/model.pkl").exists():
        subprocess.run([sys.executable, "model/train.py"], check=True)

    # Load model into the module-level cache
    from app import model as model_module
    model_module.load_model()

    # Set the readiness flag so /health/ready returns 200 in tests
    # (normally set by the lifespan startup handler)
    import app.main as main_module
    main_module._model_ready = True
