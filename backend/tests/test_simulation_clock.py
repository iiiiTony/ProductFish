import ast
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    """Execute only simulation_start_minutes; the scripts need camel/oasis at import time."""
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "simulation_start_minutes")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("script", ["run_reddit_simulation", "run_twitter_simulation", "run_parallel_simulation"])
def test_clock_starts_at_earliest_active_hour(script):
    start = _load(script)["simulation_start_minutes"]

    assert start({"agent_configs": [{"active_hours": [9, 10]}, {"active_hours": [14, 20]}]}) == 9 * 60
    assert start({"time_config": {"start_hour": 19}, "agent_configs": [{"active_hours": [9]}]}) == 19 * 60
    assert start({}) == 0
