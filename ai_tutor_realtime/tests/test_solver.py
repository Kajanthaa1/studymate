import ast
import pytest
import sympy as sp

from backend.solver import (graph_intersection, run_sandboxed_python, solve_equation, verify_symbolic,
                            try_solve_equation, verified_lesson)


def test_linear_equation_exact_solution():
    result = solve_equation("Solve 2x + 6 = 14 and show it on a graph")
    assert result and result["solutions"] == ["4"]
    assert sp.solve(sp.Eq(2*sp.Symbol('x')+6, 14))[0] == 4
    assert "4" in try_solve_equation("2x + 6 = 14")


def test_graph_expressions_and_intersection():
    graph = graph_intersection("Solve 2x + 6 = 14 and show it on a graph")
    assert graph["expressions"] == ["2*x + 6", "14"]
    assert graph["intersection"] == ["4", "14"]
    assert graph["lines"][0]["coefficients"] == [2.0, 6.0]


def test_verified_lesson_has_beat_contract():
    lesson = verified_lesson("Solve 2x + 6 = 14 and show it on a graph")
    assert lesson["verified_by"] == "SymPy"
    assert lesson["final_answer"] == "x = 4"
    for step in lesson["steps"]:
        assert step["beats"] and step["check_question"]
        for beat in step["beats"]:
            assert {"beat_id", "spoken_text", "caption_text", "board_action"} <= beat.keys()


def test_quadratic_roots_are_found():
    result = try_solve_equation("Solve x^2 + 4x + 3 = 0")
    assert result is not None
    assert "-3" in result and "-1" in result


def test_sandbox_math_and_statistics():
    result = run_sandboxed_python("import math, statistics\nresult = (math.sqrt(81), statistics.mean([2, 4, 6]))")
    assert result["ok"] and "(9.0, 4)" in result["result"]


def test_sandbox_blocks_file_and_network_access():
    with pytest.raises(ValueError):
        run_sandboxed_python("open('/tmp/pwned', 'w').write('x')")
    with pytest.raises(ValueError):
        run_sandboxed_python("import os\nresult = os.listdir('/')")
    with pytest.raises(ValueError):
        run_sandboxed_python("import numpy as np\nnp.load('/tmp/secret.npy')")
    with pytest.raises(ValueError):
        run_sandboxed_python("import urllib.request")


def test_sandbox_timeout():
    with pytest.raises(TimeoutError):
        run_sandboxed_python("while True: pass")


def test_sympy_derivative_and_integral():
    derivative = verify_symbolic("Find the derivative of x^3 + 2x")
    integral = verify_symbolic("Find the integral of 3x^2")
    assert derivative["result"] == "3*x**2 + 2"
    assert integral["result"] == "x**3"
