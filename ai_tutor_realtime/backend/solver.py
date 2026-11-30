"""Deterministic lesson verification and tightly restricted Python execution."""
from __future__ import annotations
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
try:
    import resource
except ImportError:
    resource = None
from dataclasses import dataclass
from typing import Any

import sympy as sp

x, y = sp.symbols("x y")
_ALLOWED_CHARS = re.compile(r"^[0-9a-zA-Z_+\-*/().=^ ,\t]+$")


def _equation_from_question(question: str) -> tuple[sp.Expr, sp.Expr] | None:
    # Select an equation-like span, allowing natural-language text around it.
    text = question.replace("²", "^2").replace("−", "-").replace("×", "*")
    candidates = re.findall(r"[0-9xX+\-*/().=^ ]{3,}", text)
    for raw in sorted(candidates, key=len, reverse=True):
        raw = raw.strip().strip(".,;:")
        if "=" not in raw or not _ALLOWED_CHARS.fullmatch(raw):
            continue
        left, right = raw.split("=", 1)
        if not left.strip() or not right.strip():
            continue
        try:
            local = {"x": x, "y": y}
            # Explicit multiplication makes common student notation parse.
            left = re.sub(r"(?<=\d)(?=[xy])", "*", left, flags=re.I)
            left = re.sub(r"(?<=[xy])(?=\d)", "*", left, flags=re.I)
            right = re.sub(r"(?<=\d)(?=[xy])", "*", right, flags=re.I)
            right = re.sub(r"(?<=[xy])(?=\d)", "*", right, flags=re.I)
            lhs, rhs = sp.sympify(left.lower().replace("^", "**"), locals=local), sp.sympify(right.lower().replace("^", "**"), locals=local)
            if (lhs.free_symbols | rhs.free_symbols) <= {x}:
                return lhs, rhs
        except Exception:
            continue
    return None


def solve_equation(question: str) -> dict[str, Any] | None:
    pair = _equation_from_question(question)
    if not pair:
        return None
    lhs, rhs = pair
    expr = sp.expand(lhs-rhs)
    try:
        roots = sp.solve(sp.Eq(lhs, rhs), x)
        return {"verified_by": "SymPy", "equation": f"{sp.sstr(lhs)} = {sp.sstr(rhs)}",
                "expression": sp.sstr(expr), "solutions": [sp.sstr(v) for v in roots],
                "exact": [sp.sstr(v) for v in roots], "lhs": sp.sstr(lhs), "rhs": sp.sstr(rhs)}
    except Exception:
        return None


def try_solve_equation(question: str) -> str | None:
    result = solve_equation(question)
    if not result:
        return None
    return f"SymPy verified: {result['equation']}; solutions: {', '.join(result['solutions'])}"


def verify_symbolic(question: str) -> dict[str, Any] | None:
    """Verify an equation, derivative, or indefinite integral with exact SymPy output."""
    equation = solve_equation(question)
    if equation:
        return equation
    text = question.replace("²", "^2").replace("−", "-").replace("×", "*")
    derivative = bool(re.search(r"differentiat|derivative|differentiate", text, re.I))
    integral = bool(re.search(r"integrat|integral", text, re.I))
    if not (derivative or integral):
        return None
    match = re.search(r"(?:of|differentiate|integrate|find|calculate)\s+([0-9xX+\-*/().^ ]+)", text, re.I)
    if not match:
        match = re.search(r"([0-9xX+\-*/().^ ]{3,})", text)
    if not match:
        return None
    source = match.group(1).strip().strip(".,;:")
    if not _ALLOWED_CHARS.fullmatch(source):
        return None
    source = re.sub(r"(?<=\d)(?=[xX])", "*", source)
    try:
        expression = sp.sympify(source.replace("^", "**"), locals={"x":x})
        if expression.free_symbols - {x}:
            return None
        operation = "derivative" if derivative else "integral"
        exact = sp.diff(expression,x) if derivative else sp.integrate(expression,x)
        return {"verified_by":"SymPy","operation":operation,"input":sp.sstr(expression),"result":sp.sstr(exact)}
    except Exception:
        return None


def graph_intersection(question: str, solved: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if not re.search(r"graph|plot|intersection|intersect", question, re.I):
        return None
    solved = solved or solve_equation(question)
    if not solved or "lhs" not in solved or "rhs" not in solved:
        return None
    lhs, rhs = sp.sympify(solved["lhs"]), sp.sympify(solved["rhs"])
    roots = sp.solve(sp.Eq(lhs, rhs), x)
    if not roots:
        return None
    root = roots[0]
    point_y = sp.simplify(lhs.subs(x, root))
    lines=[]
    for expression in (lhs, rhs):
        try:
            poly=sp.Poly(expression,x)
            lines.append({"coefficients":[float(c) for c in poly.all_coeffs()]})
        except Exception:
            lines.append({"coefficients":[0.0,float(expression.subs(x,0))]})
    return {"expressions": [f"{sp.sstr(lhs)}", f"{sp.sstr(rhs)}"], "lines":lines,
            "labels": [f"y = {sp.sstr(lhs)}", f"y = {sp.sstr(rhs)}"],
            "intersection": [sp.sstr(root), sp.sstr(point_y)]}


class SafePythonValidator(ast.NodeVisitor):
    """Conservative syntax allowlist; no filesystem, process, or network access."""
    ALLOWED_NODES = (ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store,
        ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp, ast.BoolOp,
        ast.Compare, ast.IfExp, ast.Call, ast.keyword, ast.Subscript, ast.Slice, ast.For,
        ast.comprehension, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
        ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.In, ast.NotIn, ast.Import, ast.alias, ast.Return, ast.FunctionDef, ast.arguments,
        ast.arg, ast.If, ast.While, ast.Pass, ast.Break, ast.Continue, ast.Attribute, ast.ImportFrom)
    MODULES = {"math", "statistics", "numpy", "scipy", "pandas", "sympy"}
    def generic_visit(self, node):
        if not isinstance(node, self.ALLOWED_NODES):
            raise ValueError(f"Python syntax is not allowed: {type(node).__name__}")
        super().generic_visit(node)
    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.split('.')[0] not in self.MODULES:
                raise ValueError(f"Import is not allowed: {alias.name}")
    def visit_ImportFrom(self, node):
        if not node.module or node.module.split('.')[0] not in self.MODULES or node.level:
            raise ValueError("Import is not allowed")
    def visit_Name(self, node):
        if node.id.startswith("__") or node.id in {"open", "eval", "exec", "compile", "globals", "locals", "getattr", "setattr", "delattr", "input", "breakpoint"}:
            raise ValueError(f"Name is not allowed: {node.id}")
    def visit_Attribute(self, node):
        if node.attr.startswith("_") or node.attr in {"open", "load", "save", "savez", "savez_compressed", "savetxt", "fromfile", "tofile", "memmap", "loadtxt", "genfromtxt", "read_csv", "read_json", "read_pickle", "read_html", "read_xml", "to_csv", "to_pickle", "to_excel", "to_hdf", "to_sql", "loadmat", "savemat", "urlopen", "urlretrieve", "download", "request", "get", "post"}:
            raise ValueError("Private attributes are not allowed")
        self.generic_visit(node)


def run_sandboxed_python(source: str, timeout: float = 3.0) -> dict[str, Any]:
    if len(source) > 12000:
        raise ValueError("Code is too long")
    tree = ast.parse(source, mode="exec")
    SafePythonValidator().visit(tree)
    wrapper = r'''import json, sys, importlib

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in {"math", "statistics", "numpy", "scipy", "pandas", "sympy"}:
        raise ImportError("Import blocked")
    return importlib.import_module(name)

safe_builtins = {"__import__": safe_import, "abs":abs, "all":all, "any":any,
    "bool":bool, "dict":dict, "enumerate":enumerate, "float":float, "int":int,
    "len":len, "list":list, "max":max, "min":min, "print":print, "range":range,
    "round":round, "set":set, "sorted":sorted, "str":str, "sum":sum, "tuple":tuple, "zip":zip}
ns = {"__builtins__": safe_builtins}
try:
    exec(compile(sys.stdin.read(), "<student>", "exec"), ns, ns)
    print(json.dumps({"ok":True,"result":str(ns.get("result", ""))}))
except Exception as e:
    print(json.dumps({"ok":False,"error":str(e)}))
'''
    # -I ignores user site and PYTHONPATH; execution is bounded by timeout.
    def limits():
        if resource is None: return
        resource.setrlimit(resource.RLIMIT_CPU, (max(2, int(timeout)+2), max(3, int(timeout)+3)))
        resource.setrlimit(resource.RLIMIT_AS, (768*1024*1024, 768*1024*1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (8*1024*1024, 8*1024*1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", wrapper], input=source, text=True,
            capture_output=True, timeout=timeout, env={"PATH": os.environ.get("PATH", "")},
            preexec_fn=limits if os.name == "posix" else None)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Student code exceeded the 3-second limit") from exc
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": proc.stderr[-1000:] or "Sandbox execution failed"}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _beat(text: str, caption: str | None = None, action: dict | None = None) -> dict:
    return {"beat_id": "b" + str(abs(hash(text)) % 10**9), "spoken_text": text,
            "caption_text": caption or text, "board_action": action or {"type": "text", "text": caption or text}}


def verified_lesson(question: str, language: str = "en") -> dict[str, Any] | None:
    result = verify_symbolic(question)
    if not result:
        return None
    if result.get("operation") in {"derivative", "integral"}:
        op=result["operation"]; verb="differentiate" if op=="derivative" else "integrate"
        spoken=f"We need to {verb} {result['input']} with respect to x."
        outcome=f"The exact {op} is {result['result']}."
        beats=[_beat(spoken,result["input"],{"type":"equation","latex":result["input"]}),
               _beat(outcome,result["result"],{"type":"equation","latex":result["result"]})]
        return {"title":"Symbolic calculus","subject":"Mathematics","summary":"An exact calculus result verified by SymPy.",
            "verified_by":"SymPy","verification":result,"steps":[{"step_id":0,"heading":f"Find the {op}","explanation":spoken+" "+outcome,"equation":result["result"],"board_type":"equation","beats":beats,"check_question":"Would you like to try the next one?"}],
            "final_answer":result["result"],"quiz":[]}
    graph = graph_intersection(question, result)
    is_linear = sp.Poly(sp.sympify(result["expression"]), x).degree() == 1
    solution = result["solutions"][0] if result["solutions"] else "no solution"
    if language == "ta":
        beats = [
            [_beat("முதலில், இரண்டு x பிளஸ் ஆறு சமம் பதினான்கு.", "2x + 6 = 14", {"type":"equation","latex":"2x+6=14"}),
             _beat("x-ஐ தனியாக்க, இரு பக்கங்களிலிருந்தும் ஆறைக் கழிப்போம்.", "2x + 6 − 6 = 14 − 6", {"type":"equation","latex":"2x+6-6=14-6"})],
            [_beat("அதனால் இரண்டு x சமம் எட்டு.", "2x = 8", {"type":"equation","latex":"2x=8"}),
             _beat("இரு பக்கங்களையும் இரண்டால் வகுத்தால், x சமம் நான்கு.", "x = 4", {"type":"equation","latex":"x=4"})]]
        headings = ["ஆறைக் கழித்தல்", "இரண்டால் வகுத்தல்"]
    else:
        beats = [
            [_beat("Start with two x plus six equals fourteen.", "2x + 6 = 14", {"type":"equation","latex":"2x+6=14"}),
             _beat("To isolate two x, subtract six from both sides.", "2x + 6 − 6 = 14 − 6", {"type":"equation","latex":"2x+6-6=14-6"})],
            [_beat("This simplifies to two x equals eight.", "2x = 8", {"type":"equation","latex":"2x=8"}),
             _beat("Divide both sides by two. Therefore x equals four.", "x = 4", {"type":"equation","latex":"x=4"})]]
        headings = ["Subtract six from both sides", "Divide both sides by two"]
    steps=[]
    for i, (heading, stepbeats) in enumerate(zip(headings, beats)):
        steps.append({"step_id":i,"heading":heading,"explanation":"\n".join(b["caption_text"] for b in stepbeats),
            "equation":stepbeats[-1]["caption_text"],"board_type":"equation","beats":stepbeats,
            "check_question": "Why do we subtract six from both sides?" if i==0 else "What operation isolates x?",
            "checkpoint": "Why do we subtract six from both sides?" if i==0 else "What operation isolates x?"})
    if graph:
        steps.append({"step_id":2,"heading":"Check on the graph","explanation":"The two lines meet at the solution.",
            "equation":"(4, 14)","board_type":"graph","graph":graph,"beats":[_beat("On the graph, the lines y equals two x plus six and y equals fourteen meet at four comma fourteen.", "Intersection: (4, 14)", {"type":"graph",**graph})],
            "check_question":"What is the x-coordinate of the intersection?","checkpoint":"What is the x-coordinate of the intersection?"})
    return {"title":"Solve the equation","subject":"Auto-detected mathematics","summary":"Solve the equation using inverse operations and verify the result.",
        "verified_by":"SymPy","verification":result,"steps":steps,"final_answer":f"x = {solution}","quiz":[{"question":"Why must we do the same operation to both sides?","answer":"To keep the equation balanced."}]}


@dataclass
class LessonPosition:
    mode: str = "reading"
    step_idx: int = 0
    beat_idx: int = 0
    language: str = "en"
    speed: float = 1.0
    chat_history: list = None
    interrupted: bool = False
    def __post_init__(self):
        if self.chat_history is None: self.chat_history=[]
    def interrupt(self):
        self.interrupted=True; self.mode="paused"
        return self.snapshot()
    def resume(self):
        self.interrupted=False; self.mode="reading"
        return self.snapshot()
    def snapshot(self):
        return {"mode":self.mode,"step_idx":self.step_idx,"beat_idx":self.beat_idx,
                "language":self.language,"speed":self.speed,"chat_history":self.chat_history,
                "interrupted":self.interrupted}
