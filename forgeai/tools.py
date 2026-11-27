"""Tool registry + automatic selection."""
import ast, json, operator, re, urllib.parse, urllib.request
from datetime import date

REGISTRY = {
    "csv_lookup": "Exact row lookup in a CSV catalogue (parts, prices, suppliers).",
    "calculator": "Safe arithmetic evaluator for totals, costs, conversions.",
    "current_date": "Returns today's date for deadline / expiry questions.",
    "weather_api": "Open-Meteo public weather API (keyless) for a named city.",
}
RULES = {
    "calculator": (r"\b(calculate|calculation|total|cost|costs|estimate|quote|price|budget|sum|convert)\b", "brief mentions numeric/cost computation"),
    "current_date": (r"\b(today|deadline|expir\w*|due date|current date|days until|how long until)\b", "brief mentions date-dependent questions"),
    "weather_api": (r"\b(weather|forecast|temperature|rain|storm|sea state)\b", "brief mentions weather"),
}


def select_tools(brief, docs):
    sel = []
    if any(d["kind"] == "csv" for d in docs):
        sel.append({"name": "csv_lookup", "reason": "knowledge folder contains a CSV catalogue"})
    for name, (pat, why) in RULES.items():
        if re.search(pat, brief, re.I):
            sel.append({"name": name, "reason": why})
    return sel


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expr):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr.replace("x", "*").replace("×", "*"), mode="eval").body)


def current_date():
    return date.today().isoformat()


def weather(city):
    g = json.loads(urllib.request.urlopen("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + urllib.parse.quote(city), timeout=8).read())
    r = g["results"][0]
    w = json.loads(urllib.request.urlopen(f"https://api.open-meteo.com/v1/forecast?latitude={r['latitude']}&longitude={r['longitude']}&current_weather=true", timeout=8).read())
    return f"{r['name']}: {w['current_weather']['temperature']} C, wind {w['current_weather']['windspeed']} km/h"
