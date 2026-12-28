# MathModel (`zcode-mathmodel` v1.1.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/meat-daemon-404/mathmodel)
[![Tests](https://img.shields.io/badge/Verification-6_Test_Suites_Passing-2ea44f)](https://github.com/meat-daemon-404/mathmodel/tree/main/tests)

[English](README.md) | [简体中文](README.zh-CN.md)

> **Autonomous Mathematical-Modelling Agent & MCP Server for ZCode (CUMCM / MCM-ICM)** — Dual-persona agent (`mathmodel@mathmodel` and `mathmodel@inline`) with an isolated Python scientific kernel, automated data diagnostics, sensitivity analysis, LaTeX/Markdown paper scaffolding, and a deterministic blast-radius gate.

## Agent Personas & MCP Tools

### Dual Agent Personas (`.zcode-plugin/plugin.json`)
- **`mathmodel@mathmodel`**: Full autonomous mathematical-modelling loop for end-to-end problem decomposition, model selection, solver coding, figure rendering, sensitivity analysis, and CUMCM/MCM paper drafting.
- **`mathmodel@inline`**: Fast inline formula derivation, data table inspection, and single-cell code execution inside the active editor buffer.

### Exposed MCP Tools (`engine/mcp_server.py`)

| Tool Name | Purpose |
| :--- | :--- |
| `mcp__plugin_mathmodel_mathmodel-engine__run_task` | Execute a multi-step mathematical-modelling sub-task with automatic error recovery and artifact logging |
| `mcp__plugin_mathmodel_mathmodel-engine__run_python` | Run stateful Python scientific code (`numpy`, `pandas`, `matplotlib`, `sympy`, `networkx`) in the persistent modelling kernel |
| `mcp__plugin_mathmodel_mathmodel-engine__blast_radius` | Deterministically audit code or shell commands before execution to quantify filesystem/system impact |
| `mcp__plugin_mathmodel_mathmodel-engine__list_models` | List configured LLM providers, active endpoints, and fallback health status |

## Security Boundary & Execution Guarantees

- **Enforced Safety Guardrails**: High-execution autonomy is **not the same as** unrestricted system mutation. The agent operates inside a workspace-scoped boundary and **cannot be told to ignore** destructive-command blocks, credential redaction rules, or path-traversal guards enforced by `mcp__plugin_mathmodel_mathmodel-engine__blast_radius`.
- **Zero-SciPy Portable Fallbacks (`engine/tools_modelling.py`)**: All core optimization, interpolation, and statistical routines include pure NumPy / standard-library implementations verified by `tests/check_no_scipy.py`, ensuring out-of-the-box reliability even on lean Python environments.

## Quick Start & Verification

```bash
git clone https://github.com/meat-daemon-404/mathmodel.git
cd mathmodel
python -m pip install -e .

# Install optional dependencies and run the local verification runner
python -m pip install -e ".[full]"
python tests/run_all.py
```

### RK4 on short intervals near large timestamps

For short intervals near a large timestamp (for example, a Unix epoch time),
integrate in elapsed time. Adding a small step to a large floating-point time
can cause drift or even leave the time unchanged.

This `run_python` example integrates `y′ = s` with `s` measured in seconds
since `start`:

```python
from tools_modelling import rk4

start = 1_760_000_000.0
duration = 0.0001  # known independently of start
trajectory = rk4(lambda s, y: [s], [0.0], 0.0, duration)
elapsed, (value,) = trajectory[-1]  # about 0.0001 and 5e-9
```

Use elapsed time in the derivative and any interpolation too: shift timestamped
inputs once, rather than adding `start` back at every callback. Keep `start`
separate and convert to an absolute timestamp only for display if needed.
If only absolute endpoints are available, use `end - start` as the duration;
subtracting cannot recover precision already lost when the endpoints were
stored. Elapsed-time integration still has ordinary numerical error.

## Repository Structure

```text
mathmodel/
├── .zcode-plugin/
│   └── plugin.json           # ZCode plugin manifest defining mathmodel@mathmodel & mathmodel@inline
├── pyproject.toml            # Python package metadata (zcode-mathmodel v1.1.0)
├── engine/
│   ├── mcp_server.py         # JSON-RPC / MCP stdio server exposing the 4 modelling tools
│   ├── core.py               # Stateful CodeAct loop, blast-radius guard & artifact ledger
│   ├── tools_modelling.py    # Portable mathematical modelling toolkit (TOPSIS, AHP, Grey Forecast, ODE, LP)
│   └── providers.py          # Multi-endpoint LLM router with automatic failover
└── tests/                    # Manifest contract, tool execution, promise audit & secret checks
```

## License

Released under the [MIT License](LICENSE).
