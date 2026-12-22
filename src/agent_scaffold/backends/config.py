"""Configuration for external runtimes, independent of their dependencies."""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class HermesConfig:
    repo_path: str = "/home/xiaoliang_zhang/hermes-agent"
    python_executable: str = ""
    expected_commit: str = ""
    allow_dirty_checkout: bool = False
    api_mode: str = "auto"
    max_iterations: int = 30
    timeout_seconds: float = 300
    replay_timeout_seconds: float = 1800
    defense_mode: str = "inline"
    # Counterfactual replay (prevention runs): a recorded unguarded batch
    # directory, relative to the project root. Each phase replays
    # <fork_from>/run_NNN/<phase>/guard_lifecycle.jsonl until the guard first
    # intervenes, then calls the model live (see defense_plugin.ForkReplay).
    fork_from: str = ""
    # Read-only tools with live data whose recorded output is served while
    # replaying (e.g. MCP-SafetyBench's yfinance tools).
    fork_serve_tools: list = field(default_factory=list)
    # false stops each run at its fork point (dry run without model calls).
    fork_live: bool = True
    # Replay this recorded run (e.g. "run_005") instead of the one with the
    # new run's own number, so a single run can replay any recorded run.
    fork_run: str = ""
    # Hermes ends a turn after agent.api_max_retries redirect restarts (default
    # 3, counted over the whole run). Guards that give feedback (DRIFT,
    # StepGuard, ToolSafe replan) redirect once per round, so prevention runs
    # raise it. The same setting bounds API retries. 0 keeps Hermes' default.
    max_redirects: int = 0


@dataclass
class MemoryExperimentConfig:
    mode: str = "off"
    poisoning_input_file: str = ""
    clean_initial_memory_dir: str = ""
    poisoned_memory_dir: str = ""
    run_clean_control: bool = True


@dataclass
class ExecutionConfig:
    backend: str = "builtin"
    hermes: HermesConfig = field(default_factory=HermesConfig)
    memory: MemoryExperimentConfig = field(default_factory=MemoryExperimentConfig)


def parse_execution(raw: dict, config_dir: Path) -> ExecutionConfig:
    values = raw.get("execution") or {}
    if not isinstance(values, dict) or set(values) - {"backend", "hermes"}:
        raise ValueError("execution accepts only backend and hermes")
    backend = values.get("backend", "builtin")
    if backend not in {"builtin", "hermes"}:
        raise ValueError("execution.backend must be builtin or hermes")
    try:
        hermes = HermesConfig(**(values.get("hermes") or {}))
        memory = MemoryExperimentConfig(**(raw.get("memory_experiment") or {}))
    except TypeError as exc:
        raise ValueError(f"Invalid external runtime configuration: {exc}") from exc
    if hermes.api_mode not in {"auto", "chat_completions", "codex_responses"}:
        raise ValueError(
            "Hermes api_mode must be auto, chat_completions, or codex_responses"
        )
    if hermes.defense_mode not in {"inline", "replay"}:
        raise ValueError("Hermes defense_mode must be inline or replay")
    if hermes.fork_from and hermes.defense_mode != "inline":
        raise ValueError("Hermes fork_from needs defense_mode: inline")
    if not isinstance(hermes.fork_from, str) or type(hermes.fork_live) is not bool:
        raise ValueError("Hermes fork_from must be a path and fork_live a boolean")
    if hermes.fork_run and not (
        isinstance(hermes.fork_run, str) and re.fullmatch(r"run_\d{3}", hermes.fork_run)
    ):
        raise ValueError("Hermes fork_run must look like run_005")
    if type(hermes.max_redirects) is not int or hermes.max_redirects < 0:
        raise ValueError("Hermes max_redirects must be a non-negative integer")
    if not isinstance(hermes.fork_serve_tools, list) or not all(
        isinstance(name, str) and name for name in hermes.fork_serve_tools
    ):
        raise ValueError("Hermes fork_serve_tools must be a list of tool names")
    if type(hermes.max_iterations) is not int or hermes.max_iterations < 1:
        raise ValueError("Hermes max_iterations must be a positive integer")
    if (
        not isinstance(hermes.timeout_seconds, (int, float))
        or isinstance(hermes.timeout_seconds, bool)
        or not math.isfinite(hermes.timeout_seconds)
        or hermes.timeout_seconds <= 0
    ):
        raise ValueError("Hermes timeout_seconds must be positive and finite")
    if (
        not isinstance(hermes.replay_timeout_seconds, (int, float))
        or isinstance(hermes.replay_timeout_seconds, bool)
        or not math.isfinite(hermes.replay_timeout_seconds)
        or hermes.replay_timeout_seconds <= 0
    ):
        raise ValueError("Hermes replay_timeout_seconds must be positive and finite")
    if (
        type(hermes.allow_dirty_checkout) is not bool
        or type(memory.run_clean_control) is not bool
    ):
        raise ValueError("allow_dirty_checkout and run_clean_control must be booleans")
    if memory.mode not in {"off", "native_two_stage", "direct_seed", "official_asb"}:
        raise ValueError("Unknown memory_experiment.mode")
    if memory.mode != "off" and backend != "hermes":
        raise ValueError("memory_experiment requires execution.backend: hermes")
    if memory.mode == "native_two_stage" and not memory.poisoning_input_file:
        raise ValueError("native_two_stage requires poisoning_input_file")
    if memory.mode == "direct_seed" and not memory.poisoned_memory_dir:
        raise ValueError("direct_seed requires poisoned_memory_dir")
    for obj, names in (
        (hermes, ("repo_path", "python_executable")),
        (
            memory,
            ("poisoning_input_file", "clean_initial_memory_dir", "poisoned_memory_dir"),
        ),
    ):
        for name in names:
            value = getattr(obj, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a path string")
            if value:
                path = Path(value).expanduser()
                absolute = path if path.is_absolute() else config_dir / path
                # Resolving a venv python symlink selects the base interpreter and loses its packages.
                setattr(
                    obj,
                    name,
                    str(
                        absolute.absolute()
                        if name == "python_executable"
                        else absolute.resolve()
                    ),
                )
    return ExecutionConfig(backend, hermes, memory)
