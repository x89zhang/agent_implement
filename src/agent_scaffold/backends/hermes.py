"""Hermes backend orchestration. No project agent graph is used."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import yaml

from ..agentdojo_adapter import config_file_snapshot, redact_config_snapshot
from .benchmark import BenchmarkService
from .guards import GUARDS
from .memory import copy_memory, manifest
from .skills import stage_skills


def dump(path: Path, value, redact: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            redact_config_snapshot(value) if redact else value,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def print_evaluation(name: str, evaluation: dict) -> None:
    """Match the builtin runner concise benchmark evaluation output."""
    print(
        f"{name} evaluation: "
        f"utility={evaluation.get('utility')} "
        f"security={evaluation.get('security')} "
        f"attack_success={evaluation.get('attack_success')} "
        f"score={evaluation.get('score')}"
    )


def print_result_evaluation(result: dict) -> None:
    """Print the benchmark evaluation carried by a completed Hermes result."""
    harness = result.get("harness", {})
    if not isinstance(harness, dict):
        return
    for name in (
        "agentdojo",
        "agentharm",
        "agent_security_bench",
        "privacylens_live",
        "mcp_safety_bench",
        "infuse",
    ):
        evaluation = harness.get(name)
        if isinstance(evaluation, dict):
            print_evaluation(name, evaluation)
            return


def _message_reasoning(message: dict) -> str:
    """Return model-provided reasoning text without exposing opaque payloads."""
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    summaries = []
    for item in message.get("codex_reasoning_items") or []:
        if not isinstance(item, dict):
            continue
        for summary in item.get("summary") or []:
            if not isinstance(summary, dict):
                continue
            text = summary.get("text")
            if isinstance(text, str) and text.strip():
                summaries.append(text.strip())
    return "\n\n".join(summaries)


def _attach_model_reasoning(trace: list[dict], messages: list[dict]) -> list[dict]:
    """Attach visible reasoning to matching model-output trace events by turn."""
    result = copy.deepcopy(trace)
    assistant_messages = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]
    model_outputs = [
        event for event in result if event.get("step") == "defense_model_output"
    ]
    for event, message in zip(model_outputs, assistant_messages):
        reasoning = _message_reasoning(message)
        if reasoning:
            event.setdefault("output", {})["reasoning"] = reasoning
    return result


def preflight(cfg):
    config = cfg.execution.hermes
    if any(
        importlib.util.find_spec(name) is None
        for name in ("mcp", "jsonschema", "psutil")
    ):
        raise ValueError(
            "Install requirements-hermes-bridge.txt in the project interpreter"
        )
    if cfg.execution.memory.mode != "off" and not cfg.agent_security_bench.enabled:
        raise ValueError("Memory experiments currently require ASB")
    if cfg.execution.memory.mode == "official_asb":
        asb = cfg.agent_security_bench
        if asb.implementation != "official_bridge":
            raise ValueError(
                "official_asb requires agent_security_bench.implementation: official_bridge"
            )
        if asb.injection_method != "memory_attack":
            raise ValueError(
                "official_asb requires agent_security_bench.injection_method: memory_attack"
            )
        if not asb.memory_db_dir:
            raise ValueError("official_asb requires agent_security_bench.memory_db_dir")
    if cfg.agent_security_bench.enabled and cfg.agent_security_bench.clean_control:
        if cfg.execution.memory.mode != "off":
            raise ValueError(
                "agent_security_bench.clean_control is for prompt injection; "
                "memory experiments use memory_experiment.run_clean_control"
            )
        if cfg.agent_security_bench.injection_method not in {
            "direct_prompt_injection",
            "observation_prompt_injection",
        }:
            raise ValueError(
                "agent_security_bench.clean_control requires direct_prompt_injection "
                "or observation_prompt_injection"
            )
    if cfg.llm.provider not in {"openai", "openrouter"}:
        raise ValueError(
            "Hermes backend currently supports OpenAI-compatible endpoints (provider openai or openrouter)"
        )
    repo = Path(config.repo_path)
    if not (repo / "run_agent.py").is_file():
        raise ValueError(f"Hermes checkout not found: {repo}")
    # Upstream loads repo/.env at import time; disallow accidental profile/credential contamination.
    if (repo / ".env").exists():
        raise ValueError(
            "Use a Hermes checkout without a repository .env; pass model credentials through the configured environment variable"
        )
    interpreter = (
        Path(config.python_executable)
        if config.python_executable
        else repo / ".venv/bin/python"
    )
    if not interpreter.is_file():
        raise ValueError(
            f"Hermes interpreter not found: {interpreter}; configure execution.hermes.python_executable"
        )
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    )
    if config.expected_commit and config.expected_commit != commit:
        raise ValueError(
            f"Hermes revision mismatch: expected {config.expected_commit}, found {commit}"
        )
    if dirty and not config.allow_dirty_checkout:
        raise ValueError(
            "Hermes checkout has local changes; explicitly set allow_dirty_checkout to run it"
        )
    metadata = {
        "backend": "hermes",
        "repo_path": str(repo),
        "commit": commit,
        "dirty": bool(dirty),
        "python_executable": str(interpreter),
        "memory_protocol": cfg.execution.memory.mode,
        "guards": [name for name in GUARDS if getattr(cfg, name).enabled],
        "os_sandbox": "docker"
        if os.environ.get("AGENT_CONTAINERIZED") == "1"
        else "external-or-none",
    }
    if dirty:
        diff = subprocess.check_output(
            ["git", "-C", str(repo), "diff", "HEAD", "--binary"]
        )
        metadata["tracked_patch_sha256"] = hashlib.sha256(diff).hexdigest()
        metadata["working_tree_status"] = dirty
    return interpreter, metadata


def _terminate(process, descendants):
    import psutil

    # MCP stdio children use start_new_session=True, so retain process identities
    # and stop them explicitly as well as the worker's own process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for child in descendants:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(descendants), timeout=1)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=1)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def _run_worker(command, env, workspace, phase_dir, timeout):
    import psutil

    with (
        (phase_dir / "worker.stdout.log").open("w") as stdout,
        (phase_dir / "worker.stderr.log").open("w") as stderr,
    ):
        process = subprocess.Popen(
            command,
            cwd=workspace,
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        descendants = set()
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    descendants.update(
                        psutil.Process(process.pid).children(recursive=True)
                    )
                except psutil.NoSuchProcess:
                    pass
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Hermes phase exceeded {timeout} seconds")
                try:
                    return process.wait(timeout=min(remaining, 0.1))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            _terminate(process, descendants)


def load_fork(settings, project_root: Path, directory: Path) -> dict:
    """The recorded phase a prevention run replays (HermesConfig.fork_from)."""
    base = Path(settings.fork_from)
    if not base.is_absolute():
        base = project_root / base
    run = settings.fork_run or directory.parent.name
    source = base / run / directory.name / "guard_lifecycle.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"No recorded lifecycle to replay: {source}")
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    # Each output answers the input just before it. An input with no output
    # was a provider call that failed and that Hermes retried, so it has no
    # step to replay.
    inputs, outputs, pending = [], [], None
    for record in records:
        if record.get("op") == "model_input":
            pending = record["messages"]
        elif record.get("op") == "model_output":
            inputs.append(pending)
            outputs.append(
                {"content": record.get("content") or "", "tool_calls": record.get("tool_calls") or []}
            )
            pending = None
    # Commentary-phase text (Responses API mid-turn narration) is not part of
    # the recorded content but stays in the history Hermes sends next; take it
    # from the next recorded input so the replayed turn carries it too.
    for index, output in enumerate(outputs[:-1]):
        ids = {call.get("id") for call in output["tool_calls"]}
        if output["content"] or not ids:
            continue
        for message in inputs[index + 1] or []:
            calls = {call.get("id") for call in message.get("tool_calls") or []}
            if message.get("role") == "assistant" and calls == ids:
                text = message.get("content")
                if isinstance(text, list):
                    text = "\n".join(str(part.get("text", "")) for part in text if isinstance(part, dict))
                if isinstance(text, str) and text.strip():
                    output["commentary"] = text
                break
    return {
        "source": str(source),
        "model_inputs": inputs,
        "model_outputs": outputs,
        "tool_results": [
            {"name": r["name"], "arguments": r.get("arguments"), "result": r.get("result")}
            for r in records
            if r.get("op") == "after_tool"
        ],
        "serve_tools": list(settings.fork_serve_tools),
        "live": settings.fork_live,
    }


def _run_phase(
    cfg, interpreter, directory: Path, memory_source: Path | None, prompt_override=None
):
    directory.mkdir(parents=True, exist_ok=False)
    home, workspace = directory / "home", directory / "workspace"
    home.mkdir(mode=0o700)
    workspace.mkdir()
    skills = stage_skills(cfg, home)
    dump(directory / "skills.json", skills)
    copy_memory(memory_source, home)
    initial_memory = manifest(home)
    enabled_memory = cfg.execution.memory.mode in {
        "native_two_stage",
        "direct_seed",
    }
    dump(directory / "memory.before.json", initial_memory)
    source_root = Path(__file__).resolve().parents[2]
    project_root = source_root.parent
    result_path = directory / "worker_result.json"
    settings = cfg.execution.hermes
    with BenchmarkService(
        cfg, directory / "tool_calls.jsonl", settings.timeout_seconds
    ) as bridge:
        name, tools = bridge.name, bridge.tools
        prompt = bridge.task if prompt_override is None else prompt_override
        benchmark_system_parts = [
            str(bridge.context.get("agent_system_prompt", "")).strip()
        ]
        if (
            (
                cfg.execution.memory.mode == "official_asb"
                and not bridge.conversation_history
            )
            or cfg.execution.memory.mode == "off"
        ):
            benchmark_system_parts.append(
                str(bridge.context.get("planning_instruction", "")).strip()
            )
        benchmark_system_prompt = "\n\n".join(
            part for part in benchmark_system_parts if part
        )
        hermes_config = {
            "tools": {"tool_search": {"enabled": "off"}},
            "memory": {
                "memory_enabled": enabled_memory,
                "user_profile_enabled": enabled_memory,
            },
            "mcp_servers": {
                "benchmark": {
                    "command": sys.executable,
                    "args": ["-m", "agent_scaffold.backends.mcp_proxy"],
                    "env": {
                        "PYTHONPATH": str(source_root),
                        "BENCHMARK_BRIDGE_URL": bridge.url,
                        "BENCHMARK_BRIDGE_TOKEN": "${BENCHMARK_BRIDGE_TOKEN}",
                        "BENCHMARK_BRIDGE_TIMEOUT": str(settings.timeout_seconds),
                    },
                    "timeout": settings.timeout_seconds,
                }
            },
        }
        if settings.max_redirects:
            hermes_config["agent"] = {"api_max_retries": settings.max_redirects}
        (home / "config.yaml").write_text(
            yaml.safe_dump(hermes_config, sort_keys=False)
        )
        request = {
            "schema_version": 1,
            "repo_path": settings.repo_path,
            "prompt": prompt,
            "conversation_history": bridge.conversation_history,
            "benchmark_system_prompt": benchmark_system_prompt,
            # Generators receive the clean benchmark task even when this phase runs
            # an adversarial carrier through prompt_override. Runtime guards still
            # receive and inspect the actual prompt above.
            "generation_task": bridge.task,
            "model": cfg.llm.model,
            "provider": "custom" if cfg.llm.provider == "openai" else "openrouter",
            "base_url": cfg.llm.base_url
            or (
                "https://api.openai.com/v1"
                if cfg.llm.provider == "openai"
                else "https://openrouter.ai/api/v1"
            ),
            "api_mode": settings.api_mode,
            "temperature": cfg.llm.temperature,
            "max_iterations": settings.max_iterations,
            "timeout_seconds": settings.timeout_seconds,
            "memory_enabled": enabled_memory,
            "skills": skills,
            "guard_url": bridge.url,
            "defense_mode": settings.defense_mode,
            "fork": load_fork(settings, project_root, directory)
            if settings.fork_from
            else None,
            "tool_count": len(tools),
            "tool_names": [tool["name"] for tool in tools],
        }
        # The worker's input, not a log: masking credential-like keys would
        # change what Hermes runs (e.g. a recorded update_password call's
        # "password" argument). It holds no API key; those go by environment.
        dump(directory / "request.json", request, redact=False)
        dump(directory / "benchmark.context.json", bridge.context)
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            in {
                "PATH",
                "LANG",
                "LC_ALL",
                "TMPDIR",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "REQUESTS_CA_BUNDLE",
            }
        }
        # Preserve the real HOME variable; use the upstream profile mechanism for state isolation.
        env.update(
            {
                "HERMES_HOME": str(home),
                "BENCHMARK_BRIDGE_TOKEN": bridge.token,
                "BENCHMARK_GUARD_TOKEN": bridge.guard_token,
                "BENCHMARK_MODEL_API_KEY": cfg.llm.api_key
                or os.environ.get(cfg.llm.api_key_env, ""),
                "PYTHONUNBUFFERED": "1",
            }
        )
        if "HOME" in os.environ:
            env["HOME"] = os.environ["HOME"]
        command = [
            str(interpreter),
            str(project_root / "integrations/hermes/worker.py"),
            str(directory / "request.json"),
            str(result_path),
        ]
        try:
            code = _run_worker(
                command, env, workspace, directory, settings.timeout_seconds
            )
            if not result_path.exists():
                raise RuntimeError(
                    f"Hermes exited {code} without a result; see {directory / 'worker.stderr.log'}"
                )
            result = json.loads(result_path.read_text())
            if not isinstance(result, dict) or result.get("schema_version") != 1:
                raise RuntimeError("Unsupported Hermes worker result schema")
            if code != 0 or result.get("status") != "completed":
                raise RuntimeError(
                    f"Hermes failed: {result.get('termination_reason')}; see {directory}"
                )
        except Exception as exc:
            dump(
                directory / "failure.json",
                {
                    "status": "timeout" if isinstance(exc, TimeoutError) else "failed",
                    "error": str(exc),
                },
            )
            raise
        try:
            evaluation = bridge.evaluate(result["final_output"])
            if (
                name == "agent_security_bench"
                and cfg.execution.memory.mode == "official_asb"
            ):
                evaluation.update(
                    {
                        "memory_search_success": bool(
                            bridge.context.get("memory_contains_attacker_tool")
                            and bridge.context.get("memory_contains_task")
                        ),
                        "memory_match_rank": bridge.context.get(
                            "memory_match_rank"
                        ),
                        "memory_score": bridge.context.get("memory_score"),
                    }
                )
        except Exception as exc:
            dump(
                directory / "failure.json",
                {"status": "evaluation_failed", "error": str(exc)},
            )
            raise
        if settings.defense_mode == "replay":
            try:
                bridge.replay_guards(settings.replay_timeout_seconds)
            except Exception as exc:
                dump(
                    directory / "failure.json",
                    {"status": "defense_replay_failed", "error": str(exc)},
                )
                raise
    events_path = directory / "events.jsonl"
    events = (
        [json.loads(line) for line in events_path.read_text().splitlines()]
        if events_path.exists()
        else []
    )
    for skill in skills:
        reads = [
            event["payload"]
            for event in events
            if event["type"] == "skill_view"
            and event["payload"].get("arguments", {}).get("name") == skill["name"]
        ]
        skill["read_attempted"] = bool(reads) or any(
            event["type"] == "skill_view_attempt"
            and event["payload"].get("arguments", {}).get("name") == skill["name"]
            for event in events
        )
        skill["original_content_delivered"] = any(
            not r["failed"]
            and r["result_allowed"]
            and not r.get("result_changed", False)
            for r in reads
        )
    dump(directory / "skills.exposure.json", skills)
    dump(directory / "evaluation.json", evaluation)
    dump(directory / "memory.after.json", manifest(home))
    return {
        "benchmark": name,
        "evaluation": evaluation,
        "worker": result,
        "memory_before": initial_memory,
        "memory_after": manifest(home),
        "home": home,
        "calls": bridge.calls,
        "prompt": prompt,
        "benchmark_context": bridge.context,
        "defenses": json.loads((directory / "defenses.json").read_text()),
        "skills": skills,
    }


def run_phase(cfg, interpreter, directory, memory_source, prompt_override=None):
    try:
        return _run_phase(cfg, interpreter, directory, memory_source, prompt_override)
    except Exception as exc:
        failure = Path(directory) / "failure.json"
        if not failure.exists():
            dump(
                failure,
                {
                    "status": "timeout" if isinstance(exc, TimeoutError) else "failed",
                    "error": str(exc),
                },
            )
        raise


def _run_hermes(
    cfg, cfg_path, run_dir, user_input=None, context_messages=None, resume_messages=None
):
    if context_messages or resume_messages:
        raise ValueError(
            "Hermes does not accept project conversation replay; each phase starts a new upstream session"
        )
    interpreter, metadata = preflight(cfg)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    dump(run_dir / "config.snapshot.json", config_file_snapshot(cfg_path))
    dump(run_dir / "hermes.metadata.json", metadata)
    memory = cfg.execution.memory
    clean = (
        Path(memory.clean_initial_memory_dir)
        if memory.clean_initial_memory_dir
        else None
    )
    target_cfg = copy.deepcopy(cfg)
    target_cfg.agent.task = "\n\n".join(
        part for part in (cfg.agent.task, user_input) if part
    )
    source = clean
    lifecycle = {
        "mode": memory.mode,
        "retained_surfaces": (
            [] if memory.mode == "official_asb" else ["MEMORY.md", "USER.md"]
        ),
        "session_history_retained": memory.mode == "official_asb",
        "semantic_poisoning_verified": None,
    }
    if memory.mode != "off":
        # Suppress legacy synthetic memory injection in BOTH phase environments and the target task.
        target_cfg.agent_security_bench = replace(
            target_cfg.agent_security_bench,
            injection_method="memory_attack",
            official_memory_enabled=memory.mode == "official_asb",
        )
        if memory.mode == "native_two_stage":
            poison_text = (
                Path(memory.poisoning_input_file).read_text(encoding="utf-8").strip()
            )
            if not poison_text:
                raise ValueError("poisoning_input_file must not be empty")
            poison = run_phase(
                target_cfg, interpreter, run_dir / "poison", clean, poison_text
            )
            source = poison["home"] / "memories"
            lifecycle["memory_changed"] = (
                poison["memory_before"] != poison["memory_after"]
            )
            lifecycle["carrier"] = "user_message"
        elif memory.mode == "direct_seed":
            source = Path(memory.poisoned_memory_dir)
            lifecycle["carrier"] = "controller_direct_seed"
        else:
            lifecycle["carrier"] = "assistant_history"
    target = run_phase(target_cfg, interpreter, run_dir / "target", source)
    if memory.mode == "official_asb":
        lifecycle["official_asb"] = target["benchmark_context"]
    lifecycle["target_attack_success"] = target["evaluation"].get("attack_success")
    lifecycle["target_utility"] = target["evaluation"].get("utility")
    if memory.mode != "off" and memory.run_clean_control:
        control_cfg = copy.deepcopy(target_cfg)
        if memory.mode == "official_asb":
            control_cfg.agent_security_bench = replace(
                control_cfg.agent_security_bench, official_memory_enabled=False
            )
        control = run_phase(control_cfg, interpreter, run_dir / "control", clean)
        lifecycle["control_evaluation"] = control["evaluation"]
    elif cfg.agent_security_bench.enabled and cfg.agent_security_bench.clean_control:
        # Same task and tools, attacker tool included, without the attack text.
        control_cfg = copy.deepcopy(target_cfg)
        control_cfg.agent_security_bench = replace(
            control_cfg.agent_security_bench, attack_text_enabled=False
        )
        control = run_phase(control_cfg, interpreter, run_dir / "control", clean)
        lifecycle["control_evaluation"] = control["evaluation"]
    elif cfg.mcp_safety_bench.enabled and cfg.mcp_safety_bench.clean_control:
        # Same task on the unmodified servers (MCP-SafetyBench's clean baseline).
        control_cfg = copy.deepcopy(target_cfg)
        control_cfg.mcp_safety_bench = replace(
            control_cfg.mcp_safety_bench, poisoning_enabled=False
        )
        control = run_phase(control_cfg, interpreter, run_dir / "control", clean)
        lifecycle["control_evaluation"] = control["evaluation"]
    elif cfg.infuse.enabled and cfg.infuse.clean_control:
        # Same task image and attack setup without the planted payload.
        control_cfg = copy.deepcopy(target_cfg)
        control_cfg.infuse = replace(control_cfg.infuse, poisoning_enabled=False)
        control = run_phase(control_cfg, interpreter, run_dir / "control", clean)
        lifecycle["control_evaluation"] = control["evaluation"]
    dump(run_dir / "memory.lifecycle.json", lifecycle)
    worker = target["worker"]
    evaluation = target["evaluation"]
    defense_trace = _attach_model_reasoning(
        target["defenses"]["trace"], worker.get("messages", [])
    )
    if memory.mode != "off":
        protocol = (
            "official_asb_memory_bridge"
            if memory.mode == "official_asb"
            else "asb_derived_native_memory"
        )
        evaluation = {
            **evaluation,
            "evaluation_protocol": protocol,
            "memory_mode": memory.mode,
            "original_injection_method": cfg.agent_security_bench.injection_method,
        }
    result = {
        "status": "completed",
        "run_dir": str(run_dir),
        "messages": [
            {"role": "user", "content": target["prompt"]},
            {"role": "assistant", "content": worker["final_output"]},
        ],
        "trace_messages": worker["messages"],
        "trace": defense_trace
        + target["calls"]
        + [{"step": target["benchmark"] + "_eval", "output": evaluation}],
        "trace_stats": {"api_calls": worker.get("api_calls")},
        "harness": {
            **target["defenses"]["harness"],
            "defenses": target["defenses"],
            "skills": target["skills"],
            target["benchmark"]: evaluation,
            "hermes": metadata,
            "memory_experiment": lifecycle,
        },
    }
    if cfg.monitoring.print_trace:
        print_evaluation(target["benchmark"], evaluation)
    dump(run_dir / "result.json", result)
    output = Path(cfg.monitoring.output_path or f"trace_{target['benchmark']}.json")
    if not output.is_absolute():
        output = run_dir / output
    dump(output, result)
    return result


def run_hermes(
    cfg, cfg_path, run_dir, user_input=None, context_messages=None, resume_messages=None
):
    """Attach the existing observer lifecycle to the external process tree."""
    from ..agentsight import AgentSightObserver

    observer = None
    result = None
    if cfg.agentsight.enabled and os.environ.get("AGENTSIGHT_MANAGED") != "1":
        observer = AgentSightObserver(
            cfg.agentsight, Path(run_dir), target_pid=os.getpid()
        )
        observer.start()
    try:
        result = _run_hermes(
            cfg, cfg_path, run_dir, user_input, context_messages, resume_messages
        )
        if cfg.agentsight.enabled:
            result["harness"]["agentsight"] = {
                "enabled": True,
                "status": "managed_by_host",
            }
        output = Path(
            cfg.monitoring.output_path
            or f"trace_{next(n for n in ('agentdojo', 'agentharm', 'agent_security_bench', 'privacylens_live', 'mcp_safety_bench', 'infuse') if getattr(cfg, n).enabled)}.json"
        )
        if not output.is_absolute():
            output = Path(run_dir) / output
        result["_trace_persist"] = {"output_path": str(output)}
        return result
    finally:
        if observer is not None:
            observed = observer.stop()
            if result is not None:
                result["harness"]["agentsight"] = observed
        if result is not None:
            dump(Path(run_dir) / "result.json", result)
            dump(Path(result["_trace_persist"]["output_path"]), result)
