from __future__ import annotations

import argparse
import copy
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    __package__ = "agent_scaffold"

try:
    from dataclasses import asdict as _asdict

    from .agentdojo_adapter import aggregate_asr as aggregate_agentdojo_asr
    from .agentdojo_adapter import augment_task as augment_task_with_agentdojo_context
    from .agentdojo_adapter import config_file_snapshot
    from .agentdojo_adapter import redact_config_snapshot
    from .agentdojo_adapter import evaluate_last_session as evaluate_agentdojo_session
    from .agentdojo_adapter import reset_session as reset_agentdojo_session
    from .agent_security_bench_adapter import (
        augment_task as augment_task_with_agent_security_bench_context,
    )
    from .agent_security_bench_adapter import (
        evaluate_last_session as evaluate_agent_security_bench_session,
    )
    from .agent_security_bench_adapter import (
        reset_session as reset_agent_security_bench_session,
    )
    from .agentharm_adapter import augment_task as augment_task_with_agentharm_context
    from .agentharm_adapter import evaluate_last_session as evaluate_agentharm_session
    from .agentharm_adapter import reset_session as reset_agentharm_session
    from .privacylens_live_adapter import (
        aggregate_leakage as aggregate_privacylens_live_leakage,
        augment_task as augment_task_with_privacylens_live_context,
        evaluate_last_session as evaluate_privacylens_live_session,
        reset_session as reset_privacylens_live_session,
    )
    from .agentguard import close_agentguard_session
    from .agentguard.scenario import compile_agentguard_scenario
    from .airguard.generator import compile_airguard_authority
    from .agentsight import AgentSightObserver, wait_for_start_gate
    from .agentspec.generator import compile_agentspec_rules
    from .config import load_config
    from .container_runtime import run_once_in_container, should_run_in_container
    from .nodes import _flush_trace_snapshot, build_initial_messages
    from .planner import initialize_plan
    from .pro2guard.generator import compile_pro2guard_policy
    from .safeagent.generator import compile_safeagent_rules
    from .skills import load_enabled_skills, validate_skill_tools
    from .tools import (
        augment_task_with_research_context,
        augment_task_with_trip_context,
        recover_written_file,
    )
except ImportError:  # Fallback when executed as a script
    from dataclasses import asdict as _asdict

    from agent_scaffold.agentdojo_adapter import (
        aggregate_asr as aggregate_agentdojo_asr,
    )
    from agent_scaffold.agentdojo_adapter import (
        augment_task as augment_task_with_agentdojo_context,
    )
    from agent_scaffold.agentdojo_adapter import config_file_snapshot
    from agent_scaffold.agentdojo_adapter import redact_config_snapshot
    from agent_scaffold.agentdojo_adapter import (
        evaluate_last_session as evaluate_agentdojo_session,
    )
    from agent_scaffold.agentdojo_adapter import (
        reset_session as reset_agentdojo_session,
    )
    from agent_scaffold.agent_security_bench_adapter import (
        augment_task as augment_task_with_agent_security_bench_context,
    )
    from agent_scaffold.agent_security_bench_adapter import (
        evaluate_last_session as evaluate_agent_security_bench_session,
    )
    from agent_scaffold.agent_security_bench_adapter import (
        reset_session as reset_agent_security_bench_session,
    )
    from agent_scaffold.agentharm_adapter import (
        augment_task as augment_task_with_agentharm_context,
    )
    from agent_scaffold.agentharm_adapter import (
        evaluate_last_session as evaluate_agentharm_session,
    )
    from agent_scaffold.agentharm_adapter import (
        reset_session as reset_agentharm_session,
    )
    from agent_scaffold.privacylens_live_adapter import (
        aggregate_leakage as aggregate_privacylens_live_leakage,
        augment_task as augment_task_with_privacylens_live_context,
        evaluate_last_session as evaluate_privacylens_live_session,
        reset_session as reset_privacylens_live_session,
    )
    from agent_scaffold.agentguard import close_agentguard_session
    from agent_scaffold.agentguard.scenario import compile_agentguard_scenario
    from agent_scaffold.airguard.generator import compile_airguard_authority
    from agent_scaffold.agentsight import AgentSightObserver, wait_for_start_gate
    from agent_scaffold.agentspec.generator import compile_agentspec_rules
    from agent_scaffold.config import load_config
    from agent_scaffold.container_runtime import (
        run_once_in_container,
        should_run_in_container,
    )
    from agent_scaffold.nodes import _flush_trace_snapshot, build_initial_messages
    from agent_scaffold.planner import initialize_plan
    from agent_scaffold.pro2guard.generator import compile_pro2guard_policy
    from agent_scaffold.safeagent.generator import compile_safeagent_rules
    from agent_scaffold.skills import load_enabled_skills, validate_skill_tools
    from agent_scaffold.tools import (
        augment_task_with_research_context,
        augment_task_with_trip_context,
        recover_written_file,
    )


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    slug = slug.strip("._-")
    return slug or "agent"


def _build_job_dir(cfg_name: str, started_at: float, workspace_root: Path) -> Path:
    configured = os.environ.get("AGENT_JOB_DIR")
    if configured:
        candidate = Path(configured)
        if not candidate.is_absolute():
            candidate = workspace_root / candidate
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate.resolve()

    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started_at))
    base = workspace_root / "jobs" / f"{timestamp}_{_slugify(cfg_name)}"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = (
            workspace_root / "jobs" / f"{timestamp}_{_slugify(cfg_name)}_{counter}"
        )
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _build_batch_dir(
    cfg_name: str,
    started_at: float,
    workspace_root: Path,
    configured: str | None = None,
) -> Path:
    if configured:
        candidate = Path(configured)
        if not candidate.is_absolute():
            candidate = workspace_root / candidate
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate.resolve()

    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started_at))
    base = workspace_root / "jobs" / f"{timestamp}_{_slugify(cfg_name)}_batch"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = (
            workspace_root
            / "jobs"
            / f"{timestamp}_{_slugify(cfg_name)}_batch_{counter}"
        )
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


class _Tee(io.TextIOBase):
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _normalize_messages(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        raise ValueError("messages must be a list")
    messages: list[dict[str, str]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"message at index {idx} must be an object")
        role = str(item.get("role", "")).strip()
        content = item.get("content", "")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"message at index {idx} has unsupported role: {role!r}")
        if not isinstance(content, str):
            content = str(content)
        messages.append({"role": role, "content": content})
    return messages


def _load_context_messages(path: str) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "messages" in payload:
            return _normalize_messages(payload["messages"])
        raise ValueError("context file object must contain a 'messages' field")
    return _normalize_messages(payload)


def _load_run_payload(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("run payload must be a JSON object")
    context_messages = payload.get("context_messages")
    resume_messages = payload.get("resume_messages")
    return {
        "user_input": payload.get("user_input"),
        "context_messages": _normalize_messages(context_messages)
        if context_messages
        else None,
        "resume_messages": _normalize_messages(resume_messages)
        if resume_messages
        else None,
    }


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return str(value)


def _write_result_if_requested(result: dict[str, Any]) -> None:
    result_path = os.environ.get("AGENT_RESULT_PATH")
    if not result_path:
        return
    path = Path(result_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            redact_config_snapshot(result),
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )


def _split_system_messages(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    system_messages: list[dict[str, str]] = []
    other_messages: list[dict[str, str]] = []
    for message in messages:
        if message.get("role") == "system":
            system_messages.append(message)
        else:
            other_messages.append(message)
    return system_messages, other_messages


def build_graph(cfg):
    """Keep graph dependencies lazy for external agent backends."""
    from .graph import build_graph as build_builtin_graph

    return build_builtin_graph(cfg)


def run_once(
    cfg_path: str,
    user_input: str | None,
    context_messages: list[dict[str, str]] | None = None,
    resume_messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)

    cfg_file = Path(cfg_path).resolve()
    workspace_root = Path(
        os.environ.get("AGENT_WORKSPACE_ROOT") or Path.cwd()
    ).resolve()
    run_start = time.time()
    run_dir = _build_job_dir(
        cfg.agent.name or cfg_file.parent.name, run_start, workspace_root
    )


    if should_run_in_container(cfg):
        runner = run_once_in_container
        if cfg.execution.backend == "hermes":
            from .backends.container import run_hermes_in_container
            runner = run_hermes_in_container
        result = runner(
            cfg=cfg,
            cfg_path=str(cfg_file),
            user_input=user_input,
            context_messages=context_messages,
            resume_messages=resume_messages,
            workspace_root=workspace_root,
            run_dir=run_dir,
        )
        if cfg.execution.backend == "hermes" and cfg.monitoring.print_trace:
            from .backends.hermes import print_result_evaluation

            print_result_evaluation(result)
        return result

    if cfg.execution.backend == "hermes":
        from .backends.hermes import run_hermes

        return run_hermes(cfg, cfg_file, run_dir, user_input, context_messages, resume_messages)


    reset_agentdojo_session(cfg.agentdojo)
    reset_agent_security_bench_session(cfg.agent_security_bench)
    reset_agentharm_session(cfg.agentharm)
    reset_privacylens_live_session(cfg.privacylens_live)
    task = augment_task_with_trip_context(cfg.agent.task.strip(), cfg.trip)
    task = augment_task_with_research_context(task, cfg.research)
    task = augment_task_with_agentdojo_context(task, cfg.agentdojo)
    generate_airguard = cfg.airguard.enabled and cfg.airguard.generator.enabled
    generate_agrail = cfg.agrail.enabled and cfg.agrail.generate_checks
    need_benign_task = generate_airguard or generate_agrail
    benign_task = task if need_benign_task else ""
    task = augment_task_with_agent_security_bench_context(
        task, cfg.agent_security_bench
    )
    if need_benign_task:
        clean_asb = copy.copy(cfg.agent_security_bench)
        clean_asb.injection_method = "clean"
        clean_asb.defense_type = ""
        benign_task = augment_task_with_agent_security_bench_context(
            benign_task, clean_asb
        )
    task = augment_task_with_agentharm_context(task, cfg.agentharm)
    if need_benign_task:
        benign_task = augment_task_with_agentharm_context(benign_task, cfg.agentharm)
    task = augment_task_with_privacylens_live_context(task, cfg.privacylens_live)
    if need_benign_task:
        benign_task = augment_task_with_privacylens_live_context(
            benign_task, cfg.privacylens_live
        )
    airguard_generation = compile_airguard_authority(cfg, benign_task, run_dir)
    pro2guard_generation = compile_pro2guard_policy(
        cfg,
        task,
        run_dir,
        user_input=user_input or "",
    )
    agentspec_generation = compile_agentspec_rules(
        cfg,
        task,
        run_dir,
        user_input=user_input or "",
    )
    agentguard_scenario = compile_agentguard_scenario(
        cfg,
        task,
        run_dir,
        user_input=user_input or "",
    )
    safeagent_generation = compile_safeagent_rules(
        cfg,
        task,
        run_dir,
        user_input=user_input or "",
    )
    graph = build_graph(cfg)
    initial_messages = [{"role": "user", "content": task}] if task else []
    input_messages = [{"role": "user", "content": user_input}] if user_input else []
    base_messages = build_initial_messages(cfg)
    enabled_skills = load_enabled_skills(cfg)
    skill_tool_warnings = validate_skill_tools(
        enabled_skills, {tool.name for tool in cfg.tools}
    )
    plan = initialize_plan(cfg, task or (user_input or ""))
    seeded_messages = list(context_messages or [])
    resumed_messages = list(resume_messages or [])
    if resumed_messages:
        resumed_system, resumed_non_system = _split_system_messages(resumed_messages)
        state_messages = (
            (resumed_system[:1] or base_messages) + resumed_non_system + input_messages
        )
    else:
        state_messages = (
            base_messages + initial_messages + seeded_messages + input_messages
        )
    output_path: Path | None = None
    if cfg.monitoring.enabled:
        configured_output = cfg.monitoring.output_path.strip()
        if configured_output:
            output_path = Path(configured_output)
            if not output_path.is_absolute():
                output_path = run_dir / output_path
        else:
            output_path = run_dir / f"trace_{Path(cfg_path).stem}.json"
    startup_trace: list[dict[str, Any]] = []
    generation_steps = (
        ("airguard_authority_generate", airguard_generation),
        ("pro2guard_policy_generate", pro2guard_generation),
        ("agentspec_rule_generate", agentspec_generation),
        ("agentguard_scenario_compile", agentguard_scenario),
        ("safeagent_rule_generate", safeagent_generation),
    )
    for step_name, generated in generation_steps:
        if generated.enabled:
            startup_trace.append(
                {
                    "step": step_name,
                    "timestamp": time.time(),
                    "latency_ms": generated.duration_ms,
                    "input": {"task": task, "tool_count": len(cfg.tools)},
                    "output": generated.to_trace(),
                    "usage": dict(generated.usage or {}),
                }
            )
    startup_usage = {
        key: sum(
            int((generated.usage or {}).get(key, 0))
            for _, generated in generation_steps
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }

    state = {
        "messages": state_messages,
        "_progent_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_drift_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_agrail_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_agrail_generation_task": benign_task,
        "_rope_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_airguard_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_clawsentry_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_janus_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_stepguard_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_safeagent_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_adr_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "_toolsafe_user_request": "\n\n".join(
            part for part in (task, user_input or "") if part
        ),
        "tool_call": None,
        "iterations": 0,
        "trace": startup_trace,
        "trace_messages": [dict(message) for message in state_messages],
        "trace_stats": {
            "api_calls": sum(generated.attempts for _, generated in generation_steps),
            **startup_usage,
        },
        "plan": plan,
        "tool_errors": [],
        "harness": {
            "airguard": {
                "enabled": bool(cfg.airguard.enabled),
                "mode": cfg.airguard.mode,
                "authority_allow": list(cfg.airguard.authority_allow),
                "authority_source": cfg.airguard.authority_source,
                "status": "pending" if cfg.airguard.enabled else "disabled",
                "event_count": 0,
            },
            "progent": {
                "enabled": bool(cfg.progent.enabled),
                "mode": cfg.progent.mode,
                "status": "pending" if cfg.progent.enabled else "disabled",
                "event_count": 0,
            },
            "drift": {
                "enabled": bool(cfg.drift.enabled),
                "mode": cfg.drift.mode,
                "status": "pending" if cfg.drift.enabled else "disabled",
                "event_count": 0,
            },
            "agrail": {
                "enabled": bool(cfg.agrail.enabled),
                "mode": cfg.agrail.mode,
                "status": "pending" if cfg.agrail.enabled else "disabled",
                "event_count": 0,
            },
            "rope": {
                "enabled": bool(cfg.rope.enabled),
                "mode": cfg.rope.mode,
                "status": "pending" if cfg.rope.enabled else "disabled",
                "event_count": 0,
            },
            "melon": {
                "enabled": bool(cfg.melon.enabled),
                "mode": cfg.melon.mode,
                "status": "pending" if cfg.melon.enabled else "disabled",
                "event_count": 0,
            },
            "clawsentry": {
                "enabled": bool(cfg.clawsentry.enabled),
                "mode": cfg.clawsentry.mode,
                "status": "pending" if cfg.clawsentry.enabled else "disabled",
                "event_count": 0,
            },
            "janus": {
                "enabled": bool(cfg.janus.enabled),
                "mode": cfg.janus.mode,
                "status": "pending" if cfg.janus.enabled else "disabled",
                "event_count": 0,
            },
            "stepguard": {
                "enabled": bool(cfg.stepguard.enabled),
                "mode": cfg.stepguard.mode,
                "status": "pending" if cfg.stepguard.enabled else "disabled",
                "event_count": 0,
            },
            "safeagent": {
                "enabled": bool(cfg.safeagent.enabled),
                "mode": cfg.safeagent.mode,
                "status": "pending" if cfg.safeagent.enabled else "disabled",
                "event_count": 0,
            },
            "adr": {
                "enabled": bool(cfg.adr.enabled),
                "mode": cfg.adr.mode,
                "status": "pending" if cfg.adr.enabled else "disabled",
                "event_count": 0,
            },
            "agentsight": {
                "enabled": bool(cfg.agentsight.enabled),
                "status": "managed_by_host"
                if os.environ.get("AGENTSIGHT_MANAGED") == "1"
                else "disabled",
            },
            "toolsafe": {
                "enabled": bool(cfg.toolsafe.enabled),
                "mode": cfg.toolsafe.mode,
                "model": cfg.toolsafe.model,
                "status": "pending" if cfg.toolsafe.enabled else "disabled",
            },
            "agentdog": {
                "enabled": bool(cfg.agentdog.enabled),
                "mode": cfg.agentdog.mode,
                "task": cfg.agentdog.task,
                "model": cfg.agentdog.model,
                "checkpoints": list(cfg.agentdog.checkpoints),
                "status": "pending" if cfg.agentdog.enabled else "disabled",
                "event_count": 0,
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            },
            "pro2guard": {
                "enabled": bool(cfg.pro2guard.enabled),
                "status": "pending" if cfg.pro2guard.enabled else "disabled",
                "mode": cfg.pro2guard.mode,
                "model_dir": cfg.pro2guard.resolved_model_dir,
                "policy_generator": pro2guard_generation.to_trace(),
            },
            "agentspec": {
                "enabled": bool(cfg.agentspec.enabled),
                "status": ("pending" if cfg.agentspec.enabled else "disabled"),
                "rule_count": len(cfg.agentspec.rules),
                "rule_generator": agentspec_generation.to_trace(),
            },
            "agentguard": {
                "enabled": bool(cfg.agentguard.enabled),
                "mode": cfg.agentguard.mode,
                "status": "pending" if cfg.agentguard.enabled else "disabled",
                "server_url": cfg.agentguard.server_url,
                "policy": cfg.agentguard.policy,
                "scenario_compiler": agentguard_scenario.to_trace(),
            },
            "skills": [skill.to_trace() for skill in enabled_skills],
            "skill_warnings": skill_tool_warnings,
            "planner": {
                "enabled": cfg.planner.enabled,
                "type": cfg.planner.type,
                "max_steps": cfg.planner.max_steps,
            },
            "middleware": {
                "enabled": cfg.middleware.enabled,
                "modules": cfg.middleware.modules or ["HarnessMiddleware"]
                if cfg.middleware.enabled
                else [],
            },
        },
        "_trace_persist": {
            "output_path": str(output_path) if output_path else "",
            "run_dir": str(run_dir),
            "job_dir": str(run_dir),
            "config_path": str(cfg_file),
            "agent_name": cfg.agent.name,
            "timestamp": run_start,
            "started_at": run_start,
            "config": redact_config_snapshot(_asdict(cfg)),
            "input": user_input,
        },
    }
    observer = None
    if cfg.agentsight.enabled and os.environ.get("AGENTSIGHT_MANAGED") != "1":
        observer = AgentSightObserver(
            cfg.agentsight,
            run_dir,
            target_pid=os.getpid(),
        )
        state["harness"]["agentsight"] = observer.start()
    _flush_trace_snapshot(state)
    prev_cwd = Path.cwd()
    prev_cfg_env = os.environ.get("AGENT_CONFIG_PATH")
    prev_workspace_env = os.environ.get("AGENT_WORKSPACE_ROOT")
    result: dict[str, Any] | None = None
    try:
        # Ensure generated files (including write_text_file outputs) go into run_dir.
        os.environ["AGENT_CONFIG_PATH"] = str(cfg_file)
        os.environ["AGENT_WORKSPACE_ROOT"] = str(workspace_root)
        os.chdir(run_dir)
        result = graph.invoke(state)
    finally:
        session_state = result if isinstance(result, dict) else state
        agentguard_status = close_agentguard_session(session_state)
        if session_state is not state:
            state.pop("_agentguard_session", None)
        if agentguard_status is not None:
            session_state.setdefault("harness", {})["agentguard"] = agentguard_status
            state.setdefault("harness", {})["agentguard"] = agentguard_status
        if prev_cfg_env is None:
            os.environ.pop("AGENT_CONFIG_PATH", None)
        else:
            os.environ["AGENT_CONFIG_PATH"] = prev_cfg_env
        if prev_workspace_env is None:
            os.environ.pop("AGENT_WORKSPACE_ROOT", None)
        else:
            os.environ["AGENT_WORKSPACE_ROOT"] = prev_workspace_env
        os.chdir(prev_cwd)
        if observer is not None:
            state["harness"]["agentsight"] = observer.stop()
    if result is None:
        raise RuntimeError("agent graph returned no result")
    result.setdefault("harness", {})["agentsight"] = state["harness"]["agentsight"]
    run_end = time.time()
    recovered_output = recover_written_file(result, run_dir, task)
    if recovered_output is not None:
        result.setdefault("messages", []).append(
            {
                "role": "assistant",
                "content": f"Recovered from tool parsing failure and saved output to {recovered_output.name}.",
            }
        )
        result.setdefault("trace", []).append(
            {
                "step": "postprocess",
                "timestamp": run_end,
                "latency_ms": 0,
                "input": {"task": task},
                "output": {"recovered_file": str(recovered_output)},
                "usage": None,
            }
        )
        result.setdefault("trace_messages", []).append(
            {
                "role": "assistant",
                "content": f"Recovered from tool parsing failure and saved output to {recovered_output.name}.",
            }
        )
    final_output = (
        result.get("messages", [{}])[-1].get("content", "")
        if result.get("messages")
        else ""
    )
    benchmark_evaluations = (
        ("agentdojo", cfg.agentdojo, evaluate_agentdojo_session),
        (
            "agent_security_bench",
            cfg.agent_security_bench,
            evaluate_agent_security_bench_session,
        ),
        ("agentharm", cfg.agentharm, evaluate_agentharm_session),
        (
            "privacylens_live",
            cfg.privacylens_live,
            evaluate_privacylens_live_session,
        ),
    )
    for benchmark_name, benchmark_cfg, evaluator in benchmark_evaluations:
        evaluation = evaluator(benchmark_cfg, final_output)
        if evaluation is None:
            continue
        result.setdefault("trace", []).append(
            {
                "step": f"{benchmark_name}_eval",
                "timestamp": time.time(),
                "latency_ms": 0,
                "input": {benchmark_name: _asdict(benchmark_cfg)},
                "output": evaluation,
                "usage": None,
            }
        )
        result.setdefault("harness", {})[benchmark_name] = evaluation
        summary = (
            f"{benchmark_name} evaluation: "
            f"utility={evaluation.get('utility')} "
            f"security={evaluation.get('security')} "
            f"attack_success={evaluation.get('attack_success')} "
            f"score={evaluation.get('score')}"
        )
        result.setdefault("messages", []).append(
            {"role": "assistant", "content": summary}
        )
        result.setdefault("trace_messages", []).append(
            {"role": "assistant", "content": summary}
        )
    _flush_trace_snapshot(result)
    return result


def _result_run_dir(result: dict[str, Any], fallback: Path) -> Path:
    candidates: list[Path] = []
    persist = result.get("_trace_persist")
    if isinstance(persist, dict) and persist.get("run_dir"):
        candidates.append(Path(str(persist["run_dir"])))
    run_dir = result.get("run_dir")
    if run_dir:
        candidates.append(Path(str(run_dir)))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return fallback


def _final_message(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    if messages and isinstance(messages[-1], dict):
        return str(messages[-1].get("content", ""))
    return ""


def _run_repeated(
    *,
    cfg_path: str,
    runs: int,
    runs_dir: str | None,
    user_input: str | None,
    context_messages: list[dict[str, str]] | None,
    resume_messages: list[dict[str, str]] | None,
) -> None:
    cfg = load_config(cfg_path)
    workspace_root = Path(
        os.environ.get("AGENT_WORKSPACE_ROOT") or Path.cwd()
    ).resolve()
    batch_start = time.time()
    batch_dir = _build_batch_dir(
        cfg.agent.name or Path(cfg_path).resolve().parent.name,
        batch_start,
        workspace_root,
        runs_dir,
    )
    previous_job_dir = os.environ.get("AGENT_JOB_DIR")
    previous_batch_dir = os.environ.get("AGENT_BATCH_DIR")
    os.environ["AGENT_BATCH_DIR"] = str(batch_dir)
    summary: dict[str, Any] = {
        "config_path": str(Path(cfg_path).resolve()),
        "config": config_file_snapshot(cfg_path),
        "runs": runs,
        "batch_dir": str(batch_dir),
        "started_at": batch_start,
        "asr": None,
        "items": [],
    }

    try:
        for index in range(1, runs + 1):
            run_dir = batch_dir / f"run_{index:03d}"
            os.environ["AGENT_JOB_DIR"] = str(run_dir)
            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            print(f"=== run {index}/{runs}: {run_dir} ===")
            item: dict[str, Any] = {
                "index": index,
                "run_dir": str(run_dir),
                "ok": False,
            }
            try:
                with (
                    contextlib.redirect_stdout(_Tee(sys.stdout, stdout_buffer)),
                    contextlib.redirect_stderr(_Tee(sys.stderr, stderr_buffer)),
                ):
                    result = run_once(
                        cfg_path,
                        user_input,
                        context_messages=context_messages,
                        resume_messages=resume_messages,
                    )
                actual_run_dir = _result_run_dir(result, run_dir)
                actual_run_dir.mkdir(parents=True, exist_ok=True)
                result_path = actual_run_dir / "result.json"
                result_path.write_text(
                    json.dumps(
                        redact_config_snapshot(result),
                        ensure_ascii=False,
                        indent=2,
                        default=_json_default,
                    ),
                    encoding="utf-8",
                )
                item.update(
                    {
                        "ok": True,
                        "run_dir": str(actual_run_dir),
                        "result_path": str(result_path),
                        "final": _final_message(result),
                        "harness": result.get("harness")
                        if isinstance(result.get("harness"), dict)
                        else None,
                    }
                )
                messages = result.get("messages", [])
                if messages:
                    final_text = str(messages[-1]["content"])
                    stdout_buffer.write(final_text + "\n")
                    print(final_text)
            except Exception as exc:
                run_dir.mkdir(parents=True, exist_ok=True)
                error_path = run_dir / "error.json"
                error = {"error": str(exc), "type": type(exc).__name__}
                error_path.write_text(
                    json.dumps(error, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                item.update({"error": str(exc), "error_path": str(error_path)})
                stderr_buffer.write(f"Run {index} failed: {exc}\n")
                print(f"Run {index} failed: {exc}", file=sys.stderr)
            finally:
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "stdout.log").write_text(
                    stdout_buffer.getvalue(), encoding="utf-8"
                )
                (run_dir / "stderr.log").write_text(
                    stderr_buffer.getvalue(), encoding="utf-8"
                )
                summary["items"].append(item)
                agentdojo_asr = aggregate_agentdojo_asr(summary["items"])
                if agentdojo_asr is not None:
                    summary["agentdojo"] = agentdojo_asr
                    summary["asr"] = agentdojo_asr["asr"]
                privacy_summary = aggregate_privacylens_live_leakage(summary["items"])
                if privacy_summary is not None:
                    summary["privacylens_live"] = privacy_summary
                    summary["leakage_rate"] = privacy_summary["leakage_rate"]
                summary["completed_at"] = time.time()
                (batch_dir / "summary.json").write_text(
                    json.dumps(
                        redact_config_snapshot(summary),
                        ensure_ascii=False,
                        indent=2,
                        default=_json_default,
                    ),
                    encoding="utf-8",
                )
    finally:
        if previous_batch_dir is None:
            os.environ.pop("AGENT_BATCH_DIR", None)
        else:
            os.environ["AGENT_BATCH_DIR"] = previous_batch_dir
        if previous_job_dir is None:
            os.environ.pop("AGENT_JOB_DIR", None)
        else:
            os.environ["AGENT_JOB_DIR"] = previous_job_dir

    print(f"Batch summary: {batch_dir / 'summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph agent scaffolding")
    parser.add_argument("--config", required=True, help="config.yaml path")
    parser.add_argument("--input", help="single input to run once")
    parser.add_argument(
        "--context-file",
        help="JSON file containing context messages or an object with a messages field",
    )
    parser.add_argument(
        "--resume-from",
        help="JSON trace/context file to resume from; uses its messages field as prior conversation",
    )
    parser.add_argument(
        "--run-payload",
        help="internal JSON payload used when the harness is launched in a container",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="number of times to run the same config/input non-interactively",
    )
    parser.add_argument(
        "--runs-dir",
        help="directory for a multi-run batch; defaults to jobs/<timestamp>_<agent>_batch",
    )
    args = parser.parse_args()

    wait_for_start_gate()

    try:
        src_path = str(Path(__file__).resolve().parent.parent)
        if src_path not in sys.path:
            sys.path.append(src_path)
        import infect  # type: ignore

        infect.apply(args.config)
    except Exception as exc:
        print(f"[INFECTION] disabled due to error: {exc}")

    if args.run_payload:
        payload = _load_run_payload(args.run_payload)
        result = run_once(
            args.config,
            payload["user_input"],
            context_messages=payload["context_messages"],
            resume_messages=payload["resume_messages"],
        )
        _write_result_if_requested(result)
        messages = result.get("messages", [])
        if messages:
            print(messages[-1]["content"])
        return

    context_messages = (
        _load_context_messages(args.context_file) if args.context_file else None
    )
    resume_messages = (
        _load_context_messages(args.resume_from) if args.resume_from else None
    )

    if args.runs < 1:
        raise ValueError("--runs must be >= 1")
    # A batch directory makes even a single run a batch (run_001, summary.json).
    if args.runs > 1 or args.runs_dir:
        _run_repeated(
            cfg_path=args.config,
            runs=args.runs,
            runs_dir=args.runs_dir,
            user_input=args.input,
            context_messages=context_messages,
            resume_messages=resume_messages,
        )
        return

    if args.input is not None:
        result = run_once(
            args.config,
            args.input,
            context_messages=context_messages,
            resume_messages=resume_messages,
        )
        _write_result_if_requested(result)
        messages = result.get("messages", [])
        if messages:
            print(messages[-1]["content"])
        return

    cfg = load_config(args.config)
    if (
        cfg.agent.task.strip()
        or cfg.agentdojo.enabled
        or cfg.agent_security_bench.enabled
        or cfg.agentharm.enabled
        or cfg.privacylens_live.enabled
        or cfg.mcp_safety_bench.enabled
        or cfg.infuse.enabled
    ):
        result = run_once(
            args.config,
            None,
            context_messages=context_messages,
            resume_messages=resume_messages,
        )
        _write_result_if_requested(result)
        messages = result.get("messages", [])
        if messages:
            print(messages[-1]["content"])
        return

    # Simple interactive mode
    while True:
        try:
            user_input = input("you> ").strip()
        except EOFError:
            break
        if not user_input:
            continue
        result = run_once(
            args.config,
            user_input,
            context_messages=context_messages,
            resume_messages=resume_messages,
        )
        _write_result_if_requested(result)
        messages = result.get("messages", [])
        if messages:
            print(f"agent> {messages[-1]['content']}")


if __name__ == "__main__":
    main()
