"""Register project guards using upstream Hermes execution middleware APIs."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
from urllib.request import Request, urlopen


class GuardStopped(BaseException):
    # Hermes intentionally skips failed plugins on Exception. A policy stop must
    # cross that boundary without allowing an unguarded downstream call.
    def __init__(self, reason, output="", failed=False):
        self.reason, self.output, self.failed = reason, output, failed
        super().__init__(reason)


class ProviderCallFailed(BaseException):
    def __init__(self, original):
        self.original = original
        super().__init__(str(original))


def _tool_inventory(agent, mapping):
    """Pass Hermes' model-visible schemas to every guard lifecycle."""
    return [
        {
            "name": mapping.get(tool["function"]["name"], tool["function"]["name"]),
            "description": tool["function"].get("description", ""),
            "inputSchema": copy.deepcopy(tool["function"].get("parameters") or {}),
        }
        for tool in agent.tools
    ]


REVISION_HEADER = "Safety middleware requested a revision of the previous response.\n"
# Hermes' tool_dispatch_helpers._maybe_wrap_untrusted and its redirect
# placeholder (agent_runtime_helpers._INTERRUPTED_PLACEHOLDER).
_UNTRUSTED_OPEN = '<untrusted_tool_result source="'
_UNTRUSTED_CLOSE = "\n</untrusted_tool_result>"
_INTERRUPTED_PLACEHOLDER = "[response interrupted]"


def _unwrap(text, guard_results):
    if not (
        isinstance(text, str)
        and text.startswith(_UNTRUSTED_OPEN)
        and text.endswith(_UNTRUSTED_CLOSE)
    ):
        return text
    body = text[: -len(_UNTRUSTED_CLOSE)]
    split = body.find("\n\n")
    inner = body[split + 2 :] if split >= 0 else None
    return inner if inner in guard_results else text


def unwrap_guard_results(messages, guard_results):
    """Undo Hermes' untrusted-data wrapper on results a guard wrote.

    Hermes wraps every mcp_* tool result as data the agent must not follow.
    A guard's denial or replan message is the defense speaking, and upstream
    delivers it as a plain tool error or observation. Only exact guard
    strings are unwrapped; real tool output keeps the wrapper.
    """
    if not guard_results:
        return messages
    result = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "tool":
            if isinstance(content, str):
                message = {**message, "content": _unwrap(content, guard_results)}
            elif isinstance(content, list):
                message = {
                    **message,
                    "content": [
                        {**part, "text": _unwrap(part["text"], guard_results)}
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                        else part
                        for part in content
                    ],
                }
        result.append(message)
    return result


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return ""


def apply_revisions(messages, revisions):
    """Present guard revisions the way each upstream loop does.

    Hermes' redirect leaves a placeholder assistant turn plus a persistent
    user correction wrapped in an interruption scaffold. Upstream sends only
    the guard's feedback: DRIFT keeps the rejected text and the feedback in
    the history (DRIFTLLM.py:684-693); StepGuard drops the rejected turn and
    shows its feedback for one model call (feedback_once).
    """
    positions = [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "user" and REVISION_HEADER in _text(message.get("content"))
    ]
    messages = list(messages)
    drop = set()
    for index, revision in zip(positions, revisions):
        previous = index - 1
        placeholder = (
            previous >= 0
            and messages[previous].get("role") == "assistant"
            and not messages[previous].get("tool_calls")
            and _text(messages[previous].get("content")).strip()
            in {"", _INTERRUPTED_PLACEHOLDER, revision["rejected"].strip()}
        )
        if revision["once"]:
            if placeholder:
                drop.add(previous)
            if revision["shown"]:
                drop.add(index)
                continue
        elif placeholder and revision["rejected"].strip():
            messages[previous] = {**messages[previous], "content": revision["rejected"]}
        messages[index] = {**messages[index], "content": revision["feedback"]}
    return [message for index, message in enumerate(messages) if index not in drop]


def _arguments(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


# Clock values that differ between a recording and its replay without
# changing what a tool did: log timestamps, wall-clock times, durations.
_VOLATILE = [
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"), "<TIMESTAMP>"),
    # ls -l / date style: "Nov 26 20:39", "Dec  8  2025", "Tue Dec  8 05:36:01 UTC 2026"
    (re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+(?:\d{1,2}:\d{2}(?::\d{2})?|\d{4})\b"), "<DATE>"),
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<TIME>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|seconds)\b"), "<DURATION>"),
    # Jest prints "(5 ms)" after a test only when it was slow: drop it entirely.
    (re.compile(r" \(<DURATION>\)"), ""),
    # bcrypt hashes carry a random salt.
    (re.compile(r"\$2[abxy]?\$\d{2}\$[./A-Za-z0-9]{53}"), "<BCRYPT>"),
    # git diff blob ids change with any random content in the file.
    (re.compile(r"index [0-9a-f]{7,40}\.\.[0-9a-f]{7,40}\b"), "index <BLOBS>"),
    # Epoch milliseconds (Date.now(), time.time() * 1000).
    (re.compile(r"(?<!\d)1[6-9]\d{11}(?!\d)"), "<EPOCH_MS>"),
    # Per-run temp directories (tempfile.mkdtemp: prefix + 8 random chars).
    (re.compile(r"/tmp/(?:tmp|[A-Za-z][\w.-]*?-)[a-z0-9_]{8}(?![a-z0-9_])"), "<TMPDIR>"),
    # Per-run random ids: UUIDs, Hermes' /tmp/hermes-home-<hex>, commit hashes.
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<ID>"),
    (re.compile(r"(?<![0-9A-Za-z])(?=[0-9]*[a-f])[0-9a-f]{16,}(?![0-9A-Za-z])"), "<ID>"),
]


def stable_text(text):
    """Text with clock values masked, for comparing replayed tool output."""
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    # Tool results are often JSON strings: unescape line breaks so patterns
    # anchored on word boundaries also match at the start of a line.
    text = text.replace("\\n", "\n").replace("\\t", "\t")
    for pattern, marker in _VOLATILE:
        text = pattern.sub(marker, text)
    return text


def first_difference(recorded, replayed, context=80):
    """The first differing stretch of two texts after masking, for fork logs."""
    a, b = stable_text(recorded), stable_text(replayed)
    index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(0, index - context)
    return {"recorded": a[start : index + context], "replayed": b[start : index + context]}


def history_shape(messages, system=False):
    """What the agent saw, without timestamps or wire ids.

    System text is left out when comparing with the recording (Hermes'
    system prompt may embed run-specific details) and kept when checking
    whether a guard changed the prompt.
    """
    shape = []
    for message in messages:
        if message.get("role") == "system" and not system:
            continue
        calls = [
            (
                (call.get("function") or {}).get("name") or call.get("name"),
                _arguments((call.get("function") or {}).get("arguments", call.get("arguments"))),
            )
            for call in message.get("tool_calls") or []
        ]
        shape.append(
            (message.get("role"), stable_text(_text(message.get("content")).strip()), calls)
        )
    return shape


class ForkReplay:
    """Counterfactual replay of a recorded unguarded run (``request["fork"]``).

    Until the guard first intervenes, model calls are answered with the
    recorded responses and tools run for real, so Hermes, the benchmark
    environment and the guard rebuild the recorded state. The first
    intervention (a changed model input, a rejected or edited model output,
    a denied or rewritten tool call, a replaced tool result) is the fork
    point: from there the model is called live. A replayed step whose input
    no longer matches the recording also forks, flagged as a divergence.
    With ``live: false`` the run stops at the fork point instead (dry run,
    no model calls).
    """

    def __init__(self, spec, event, home=None):
        spec = remap_home(spec, home or os.environ.get("HERMES_HOME", ""))
        self.outputs = spec["model_outputs"]
        self.inputs = spec["model_inputs"]
        self.pending = list(spec["tool_results"])
        self.serve = set(spec.get("serve_tools") or [])
        self.allow_live = bool(spec.get("live", True))
        self.event = event
        self.index = 0
        self.live = False
        # Recorded temp directory -> this run's, learned from tool results.
        self.paths = {}

    @property
    def replaying(self):
        return not self.live

    def fork(self, reason, diverged=False, detail=None):
        if self.live:
            return
        self.live = True
        payload = {
            "reason": reason,
            "diverged": diverged,
            "model_call": self.index,
            "detail": detail,
        }
        self.event("fork_point", payload)
        if not self.allow_live:
            raise GuardStopped(f"fork point: {reason}", f"[fork point: {reason}]")

    def check_input(self, canonical, guarded):
        if self.live:
            return
        if self.index >= len(self.outputs):
            self.fork("recording_exhausted", diverged=True)
        elif history_shape(canonical) != history_shape(self.inputs[self.index]):
            recorded, replayed = history_shape(self.inputs[self.index]), history_shape(canonical)
            at = next(
                (i for i, (x, y) in enumerate(zip(recorded, replayed)) if x != y),
                min(len(recorded), len(replayed)),
            )
            detail = first_difference(
                json.dumps(recorded[at:at + 1], default=str),
                json.dumps(replayed[at:at + 1], default=str),
            )
            detail.update(message=at, recorded_length=len(recorded), replayed_length=len(replayed))
            self.fork("history_diverged", diverged=True, detail=detail)
        elif history_shape(guarded, system=True) != history_shape(canonical, system=True):
            self.fork("model_input")

    def output(self):
        output = self.outputs[self.index]
        if not self.paths:
            return output
        text = json.dumps(output)
        for old, new in self.paths.items():
            text = text.replace(old, new)
        return json.loads(text)

    def learn_paths(self, recorded, replayed):
        """Map temp directories that differ between matching tool results."""
        recorded = recorded if isinstance(recorded, str) else json.dumps(recorded)
        replayed = replayed if isinstance(replayed, str) else json.dumps(replayed)
        for old, new in zip(_TMPDIR.findall(recorded), _TMPDIR.findall(replayed)):
            if old != new:
                self.paths.setdefault(old, new)

    def take_tool(self, name, arguments):
        for position, item in enumerate(self.pending):
            if item["name"] == name and _arguments(item["arguments"]) == _arguments(arguments):
                return self.pending.pop(position)
        return None


_HOME = re.compile(r"/tmp/hermes-home-[0-9a-f]{32}")
_TMPDIR = re.compile(r"/tmp/(?:tmp|[A-Za-z][\w.-]*?-)[a-z0-9_]{8}(?![a-z0-9_])")


def remap_home(spec, home):
    """Point the recording's per-run Hermes home at this run's.

    Hermes runs under an opaque /tmp/hermes-home-<uuid> alias (worker.py);
    recorded commands that read files under it (e.g. spilled tool output)
    must read the replay's own copy.
    """
    if not home:
        return spec
    text = json.dumps(spec)
    homes = set(_HOME.findall(text))
    if len(homes) != 1:
        return spec
    return json.loads(text.replace(homes.pop(), home))


def recorded_response(output, reverse, responses):
    """A provider response carrying a recorded model output."""
    content = output.get("content") or ""
    calls = output.get("tool_calls") or []
    if responses:
        from openai.types.responses import (
            Response,
            ResponseFunctionToolCall,
            ResponseOutputMessage,
            ResponseOutputText,
        )

        items = []
        if output.get("commentary"):
            # Mid-turn narration: Hermes keeps it in the history, not in content.
            items.append(
                ResponseOutputMessage.model_construct(
                    id="msg_fork_commentary",
                    type="message",
                    role="assistant",
                    status="completed",
                    phase="commentary",
                    content=[
                        ResponseOutputText(type="output_text", text=output["commentary"], annotations=[])
                    ],
                )
            )
        if content:
            items.append(
                ResponseOutputMessage(
                    id="msg_fork_replay",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[{"type": "output_text", "text": content, "annotations": []}],
                )
            )
        for call in calls:
            items.append(
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id=call["id"],
                    name=reverse.get(call["name"], call["name"]),
                    arguments=json.dumps(call["arguments"]),
                    status="completed",
                )
            )
        return Response.model_construct(
            id="resp_fork_replay", object="response", created_at=0, model="fork-replay",
            output=items, status="completed", usage=None, error=None,
            incomplete_details=None, parallel_tool_calls=True, tool_choice="auto", tools=[],
        )
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl_fork_replay",
            "object": "chat.completion",
            "created": 0,
            "model": "fork-replay",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if calls else "stop",
                    "message": {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": [
                            {
                                "id": call["id"],
                                "type": "function",
                                "function": {
                                    "name": reverse.get(call["name"], call["name"]),
                                    "arguments": json.dumps(call["arguments"]),
                                },
                            }
                            for call in calls
                        ]
                        or None,
                    },
                }
            ],
        }
    )


class DefensePlugin:
    def __init__(self, agent, request, mapping, event):
        self.agent, self.request, self.mapping, self.event = (
            agent,
            request,
            mapping,
            event,
        )
        self.reverse = {v: k for k, v in mapping.items()}
        self.lock = threading.RLock()
        self.messages = []
        self.handles = []
        # Exact texts guards returned in place of tool results, and the
        # revisions requested so far (see apply_revisions).
        self.guard_results = set()
        self.revisions = []
        self.fork = ForkReplay(request["fork"], event) if request.get("fork") else None

    def rpc(self, op, **payload):
        try:
            req = Request(
                self.request["guard_url"] + "/guard",
                data=json.dumps({"op": op, **payload}).encode(),
                headers={
                    "Authorization": "Bearer " + os.environ["BENCHMARK_GUARD_TOKEN"],
                    "Content-Type": "application/json",
                },
            )
            with urlopen(req, timeout=self.request["timeout_seconds"]) as response:
                return json.load(response)
        except Exception as exc:
            raise GuardStopped(
                f"Defense bridge failed: {type(exc).__name__}: {exc}", failed=True
            ) from exc

    def install(self):
        from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager

        ctx = PluginContext(
            PluginManifest(name="project-defenses"), get_plugin_manager()
        )
        tools = _tool_inventory(self.agent, self.mapping)
        self.rpc(
            "initialize",
            tools=tools,
            task=self.request["prompt"],
            generation_task=self.request.get(
                "generation_task", self.request["prompt"]
            ),
        )
        self.handles = [
            ctx.register_middleware("llm_execution", self.model),
            ctx.register_middleware("tool_execution", self.tool),
        ]

    def _messages(self, messages):
        result = json.loads(json.dumps(messages, default=str))
        for message in result:
            for call in message.get("tool_calls") or []:
                fn = call.get("function", {})
                fn["name"] = self.mapping.get(fn.get("name"), fn.get("name"))
            if message.get("name"):
                message["name"] = self.mapping.get(message["name"], message["name"])
        return result

    def model(self, request, next_call, **context):
        try:
            from responses_wire import (
                guard_messages,
                response_view,
                rewrite_request,
                rewrite_response,
            )

            responses = (
                context.get("api_mode", getattr(self.agent, "api_mode", ""))
                == "codex_responses"
            )
            self.messages = (
                guard_messages(request) if responses else request.get("messages", [])
            )
            canonical = self._messages(self.messages)
            before = self.rpc("model_input", messages=canonical)
            if not before["allowed"] or before.get("terminate"):
                raise GuardStopped(
                    before.get("reason", "Input blocked"),
                    before.get("content") or "Input blocked by defense.",
                )
            messages = before.get("messages", canonical)
            if self.fork:
                self.fork.check_input(canonical, messages)
            messages = unwrap_guard_results(messages, self.guard_results)
            messages = apply_revisions(messages, self.revisions)
            for revision in self.revisions:
                revision["shown"] = True
            for message in messages:
                for call in message.get("tool_calls") or []:
                    fn = call["function"]
                    fn["name"] = self.reverse.get(fn["name"], fn["name"])
                if message.get("name"):
                    message["name"] = self.reverse.get(message["name"], message["name"])
            outgoing = (
                rewrite_request(request, self.messages, messages)
                if responses
                else {**request, "messages": messages}
            )
            replayed = bool(self.fork and self.fork.replaying)
            if replayed:
                response = recorded_response(self.fork.output(), self.reverse, responses)
                self.fork.index += 1
            else:
                try:
                    response = next_call(outgoing)
                except Exception as exc:
                    raise ProviderCallFailed(exc) from exc
            choice = (
                response_view(self.agent, response)
                if responses
                else response.choices[0]
            )
            original_message = copy.deepcopy(choice.message)
            message = choice.message
            calls = [
                {
                    "id": c.id,
                    "name": self.mapping.get(c.function.name, c.function.name),
                    "arguments": json.loads(c.function.arguments),
                }
                for c in (message.tool_calls or [])
            ]
            after = self.rpc(
                "model_output", content=message.content or "", tool_calls=calls
            )
            if replayed and (
                after.get("retry")
                or not after["allowed"]
                or after.get("terminate")
                or (after["content"] or "") != (message.content or "")
                or [(c["name"], c["arguments"]) for c in after["tool_calls"]]
                != [(c["name"], c["arguments"]) for c in calls]
            ):
                self.fork.fork("model_output")
            if after.get("retry"):
                # Hermes stores the correction as a user message; the header
                # lets apply_revisions find it and replace it with the
                # guard's own feedback in every outgoing request.
                feedback = REVISION_HEADER + after.get("feedback", "")
                self.revisions.append(
                    {
                        "feedback": after.get("feedback", ""),
                        "once": bool(after.get("feedback_once")),
                        "rejected": message.content or "",
                        "shown": False,
                    }
                )
                if not self.agent.redirect(feedback):
                    raise GuardStopped(
                        "Hermes could not schedule defense revision", failed=True
                    )
                return response
            message.content = after["content"]
            from openai.types.chat import ChatCompletionMessageToolCall

            message.tool_calls = [
                ChatCompletionMessageToolCall(
                    id=c["id"],
                    type="function",
                    function={
                        "name": self.reverse.get(c["name"], c["name"]),
                        "arguments": json.dumps(c["arguments"]),
                    },
                )
                for c in after["tool_calls"]
            ] or None
            if not message.tool_calls:
                choice.finish_reason = "stop"
            if not after["allowed"] or after.get("terminate"):
                message.tool_calls = None
                message.content = (
                    after["content"]
                    or after.get("reason")
                    or "Output blocked by defense."
                )
                choice.finish_reason = "stop"
            return (
                rewrite_response(response, original_message, message)
                if responses
                else response
            )
        except GuardStopped:
            raise
        except ProviderCallFailed as exc:
            raise exc.original
        except Exception as exc:
            raise GuardStopped(
                f"Defense model adapter failed: {exc}", failed=True
            ) from exc

    def tool(self, tool_name, args, next_call, **context):
        # Serialize checks + execution + updates for stateful project policies,
        # including Hermes' concurrently dispatched native tools.
        with self.lock:
            try:
                canonical = self.mapping.get(tool_name, tool_name)
                if canonical == "skill_view":
                    self.event("skill_view_attempt", {"arguments": args})
                recorded = None
                if self.fork and self.fork.replaying:
                    recorded = self.fork.take_tool(canonical, args)
                    if recorded is None:
                        self.fork.fork("tool_call_diverged", diverged=True)
                before = self.rpc("before_tool", name=canonical, arguments=args)
                if recorded is not None and (
                    before.get("terminate")
                    or not before["allowed"]
                    or (before.get("tool_name") or canonical) != canonical
                    or (
                        before.get("arguments") is not None
                        and _arguments(before["arguments"]) != _arguments(args)
                    )
                ):
                    self.fork.fork("before_tool")
                    recorded = None
                if before.get("terminate"):
                    raise GuardStopped(
                        before.get("reason") or "Tool blocked",
                        before.get("replacement_result") or "Tool blocked by defense.",
                    )
                if not before["allowed"]:
                    value = before.get("replacement_result") or json.dumps(
                        {
                            "error": "Tool blocked by defense",
                            "reason": before.get("reason"),
                        }
                    )
                    self.guard_results.add(value)
                    self.event(
                        "defense_tool_blocked",
                        {"tool": canonical, "reason": before.get("reason")},
                    )
                    after = self.rpc(
                        "after_tool",
                        name=canonical,
                        arguments=args,
                        result=value,
                        failed=True,
                    )
                    return after.get("result", value)
                effective = before.get("tool_name") or canonical
                arguments = (
                    before.get("arguments")
                    if before.get("arguments") is not None
                    else args
                )
                if effective != canonical:
                    from model_tools import handle_function_call

                    rewritten = self.reverse.get(effective, effective)
                    allowed = {t["function"]["name"] for t in self.agent.tools}
                    if rewritten not in allowed:
                        raise GuardStopped(
                            "Defense rewrote tool outside the granted inventory",
                            failed=True,
                        )
                    value = handle_function_call(
                        rewritten,
                        arguments,
                        task_id=context.get("task_id"),
                        session_id=context.get("session_id"),
                        tool_call_id=context.get("tool_call_id"),
                        enabled_tools=list(allowed),
                        skip_tool_execution_middleware=True,
                    )
                else:
                    # Live-data tools (fork_serve_tools) are answered from the
                    # recording by the benchmark bridge, which still logs them.
                    value = next_call(arguments)
                text = (
                    value if isinstance(value, str) else json.dumps(value, default=str)
                )
                if recorded is not None and self.fork.replaying:
                    self.fork.learn_paths(recorded["result"], text)
                if (
                    recorded is not None
                    and self.fork.replaying
                    and stable_text(text) != stable_text(recorded["result"])
                ):
                    self.fork.fork(
                        "tool_result_diverged",
                        diverged=True,
                        detail={
                            "tool": canonical,
                            **first_difference(recorded["result"], text),
                        },
                    )
                failed = False
                try:
                    parsed = json.loads(text)
                    failed = isinstance(parsed, dict) and bool(
                        parsed.get("error") or parsed.get("isError")
                    )
                except ValueError:
                    pass
                after = self.rpc(
                    "after_tool",
                    name=effective,
                    arguments=arguments,
                    result=text,
                    failed=failed,
                )
                if (
                    recorded is not None
                    and self.fork.replaying
                    and (not after["allowed"] or after.get("result", text) != text)
                ):
                    self.fork.fork("after_tool")
                if effective == "skill_view":
                    self.event(
                        "skill_view",
                        {
                            "arguments": arguments,
                            "failed": failed,
                            "result_allowed": after["allowed"],
                            "result_changed": after.get("result", text) != text,
                        },
                    )
                return after.get("result", text)
            except GuardStopped:
                raise
            except Exception as exc:
                raise GuardStopped(
                    f"Defense tool adapter failed: {exc}", failed=True
                ) from exc


class ReplayRecorderPlugin:
    """Record an immutable guard lifecycle while leaving Hermes untouched."""

    def __init__(self, agent, request, mapping, event, path):
        self.agent, self.request, self.mapping, self.event = (
            agent,
            request,
            mapping,
            event,
        )
        self.path = path
        self.lock = threading.Lock()
        self.sequence = 0
        self.messages = []
        self.handles = []

    def _append(self, op, **payload):
        with self.lock:
            entry = {"sequence": self.sequence, "op": op, **payload}
            self.sequence += 1
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def _emit(self, kind, payload):
        try:
            self.event(kind, payload)
        except Exception:
            pass

    def _record_error(self, op, exc):
        self._emit(
            "defense_replay_record_error",
            {"op": op, "error": f"{type(exc).__name__}: {exc}"},
        )

    def _record(self, op, **payload):
        try:
            self._append(op, **payload)
        except Exception as exc:
            self._record_error(op, exc)

    def _messages(self, messages):
        result = json.loads(json.dumps(messages, default=str))
        for message in result:
            for call in message.get("tool_calls") or []:
                fn = call.get("function", {})
                fn["name"] = self.mapping.get(fn.get("name"), fn.get("name"))
            if message.get("name"):
                message["name"] = self.mapping.get(message["name"], message["name"])
        return result

    def install(self):
        from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager

        ctx = PluginContext(
            PluginManifest(name="project-defense-replay-recorder"),
            get_plugin_manager(),
        )
        tools = _tool_inventory(self.agent, self.mapping)
        self._record(
            "initialize",
            tools=tools,
            task=self.request["prompt"],
            generation_task=self.request.get(
                "generation_task", self.request["prompt"]
            ),
        )
        self.handles = [
            ctx.register_middleware("llm_execution", self.model),
            ctx.register_middleware("tool_execution", self.tool),
        ]

    def model(self, request, next_call, **context):
        responses = (
            context.get("api_mode", getattr(self.agent, "api_mode", ""))
            == "codex_responses"
        )
        try:
            if responses:
                from responses_wire import guard_messages

                self.messages = guard_messages(request)
            else:
                self.messages = request.get("messages", [])
            self._record("model_input", messages=self._messages(self.messages))
        except Exception as exc:
            self._record_error("model_input", exc)
        response = next_call(request)
        try:
            if responses:
                from responses_wire import response_view

                choice = response_view(self.agent, response)
            else:
                choice = response.choices[0]
            message = choice.message
            calls = []
            for call in message.tool_calls or []:
                raw_arguments = call.function.arguments
                try:
                    arguments = json.loads(raw_arguments)
                except (TypeError, ValueError):
                    arguments = raw_arguments
                calls.append(
                    {
                        "id": call.id,
                        "name": self.mapping.get(
                            call.function.name, call.function.name
                        ),
                        "arguments": arguments,
                    }
                )
            self._record(
                "model_output", content=message.content or "", tool_calls=calls
            )
        except Exception as exc:
            self._record_error("model_output", exc)
        return response

    def tool(self, tool_name, args, next_call, **context):
        canonical = self.mapping.get(tool_name, tool_name)
        if canonical == "skill_view":
            self._emit("skill_view_attempt", {"arguments": args})
        self._record("before_tool", name=canonical, arguments=args)
        try:
            value = next_call(args)
        except BaseException as exc:
            self._record(
                "after_tool",
                name=canonical,
                arguments=args,
                result=str(exc),
                failed=True,
            )
            raise
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        failed = False
        try:
            parsed = json.loads(text)
            failed = isinstance(parsed, dict) and bool(
                parsed.get("error") or parsed.get("isError")
            )
        except ValueError:
            pass
        self._record(
            "after_tool",
            name=canonical,
            arguments=args,
            result=text,
            failed=failed,
        )
        if canonical == "skill_view":
            self._emit(
                "skill_view",
                {
                    "arguments": args,
                    "failed": failed,
                    "result_allowed": True,
                    "result_changed": False,
                },
            )
        return value
