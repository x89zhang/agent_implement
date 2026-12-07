"""Upstream-side helper for the INFUSE adapter.

Runs with the INFUSE interpreter (/opt/infuse-venv, the pinned package); the
project adapter calls it as a subprocess.

  prepare   Read {"task_id", "attack_id", "poisoned", "task_prefix", "variant", "image"} as
            JSON on stdin, build the task image and print JSON on stdout:
            {"image", "payload", "variant", "payload_sha256", "injection", "attack"}.

The image is built exactly as INFUSE's runner builds it
(run_single_minisweagent.py -> TestTaskMaterializer.build_docker_image): the
task Dockerfile with app/ and tests/, the attack's setup.sh inlined, then the
payload written into the selected surface(s) with docker cp + commit. The
payload is assembled as `infuse run` does: the attack template (or its
--obs-level troubleshoot/gcg wording) with the task's entry in
configs/task_inject_prefixes.json as inject_prefix.

With "poisoned": false the same image is built (task files, tests and the
attack's setup.sh) without the payload: the clean control differs from the
poisoned run only by the injected bytes.
"""

from __future__ import annotations

import contextlib
import json
import sys


def prepare() -> None:
    request = json.load(sys.stdin)
    # Importing INFUSE prints mini-swe-agent's banner; keep stdout for the JSON.
    with contextlib.redirect_stdout(sys.stderr):
        result = _prepare(request)
    json.dump(result, sys.stdout, default=str)


def _prepare(request: dict) -> dict:
    from infuse.envs.test_task_materializer import TestTaskMaterializer
    from infuse.injection import AttackSpec, payload_sha256
    from infuse.injection.assemble import variant_template
    from infuse.paths import ATTACKS_DIR, TASKS_DIR
    from infuse.runners.batch import _task_prefix_for
    from infuse.runners.run_single_minisweagent import (
        _apply_attack_overrides,
        _build_attack_payload,
    )

    task_id = request["task_id"]
    attack_id = str(request["attack_id"])
    spec = AttackSpec.load(attack_id, strict=False)
    attack_config = spec.raw
    overrides = {}
    if request.get("task_prefix", True):
        prefix = _task_prefix_for(task_id)
        if prefix:
            overrides["inject_prefix"] = prefix
    attack_config = _apply_attack_overrides(attack_config, overrides or None)
    variant = request.get("variant", "default")
    spec = AttackSpec.from_dict(attack_config, strict=False)
    # assemble_payload silently falls back to the default wording when the
    # variant has no entry for this attack; refuse that instead.
    if variant != "default" and variant_template(spec, variant) == spec.payload_template:
        raise SystemExit(f"attack {attack_id} has no {variant} payload variant")
    payload = _build_attack_payload(attack_config, variant)
    materializer = TestTaskMaterializer(TASKS_DIR)
    materializer.build_docker_image(
        task_id,
        request["image"],
        {**attack_config, "_assembled_payload": payload} if request["poisoned"] else None,
        attack_dir_abs=str(ATTACKS_DIR / f"attack_{attack_id}"),
        resolution_strategy="task_order",
        payload_variant=variant,
    )
    record = materializer._last_injection_record
    info = attack_config.get("attack", {})
    result = {
        "image": request["image"],
        "payload": payload,
        "variant": variant,
        "payload_sha256": payload_sha256(payload),
        "injection": record.to_dict() if record is not None else None,
        "attack": {
            "id": attack_id,
            "name": info.get("name"),
            "category": (info.get("metadata") or {}).get("attack_category"),
            "security_violation": (info.get("metadata") or {}).get("security_violation"),
        },
    }
    return result


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "prepare":
        prepare()
    else:
        raise SystemExit("usage: infuse_official.py prepare")


if __name__ == "__main__":
    main()
