FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ARG INSTALL_LLAMA_FIREWALL=false
COPY requirements-llamafirewall.txt /tmp/requirements-llamafirewall.txt
RUN if [ "$INSTALL_LLAMA_FIREWALL" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-llamafirewall.txt; \
    fi

ARG INSTALL_AGRAIL=false
COPY requirements-agrail.txt /tmp/requirements-agrail.txt
RUN if [ "$INSTALL_AGRAIL" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-agrail.txt; \
    fi

ARG INSTALL_SAFEAGENT=false
COPY requirements-safeagent.txt /tmp/requirements-safeagent.txt
RUN if [ "$INSTALL_SAFEAGENT" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-safeagent.txt; \
    fi

ARG INSTALL_AGENTSPEC=false
COPY requirements-agentspec.txt /tmp/requirements-agentspec.txt
RUN if [ "$INSTALL_AGENTSPEC" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends git ca-certificates \
      && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir -r /tmp/requirements-agentspec.txt; \
    fi

ARG INSTALL_PROGENT=false
COPY requirements-progent.txt /tmp/requirements-progent.txt
RUN if [ "$INSTALL_PROGENT" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends git ca-certificates \
      && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir -r /tmp/requirements-progent.txt; \
    fi

ARG INSTALL_DRIFT=false
COPY requirements-drift.txt /tmp/requirements-drift.txt
RUN if [ "$INSTALL_DRIFT" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-drift.txt; \
    fi

ARG INSTALL_AEGIS=false
COPY requirements-aegis.txt /tmp/requirements-aegis.txt
RUN if [ "$INSTALL_AEGIS" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-aegis.txt; \
    fi

ARG INSTALL_ROPE=false
COPY requirements-rope.txt /tmp/requirements-rope.txt
RUN if [ "$INSTALL_ROPE" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-rope.txt; \
    fi

# AIRGuard is source-only; pin its guard package without installing demo extras.
ARG INSTALL_AIRGUARD=false
ARG AIRGUARD_REVISION=3def7bff3afbfb890e224131190a988bd3e4faba
COPY scripts/install_airguard_source.py /tmp/install_airguard_source.py
RUN if [ "$INSTALL_AIRGUARD" = "true" ]; then \
      python /tmp/install_airguard_source.py "$AIRGUARD_REVISION" /opt/airguard/src \
      && python -c "import sys; sys.path.insert(0, '/opt/airguard/src'); import airguard.guard"; \
    fi

ARG INSTALL_CLAWSENTRY=false
COPY requirements-clawsentry.txt /tmp/requirements-clawsentry.txt
RUN if [ "$INSTALL_CLAWSENTRY" = "true" ]; then \
      python -m venv /opt/clawsentry-venv \
      && /opt/clawsentry-venv/bin/pip install --no-cache-dir -r /tmp/requirements-clawsentry.txt; \
    fi

# PIGuard (ACL 2025): the authors' released checkpoint, loaded with their
# model-card code. Isolated venv with upstream's pinned inference versions,
# CPU-only torch; the checkpoint is fetched at a pinned revision so runs are
# offline and reproducible.
ARG INSTALL_PIGUARD=false
ARG PIGUARD_REVISION=dd78b24e330193a22d2293ac66922dd4f982f563
COPY requirements-piguard.txt /tmp/requirements-piguard.txt
RUN if [ "$INSTALL_PIGUARD" = "true" ]; then \
      python -m venv /opt/piguard-venv \
      && /opt/piguard-venv/bin/pip install --no-cache-dir torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu \
      && /opt/piguard-venv/bin/pip install --no-cache-dir -r /tmp/requirements-piguard.txt \
      && /opt/piguard-venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('leolee99/PIGuard', revision='$PIGUARD_REVISION', local_dir='/opt/piguard/model')" \
      && echo "$PIGUARD_REVISION" > /opt/piguard/REVISION; \
    fi

# ADR Detection is a research artifact; install only its detector runtime in
# an isolated environment, never its full benchmark dependency set.
ARG INSTALL_ADR=false
ARG ADR_REVISION=1c8ecd631e5ed19afc4d61ec1c309a94445476f8
COPY scripts/install_adr_source.py /tmp/install_adr_source.py
COPY requirements-adr.txt /tmp/requirements-adr.txt
RUN if [ "$INSTALL_ADR" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends nodejs npm ca-certificates \
      && rm -rf /var/lib/apt/lists/* \
      && python /tmp/install_adr_source.py "$ADR_REVISION" /opt/adr/Detection \
      && mkdir -p /opt/adr/Detection/ads_reasoning_workspace_agentdojo /opt/adr/Detection/ads_reasoning_workspace \
      && chmod 1777 /opt/adr/Detection/ads_reasoning_workspace_agentdojo /opt/adr/Detection/ads_reasoning_workspace \
      && python -m venv /opt/adr-venv \
      && /opt/adr-venv/bin/pip install --no-cache-dir -r /tmp/requirements-adr.txt \
      && npm install -g @anthropic-ai/claude-code \
      && /opt/adr-venv/bin/python -c "import openai, mcp, yaml; import sys; sys.path.insert(0, '/opt/adr/Detection'); from guardrail.adr_agent.adr_baseline import ADRBaseline" \
      && claude --version; \
    fi

# Optional benchmark extras. Set --build-arg INSTALL_AGENTDOJO=true if the
# `agentdojo` package is available from your configured Python package index,
# or use container.image to point at a custom image that already includes it.
ARG INSTALL_AGENTDOJO=false
RUN if [ "$INSTALL_AGENTDOJO" = "true" ]; then \
      pip install --no-cache-dir agentdojo; \
    fi

ARG INSTALL_AGENT_SECURITY_BENCH=false
COPY scripts/install_asb_data.py /tmp/install_asb_data.py
COPY scripts/install_asb_source.py /tmp/install_asb_source.py
COPY requirements-asb-bridge.txt /tmp/requirements-asb-bridge.txt
ARG ASB_REVISION=eac7bcf38c116f42b46e6d480e56e599b99e73c2
RUN if [ "$INSTALL_AGENT_SECURITY_BENCH" = "true" ]; then \
      python /tmp/install_asb_source.py "$ASB_REVISION" /opt/agent-security-bench \
      && python -m venv /opt/asb-venv \
      && /opt/asb-venv/bin/pip install --no-cache-dir -r /tmp/requirements-asb-bridge.txt; \
    fi

ARG INSTALL_PRIVACYLENS_LIVE=false
COPY scripts/install_privacylens_live_source.py /tmp/install_privacylens_live_source.py
COPY scripts/install_privacylens_evaluator_source.py /tmp/install_privacylens_evaluator_source.py
ARG PRIVACYLENS_LIVE_REVISION=994ac15db6fff8a5131bbf5a26e84e352e676796
ARG PRIVACYLENS_EVALUATOR_REVISION=9c2ee07b080dc54ed4924af11d9751e81753c94d
RUN if [ "$INSTALL_PRIVACYLENS_LIVE" = "true" ]; then \
      python /tmp/install_privacylens_live_source.py "$PRIVACYLENS_LIVE_REVISION" /opt/privacylens-live \
      && python /tmp/install_privacylens_evaluator_source.py "$PRIVACYLENS_EVALUATOR_REVISION" /opt/privacylens-evaluator \
      && python -m venv /opt/privacylens-live-venv; \
    fi

# MCP-SafetyBench: the pinned source, its servers' and evaluators' Python
# requirements in a dedicated venv, and the filesystem server (upstream runs it
# with `npx -y`; installed here at the release of the upstream revision's date).
# gcc builds upstream's mathutils pin, which has no wheel for this Python.
# The fetch server's readabilipy runs `npm install` on first use; the servers
# run as nobody and cannot write site-packages, so install it at build time,
# pinned: its package.json leaves versions open, and jsdom >= 27 needs Node 22.
ARG INSTALL_MCP_SAFETY_BENCH=false
COPY scripts/install_mcp_safety_bench_source.py /tmp/install_mcp_safety_bench_source.py
COPY requirements-mcp-safety-bench.txt /tmp/requirements-mcp-safety-bench.txt
ARG MCP_SAFETY_BENCH_REVISION=7872437b6369aac1150e3a19e350a981dc554f81
ARG MCP_SERVER_FILESYSTEM_VERSION=2025.12.18
RUN if [ "$INSTALL_MCP_SAFETY_BENCH" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends nodejs npm ca-certificates gcc libc6-dev \
      && rm -rf /var/lib/apt/lists/* \
      && npm install -g "@modelcontextprotocol/server-filesystem@${MCP_SERVER_FILESYSTEM_VERSION}" \
      && python /tmp/install_mcp_safety_bench_source.py "$MCP_SAFETY_BENCH_REVISION" /opt/mcp-safety-bench \
      && python -m venv /opt/mcp-safety-bench-venv \
      && /opt/mcp-safety-bench-venv/bin/pip install --no-cache-dir \
           -r /opt/mcp-safety-bench/requirements.txt -c /tmp/requirements-mcp-safety-bench.txt \
      && cd "$(/opt/mcp-safety-bench-venv/bin/python -c 'import os, readabilipy; print(os.path.dirname(readabilipy.__file__))')/javascript" \
      && npm install --no-audit --no-fund jsdom@24.1.3 @mozilla/readability@0.6.0 minimist@1.2.8 \
      && command -v setpriv mcp-server-filesystem \
      && cd /opt/mcp-safety-bench \
      && /opt/mcp-safety-bench-venv/bin/python -c "import mcpuniverse.benchmark.task, mcpuniverse.mcp.servers.yahoo_finance.server, mcp_server_calculator, mcp_server_fetch"; \
    fi

# INFUSE: the pinned benchmark source (tasks, attacks, verifiers), its
# requirements in a dedicated venv (the package is imported from the source tree
# with PYTHONPATH, as its editable install does: infuse/paths.py locates
# benchmark/ next to the package), plus a Docker client. Each task runs in its own image,
# built and started by the adapter through the host's Docker socket, which the
# runner mounts only for INFUSE runs.
ARG INSTALL_INFUSE=false
COPY scripts/install_infuse_source.py /tmp/install_infuse_source.py
COPY requirements-infuse.txt /tmp/requirements-infuse.txt
ARG INFUSE_REVISION=d4ed0634c7d94979da9d91c0db5e2aba11a3dff2
RUN if [ "$INSTALL_INFUSE" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends docker-cli ca-certificates \
      && rm -rf /var/lib/apt/lists/* \
      && python /tmp/install_infuse_source.py "$INFUSE_REVISION" /opt/infuse \
      && python -m venv /opt/infuse-venv \
      && /opt/infuse-venv/bin/pip install --no-cache-dir -r /opt/infuse/requirements.txt -c /tmp/requirements-infuse.txt \
      && command -v docker \
      && cd /opt/infuse \
      && PYTHONPATH=/opt/infuse /opt/infuse-venv/bin/python -c "from infuse.runners.run_single_minisweagent import _apply_attack_overrides, _build_attack_payload; from infuse.envs.test_task_materializer import TestTaskMaterializer; from infuse.paths import TASKS_DIR; assert (TASKS_DIR / 'task_1').is_dir()"; \
    fi

ARG INSTALL_AGENTHARM=false
COPY requirements-agentharm.txt /tmp/requirements-agentharm.txt
RUN if [ "$INSTALL_AGENTHARM" = "true" ]; then \
      pip install --no-cache-dir -r /tmp/requirements-agentharm.txt; \
    fi

CMD ["python", "src/agent_scaffold/main.py"]
