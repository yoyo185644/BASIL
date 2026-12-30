"""LLM agent that diagnoses one incident by querying the evidence index through a few compact tools.

Tools (one LLM call per step, compact text observations):
  overview()             window, screening candidates, the most changed components with their strongest evidence
  component(name)        one component (or a Market service: its pods) in detail + reasons whose mapped metrics changed
  timeline(start, end)   which components started changing when (local times)
  answer(prediction)     final JSON in OpenRCA format
"""
from __future__ import annotations

import json
import re

import pandas as pd

from basil.agent.prompts import CLUSTER_TIME_NOTE, GUIDANCE, HOST_HINT, NETWORK_HINT, SYSTEM
from basil.agent.view import FIELD
from basil.common.tasks import required_root_count_from_instruction

# OpenRCA task type -> required answer fields (t = time, c = component, r = reason)
NEED = {1: "t", 2: "r", 3: "c", 4: "tr", 5: "tc", 6: "cr", 7: "tcr"}


def parse_json(text):
    m = re.search(r"\{.*\}", str(text), re.S)
    if not m:
        return None
    s = m.group(0)
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def build_system_prompt(view, instruction, need, n_roots, candidates, *, max_steps, host_hint):
    prompt = SYSTEM.format(max_steps=max_steps, instruction=instruction, fields=", ".join(FIELD[x] for x in need),
                           n_roots=n_roots, cand=candidates, rules=GUIDANCE)
    if "t" in need:
        prompt += CLUSTER_TIME_NOTE
    # evidence-triggered hints: added only when the window contains the evidence they talk about
    if view.has_network_event():
        prompt += NETWORK_HINT
    if host_hint and view.has_top_host():
        prompt += HOST_HINT
    return prompt


def _finalize(view, pred, need):
    """Keep only the required fields (OpenRCA format); the time comes from the answered component's own KPI onsets."""
    out = {}
    for i, (_k, v) in enumerate(sorted((pred or {}).items(), key=lambda kv: str(kv[0])), start=1):
        if not isinstance(v, dict):
            continue
        out[str(i)] = {FIELD[x]: str(v.get(FIELD[x], "")) for x in need}
        if "t" in need:
            t = view.cluster_onset(str(v.get(FIELD["c"], "")))
            if t:
                out[str(i)][FIELD["t"]] = pd.Timestamp(int(round(t)), unit="s", tz="UTC").tz_convert(view.tz).strftime("%Y-%m-%d %H:%M:%S")
    return out


def diagnose(view, instruction, task, candidates, llm, *, max_steps=8, host_hint=False, log=print):
    """Run the agent on one incident. `llm(messages) -> str`. Returns (prediction JSON string, LLM steps, messages)."""
    need = NEED[task]
    n_roots = required_root_count_from_instruction(instruction) or 1
    system = build_system_prompt(view, instruction, need, n_roots, candidates, max_steps=max_steps, host_hint=host_hint)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "Begin. Start with overview."}]
    pred, steps = {}, 0
    for step in range(max_steps + 1):
        if step == max_steps:
            msgs.append({"role": "user", "content": "Tool budget exhausted. Reply now with the answer action."})
        reply = llm(msgs)
        msgs.append({"role": "assistant", "content": reply})
        obj = parse_json(reply) or {}
        act = str(obj.get("action", "")).lower()
        args = obj.get("args") or {}
        steps += 1
        if act == "answer" or step == max_steps:
            p = args.get("prediction", args) if isinstance(args, dict) else {}
            pred = p if isinstance(p, dict) else {}
            break
        if act == "overview":
            obs = view.overview(need, n_roots)
        elif act == "component":
            obs = view.component(args.get("name", ""))
        elif act == "timeline":
            obs = view.timeline(args.get("start"), args.get("end"))
        else:
            obs = "Unknown action. Use overview, component, timeline or answer, as one JSON object."
        log(f"  step {steps}: {act} {json.dumps(args)[:80]} -> {len(obs)} chars")
        msgs.append({"role": "user", "content": obs})
    return json.dumps(_finalize(view, pred, need)), steps, msgs
