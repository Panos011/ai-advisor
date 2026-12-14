"""Paired workflow model probes. Offline by default; never contacts the app.

Run with the test Python plus tiktoken (o200k_base vocabulary). Offline rows
count JSON and message tokens, not provider overhead or time savings. --live
requires a separate WORKFLOW_EVAL_OPENAI_API_KEY, and uses synthetic goals
and public catalogue evidence only. No user history or Firebase operations.
"""
import argparse
import dataclasses
import json
import os
import time
from types import SimpleNamespace

import api


CASES = [
    ("Draft", "Draft weekly social posts from approved sources",
     "Produce a weekly campaign, require owner approval before publishing and report results."),
    ("Qualify", "Review leads and update the existing CRM",
     "Qualify prospects, check consent, get sales approval and log approved outreach in the CRM."),
    ("Review", "Extract invoice fields and flag discrepancies",
     "Check invoices against purchase orders and require finance approval before updating the ERP."),
]


def replay_rank(items, compact):
    # Fixed selections independent of the provider. Deliberately exercise both
    # positive and unknown assessments without inferring tool quality from them.
    requirements = [
        {"id": f"r{i}", "importance": "required", "statement": statement}
        for i, statement in enumerate(["Prepare input", "Perform task", "Export result"], 1)
    ]
    selected = []
    for tool in items[:8]:
        claims = tool["evidence_claims"]
        checks = []
        for i, req in enumerate(requirements):
            refs = [claims[i]["id"]] if i < len(claims) else []
            checks.append({
                "req" if compact else "requirement_id": req["id"],
                "status": "supported" if refs else "unknown",
                "refs" if compact else "evidence_claim_ids": refs,
            })
        selected.append({
            "id": tool["id"], "reason": "Matches the task in the supplied brief.",
            "best_for": "Weekly processing", "tradeoff": "Verify export limits.",
            "checks" if compact else "requirement_assessments": checks,
        })
    return {"intent": {"goal": "Prepare output", "inputs": ["brief"],
                       "outputs": ["report"], "requirements": requirements},
            "selected": selected}


PLAN_STEPS = [
    [
        ("research", "Check sources", "Verified campaign brief with current source links"),
        ("create", "Draft posts", "Channel-specific drafts with a source checklist"),
        ("review", "Owner signs off", "Owner-approved drafts and restricted publication schedule"),
        ("publish", "Schedule posts", "Published post identifiers with channel and timestamp"),
        ("measure", "Report outcomes", "Weekly report"),
    ],
    [
        ("research", "Qualify leads", "Shortlist with fit evidence and consent status"),
        ("review", "Sales approves consented leads", "Approved outreach list"),
        ("publish", "Log approved outreach", "Existing CRM records updated"),
    ],
    [
        ("create", "Extract invoice data", "Invoice fields and discrepancy flags"),
        ("review", "Match purchase orders", "Reconciled items and an exceptions report"),
        ("review", "Finance approves", "Signed list of approved payments"),
        ("publish", "Record approved items", "ERP entries"),
    ],
]


def replay_plan(index, concise):
    steps = []
    stage, job, goal = CASES[index]
    material = ["Weekly brief", "Prospect records", "Invoices and purchase orders"][index]
    for kind, action, output in PLAN_STEPS[index]:
        steps.append({"label": action, "action": action, "kind": kind,
                      "input": "@prev" if concise and steps else material,
                      "output": output, "capability_ids": [kind]})
        material = output
    return {"domain": stage, "complexity": "compound", "assumptions": [],
            "candidates": [{"id": "review", "title": job,
                            "rationale": "Owner checks each batch before release.",
                            "jobs": [{"label": stage, "focus_goal": goal, "steps": steps}]}]}


def measure(fn, live):
    api.begin_request_usage()
    api.begin_degradation_tracking()
    start = time.monotonic()
    result = fn()
    ms = round(1000 * (time.monotonic() - start))
    if api.current_degradation_reasons():
        raise RuntimeError("Degraded path; do not count as a speedup")
    if live:
        usage = api.current_request_usage()
        if usage["model_calls"] != 1:
            raise RuntimeError("Expected one measured model call")
        print(f"model_ms={ms} input={usage['input_tokens']} output={usage['output_tokens']}")
    return result


def offline_client():
    import tiktoken
    codec = tiktoken.get_encoding("o200k_base")

    def create(messages, response_format, **kwargs):
        name = response_format["json_schema"]["name"]
        if name == "workflow_architect":
            index = next(i for i, (_, _, goal) in enumerate(CASES) if goal in messages[1]["content"])
            payload = replay_plan(index, "@prev" in messages[0]["content"])
        else:
            items = json.loads(messages[1]["content"].split("Choose from these candidates:\n", 1)[1])
            payload = replay_rank(items, name == "workflow_rank")
        text = json.dumps(payload, separators=(",", ":"))
        prompt = sum(len(codec.encode_ordinary(m["content"])) for m in messages)
        print(f"message_tokens={prompt} replay_tokens={len(codec.encode_ordinary(text))}")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def main(live):
    settings = api.Settings(openai_api_key=None)
    if live:
        key = os.getenv("WORKFLOW_EVAL_OPENAI_API_KEY", "").strip()
        if not key or key == os.getenv("OPENAI_API_KEY", "").strip():
            raise SystemExit("Use a dedicated WORKFLOW_EVAL_OPENAI_API_KEY, not the app key.")
        client = api.OpenAI(api_key=key, base_url="https://api.openai.com/v1",
                            timeout=45, max_retries=0)
    else:
        client = offline_client()
    store = api.load_tool_store(settings)

    def service(**variants):
        return api.RecommendationService(store, client, dataclasses.replace(settings, **variants),
                                         api.RuntimeMetrics())

    for i, (stage, job, goal) in enumerate(CASES):
        query = f"Recommend tools specifically for the {stage} stage. Required job: {job}. Workflow outcome: {goal}."
        # Hold candidates fixed. Measure only generation, not retrieval or a full workflow.
        pool = api.keyword_scores(query, 24, store.meta)
        source = service()
        candidates = [source._candidate_for_id(idx, score) for score, idx in pool]
        if not candidates:
            raise RuntimeError("No local candidates")
        modes = ["baseline", "refs", "compact"]
        results = []
        for mode in modes[i:] + modes[:i]:
            svc = service(workflow_rank_format=mode)
            print(stage, len(candidates), mode, end=" ", flush=True)
            ranked, intent = measure(lambda: svc._rank_with_llm(
                query, candidates, 8, workflow_rank=mode != "baseline"), live)
            if not intent or not ranked:
                raise RuntimeError("No grounded ranking; review this case")
            results.append((ranked, intent))
            if live:
                print("selected", [row["id"] for row in ranked],
                      "requirements", len(intent["requirements"]),
                      "grounded", sum(bool(a["evidence"]) for row in ranked
                                      for a in row["requirement_assessments"]))
        if not live and results[1:] != results[:-1]:
            raise RuntimeError("Replay ranking changed")
        plans = []
        outline = " > ".join(action for _, action, _ in PLAN_STEPS[i])
        for concise in [bool(i % 2), not bool(i % 2)]:
            svc = service(concise_architect=concise)
            print(stage, "strategy", "concise" if concise else "baseline", end=" ", flush=True)
            plan = measure(lambda: svc.workflow_architect(goal, outline), live)
            api.WorkflowArchitectResponse.model_validate(plan)
            if plan["source"] != "llm":
                raise RuntimeError("Strategy unavailable")
            plans.append(plan)
            if live:
                print("strategies", len(plan["candidates"]), "steps", [
                    [step["label"] for job in c["jobs"] for step in job["steps"]]
                    for c in plan["candidates"]])
        if not live and plans[0] != plans[1]:
            raise RuntimeError("Replay strategy changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Paid isolated model comparison")
    main(parser.parse_args().live)
