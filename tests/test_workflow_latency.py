"""Offline contract tests. No provider, Firebase or production credentials."""
import dataclasses
import json
from types import SimpleNamespace
from unittest import TestCase

import api
from tests.test_backend_unit import RecordingClient, make_service


def service(rank="baseline", concise=False):
    svc = make_service(RecordingClient())
    svc.settings = dataclasses.replace(
        svc.settings, workflow_rank_format=rank, concise_architect=concise,
    )
    svc.store.meta[0]["Categories"] = "workflow automation | marketing | writing"
    return svc


def reply(payload):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])


class RankingTests(TestCase):
    query = ("Recommend tools specifically for the Draft stage. Required job: "
             "Draft social posts. Workflow outcome: Run a marketing campaign.")

    def test_only_canonical_workflow_requests_opt_in(self):
        def capture(rank, query, mode):
            svc = service(rank)
            svc.recommend(query, 2, 2, mode=mode)
            return svc.client.chat.completions.calls[0]

        for query, mode in [(self.query, "balanced"), ("marketing workflow automation tools", "stack")]:
            self.assertEqual(capture("compact", query, mode), capture("baseline", query, mode))
        original = capture("baseline", self.query, "stack")
        compact = capture("compact", self.query, "stack")
        self.assertEqual(original["model"], compact["model"])
        self.assertIn('"id": "tool:', original["messages"][1]["content"])
        self.assertEqual(compact["response_format"]["json_schema"]["name"], "workflow_rank")
        self.assertIn('"id":"c1"', compact["messages"][1]["content"])

    def test_short_checks_keep_evidence_and_order_with_or_without_strict_schema(self):
        def run(mode, strict=True):
            svc = service(mode)
            svc._json_schema_supported = strict
            candidates = [svc._candidate_for_id(i, 1.0) for i in range(2)]

            def respond(**kwargs):
                items = json.loads(kwargs["messages"][1]["content"].split("Choose from these candidates:\n")[1])
                ref = items[0]["evidence_claims"][0]["id"]
                rows = []
                for tool_id in [1, 0]:
                    # Same citation for both candidates. Only the owner can get credit.
                    check = {"status": "supported"}
                    if mode == "compact":
                        check.update(req="r1", refs=[ref, ref, "invented"])
                        rows.append({"id": tool_id, "checks": [check]})
                    else:
                        check.update(requirement_id="r1", evidence_claim_ids=[ref, ref, "invented"])
                        rows.append({"id": tool_id, "requirement_assessments": [check]})
                return reply({"intent": {"goal": "Draft copy", "requirements": [
                    {"id": "r1", "statement": "Drafts posts", "importance": "required"},
                    {"id": "r2", "statement": "Exports to CSV", "importance": "preferred"},
                ]}, "selected": rows})

            svc.client.chat.completions.create = respond
            return svc._rank_with_llm(self.query, candidates, 2, workflow_rank=mode != "baseline")

        original = run("baseline")
        self.assertEqual(original, run("refs"))
        self.assertEqual(original, run("compact"))
        self.assertEqual(original, run("compact", strict=False))
        ranked, _ = original
        self.assertEqual([row["id"] for row in ranked], [0, 1])
        self.assertEqual(ranked[1]["requirement_assessments"][0]["status"], "unknown")
        self.assertEqual(ranked[0]["requirement_assessments"][1]["status"], "unknown")
        self.assertEqual(len(ranked[0]["requirement_assessments"][0]["evidence"]), 1)


class ArchitectureTests(TestCase):
    goal = "Review the weekly campaign, get owner approval and update the existing CRM."
    baseline = "Draft > Review > Publish"

    def call(self, concise, candidates):
        svc = service(concise=concise)
        messages = []

        def respond(**kwargs):
            messages.extend(kwargs["messages"])
            self.assertEqual(kwargs["model"], svc.settings.chat_model)
            self.assertEqual(kwargs["response_format"]["json_schema"]["schema"], api.WORKFLOW_ARCHITECT_SCHEMA)
            return reply({"complexity": "compound", "assumptions": ["CRM exists"], "candidates": candidates})

        svc.client.chat.completions.create = respond
        result = svc.workflow_architect(self.goal, self.baseline)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1]["content"], f"Goal: {self.goal}\n\nBaseline step outline:\n{self.baseline}")
        self.assertEqual(messages[0]["content"], api.CONCISE_ARCHITECT_SYSTEM if concise else api.WORKFLOW_ARCHITECT_SYSTEM)
        api.WorkflowArchitectResponse.model_validate(result)
        return result

    def test_distinct_strategies_preserve_complete_handoffs(self):
        def options(compact):
            draft = "Campaign draft with audience, sources, and channel-specific copy"
            return [{"title": title, "jobs": [{"label": "Campaign", "steps": [
                {"kind": "create", "input": "Brief", "output": draft, "capability_ids": ["text_generation"]},
                {"kind": "review", "action": "Owner approval", "input": "@prev" if compact else draft,
                 "output": "Approved campaign"},
                {"kind": "publish", "input": "Approved campaign plus CRM record", "output": "CRM update"},
            ]}]} for title in ["Batch review", "Rolling review"]]

        original = self.call(False, options(False))
        self.assertEqual(len(original["candidates"]), 2)
        self.assertEqual(original, self.call(True, options(True)))

    def test_bad_reference_discards_whole_candidate_not_an_approval_step(self):
        job = {"label": "Research", "steps": [{"output": "Report"}]}
        for value in ["@prev", "@prev + owner signature", "@PREV"]:
            with self.subTest(value=value):
                bad = {"jobs": [job, {"label": "Approval", "steps": [{"input": value}]}]}
                self.assertEqual(self.call(True, [bad])["source"], "unavailable")
                result = self.call(True, [bad, {"title": "Independent", "jobs": [job]}])
                self.assertEqual([c["title"] for c in result["candidates"]], ["Independent"])
