"""Offline contract tests. No provider, Firebase or production credentials."""
import dataclasses
import json
from types import SimpleNamespace
from unittest import TestCase

import api
from tests.test_backend_unit import FakeClient, RecordingClient, make_service
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch


def service(rank="baseline", concise=False):
    svc = make_service(RecordingClient())
    svc.settings = dataclasses.replace(
        svc.settings, workflow_rank_format=rank, concise_architect=concise,
    )
    svc.store.meta[0]["Categories"] = "workflow automation | marketing | writing"
    return svc


def reply(payload):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])


class CacheTests(TestCase):
    query = ("Recommend tools specifically for the Draft stage. Required job: "
             "Draft blog posts. Workflow outcome: Write a blog.")

    def setUp(self):
        self.client = FakeClient()
        self.svc = make_service(self.client)
        self.svc.store.meta[0]["Categories"] = "workflow automation | marketing | writing"

    def search(self, **kwargs):
        api.begin_degradation_tracking()
        result = self.svc.recommend(self.query, 40, 8, mode="stack", **kwargs)
        return result, api.current_degradation_reasons()

    def test_rank_faults_are_distinct_safe_and_not_retried_or_cached(self):
        def choice(content, finish="stop", refusal=None):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=content, refusal=refusal), finish_reason=finish)])

        limited = RuntimeError("private error")
        limited.status_code = 429
        for cause, output in [
            ("provider_rate_limit", limited),
            ("provider_timeout", TimeoutError("private error")),
            ("provider_connection", ConnectionError("private error")),
            ("refused", choice(None, refusal="private refusal")),
            ("truncated", choice('{"selected": []}', "length")),
            ("invalid_json", choice("private data")),
            ("invalid_shape", reply({"selected": "private data"})),
            ("empty_selection", reply({"selected": []})),
            ("no_eligible_hits", reply({"selected": [{"id": 999999}]})),
        ]:
            with self.subTest(cause=cause), patch.object(
                    self.client.chat.completions, "create", side_effect=[output]) as create:
                result, reasons = self.search()
                self.assertTrue(result["hits"])
                self.assertIn("rank_" + cause, reasons)
                self.assertNotIn("private", str(reasons))
                self.assertEqual(create.call_count, 1)
                self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)
        self.assertFalse(self.search()[1])

    def test_outage_recovery_is_not_masked_by_either_cache(self):
        self.client.embeddings.should_fail = True
        fallback, reasons = self.search()
        self.assertTrue(reasons and fallback["hits"])
        self.client.embeddings.should_fail = False
        with patch.object(self.client.chat.completions, "create", return_value=reply({})):
            fallback, reasons = self.search()
            self.assertTrue(reasons and fallback["hits"])
        self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)
        ranked, reasons = self.search()
        self.assertFalse(reasons)
        self.assertEqual(self.search()[0], ranked)
        self.assertEqual(self.client.embeddings.calls, 2)
        self.assertEqual(self.client.chat.completions.calls, 1)

    def test_simultaneous_identical_searches_share_work_not_mutable_results(self):
        for outage in (False, True):
            with self.subTest(outage=outage):
                client = FakeClient(embedding_failure=outage)
                self.svc = make_service(client)
                self.svc.store.meta[0]["Categories"] = "workflow automation | marketing | writing"
                joined = Event()
                create = client.embeddings.create
                def wait_for_join(**kwargs):
                    if not joined.wait(5):
                        raise TimeoutError("no follower")
                    return create(**kwargs)
                def count(name, amount=1):
                    if name == "recommend_inflight_join":
                        joined.set()
                with patch.object(client.embeddings, "create", wait_for_join), patch.object(
                        self.svc.metrics, "increment", count), ThreadPoolExecutor(2) as pool:
                    futures = [pool.submit(self.search) for _ in range(2)]
                    a, b = [f.result(timeout=8) for f in futures]
                self.assertTrue(joined.is_set())
                self.assertEqual(a, b)
                self.assertEqual(bool(a[1]), outage)
                self.assertEqual(client.embeddings.calls, 1)
                self.assertEqual(client.chat.completions.calls, 0 if outage else 1)
                self.assertIsNot(a[0]["hits"][0], b[0]["hits"][0])
                self.assertFalse(self.svc._flights)

    def test_owner_error_releases_key_and_separate_sessions_keep_their_shortlists(self):
        with patch.object(self.svc, "_recommend", side_effect=ValueError("bad input")):
            with self.assertRaises(ValueError):
                self.search()
        self.assertFalse(self.svc._flights)
        self.search()
        self.search(conversation_id="first")
        self.search(conversation_id="second")
        self.assertIsNot(self.svc.shortlists["first"], self.svc.shortlists["second"])


class RankingTests(TestCase):
    def test_lean_checks_restore_exact_ids_and_statuses(self):
        self.assertEqual(api._evidence_checks({"checks": ["1+c2", "2~c1,c4", "3-c2", "4?",
                                                          "1+bad", "0+c3", "6+c1:?", "7+"]}, lean=True),
                         api._evidence_checks({"checks": ["r1:s:c2", "r2:p:c1,c4", "r3:n:c2", "r4:?"]}))

    def test_lean_candidate_never_drops_distinct_description_or_citation(self):
        tool = dict(id=5, name="Tool", description="Transcribe", price="Free", categories="Audio",
                    evidence_claims=[dict(id="c1", source_field="Description", quote="Transcribe"),
                                     dict(id="c2", source_field="Features", quote="Export")])
        result = api._lean_candidate(tool)
        self.assertNotIn("description", result)
        self.assertEqual(result["claims"], {"c1": ["Description", "Transcribe"], "c2": ["Features", "Export"]})
        tool["description"] = "Transcribe and summarise"
        self.assertEqual(api._lean_candidate(tool)["description"], tool["description"])
        self.assertEqual(len(tool["evidence_claims"]), 2)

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

    def test_evidence_format_only_for_catalogue_backed_workflow_shortlists(self):
        for size, expected in [(1, "rank_selection"), (8, "workflow_evidence")]:
            svc = service("evidence")
            svc.recommend(self.query, 40, size, mode="stack")
            call = svc.client.chat.completions.calls[0]
            schema = call["response_format"]["json_schema"]
            self.assertEqual(schema["name"], expected)
            fields = schema["schema"]["properties"]["selected"]["items"]["required"]
            self.assertEqual("reason" in fields, size == 1)

    def test_evidence_wire_checks_are_explicit_not_positional(self):
        item = {"checks": ["r2:p:c2,c3", "r1:s:c1", "r3:n:c7", "r4:?",
                           "r5:s:", "r6:s:invented", None, "r7:s:c1:extra"]}
        checks = api._evidence_checks(item)
        self.assertNotIn("checks", item)
        self.assertEqual([r["status"] for r in checks], ["partial", "supported", "unsupported", "unknown"])
        self.assertEqual(checks[0]["requirement_id"], "r2")
        self.assertEqual(checks[0]["evidence_claim_ids"], ["c2", "c3"])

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
                    if mode == "evidence":
                        rows.append({"id": tool_id, "checks": [f"r1:s:{ref},{ref},c9999"]})
                    elif mode == "compact":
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
        for strict in (True, False):
            evidence = run("evidence", strict)
            for row in evidence[0]:
                self.assertTrue(row.pop("reason"))
            self.assertEqual(original, evidence)
        ranked, _ = original
        self.assertEqual([row["id"] for row in ranked], [0, 1])
        self.assertEqual(ranked[1]["requirement_assessments"][0]["status"], "unknown")
        self.assertEqual(ranked[0]["requirement_assessments"][1]["status"], "unknown")
        self.assertEqual(len(ranked[0]["requirement_assessments"][0]["evidence"]), 1)


class ArchitectureTests(TestCase):
    def test_lean_steps_preserve_fields_and_fail_closed(self):
        svc = service()
        svc.settings = dataclasses.replace(svc.settings, lean_architecture=True)
        first = dict(kind="create", label="Draft copy", action="=", input="Brief",
                     output="Campaign", capability_ids=["text_generation"])
        second = dict(kind="review", label="Approve", action="Owner reviews and signs", input="@prev",
                      output="Signed copy", capability_ids=["review", "approval_workflow"])

        def call(steps):
            def respond(**kwargs):
                self.assertEqual(kwargs["response_format"]["json_schema"]["name"], "lean_architect")
                self.assertEqual(kwargs["response_format"]["json_schema"]["schema"], api.WORKFLOW_ARCHITECT_SCHEMA)
                return reply({"candidates": [{"jobs": [{"label": "Campaign", "steps": steps}]}]})
            svc.client.chat.completions.create = respond
            result = svc.workflow_architect(self.goal, self.baseline)
            api.WorkflowArchitectResponse.model_validate(result)
            return result

        steps = call([first, second])["candidates"][0]["jobs"][0]["steps"]
        self.assertEqual(steps[0]["action"], "Draft copy")
        self.assertEqual(steps[1], dict(kind="review", label="Approve", action="Owner reviews and signs",
                                        input="Campaign", output="Signed copy", capability_ids=["review", "approval_workflow"]))
        for invalid in [[second], [first, "review|bad"], [first, dict(second, label="")],
                        [first, dict(second, input="@prev + signature")],
                        [first, dict(second, kind="bogus")], [first, None], [first] * 11]:
            self.assertEqual(call(invalid)["source"], "unavailable")

    def test_review_uses_same_model_schema_and_full_context(self):
        svc = service()
        svc.settings = dataclasses.replace(svc.settings, lean_review=True)
        result = dict(verdict="revise", summary="Missing approval.", why_this_should_work="Stages connect.",
                      risks=["Unsigned release"], strategy_improvements=["Assign owner"],
                      missing_business_steps=["Require an owner signature"])
        def respond(**kwargs):
            self.assertEqual(kwargs["model"], svc.settings.chat_model)
            self.assertEqual(kwargs["response_format"]["json_schema"]["schema"], api.WORKFLOW_CRITIC_SCHEMA)
            self.assertIn(api.WORKFLOW_CRITIC_SYSTEM, kwargs["messages"][0]["content"])
            self.assertIn(self.baseline, kwargs["messages"][1]["content"])
            self.assertIn(self.goal, kwargs["messages"][1]["content"])
            return reply(result)
        svc.client.chat.completions.create = respond
        self.assertEqual(svc.workflow_critic(self.goal, self.baseline), {"source": "llm", **result})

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
