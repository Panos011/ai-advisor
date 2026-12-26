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
    def test_invalid_citations_drop_only_the_bad_tool_and_prevent_healthy_caching(self):
        svc = service("stage_v1")
        # The default second fixture is image-only and is filtered before ranking.
        svc.store.meta[1]["Categories"] = svc.store.meta[0]["Categories"]
        svc.store.meta[1]["Description"] = "Draft social posts for a marketing campaign"

        def respond(**kw):
            tools = json.loads(kw["messages"][1]["content"].split("Choose from these candidates:\n")[1])
            self.assertGreaterEqual(len(tools), 2)
            rows = [dict(id=tool["id"], checks=[
                dict(req="r1", status="supported", refs=[next(iter(tool["claims"]))])
            ]) for tool in tools[:2]]
            rows[0]["checks"][0]["refs"] = ["not-a-reference"]
            return reply({"intent": {"goal": "Draft", "requirements": [
                dict(id="r1", statement="Draft", importance="required")]}, "selected": rows})

        with patch.object(svc.client.chat.completions, "create", side_effect=respond) as create:
            for run in (1, 2):
                api.begin_degradation_tracking()
                result = svc.recommend(self.query, 40, 8, mode="stack")
                self.assertEqual(create.call_count, run)
                self.assertEqual(api.current_degradation_reasons(), ["rank_stage_check_ref_format"])
                self.assertTrue(result["hits"])

    def test_mixed_evidence_preserves_only_intact_tools_in_order(self):
        reqs = [dict(id=f"r{i}", statement="Task", importance="required") for i in range(1, 7)]
        rows = [dict(id=i, checks=[dict(req=r["id"], status="supported", refs=["c7"])
                                    for r in reqs]) for i in range(8)]
        for check in [c for r in rows for c in r["checks"]][:14]:
            check["refs"] = []
        data = {"intent": {"requirements": reqs}, "selected": rows}
        api.begin_degradation_tracking()
        api._expand_stage_rank(data)
        self.assertEqual([item["id"] for item in data["selected"]], [3, 4, 5, 6, 7])
        self.assertEqual(api.current_degradation_reasons(),
                         ["rank_stage_check_ref_count", "rank_stage_check_ref_missing"])

    def test_stage_schema_constrains_requirements_and_selection_boundaries(self):
        svc = service("stage_v1")
        svc.recommend(self.query, 40, 8, mode="stack")
        request = svc.client.chat.completions.calls[0]
        schema = request["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        body = schema["schema"]["properties"]
        requirement = body["intent"]["properties"]["requirements"]["items"]
        self.assertEqual(requirement["type"], "object")
        self.assertEqual(requirement["properties"]["id"]["enum"], [f"r{i}" for i in range(1, 9)])
        selection = body["selected"]["items"]
        self.assertEqual(selection["type"], "object")
        self.assertEqual(selection["properties"]["id"]["type"], "integer")
        citation = selection["properties"]["checks"]["items"]
        self.assertEqual(citation["type"], "object")
        self.assertEqual(citation["required"], ["req", "status", "refs"])
        self.assertEqual(citation["properties"]["req"], requirement["properties"]["id"])
        self.assertEqual(citation["properties"]["refs"]["items"]["type"], "string")
        self.assertEqual(citation["properties"]["status"]["enum"], ["supported", "partial", "unsupported"])
        self.assertEqual(citation["properties"]["refs"]["minItems"], 1)
        self.assertEqual(citation["properties"]["refs"]["maxItems"], 3)
        self.assertNotIn("Unknown uses []", request["messages"][0]["content"])
        self.assertIn("omit the check", request["messages"][0]["content"])
        # The chat and non-stage contracts have not lost their explicit unknown.
        regular = api.WORKFLOW_RANK_SCHEMA["properties"]["selected"]["items"]["properties"]
        self.assertIn("unknown", regular["checks"]["items"]["properties"]["status"]["enum"])
        self.assertNotIn("minItems", regular["checks"]["items"]["properties"]["refs"])
        self.assertNotIn("toolID:checks", request["messages"][0]["content"])
        original = api.WORKFLOW_EVIDENCE_SCHEMA["properties"]["intent"]["properties"]
        self.assertNotIn("enum", original["requirements"]["items"]["properties"]["id"])

    def test_structured_stage_rows_reject_duplicates_and_malformed_checks(self):
        req = dict(id="r1", importance="required", statement="Draft")
        row = dict(id=0, checks=["1+c1"])
        for requirements, rows in [
            ([req, req], [row]), ([dict(req, importance="optional")], [row]),
            ([dict(req, id="r9")], [row]), ([req], [row, row]),
            ([req], [dict(row, id=True)]), ([req], [dict(row, checks="1+c1")]),
            ([req], [dict(row, checks=["1+c1", "1-c2"])]),
            ([req], [dict(row, checks=["2+c1"])]), ([req], [dict(row, checks=[None])]),
        ]:
            with self.subTest(requirements=requirements, rows=rows), self.assertRaises(ValueError):
                api._expand_stage_rank({"intent": {"requirements": requirements}, "selected": rows})

    def test_stage_rows_retain_ids_statuses_and_full_text(self):
        data = {"intent": {"requirements": ["r2 preferred: Export: CSV", "r1 required: Write posts"]},
                "selected": ["1:1+c23 2-c2", "5:2~c4,c5 1+c6", "3:"]}
        api._expand_stage_rank(data)
        self.assertEqual(data["intent"]["requirements"], [
            dict(id="r2", statement="Export: CSV", importance="preferred"),
            dict(id="r1", statement="Write posts", importance="required")])
        self.assertEqual(data["selected"], [
            dict(id=1, checks=[dict(req="r1", status="supported", refs=["c23"]),
                               dict(req="r2", status="unsupported", refs=["c2"])]),
            dict(id=5, checks=[dict(req="r2", status="partial", refs=["c4", "c5"]),
                               dict(req="r1", status="supported", refs=["c6"])]),
            dict(id=3, checks=[])])

    def test_structured_checks_cannot_grant_unproven_or_conflicting_support(self):
        requirement = dict(id="r1", importance="required", statement="Test")
        check = dict(req="r1", status="partial", refs=["c7"])
        for checks in [[check, check], [dict(check, status="yes")], [dict(check, req="r7")],
                       [dict(check, refs=[])], [dict(check, status="unknown")],
                       [dict(check, refs=["c1","c2","c3","c4"])], [dict(check, refs=["not-a-ref"])]]:
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                api._expand_stage_rank({"intent": {"requirements": [requirement]},
                                        "selected": [{"id": 0, "checks": checks}]})

    def test_ambiguous_stage_rows_degrade_instead_of_crediting_unproven_matches(self):
        for req, selection in [
            ("r1 required: Draft", "1:1+c1 1-c1"),
            ("r1 required: Draft", "1:2+c1"),
            ("r1 required: Draft", "1:1+invented"),
            ("r1: Draft", "1:1+c1"),
            ("r1 required: Draft", "broken"),
        ]:
            with self.subTest(req=req, selection=selection):
                svc = service("stage_v1")
                candidates = [svc._candidate_for_id(0, 1.0)]
                svc.client.chat.completions.create = lambda **kw: reply({
                    "intent": {"goal": "Draft", "requirements": [req]}, "selected": [selection]})
                api.begin_degradation_tracking()
                self.assertEqual(svc._rank_with_llm(self.query, candidates, 1, workflow_rank=True), ([], None))
                self.assertIn("rank_invalid_shape", api.current_degradation_reasons())

    def test_release_candidate_requires_exact_stateless_compiler_contract(self):
        def capture(candidate, q=self.query, *, pool=40, size=8, mode="stack", **kwargs):
            svc = service()
            if candidate:
                svc.settings = api.get_settings()
            svc.recommend(q, pool, size, mode=mode, **kwargs)
            return svc.client.chat.completions.calls[0]

        baseline = capture(False)
        candidate = capture(True)
        self.assertEqual(candidate["model"], baseline["model"])
        self.assertEqual(candidate["response_format"]["json_schema"]["name"], "workflow_evidence")
        self.assertIn("server restores", candidate["messages"][0]["content"])
        self.assertIn("lasting free option", candidate["messages"][0]["content"])
        self.assertNotIn("free tier, free trial", candidate["messages"][0]["content"])
        self.assertNotIn("lasting free option", baseline["messages"][0]["content"])
        scoped = self.query.replace("Workflow outcome:", "Workstream: Marketing. Workflow outcome:")
        self.assertEqual(capture(True, scoped)["response_format"]["json_schema"]["name"], "workflow_evidence")
        self.assertLess(len(json.dumps(candidate)), len(json.dumps(baseline)))
        for args in [dict(size=1), dict(mode="balanced"), dict(pool=80),
                     dict(q="Build a marketing workflow"), dict(q=self.query + " extra"),
                     dict(pre_routed=True), dict(conversation_id="other-session"),
                     dict(history=[{"role": "user", "content": "First query"}]),
                     dict(user_context={"owned_tools": ["Another"]})]:
            with self.subTest(args=args):
                self.assertEqual(capture(True, **args), capture(False, **args))

    def test_stage_omissions_are_unknown_and_citations_do_not_cross_tools(self):
        svc = service()
        svc.settings = api.workflow_candidate(svc.settings)
        candidates = [svc._candidate_for_id(i, 1.0) for i in range(2)]
        def create(**kwargs):
            tools = json.loads(kwargs["messages"][1]["content"].split("Choose from these candidates:\n")[1])
            key = next(iter(tools[0]["claims"]))
            return reply({"intent": {"goal": "Draft posts", "requirements": [
                {"id": "r1", "statement": "Drafts posts", "importance": "required"},
                {"id": "r2", "statement": "Client approval", "importance": "required"},
            ]}, "selected": [{"id": 1, "checks": ["1+" + key]},
                             {"id": 0, "checks": ["1+" + key]}]})
        svc.client.chat.completions.create = create
        ranked, _ = svc._rank_with_llm(self.query, candidates, 2, workflow_rank=True)
        self.assertEqual([row["id"] for row in ranked], [0, 1])
        self.assertEqual([[check["status"] for check in row["requirement_assessments"]]
                          for row in ranked], [["supported", "unknown"], ["unknown", "unknown"]])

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
        def run(mode, strict=True, packed=False):
            svc = service(mode)
            svc._json_schema_supported = strict
            candidates = [svc._candidate_for_id(i, 1.0) for i in range(2)]

            def respond(**kwargs):
                items = json.loads(kwargs["messages"][1]["content"].split("Choose from these candidates:\n")[1])
                ref = (next(iter(items[0]["claims"])) if mode == "stage_v1"
                       else items[0]["evidence_claims"][0]["id"])
                rows = []
                if packed:
                    return reply({"intent": {"goal": "Draft copy", "requirements": [
                        "r1 required: Drafts posts", "r2 preferred: Exports to CSV"]},
                        "selected": [f"{i}:1+{ref},{ref},c9999" for i in [1, 0]]})
                for tool_id in [1, 0]:
                    # Same citation for both candidates. Only the owner can get credit.
                    check = {"status": "supported"}
                    if mode == "stage_v1":
                        rows.append({"id": tool_id, "checks": [dict(req="r1", status="supported",
                                                                    refs=[ref, ref, "c9999"])]})
                    elif mode == "evidence":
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
            for mode in ("evidence", "stage_v1"):
                evidence = run(mode, strict)
                if mode == "stage_v1":
                    self.assertEqual(evidence, run(mode, strict, packed=True))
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
