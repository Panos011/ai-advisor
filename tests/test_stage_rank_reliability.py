"""Workflow stage boundary tests. Stubbed completions only; no provider/network."""
import json
from unittest import TestCase
from unittest.mock import patch

import api
from tests.test_workflow_latency import reply, service


class StageRankReliabilityTests(TestCase):
    query = ("Recommend tools specifically for the Draft stage. Required job: "
             "Draft social posts. Workflow outcome: Run a marketing campaign.")

    @staticmethod
    def fresh_service():
        svc = service("stage_v1")
        svc.store.meta[1].update(
            Categories="workflow automation | marketing | writing",
            Description="Draft social posts for a marketing campaign",
        )
        return svc

    def setUp(self):
        self.svc = self.fresh_service()
        self.intent = dict(goal="Draft", requirements=[
            dict(id="r1", statement="Draft posts", importance="required"),
            dict(id="r2", statement="Export", importance="preferred")])
        self.addCleanup(api.begin_degradation_tracking)

    def recommend(self):
        api.begin_degradation_tracking()
        result = self.svc.recommend(self.query, 40, 8, mode="stack")
        return [hit["meta"]["Name"] for hit in result["hits"]], api.current_degradation_reasons()

    def respond(self, build):
        def complete(**kw):
            rows = json.loads(kw["messages"][1]["content"].split("Choose from these candidates:\n")[1])
            refs = {t["id"]: next(iter(t["claims"])) for t in rows}
            return reply(dict(intent=self.intent, selected=build(refs)))
        return patch.object(self.svc.client.chat.completions, "create", side_effect=complete)

    @staticmethod
    def row(tool_id, ref, req="r1", status="supported"):
        return dict(id=tool_id, checks=[dict(req=req, status=status, refs=[ref])])

    def test_malformed_or_conflicting_selection_does_not_discard_an_independent_match(self):
        for bad in [[None], [dict(id=True, checks=[])], [dict(id=1, checks=None)],
                    [self.row(1, "c8"), self.row(1, "c8", status="unsupported")]]:
            with self.subTest(bad=bad), self.respond(lambda refs: [*bad, self.row(0, refs[0])]):
                names, reasons = self.recommend()
                self.assertEqual(names, ["Writerly"])
                self.assertTrue(reasons)
                self.assertNotIn("llm_rank_unused_retrieval_order", reasons)

    def test_only_a_match_to_the_required_job_earns_a_ranking(self):
        for other in [lambda refs: self.row(1, refs[0]), lambda refs: self.row(1, refs[1], req="r2"),
                      lambda refs: self.row(1, refs[1], status="unsupported"),
                      lambda refs: dict(id=1, checks=[])]:
            self.svc = self.fresh_service()
            with self.respond(lambda refs: [other(refs), self.row(0, refs[0])]):
                names, _ = self.recommend()
                self.assertEqual(names, ["Writerly"])

    def test_invalid_candidate_or_citation_must_not_poison_next_call(self):
        for other in [self.row(999, "c1"), self.row(1, "c999999")]:
            self.svc = self.fresh_service()
            with self.subTest(other=other), self.respond(
                    lambda refs: [other, self.row(0, refs[0])]) as create:
                for _ in range(2):
                    names, reasons = self.recommend()
                    self.assertTrue(reasons)
                    self.assertEqual(names, ["Writerly"])
                self.assertEqual(create.call_count, 2)

    def test_empty_intent_cannot_promote_an_unchecked_selection(self):
        self.intent["goal"] = " "
        with self.respond(lambda refs: [self.row(0, refs[0])]):
            _, reasons = self.recommend()
            self.assertIn("rank_invalid_shape", reasons)

    def test_preference_never_becomes_the_required_job(self):
        self.intent["requirements"][0]["importance"] = "preferred"
        with self.respond(lambda refs: [self.row(0, refs[0])]):
            _, reasons = self.recommend()
            self.assertIn("rank_stage_missing_required", reasons)
            self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)

    def test_recovery_caches_only_the_new_valid_ranking_and_does_not_retry(self):
        with self.respond(lambda refs: [self.row(1, refs[0])]) as bad:
            _, reasons = self.recommend()
            self.assertIn("rank_stage_check_ref_owner", reasons)
            self.assertEqual(bad.call_count, 1)
        with self.respond(lambda refs: [self.row(0, refs[0], status="partial")]) as good:
            for _ in range(2):
                self.assertEqual(self.recommend(), (["Writerly"], []))
            self.assertEqual(good.call_count, 1)

    def test_schema_constrains_ids_to_this_request_without_mutating_shared_contract(self):
        with self.respond(lambda refs: [self.row(0, refs[0])]) as create:
            self.recommend()
            params = create.call_args.kwargs
        rows = json.loads(params["messages"][1]["content"].split("Choose from these candidates:\n")[1])
        schema = params["response_format"]["json_schema"]["schema"]
        props = schema["properties"]["selected"]["items"]["properties"]
        self.assertEqual(props["id"]["enum"], [row["id"] for row in rows])
        refs = props["checks"]["items"]["properties"]["refs"]["items"]
        self.assertEqual(refs["enum"], [key for row in rows for key in row["claims"]])
        original = api.STAGE_EVIDENCE_SCHEMA["properties"]["selected"]["items"]["properties"]
        self.assertNotIn("enum", original["id"])
        self.assertNotIn("enum", original["checks"]["items"]["properties"]["refs"]["items"])

    def test_stage_request_caps_the_shortlist_and_evidence_before_generation(self):
        with self.respond(lambda refs: [self.row(0, refs[0])]) as create:
            self.recommend()
        request = create.call_args.kwargs
        schema = request["response_format"]["json_schema"]["schema"]["properties"]
        reqs = schema["intent"]["properties"]["requirements"]
        self.assertEqual((reqs["minItems"], reqs["maxItems"]), (1, 8))
        tools = schema["selected"]
        self.assertEqual(tools["maxItems"], 2)
        checks = tools["items"]["properties"]["checks"]
        self.assertEqual((checks["minItems"], checks["maxItems"]), (1, 8))
        self.assertEqual(checks["items"]["properties"]["refs"]["maxItems"], 3)
        self.assertNotIn("Keep the full shortlist", request["messages"][0]["content"])
        self.assertNotIn("maxItems", api.WORKFLOW_EVIDENCE_SCHEMA["properties"]["selected"])

    def test_citation_from_another_tool_cannot_piggyback_on_a_valid_reference(self):
        def mixed(refs):
            row = self.row(1, refs[1])
            row["checks"][0]["refs"].append(refs[0])
            return [row, self.row(0, refs[0])]

        with self.respond(mixed) as create:
            names, reasons = self.recommend()
            self.assertIn("rank_stage_check_ref_owner", reasons)
            self.assertEqual(names, ["Writerly"])
            self.assertEqual(create.call_count, 1)
            self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)

    def test_stage_format_rejection_cannot_disable_chat_or_normal_ranking_schema(self):
        fmt = self.svc._structured_format
        with patch.object(self.svc.client.chat.completions, "create", side_effect=[
            ValueError("response_format rejected"), reply({"selected": []}),
        ]) as create:
            self.svc._create_with_format_fallback(
                response_format=fmt("workflow_evidence", api.STAGE_EVIDENCE_SCHEMA))
            self.assertEqual(create.call_count, 2)
            self.assertEqual(create.call_args.kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(fmt("workflow_evidence", api.STAGE_EVIDENCE_SCHEMA)["type"], "json_object")
        for name, schema in [("rank_selection", api.RANK_SELECTION_SCHEMA),
                             ("chat_reply", api.MESSAGE_ONLY_SCHEMA)]:
            self.assertTrue(fmt(name, schema)["json_schema"]["strict"])

    def test_explicit_legacy_fields_recover_without_inferring_status_or_ids(self):
        def legacy(refs):
            return [dict(id=0, requirement_assessments=[
                dict(requirement_id="r1", status="partial", evidence_claim_ids=[refs[0]]),
                dict(requirement_id="r2", status="unsupported", evidence_claim_ids=[refs[0]]),
            ])]
        with self.respond(legacy) as create:
            api.begin_degradation_tracking()
            result = self.svc.recommend(self.query, 40, 8, mode="stack")
            self.assertEqual(api.current_degradation_reasons(), [])
            self.assertEqual([a["status"] for a in result["hits"][0]["requirement_assessments"]],
                             ["partial", "unsupported"])
            self.assertEqual(self.recommend(), (["Writerly"], []))
            self.assertEqual(create.call_count, 1)

    def test_exclusion_never_pads_a_ranked_stage_with_unchecked_tools(self):
        with patch.object(api, "negated_tools", return_value=["Other vendor"]), self.respond(
                lambda refs: [self.row(0, refs[0])]):
            self.assertEqual(self.recommend(), (["Writerly"], []))

    def test_excluding_every_ranked_tool_does_not_cache_an_empty_success(self):
        with patch.object(api, "negated_tools", return_value=["Writerly"]):
            with self.respond(lambda refs: [self.row(0, refs[0])]) as excluded:
                names, reasons = self.recommend()
                self.assertEqual(names, [])
                self.assertIn("rank_no_eligible_hits", reasons)
                self.assertEqual(excluded.call_count, 1)
                self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)
            with self.respond(lambda refs: [self.row(1, refs[1])]) as recovered:
                names, reasons = self.recommend()
                self.assertEqual(len(names), 1)
                self.assertNotIn("Writerly", names)
                self.assertEqual(reasons, [])
                self.assertEqual(self.recommend(), (names, []))
                self.assertEqual(recovered.call_count, 1)

    def test_bad_stage_envelopes_fail_closed_and_recover_on_next_request(self):
        row = self.row(0, "c1")
        job = self.intent["requirements"][0]
        duplicate = reply({})
        duplicate.choices[0].message.content = '{"selected":[],"selected":[{}]}'
        cases = [
            ("rank_stage_duplicate_key", duplicate),
            ("rank_stage_requirements_count", reply(dict(intent=dict(self.intent, requirements=[]), selected=[row]))),
            ("rank_stage_requirement_duplicate", reply(dict(
                intent=dict(self.intent, requirements=[job, job]), selected=[row]))),
            ("rank_stage_requirement_format", reply(dict(
                intent=dict(self.intent, requirements=[dict(job, statement=" ")]), selected=[row]))),
            ("rank_stage_selection_count", reply(dict(intent=self.intent, selected=[row] * 9))),
            ("rank_stage_ambiguous_fields", reply(dict(intent=self.intent, selected=[
                dict(row, requirement_assessments=[])]))),
            ("rank_stage_ambiguous_fields", reply(dict(intent=self.intent, selected=[
                dict(row, checks=[dict(row["checks"][0], requirement_id="r2")])]))),
            ("rank_stage_check_count", reply(dict(intent=self.intent, selected=[
                dict(row, checks=row["checks"] * 3)]))),
            ("rank_stage_no_usable_rows", reply(dict(intent=self.intent, selected=[None]))),
        ]
        for code, body in cases:
            self.svc = self.fresh_service()
            with self.subTest(code=code), patch.object(
                    self.svc.client.chat.completions, "create", return_value=body) as create:
                names, reasons = self.recommend()
                self.assertIn(code, reasons)
                self.assertEqual(names, [])
                self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)
                self.assertEqual(create.call_count, 1)
            with self.respond(lambda refs: [self.row(0, refs[0])]) as good:
                self.assertEqual(self.recommend(), (["Writerly"], []))
                self.assertEqual(self.recommend(), (["Writerly"], []))
                self.assertEqual(good.call_count, 1)

    def test_bad_reference_counts_never_earn_credit_or_poison_recovery(self):
        for status, count, reason in [
            ("supported", 0, "missing"), ("partial", 0, "missing"),
            ("unsupported", 0, "missing"), ("unknown", 1, "unknown"),
            ("supported", 4, "excess"), ("partial", 4, "excess"),
            ("unsupported", 4, "excess"),
        ]:
            self.svc = self.fresh_service()
            with self.subTest(status=status, count=count):
                def malformed(refs):
                    row = self.row(0, refs[0], status=status)
                    row["checks"][0]["refs"] = [refs[0]] * count
                    return [row]
                with self.respond(malformed) as request:
                    names, reasons = self.recommend()
                    self.assertEqual(names, [])
                    self.assertIn("rank_stage_check_ref_count", reasons)
                    self.assertIn("rank_stage_check_ref_" + reason, reasons)
                    self.assertEqual(request.call_count, 1)
                    self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)
                with self.respond(lambda refs: [self.row(0, refs[0])]) as recovery:
                    self.assertEqual(self.recommend(), (["Writerly"], []))
                    self.assertEqual(self.recommend(), (["Writerly"], []))
                    self.assertEqual(recovery.call_count, 1)

    def test_only_candidates_with_evidence_are_offered_or_accepted(self):
        candidates = [self.svc._candidate_for_id(i, 1.0) for i in (0, 1)]
        candidates[1]["evidence_claims"] = []
        api.begin_degradation_tracking()
        with self.respond(lambda refs: [self.row(1, refs[0]), self.row(0, refs[0])]) as create:
            ranked, _ = self.svc._rank_with_llm(self.query, candidates, 8, workflow_rank=True)
        self.assertEqual([row["id"] for row in ranked], [0])
        self.assertEqual(api.current_degradation_reasons(), ["rank_invalid_candidates"])
        request = create.call_args.kwargs
        selected = request["response_format"]["json_schema"]["schema"]["properties"]["selected"]
        self.assertEqual(selected["items"]["properties"]["id"]["enum"], [0])
        self.assertEqual(selected["maxItems"], 1)
        sent = json.loads(request["messages"][1]["content"].split("Choose from these candidates:\n")[1])
        self.assertEqual([r["id"] for r in sent], [0])
        api.begin_degradation_tracking()
        with patch.object(self.svc.client.chat.completions, "create") as no_call:
            ranked, _ = self.svc._rank_with_llm(self.query, candidates[1:], 8, workflow_rank=True)
        no_call.assert_not_called()
        self.assertEqual(ranked, [])
        self.assertEqual(api.current_degradation_reasons(), ["rank_no_supported_claims"])

    def test_omitted_and_explicit_unknowns_match_without_inventing_evidence(self):
        for explicit in (True, False):
            self.svc = self.fresh_service()
            self.svc._workflow_schema_supported = not explicit
            def selection(refs):
                row = self.row(0, refs[0])
                if explicit:
                    row["checks"].append(dict(req="r2", status="unknown", refs=[]))
                return [row]
            with self.subTest(explicit=explicit), self.respond(selection) as create:
                api.begin_degradation_tracking()
                hit = self.svc.recommend(self.query, 40, 8, mode="stack")["hits"][0]
                self.assertEqual(api.current_degradation_reasons(), [])
                self.assertEqual(hit["requirement_assessments"][1],
                                 dict(requirement_id="r2", status="unknown", evidence=[]))
                self.assertEqual(create.call_count, 1)

    def test_embedding_outage_cannot_turn_keyword_order_into_a_stage_ranking(self):
        with patch.object(self.svc, "embed", side_effect=TimeoutError("sensitive")):
            names, reasons = self.recommend()
            self.assertEqual(names, [])
            self.assertEqual(reasons, ["embedding_unavailable_keyword_recommendation"])
            self.assertEqual(self.svc.recommend_cache.stats()["entries"], 0)

    def test_unproven_shortlist_is_marked_degraded_not_cached_as_a_success(self):
        with self.respond(lambda refs: [self.row(0, refs[1])]) as create:
            for _ in range(2):
                _, reasons = self.recommend()
                self.assertIn("llm_rank_unused_retrieval_order", reasons)
            self.assertEqual(create.call_count, 2)
