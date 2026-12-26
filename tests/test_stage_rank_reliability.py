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

    def test_unproven_shortlist_is_marked_degraded_not_cached_as_a_success(self):
        with self.respond(lambda refs: [self.row(0, refs[1])]) as create:
            for _ in range(2):
                _, reasons = self.recommend()
                self.assertIn("llm_rank_unused_retrieval_order", reasons)
            self.assertEqual(create.call_count, 2)
