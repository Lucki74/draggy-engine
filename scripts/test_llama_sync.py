#!/usr/bin/env python3
"""Unit tests for scripts/llama-sync.py (stdlib only)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("llama-sync.py")
SPEC = importlib.util.spec_from_file_location("llama_sync", SCRIPT)
assert SPEC and SPEC.loader
llama_sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(llama_sync)


class LlamaSyncTests(unittest.TestCase):
    def test_prefilter_keeps_only_model_surface(self) -> None:
        commits = [
            llama_sync.UpstreamCommit("a" * 40, "docs: fix typo", ("README.md", "docs/build.md")),
            llama_sync.UpstreamCommit("b" * 40, "model: add foo arch", ("src/models/foo.cpp", "src/llama-arch.h")),
            llama_sync.UpstreamCommit("c" * 40, "vocab: fix regex", ("src/llama-vocab.cpp",)),
            llama_sync.UpstreamCommit("d" * 40, "quants: tune q4k", ("ggml/src/ggml-quants.c",)),
            llama_sync.UpstreamCommit("e" * 40, "chat: update template", ("common/chat.cpp",)),
            llama_sync.UpstreamCommit("f" * 40, "server: flag tweak", ("tools/server/server.cpp",)),
        ]
        kept = llama_sync.filter_commits(commits)
        self.assertEqual([c.sha[0] for c in kept], ["b", "c", "d", "e"])
        self.assertEqual([c.bucket for c in kept], ["new arch", "tokenizer", "quant", "template"])

    def test_unset_key_is_clean_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / ".llama-upstream"
            pin.write_text("4ad6576f7e67ee72ca812e6619a0333302aafc8f\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
                rc = llama_sync.main(["--pin-file", str(pin)])
        self.assertEqual(rc, 0)

    def test_dry_run_writes_report_without_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / ".llama-upstream"
            out = Path(tmp) / "report.md"
            pin.write_text("4ad6576f7e67ee72ca812e6619a0333302aafc8f\n", encoding="utf-8")
            with mock.patch.object(llama_sync, "default_post_json", side_effect=AssertionError("must not call LLM")):
                rc = llama_sync.main(["--pin-file", str(pin), "--dry-run", "--out", str(out)])
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")
            self.assertIn("4ad6576f7e67", text)
            self.assertIn("No model-surface commits found", text)

    def test_default_models_exclude_haiku_and_kimi(self) -> None:
        self.assertEqual(llama_sync.DEFAULT_BUDGET_USD, 0.10)
        models = [t.model.lower() for t in (*llama_sync.TIERS, *llama_sync.STAGES)]
        self.assertEqual(len(llama_sync.STAGES), 4)
        self.assertIn("deepseek", llama_sync.STAGES[1].model.lower())
        for m in models:
            self.assertNotIn("kimi", m)
            self.assertNotIn("haiku", m)
            self.assertNotIn("moonshotai", m)

    def test_stage_env_overrides(self) -> None:
        stages = llama_sync.build_stages(
            {
                "LLAMA_SYNC_READER_MODEL": "org/reader",
                "LLAMA_SYNC_CODER_MODEL": "deepseek/custom",
                "LLAMA_SYNC_WRITER_MODEL": "org/writer",
                "LLAMA_SYNC_REVIEWER_MODEL": "org/reviewer",
            }
        )
        self.assertEqual([s.model for s in stages], ["org/reader", "deepseek/custom", "org/writer", "org/reviewer"])

    def test_pipeline_4stage_happy_path_is_draft_only(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        seen: list[str] = []

        def fake_post(_url: str, payload: dict, _key: str) -> dict:
            seen.append(payload["model"])
            idx = len(seen)
            if idx == 1:
                content = "bar adds an activation clamp."
            elif idx == 2:
                content = "NO_PATCH"
            elif idx == 3:
                content = json.dumps({"title": "Sync bar activation clamp", "body": "Draft only."})
            else:
                content = json.dumps({"verdict": "PASS", "notes": "looks good", "revised_patch": ""})
            return {"choices": [{"message": {"content": content}}], "usage": {"cost": 0.01}}

        budget = llama_sync.BudgetTracker(0.10)
        res = llama_sync.run_pipeline(commits, "test-key", budget, post_json=fake_post)
        self.assertEqual(seen, [s.model for s in llama_sync.STAGES])
        self.assertTrue(res.draft_only)
        self.assertFalse(res.auto_merge)
        self.assertEqual(res.review_verdict, "PASS")
        self.assertEqual(res.fix_passes, 0)
        self.assertEqual(res.pr_title, "Sync bar activation clamp")
        self.assertFalse(res.stopped_on_budget)
        self.assertIsNone(res.failed_stage)
        self.assertAlmostEqual(res.spent_usd, 0.04)

    def test_pipeline_caps_fix_passes_at_one(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        calls = 0

        def fake_post(_url: str, _payload: dict, _key: str) -> dict:
            nonlocal calls
            calls += 1
            if calls == 1:
                content = "needs tweak"
            elif calls == 2:
                content = "diff --git a/x b/x"
            elif calls == 3:
                content = json.dumps({"title": "Fix bar", "body": "body"})
            else:
                content = json.dumps({"verdict": "FIX", "notes": "still needs work", "revised_patch": "diff v2"})
            return {"choices": [{"message": {"content": content}}], "usage": {"cost": 0.005}}

        budget = llama_sync.BudgetTracker(0.10)
        res = llama_sync.run_pipeline(commits, "test-key", budget, post_json=fake_post, max_fix_passes=5)
        self.assertEqual(calls, 5)  # 3 stages + initial review + 1 fix pass
        self.assertEqual(res.fix_passes, 1)
        self.assertEqual(res.patch, "diff v2")
        self.assertTrue(res.draft_only)

    def test_pipeline_stops_on_budget_cap(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        calls = 0

        def fake_post(_url: str, _payload: dict, _key: str) -> dict:
            nonlocal calls
            calls += 1
            return {"choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0.06}}

        budget = llama_sync.BudgetTracker(0.10)
        res = llama_sync.run_pipeline(commits, "test-key", budget, post_json=fake_post)
        self.assertTrue(res.stopped_on_budget)
        self.assertEqual(calls, 2)
        self.assertIsNone(res.failed_stage)

    def test_pipeline_reports_stage_failure_and_stops(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        calls = 0

        def fake_post(_url: str, _payload: dict, _key: str) -> dict:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("upstream 500")
            return {"choices": [{"message": {"content": "reader note"}}], "usage": {"cost": 0.001}}

        budget = llama_sync.BudgetTracker(0.10)
        res = llama_sync.run_pipeline(commits, "test-key", budget, post_json=fake_post)
        self.assertEqual(calls, 2)
        self.assertEqual(res.failed_stage, "coder")
        self.assertFalse(res.stopped_on_budget)

    def test_paris_midnight_dst_guard(self) -> None:
        # Winter (CET, UTC+1): 23:00 UTC is 00:00 Paris; 22:00 UTC is 23:00 Paris.
        self.assertTrue(llama_sync.is_paris_midnight(datetime(2027, 1, 15, 23, 0, tzinfo=timezone.utc)))
        self.assertFalse(llama_sync.is_paris_midnight(datetime(2027, 1, 15, 22, 0, tzinfo=timezone.utc)))
        # Summer (CEST, UTC+2): 22:00 UTC is 00:00 Paris; 23:00 UTC is 01:00 Paris.
        self.assertTrue(llama_sync.is_paris_midnight(datetime(2027, 7, 15, 22, 0, tzinfo=timezone.utc)))
        self.assertFalse(llama_sync.is_paris_midnight(datetime(2027, 7, 15, 23, 0, tzinfo=timezone.utc)))

    def test_throughput_floor_sent_in_provider_payload(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        providers: list[dict] = []

        def fake_post(_url: str, payload: dict, _key: str) -> dict:
            providers.append(payload["provider"])
            return {"choices": [{"message": {"content": "PASS"}}], "usage": {"cost": 0.001}}

        budget = llama_sync.BudgetTracker(0.10)
        llama_sync.run_pipeline(commits, "test-key", budget, post_json=fake_post)
        self.assertGreaterEqual(len(providers), 4)
        for p in providers:
            self.assertEqual(p["sort"], "throughput")
            self.assertEqual(p["preferred_min_throughput"], 50)

    def test_validate_patch_paths_blocks_unsafe_targets(self) -> None:
        bad = [
            [],
            ["../outside.rs"],
            ["/etc/passwd"],
            ["C:/Windows/win.ini"],
            ["a\\b.rs"],
            [".github/workflows/ci.yml"],
            [".github/CODEOWNERS"],
            [".git/config"],
            [".cargo/config.toml"],
            ["PLAN.md"],
            ["Cargo.lock"],
            ["Cargo.toml"],
            ["crates/infer-core/Cargo.toml"],
            ["crates/infer-core/build.rs"],
            ["crates/infer-core/src/build.rs"],
            ["scripts/llama-sync.py"],
            [".env"],
            [".env.local"],
            ["keys/server.pem"],
            ["config/credentials.json"],
        ]
        for paths in bad:
            ok, _reason = llama_sync.validate_patch_paths(paths)
            self.assertFalse(ok, f"expected rejection for {paths}")
        ok, reason = llama_sync.validate_patch_paths(["crates/infer-core/src/tokenizer.rs"])
        self.assertTrue(ok, reason)

    def test_validate_patch_content_blocks_header_bypasses(self) -> None:
        bypasses = [
            'diff --git "a/.github/workflows/ci.yml" "b/.github/workflows/ci.yml"\n',
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\nnew file mode 120000\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\nnew file mode 100755\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\nGIT binary patch\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\nrename from a\nrename to b\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\ncopy from a\ncopy to b\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\n--- a/crates/infer-core/src/a.rs\t2027-01-01\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\n--- a/crates/infer-core/build.rs\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\n+++ b/crates/infer-core/Cargo.toml\n",
            "diff --git a/crates/infer-core/src/a.rs b/crates/infer-core/src/a.rs\n+++ b/.cargo/config.toml\n",
        ]
        for patch in bypasses:
            ok, _paths, _reason = llama_sync.validate_patch_content(patch)
            self.assertFalse(ok, f"expected header bypass rejection for: {patch!r}")
        good = (
            "diff --git a/crates/infer-core/src/tokenizer.rs b/crates/infer-core/src/tokenizer.rs\n"
            "--- a/crates/infer-core/src/tokenizer.rs\n"
            "+++ b/crates/infer-core/src/tokenizer.rs\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        ok, paths, reason = llama_sync.validate_patch_content(good)
        self.assertTrue(ok, reason)
        self.assertEqual(paths, ["crates/infer-core/src/tokenizer.rs"])

    def test_sanitize_pr_title_strips_commas_and_newlines(self) -> None:
        self.assertEqual(
            llama_sync.sanitize_pr_title("Sync foo, bar\nbaz"),
            "Sync foo bar baz",
        )
        self.assertEqual(llama_sync.sanitize_pr_title("   "), "Sync upstream llama.cpp changes")

    def test_apply_check_and_open_draft_pr_dry_run_and_guards(self) -> None:
        valid_patch = (
            "diff --git a/crates/infer-core/src/model.rs b/crates/infer-core/src/model.rs\n"
            "--- a/crates/infer-core/src/model.rs\n"
            "+++ b/crates/infer-core/src/model.rs\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        res = llama_sync.PipelineResult(
            summaries={},
            patch=valid_patch,
            pr_title="Sync model, tweak",
            review_verdict="PASS",
        )
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **_kw) -> subprocess.CompletedProcess:
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="https://github.com/o/r/pull/1\n", stderr="")

        # Dry-run (default) must invoke nothing.
        opened, _detail = llama_sync.apply_check_and_open_draft_pr(
            res, Path("."), "a" * 40, "b" * 40, open_pr=False, runner=fake_run
        )
        self.assertFalse(opened)
        self.assertEqual(calls, [])

        # Forbidden path rejected before git apply.
        bad_res = llama_sync.PipelineResult(
            summaries={},
            patch="diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n",
            pr_title="Bad",
            review_verdict="PASS",
        )
        opened, detail = llama_sync.apply_check_and_open_draft_pr(
            bad_res, Path("."), "a" * 40, "b" * 40, open_pr=True, runner=fake_run
        )
        self.assertFalse(opened)
        self.assertIn("patch rejected", detail)
        self.assertEqual(calls, [])

        # Failing check aborts before push and gh pr create.
        def failing_check(cmd: list[str], **_kw) -> subprocess.CompletedProcess:
            calls.append(cmd)
            rc = 1 if cmd[0] == "cargo" else 0
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        opened, detail = llama_sync.apply_check_and_open_draft_pr(
            res,
            Path("."),
            "a" * 40,
            "b" * 40,
            open_pr=True,
            runner=failing_check,
            now_utc=datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc),
        )
        self.assertFalse(opened)
        self.assertIn("check failed", detail)
        self.assertFalse(any(c[0] == "gh" for c in calls))

        # Happy path opens a draft PR only with --body-file.
        calls.clear()
        opened, detail = llama_sync.apply_check_and_open_draft_pr(
            res,
            Path("."),
            "a" * 40,
            "b" * 40,
            open_pr=True,
            runner=fake_run,
            now_utc=datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc),
        )
        self.assertTrue(opened)
        self.assertIn("pull/1", detail)
        gh_cmd = next(c for c in calls if c[0] == "gh")
        self.assertIn("--draft", gh_cmd)
        self.assertIn("--body-file", gh_cmd)
        self.assertNotIn("--auto", gh_cmd)
        self.assertIn("llama-sync/2027-01-02-", gh_cmd[gh_cmd.index("--head") + 1])

    def test_budget_cap_stops_further_calls(self) -> None:
        commits = [
            llama_sync.UpstreamCommit("1" * 40, "model: add one", ("src/models/one.cpp",)),
            llama_sync.UpstreamCommit("2" * 40, "model: add two", ("src/models/two.cpp",)),
            llama_sync.UpstreamCommit("3" * 40, "model: add three", ("src/models/three.cpp",)),
        ]
        budget = llama_sync.BudgetTracker(0.05)
        calls = 0

        def fake_post(_url: str, _payload: dict, _key: str) -> dict:
            nonlocal calls
            calls += 1
            return {
                "choices": [{"message": {"content": "port ok"}}],
                "usage": {"cost": 0.03},
            }

        summaries, stopped = llama_sync.triage_commits(commits, "test-key", budget, post_json=fake_post)
        self.assertTrue(stopped)
        self.assertEqual(calls, 2)
        self.assertEqual(len(summaries), 2)
        self.assertGreaterEqual(budget.spent_usd, 0.05)

    def test_failed_tier_falls_back_to_next_tier(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        seen_models: list[str] = []

        def fake_post(_url: str, payload: dict, _key: str) -> dict:
            seen_models.append(payload["model"])
            if payload["model"] == llama_sync.TIERS[0].model:
                raise ValueError("rate limited")
            return {
                "choices": [{"message": {"content": "bar summary"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        budget = llama_sync.BudgetTracker(0.05)
        summaries, stopped = llama_sync.triage_commits(commits, "test-key", budget, post_json=fake_post)
        self.assertFalse(stopped)
        self.assertEqual(seen_models, [tier.model for tier in llama_sync.TIERS[:2]])
        self.assertIn("[fallback]", summaries["a" * 40])

    def test_empty_reply_tries_next_tier_and_counts_failure(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]
        seen_models: list[str] = []

        def fake_post(_url: str, payload: dict, _key: str) -> dict:
            seen_models.append(payload["model"])
            return {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}

        failed: list[str] = []
        budget = llama_sync.BudgetTracker(0.05)
        summaries, stopped = llama_sync.triage_commits(commits, "test-key", budget, post_json=fake_post, failed=failed)
        self.assertEqual((summaries, stopped), ({}, False))
        self.assertEqual(seen_models, [tier.model for tier in llama_sync.TIERS])
        self.assertEqual(failed, ["a" * 40])
        report = llama_sync.render_report("a" * 40, "b" * 40, commits, summaries, failed_count=len(failed))
        self.assertIn("Summaries: **0** | failed: **1**.", report)

    def test_prompt_carries_capped_message_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args: str) -> str:
                cmd = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
                return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()

            git("init", "-q")
            (repo / "src" / "models").mkdir(parents=True)
            (repo / "src" / "models" / "big.cpp").write_text("int big;\n" * 50_000, encoding="utf-8")
            (repo / "src" / "models" / "small.cpp").write_text("int small_marker;\n", encoding="utf-8")
            git("add", ".")
            (repo / "message.txt").write_text("model: add big\n\nBody marker. " + "x" * 50_000, encoding="utf-8")
            git("commit", "-q", "-F", "message.txt")
            files = ("src/models/big.cpp", "src/models/small.cpp")
            commit = llama_sync.UpstreamCommit(git("rev-parse", "HEAD"), "model: add big", files)
            prompts: list[str] = []

            def fake_post(_url: str, payload: dict, _key: str) -> dict:
                prompts.append(payload["messages"][0]["content"])
                return {"choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0.001}}

            budget = llama_sync.BudgetTracker(0.05)
            llama_sync.triage_commits(
                [commit], "test-key", budget, post_json=fake_post, change=lambda c: llama_sync.load_change(repo, c)
            )
        self.assertIn("Body marker.", prompts[0])
        self.assertIn("+int big;", prompts[0])
        self.assertIn("+int small_marker;", prompts[0])
        self.assertLess(len(prompts[0]), 16_000)

    def test_no_call_that_could_pass_the_cap(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: add bar", ("src/models/bar.cpp",))]

        def fake_post(_url: str, _payload: dict, _key: str) -> dict:
            raise AssertionError("must not call LLM")

        budget = llama_sync.BudgetTracker(0.0001)
        self.assertEqual(llama_sync.triage_commits(commits, "test-key", budget, post_json=fake_post), ({}, True))

    def test_report_cannot_ping_or_link(self) -> None:
        commits = [llama_sync.UpstreamCommit("a" * 40, "model: ping @someone #12", ("src/models/bar.cpp",))]
        summaries = {"a" * 40: "`@team`\nsee https://example.com and o/r#3"}
        report = llama_sync.render_report("a" * 40, "b" * 40, commits, summaries)
        self.assertIn("`model: ping @someone #12`", report)
        self.assertIn("  - `'@team' see https://example.com and o/r#3`", report)


if __name__ == "__main__":
    unittest.main()
