#!/usr/bin/env python3
"""Unit tests for scripts/llama-sync.py (stdlib only)."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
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
        self.assertEqual(seen_models, ["upstage/solar-mini-4-5", "deepseek/deepseek-v4.1-flash"])
        self.assertIn("[simple-port]", summaries["a" * 40])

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


if __name__ == "__main__":
    unittest.main()
