"""Minimal temporary metadata fixtures. No model weights are read or created."""

import json
from pathlib import Path
import tempfile
import unittest

from tools.check_setup import snapshot


class Layout(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mtp = self.root / "mtp"
        self.mtp.mkdir()
        self.target = dict(
            model_type="iquest_q1",
            hidden_size=3072,
            num_hidden_layers=88,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            num_experts=256,
            num_experts_per_tok=8,
            intermediate_size=1536,
            sliding_window=4096,
            max_position_embeddings=65536,
        )
        self.draft = dict(
            model_type="iquest_q1_mtp",
            target_config=self.target,
            num_target_layers=88,
            num_draft_slots=3,
            sliding_window=512,
            max_position_embeddings=65536,
        )
        (self.root / "config.json").write_text(json.dumps(self.target))
        (self.root / "tokenizer.json").write_text("{}")
        self.write_draft()
        self.index = self.root / "model.safetensors.index.json"
        self.index.write_text(json.dumps({"weight_map": {"a": "p1", "b": "p2", "c": "p2"}}))
        for path in [self.root / "p1", self.root / "p2", self.mtp / "model.safetensors"]:
            path.write_text("mock")

    def write_draft(self):
        (self.mtp / "config.json").write_text(json.dumps(self.draft))

    def test_count_and_missing_shard(self):
        self.assertEqual(snapshot(self.root), (2, 1))
        (self.root / "p2").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty shard"):
            snapshot(self.root)

    def test_config_pair(self):
        self.draft["target_config"] = {"other": True}
        self.write_draft()
        with self.assertRaisesRegex(ValueError, "target_config"):
            snapshot(self.root)

    def test_three_steps(self):
        self.draft["num_draft_slots"] = 2
        self.write_draft()
        with self.assertRaisesRegex(ValueError, "three draft"):
            snapshot(self.root)

    def test_released_draft_capacity(self):
        self.draft["num_draft_slots"] = 7
        self.write_draft()
        self.assertEqual(snapshot(self.root), (2, 1))
        self.draft["sliding_window"] = 4096
        self.write_draft()
        with self.assertRaisesRegex(ValueError, "draft window"):
            snapshot(self.root)

    def test_top_k(self):
        self.target["num_experts_per_tok"] = 4
        (self.root / "config.json").write_text(json.dumps(self.target))
        self.write_draft()
        with self.assertRaisesRegex(ValueError, "num_experts_per_tok"):
            snapshot(self.root)

    def test_index_path(self):
        self.index.write_text(json.dumps({"weight_map": {"x": "../p1"}}))
        with self.assertRaisesRegex(ValueError, "relative"):
            snapshot(self.root)
