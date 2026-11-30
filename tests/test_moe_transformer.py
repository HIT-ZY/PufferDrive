"""Top-1 routing and integration tests for the fixed-window Drive policy."""

import contextlib
import importlib
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from tests import test_lstm_sequence as sequence_tests
from tests.test_drive_models import evaluation_module, fake_env, observations, policy_modules


def make_model(models, length=4, env=None, input_size=8, hidden_size=16, num_experts=3, num_layers=1):
    env = env or fake_env()
    return models.MoETransformer(
        env, models.Drive(env, input_size=input_size, hidden_size=hidden_size),
        sequence_length=length, dim_feedforward=2 * hidden_size,
        num_experts=num_experts, num_layers=num_layers)


def route_by_sign(moe):
    """Expert 0 gets positive first coordinates, expert 1 negative ones."""
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = 1.
        moe.router.weight[1, 0] = -1.


def ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        with policy_modules() as (models, _):
            moe = make_model(models).transformer.layers[0].moe
            route_by_sign(moe)
            ddp = torch.nn.parallel.DistributedDataParallel(
                moe, find_unused_parameters=True, broadcast_buffers=False)
            for step in range(2):
                inputs = torch.ones(1, rank + 1, 16)
                inputs[..., 0] = 1. if (rank + step) % 2 == 0 else -1.
                ddp.zero_grad(set_to_none=True)
                ddp(inputs).sum().backward()
                # Both ranks receive gradients from both active experts; the third stays unused.
                for expert in moe.experts[:2]:
                    assert expert[2].bias.grad.abs().sum() > 0
                assert moe.experts[2][2].bias.grad is None
            assert moe.token_counts.tolist() == [rank + 1, rank + 1, 0]
            torch.distributed.all_reduce(moe.token_counts)
            assert moe.token_counts.tolist() == [3, 3, 0]
    finally:
        torch.distributed.destroy_process_group()


class MoETransformerTests(unittest.TestCase):
    model_type = "moe_transformer"
    wrapper_name = "MoETransformer"
    temporal_weight_name = "transformer.layers.0.moe.router.weight"
    model = staticmethod(make_model)

    # Exercise the same rollout, reset, PPO and checkpoint contracts as the dense policy.
    setUp = sequence_tests.SequenceTests.setUp
    tearDown = sequence_tests.SequenceTests.tearDown
    test_config_checkpoint_and_validation = sequence_tests.SequenceTests.test_config_checkpoint_and_validation
    test_all_inference_entrypoints_use_the_same_windows = sequence_tests.SequenceTests.test_all_inference_entrypoints_use_the_same_windows
    test_uneven_chunks_match_full_minibatch_loss_and_gradients = sequence_tests.SequenceTests.test_uneven_chunks_match_full_minibatch_loss_and_gradients
    test_real_trainer_rollout_update_and_cross_batch_history = sequence_tests.SequenceTests.test_real_trainer_rollout_update_and_cross_batch_history
    test_continuous_inference_chunks_preserve_order_and_outputs = sequence_tests.SequenceTests.test_continuous_inference_chunks_preserve_order_and_outputs
    test_native_simulator_sequence_rollout = sequence_tests.SequenceTests.test_native_simulator_sequence_rollout
    test_cuda_training_with_amp_and_cpu_offload = sequence_tests.SequenceTests.test_cuda_training_with_amp_and_cpu_offload

    def config(self, selector, length=4, chunks=None):
        config = sequence_tests.SequenceTests.config(self, selector, length, chunks)
        config["policy"].update(input_size=8, hidden_size=16)
        config["transformer"]["dim_feedforward"] = 32
        config["moe"]["num_experts"] = 3
        selector.apply_model_type(config)
        return config

    def test_single_expert_matches_dense_transformer_in_training_and_inference(self):
        with policy_modules() as (models, _):
            env = fake_env()
            torch.manual_seed(42)
            dense = models.TransformerSequence(env, models.Drive(env, input_size=8, hidden_size=16),
                                               sequence_length=4, num_layers=2, dim_feedforward=32)
            torch.manual_seed(42)
            sparse = self.model(models, num_layers=2, num_experts=1)
            inputs = observations(12).reshape(3, 4, -1)
            for training in (True, False):
                with self.subTest(training=training), torch.set_grad_enabled(training):
                    logits, values = sparse.train(training)(inputs)
                    expected, target = dense.train(training)(inputs)
                    torch.testing.assert_close(logits[0], expected[0])
                    torch.testing.assert_close(values, target)
            # The no-grad pass above must not count towards training utilization.
            self.assertEqual(sparse.take_routing_counts().tolist(), [[12], [12]])
            self.assertEqual(sparse.take_routing_counts().tolist(), [[0], [0]])
            self.assertFalse(any("token_counts" in key for key in sparse.state_dict()))

    def test_token_dispatch_matches_weighted_expert_and_trains_router(self):
        with policy_modules() as (models, _):
            moe = self.model(models).transformer.layers[0].moe
            route_by_sign(moe)
            tokens = torch.randn(2, 3, 16)
            tokens[..., 0] = torch.tensor([[1., -2., 3.], [-1., 1., 2.]])
            with torch.no_grad():
                probabilities = moe.router(tokens).softmax(-1)
                gate, chosen = probabilities.max(-1)
                all_outputs = torch.stack([expert(tokens) for expert in moe.experts], dim=2)
                batch, step = torch.meshgrid(torch.arange(2), torch.arange(3), indexing="ij")
                expected = gate[..., None] * all_outputs[batch, step, chosen]
            for training in (True, False):
                with self.subTest(training=training), contextlib.ExitStack() as stack:
                    stack.enter_context(torch.set_grad_enabled(training))
                    calls = [stack.enter_context(patch.object(expert, "forward", wraps=expert.forward))
                             for expert in moe.experts]
                    actual = moe.train(training)(tokens)
                    torch.testing.assert_close(actual, expected)
                    self.assertEqual([call.call_count for call in calls], [1, 1, 0])
                    self.assertEqual([call.call_args.args[0].shape[0] for call in calls[:2]], [4, 2])
                    if training:
                        actual.square().sum().backward()
                        self.assertGreater(moe.router.weight.grad.norm().item(), 0)
                        for expert in moe.experts[:2]:
                            self.assertGreater(expert[0].weight.grad.norm().item(), 0)
                        self.assertIsNone(moe.experts[2][0].weight.grad)
            self.assertEqual(moe.token_counts.tolist(), [4, 2, 0])

    def test_expert_count_validation_and_checkpoint_mismatch(self):
        with policy_modules() as (models, selector), tempfile.TemporaryDirectory() as directory:
            evaluator = evaluation_module()
            config = self.config(selector)
            checkpoint = Path(directory) / "model.pt"
            torch.save(self.model(models).state_dict(), checkpoint)
            config["moe"]["num_experts"] = 2
            with self.assertRaises(RuntimeError):
                evaluator.load_policy(config, fake_env(), checkpoint, "cpu")
            for bad in (0, -1, 1.5, True):
                with self.subTest(bad=bad):
                    config["moe"]["num_experts"] = bad
                    with self.assertRaises(ValueError):
                        selector.apply_model_type(config)
                    with self.assertRaises(ValueError):
                        self.model(models, num_experts=bad)
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        evaluator.parse_args(["--checkpoint", "model.pt", "--moe.num-experts", str(bad)])

    def test_routing_fractions_aggregate_tokens_across_uneven_batches(self):
        with policy_modules() as (models, selector):
            Trainer = sequence_tests.load_trainer(importlib.import_module("pufferlib.sequence"))
            model = self.model(models)
            moe = model.transformer.layers[0].moe
            route_by_sign(moe)
            moe(torch.ones(1, 4, 16))
            moe(-torch.ones(2, 4, 16))
            trainer = SimpleNamespace(config=self.config(selector)["train"], uncompiled_policy=model,
                stats={}, losses={}, profile=[], sps=0, global_step=8, epoch=1, start_time=time.time(),
                ent_coef_initial=.005, total_epochs=3, optimizer=SimpleNamespace(param_groups=[dict(lr=.001)]),
                logger=Mock())
            with patch.dict(Trainer.mean_and_log.__globals__, dist_sum=lambda value, device: value):
                logs = Trainer.mean_and_log(trainer)
            self.assertEqual(logs["moe/num_experts"], 3)
            self.assertEqual(logs["moe/top_k"], 1)
            for i, expected in enumerate((1/3, 2/3, 0)):
                self.assertAlmostEqual(logs[f"moe/layer_0/expert_{i}_fraction"], expected)
            self.assertEqual(model.take_routing_counts().tolist(), [[0, 0, 0]])

    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                         "PyTorch Gloo unavailable")
    def test_ddp_reduces_gradients_with_different_unused_experts_on_each_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(ddp_worker, args=(rendezvous,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
