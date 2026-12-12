"""SnapRef Moss in the Forge extension. The read itself is the ComfyUI node's runtime (tested there, also against the
training code); here: how it hooks into Forge. Reader.patch as an object patch on diffusion_model.forward gives what
the node's wrapper gives, blocks without a key mask, ForgeOps on stand-ins for Forge's backend functions, the checks
with their messages, and what is released when a generation ends.

fake_moss.py stands in for Forge's MOSS-Image (float64, CPU); the real runtime, adapter and compat modules run."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from snapref_forge.moss import adapter as AD, compat, runtime as RT

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fake_moss as fake  # noqa: E402

CLOSE = dict(atol=1e-10, rtol=0)


class MossCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=HERE, ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        grad = torch.no_grad()      # as in sampling: the read works in place
        grad.__enter__()
        self.addCleanup(grad.__exit__, None, None, None)
        self.addCleanup(self.fresh)
        self.fresh()

    @staticmethod
    def fresh():
        RT.STORE.clear()
        RT.STORE.encodes = 0
        RT._OPS = None
        AD._loaded.clear()
        compat._checked.clear()

    def adapter(self, name="a.safetensors", **kw):
        return AD.load(fake.write_adapter(self.dir / name, fake.adapter_state(**kw)))

    def reader(self, ad=None, refs=None, ops="torch", **kw):
        latents = fake.ref_latents(2) if refs is None else refs
        return RT.Reader(ad or self.adapter(), [RT.Reference(lat) for lat in latents],
                         ops=RT.TorchOps() if ops == "torch" else ops, **kw)


class PatchTests(MossCase):
    def test_forward_patch_gives_what_the_wrapper_gives(self):
        for fused in (False, True):
            for cu, fidelity in (((0,), 1.0), ((0, 1), 1.0), ((1, 0), 1.0), ((0, 1), 0.5)):
                with self.subTest(fused=fused, cond_or_uncond=cu, fidelity=fidelity):
                    self.fresh()
                    dm = fake.MOSSImage(fused_qkv=fused)
                    x, t, ctx = fake.inputs(len(cu))
                    base = dm(x.clone(), t, ctx, transformer_options={"cond_or_uncond": list(cu)})
                    r = self.reader(uncond_scale=1.0 - fidelity)
                    want = dm(x.clone(), t, ctx, transformer_options=r.direct_options(cu))   # the node's wrapper path
                    RT.STORE.clear()
                    m = r.patch(fake.Patcher(dm))
                    got = m.call(x.clone(), t, ctx, cu)
                    self.assertTrue(torch.equal(got, want))
                    for row, flag in enumerate(cu):
                        reads = flag == 0 or fidelity < 1
                        self.assertEqual(torch.equal(got[row], base[row]), not reads, row)

    def test_only_calls_with_this_patchers_token_read(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        base = dm(x.clone(), t, ctx)
        r = self.reader()
        unet = fake.Patcher(dm)
        m = r.patch(unet)
        self.assertIsNot(m, unet)
        self.assertEqual(unet.patches, {})                                   # the original patcher is untouched
        self.assertEqual(set(m.patches), {"diffusion_model.forward"})
        self.assertIn(RT.PATCH_KEY, m.options)
        forward = m.patches["diffusion_model.forward"]
        self.assertTrue(torch.equal(forward(x.clone(), t, context=ctx, transformer_options={}), base))
        self.assertTrue(torch.equal(forward(x.clone(), t, context=ctx, transformer_options={RT.PATCH_KEY: object()}), base))
        self.assertEqual(r.stats["calls"], 0)
        self.assertFalse(torch.equal(m.call(x.clone(), t, ctx), base))
        self.assertEqual((r.stats["calls"], r.stats["read"], r.stats["encodes"]), (1, 1, 1))

    def test_inactive_reader_and_zero_lam_are_the_stock_model(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        base = dm(x.clone(), t, ctx)
        for r in (self.reader(refs=[]), self.reader(strength=0.0)):
            self.assertTrue(torch.equal(r.patch(fake.Patcher(dm)).call(x.clone(), t, ctx), base))
            self.assertEqual(RT.STORE.encodes, 0)
        r = self.reader(self.adapter("zero.safetensors", lam=0.0))
        self.assertTrue(torch.equal(r.patch(fake.Patcher(dm)).call(x.clone(), t, ctx), base))
        self.assertEqual(r.stats["read"], 1)                                 # it did read: the read is exactly zero

    def test_blocks_take_no_key_mask(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        base = dm(x.clone(), t, ctx)
        self.assertEqual(RT.install(dm), len(dm.layers))
        self.assertTrue(torch.equal(dm(x.clone(), t, ctx), base))            # installed, nothing to read: the stock call
        replaced = {}

        def replace(args, extra):                                            # skip-layer guidance and the like
            replaced["called"] = True
            return extra["original_block"](args)
        to = {"patches_replace": {"dit": {("single_block", 1): replace}}}
        self.assertTrue(torch.equal(dm(x.clone(), t, ctx, transformer_options=to), base))
        self.assertTrue(replaced)
        self.assertEqual(RT.uninstall(dm), len(dm.layers))
        self.assertTrue(all("forward" not in block.__dict__ for block in dm.layers))
        with self.assertRaisesRegex(RuntimeError, "takes no key mask"):
            ops = self.forge_ops()
            ops.attention(dm.layers[0], None, None, None, None, {}, mask=torch.zeros(1))

    def forge_ops(self, **kw):
        with patch.dict(sys.modules, fake.forge_backend(**kw)):
            return RT.ForgeOps()

    def test_several_passes_of_one_generation_encode_once(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        r = self.reader()
        first = r.patch(fake.Patcher(dm)).call(x.clone(), t, ctx)
        again = RT.Reader(r.adapter, r.refs, ops=RT.TorchOps())              # the Hires pass: a new reader, the same pictures
        self.assertTrue(torch.equal(again.patch(fake.Patcher(dm)).call(x.clone(), t, ctx), first))
        self.assertEqual((RT.STORE.encodes, again.stats["encodes"]), (1, 0))

    def test_release_frees_the_caches_and_takes_the_patch_off(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        r = self.reader()
        m = r.patch(fake.Patcher(dm))
        m.call(x.clone(), t, ctx)
        self.assertIsNotNone(RT.STORE.cache)
        self.assertGreater(r.adapter.device_bytes, 0)
        RT.release(dm)
        self.assertIsNone(RT.STORE.cache)
        self.assertEqual(r.adapter.device_bytes, 0)
        self.assertTrue(all("forward" not in block.__dict__ for block in dm.layers))
        RT.release(dm)                                                       # twice is fine
        RT.release()

    def test_memory_estimate_counts_the_kept_keys(self):
        ad = self.adapter()
        lat = fake.ref_latents(1)[0]                                         # 2 x 3 tokens
        full = RT.Reader(ad, [RT.Reference(lat)], ops=RT.TorchOps())
        part = RT.Reader(ad, [RT.Reference(lat, torch.tensor([0, 4]))], ops=RT.TorchOps())
        matrices = sum(t.numel() for state in (ad.read, ad.draw) for t in state.values()) * 2
        kv = lambda tokens: tokens * ad.layers * 2 * ad.dim * 2   # noqa: E731
        self.assertEqual(full.memory_estimate(), kv(6) + kv(6) // 8 + matrices)
        self.assertEqual(part.memory_estimate(), kv(2) + kv(2) // 8 + matrices)
        m = full.patch(fake.Patcher(fake.MOSSImage()))
        self.assertEqual(m.preserved, full.memory_estimate())


class ForgeOpsTests(MossCase):
    def run_with(self, ops, cu=(0, 1), fused=False):
        dm = fake.MOSSImage(fused_qkv=fused)
        x, t, ctx = fake.inputs(len(cu))
        RT.STORE.clear()
        return self.reader(ops=ops).patch(fake.Patcher(dm)).call(x.clone(), t, ctx, cu)

    def test_forge_helpers_give_the_same_read(self):
        for fused in (False, True):
            want = self.run_with(RT.TorchOps(), fused=fused)
            for kernel, expect in (("pair", 2), ("single", 1), (None, 0)):
                with self.subTest(fused=fused, kernel=kernel):
                    modules = fake.forge_backend(kernel=kernel)
                    with patch.dict(sys.modules, modules):
                        ops = RT.ForgeOps()
                        self.assertEqual((ops.name, ops.q_kernel), ("forge", expect))
                        got = self.run_with(ops, fused=fused)
                    torch.testing.assert_close(got, want, **CLOSE)
                    self.assertEqual(ops.q_kernel, expect)
                    used = set(modules["backend.quant_ops"].calls)
                    self.assertEqual(used, {"pair"} if kernel == "pair" else {"single"} if kernel == "single" else set())
                    self.assertTrue(modules["backend.operations"].casts)     # the norm weight went through Forge's cast

    def test_a_failing_kernel_falls_back_to_plain_torch(self):
        want = self.run_with(RT.TorchOps())
        modules = fake.forge_backend(kernel="single", kernel_error=NotImplementedError("no kernel for this device"))
        with patch.dict(sys.modules, modules):
            ops = RT.ForgeOps()
            got = self.run_with(ops)
        torch.testing.assert_close(got, want, **CLOSE)
        self.assertEqual(ops.q_kernel, 0)
        self.assertIn("NotImplementedError: no kernel for this device", ops.q_kernel_error)
        self.assertEqual(modules["backend.quant_ops"].calls.count("single"), 1)   # tried once, then never again

    def test_default_ops_are_forges(self):
        with patch.dict(sys.modules, fake.forge_backend()):
            r = RT.Reader(self.adapter(), [RT.Reference(fake.ref_latents(1)[0])])
            self.assertIsInstance(r._get_ops(), RT.ForgeOps)
            self.assertIs(r._get_ops(), RT._forge_ops())

    def test_forges_own_reference_in_the_same_call_is_refused(self):
        dm = fake.MOSSImage()
        x, t, ctx = fake.inputs()
        with patch.dict(sys.modules, fake.forge_backend(refs=[torch.zeros(1, 6, 2, 2)])):
            ops = RT.ForgeOps()
            self.assertTrue(ops.native_refs())
            with self.assertRaises(RuntimeError) as caught:
                self.reader(ops=ops).patch(fake.Patcher(dm)).call(x.clone(), t, ctx)
        self.assertEqual(str(caught.exception), RT.NATIVE_REFS)
        self.assertIn("[Moss-Image] Reference Method to Disable", RT.NATIVE_REFS)
        with patch.dict(sys.modules, fake.forge_backend()):
            self.assertFalse(RT.ForgeOps().native_refs())
        self.assertFalse(RT.TorchOps().native_refs())
        kv = dm.preprocess_refs(fake.ref_latents(1))                         # reference K/V handed to the call itself
        with self.assertRaisesRegex(RuntimeError, "Forge's own Moss-Image reference"):
            self.reader().patch(fake.Patcher(dm)).call(x.clone(), t, ctx, ref_kv=kv)


class CompatTests(MossCase):
    def test_model_checks(self):
        dm = fake.MOSSImage()
        with patch.dict(sys.modules, fake.forge_backend()):
            compat.check_model(dm, "token")
            self.assertIn("token", compat._checked)
            compat.check_model(object(), "token")                            # checked once per model

            class Anima:
                pass
            with self.assertRaises(RuntimeError) as caught:
                compat.check_model(Anima())
            self.assertEqual(str(caught.exception), "SnapRef Moss works with MOSS-Image checkpoints only; the loaded "
                                                    "model is Anima. (For Anima use the SnapRef panel.)")

            class MOSSImage:                                                 # an older Forge Neo: no reference support
                layers = [object()]
            with self.assertRaisesRegex(RuntimeError, "needs a newer Forge Neo.*no MOSSImage.preprocess_refs"):
                compat.check_model(MOSSImage())
            del dm.layers[0].q_norm
            with self.assertRaisesRegex(RuntimeError, r"does not fit this Forge Neo's MOSS-Image code.*Missing: Block\.q_norm\."):
                compat.check_model(dm)
        modules = fake.forge_backend()
        del modules["backend.nn.moss_image"].residual, modules["backend.operations_mixed_precision"].linear_input_act
        with patch.dict(sys.modules, modules):
            self.assertEqual(compat._missing_helpers(), ["backend.nn.moss_image.residual",
                                                         "backend.operations_mixed_precision.linear_input_act"])

    def test_adapter_must_fit_the_model(self):
        ad = self.adapter()
        compat.check_adapter_fits(ad, fake.MOSSImage())
        with self.assertRaises(RuntimeError) as caught:
            compat.check_adapter_fits(ad, fake.MOSSImage(layers=2, heads=4))
        self.assertEqual(str(caught.exception), "SnapRef Moss: a.safetensors was trained for a model with 3 layers (the "
                                                "model has 2), 2 heads (the model has 4). Use it with the MOSS-Image "
                                                "checkpoint it was made for.")
        anima = self.dir / "snapref_v3.safetensors"
        fake.write_adapter(anima, meta={"format": "anima_ref_kv/1"})
        with self.assertRaisesRegex(AD.AdapterError, "is a SnapRef adapter for Anima"):
            AD.load(str(anima))


if __name__ == "__main__":
    unittest.main()
