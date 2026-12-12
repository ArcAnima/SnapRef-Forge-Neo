"""The SnapRef Moss panel of the Forge extension: its controls and argument order, which adapter files it lists (and
that the Anima panel does not list them), how a picture becomes a reference (0.5 MP, transparency as the foreground,
the background setting), the checks before anything is encoded, and what happens when a generation ends.
Gradio and Forge are stubbed as in test_script_args; the real scripts/snapref_moss.py, runtime and adapter run on
the fake MOSS-Image of fake_moss.py."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from snapref_forge.moss import adapter as AD, compat, matting, runtime as RT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fake_moss as fake  # noqa: E402
from test_script_args import Component, load_script, stubs  # noqa: E402


def forge_stubs(reference="Disable"):
    modules = stubs()
    modules["modules.shared"].opts = SimpleNamespace(anima_do_reference=False, moss_do_reference=reference)
    modules["modules.shared"].models_path = str(ROOT / "models")
    modules.update(fake.forge_backend())
    for name in ("backend.memory_management", "backend.args"):   # keep the stand-ins of test_script_args where both exist
        modules[name] = modules[name]
    modules["backend"].args = modules["backend.args"]
    return modules


def load_moss_script(reference="Disable"):
    modules = forge_stubs(reference)
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("snapref_moss_script_test", ROOT / "scripts" / "snapref_moss.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module, modules


class VAE:
    """Forge's VAE as far as the panel uses it: encode(pixels [B, H, W, 3] in 0..1) and first_stage_model.process_in."""

    def __init__(self, channels=6, down=16):
        self.channels, self.down, self.sizes = channels, down, []
        self.first_stage_model = SimpleNamespace(process_in=lambda sample: sample * 2.0)

    def encode(self, pixels):
        B, H, W, C = pixels.shape
        assert C == 3 and 0.0 <= float(pixels.min()) and float(pixels.max()) <= 1.0
        self.sizes.append((W, H))
        gen = torch.Generator().manual_seed(int(pixels.sum() * 1000) % 100000)
        return torch.randn(B, self.channels, H // self.down, W // self.down, generator=gen)


class PanelTests(unittest.TestCase):
    def setUp(self):
        Component.created = []
        self.mod, self.modules = load_moss_script()
        self.script = self.mod.SnapRefMossScript()
        directory = tempfile.TemporaryDirectory(dir=HERE, ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.adapter = Path(fake.write_adapter(self.dir / "snapref_moss_test.safetensors"))
        self.found = {self.adapter.name: self.adapter}
        grad = torch.no_grad()
        grad.__enter__()
        self.addCleanup(grad.__exit__, None, None, None)
        self.addCleanup(self.fresh)
        self.fresh()
        ops = patch.object(RT, "_forge_ops", lambda: RT.TorchOps())   # the fake model computes in float64 on the CPU
        ops.start()
        self.addCleanup(ops.stop)

    @staticmethod
    def fresh():
        RT.STORE.clear()
        RT.STORE.encodes = 0
        AD._loaded.clear()
        compat._checked.clear()

    def sample(self, pictures=(("red", None),), enabled=True, adapter=None, strength=1.0, fidelity=1.0, background="keep",
               dm=None, vae=None, weights=None, mod=None, script=None):
        """pictures: (colour, alpha array or None) per slot, None for an empty slot. Returns (p, unet, dm, vae)."""
        mod, script = mod or self.mod, script or self.script
        dm = fake.MOSSImage() if dm is None else dm
        vae = vae or VAE()
        unet = fake.Patcher(dm)
        p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet, vae=vae)), extra_generation_params={})
        slots = []
        for i in range(4):
            item = pictures[i] if i < len(pictures) else None
            image = None
            if item is not None:
                colour, alpha = item
                image = Image.new("RGB", (64, 48), colour)
                if alpha is not None:
                    image.putalpha(Image.fromarray(alpha))
            slots += [image, 1.0 if weights is None else weights[i]]
        with patch.dict(sys.modules, self.modules), patch.object(mod, "model_files", return_value=self.found):
            script.process_before_every_sampling(p, enabled, adapter or self.adapter.name, strength, fidelity, background, *slots)
        return p, unet, dm, vae

    def test_controls_and_argument_order(self):
        with patch.object(self.mod, "model_files", return_value={}):
            values = self.script.ui(False)
        labels = [getattr(v, "kwargs", {}).get("label") for v in values]
        self.assertEqual(labels, ["SnapRef Moss", "SnapRef Moss adapter", "Strength", "Fidelity", "Background",
                                  "Reference 1", "Weight 1", "Reference 2", "Weight 2",
                                  "Reference 3", "Weight 3", "Reference 4", "Weight 4"])
        images = [c for c in Component.created if type(c).__name__ == "Image"]
        self.assertTrue(all(c.kwargs["image_mode"] == "RGBA" and c.kwargs["type"] == "pil" for c in images))   # transparency arrives
        radio = next(c for c in Component.created if c.kwargs.get("label") == "Background")
        self.assertEqual((radio.args[0], radio.kwargs["value"]), (["auto", "remove", "keep"], "auto"))
        names = [name for _, name in self.script.infotext_fields if isinstance(name, str)]
        self.assertEqual(names, ["SnapRef Moss " + n for n in ("Adapter", "Strength", "Fidelity", "Background",
                                                              "Weight 1", "Weight 2", "Weight 3", "Weight 4")])
        self.assertEqual(self.script.title(), "SnapRef Moss")
        dropdown = next(c for c in Component.created if c.kwargs.get("label") == "SnapRef Moss adapter")
        self.assertEqual(dropdown.args[0], list(self.mod.RELEASES))
        self.assertEqual(dropdown.kwargs["value"], "snapref_moss_v1_pre1.safetensors")
        self.assertEqual(self.mod.CHECKSUMS, {
            "snapref_moss_v1_pre1.safetensors": (363411912, "6cb398e06bdf58772c2632e1677078ae18ec94d4caaca69c6bc7895b65e7a1ad"),
            "snapref_moss_v1_pre1_fp8.safetensors": (188261888, "b16bf3e9b7770bcb98caa2cfc5b565465b92d30857f518d9071ed923803baf80")})
        self.assertEqual(set(self.mod.RELEASES.values()), {"0ppxnhximxr/SnapRef-Moss-PRE1"})
        self.assertEqual(len(matting.search_dirs), 3)
        self.assertTrue(matting.search_dirs[1].replace("\\", "/").endswith("models/snapref_moss"))

    def test_each_panel_lists_its_own_adapters(self):
        for name in ("snapref_v3.safetensors", "snapref_moss_v1_pre1.safetensors", "SnapRef_Moss_mine.safetensors", "other.safetensors"):
            (self.dir / name).write_bytes(b"")
        self.modules["modules.shared"].cmd_opts.lora_dir = str(self.dir)
        with patch.dict(sys.modules, self.modules), patch.object(self.mod, "ROOT", self.dir / "extension"):
            (self.dir / "extension").mkdir()
            moss = set(self.mod.model_files())
        self.assertEqual(moss, {"snapref_moss_v1_pre1.safetensors", "SnapRef_Moss_mine.safetensors", self.adapter.name})
        anima = load_script()
        anima.shared.cmd_opts.lora_dir = str(self.dir)
        with patch.object(anima, "ROOT", self.dir / "extension"):
            self.assertEqual(set(anima.model_files()), {"snapref_v3.safetensors"})
        default = self.mod.default_adapter
        self.assertEqual(default({}), "snapref_moss_v1_pre1.safetensors")
        self.assertEqual(default({"snapref_moss_mine.safetensors": "p"}), "snapref_moss_mine.safetensors")
        self.assertEqual(default({"snapref_moss_mine.safetensors": "p", "snapref_moss_v1_pre1_fp8.safetensors": "p"}),
                         "snapref_moss_v1_pre1_fp8.safetensors")

    def test_a_generation_reads_then_releases(self):
        p, unet, dm, vae = self.sample(pictures=(("red", None), ("blue", None)))
        reader, patched = self.script.reader, p.sd_model.forge_objects.unet
        self.assertIs(patched, self.script.patched_unet)
        self.assertIsNot(patched, unet)
        self.assertEqual(len(reader.refs), 2)
        self.assertEqual(vae.sizes, [(64, 48), (64, 48)])
        self.assertEqual(getattr(p, self.mod.CLEANUP), self.script.release)
        x, t, ctx = fake.inputs()
        base = dm(x.clone(), t, ctx)
        self.assertFalse(torch.equal(patched.call(x.clone(), t, ctx), base))
        self.assertEqual(RT.STORE.encodes, 1)
        self.assertEqual({k: v for k, v in p.extra_generation_params.items()}, {
            "SnapRef Moss Adapter": self.adapter.name, "SnapRef Moss Strength": 1.0, "SnapRef Moss Fidelity": 1.0,
            "SnapRef Moss Background": "keep", "SnapRef Moss Weight 1": 1.0, "SnapRef Moss Weight 2": 1.0,
            "SnapRef Moss Weight 3": 1.0, "SnapRef Moss Weight 4": 1.0, "SnapRef Moss References": 2,
            "SnapRef Moss Reference keys": "12,12"})
        self.script.postprocess(p, None)
        self.assertIs(p.sd_model.forge_objects.unet, unet)
        self.assertIsNone(RT.STORE.cache)
        self.assertTrue(all("forward" not in block.__dict__ for block in dm.layers))
        self.assertTrue(torch.equal(dm(x.clone(), t, ctx), base))

    def test_the_hires_pass_reuses_the_references(self):
        dm, vae = fake.MOSSImage(), VAE()
        x, t, ctx = fake.inputs()
        p, unet, _, _ = self.sample(dm=dm, vae=vae)
        first = p.sd_model.forge_objects.unet.call(x.clone(), t, ctx)
        with patch.dict(sys.modules, self.modules), patch.object(self.mod, "model_files", return_value=self.found):
            self.script.process_before_every_sampling(p, True, self.adapter.name, 1.0, 1.0, "keep", Image.new("RGB", (64, 48), "red"), 1.0)
        second = p.sd_model.forge_objects.unet
        self.assertIsNot(second, unet)
        self.assertTrue(torch.equal(second.call(x.clone(), t, ctx), first))
        self.assertEqual(RT.STORE.encodes, 1)             # the pictures were encoded by the VAE again, their K/V were not
        self.script.postprocess(p, None)
        self.assertIs(p.sd_model.forge_objects.unet, unet)

    def test_pictures_are_fitted_and_the_foreground_kept(self):
        alpha = np.zeros((48, 64), dtype=np.uint8)
        alpha[:, :32] = 255                                # the left half is the character
        p, _, _, vae = self.sample(pictures=(("red", alpha),), background="auto")
        ref = self.script.reader.refs[0]
        self.assertEqual(tuple(ref.latent.shape), (1, 6, 3, 4))
        self.assertEqual(ref.keep.tolist(), [0, 1, 4, 5, 8, 9])            # the left two of four token columns
        self.assertIn("keys 6/12 (alpha)", ref.note)
        self.assertEqual(p.extra_generation_params["SnapRef Moss Reference keys"], "6")
        self.script.release(p)
        p, _, _, _ = self.sample(pictures=(("red", alpha),), background="keep")
        self.assertIsNone(self.script.reader.refs[0].keep)
        self.script.release(p)
        big = Image.new("RGB", (2000, 1000), "green")                      # more than 0.5 MP: shrunk, sides multiples of 16
        vae = VAE()
        self.mod.prepare(vae, fake.MOSSImage(), self.mod.picture(big, 1.0, "big"), "keep")
        (w, h), = vae.sizes
        self.assertTrue(w % 16 == 0 and h % 16 == 0 and w * h <= 524288 and w * h > 400000)

    def test_background_removal_without_a_mask_source(self):
        missing = matting.Unavailable("onnxruntime is not installed.")
        with patch.object(matting, "isnetis_mask", side_effect=missing), self.assertLogs("snapref_moss", "WARNING") as logs:
            p, _, _, _ = self.sample(background="auto")
        self.assertIsNone(self.script.reader.refs[0].keep)
        self.assertIn("every key, no background removal", self.script.reader.refs[0].note)
        self.assertIn("background not removed", logs.output[0])
        self.script.release(p)
        with patch.object(matting, "isnetis_mask", side_effect=missing), self.assertRaises(self.mod.gr.Error) as caught:
            self.sample(background="remove")
        self.assertEqual(str(caught.exception), "SnapRef Moss: background 'remove' needs a foreground mask. onnxruntime is not installed.")
        mask = np.zeros((48, 64), dtype=np.float32)
        mask[:16] = 1.0                                    # isnetis says: the top row of tokens
        with patch.object(matting, "isnetis_mask", return_value=mask):
            p, _, _, _ = self.sample(background="remove")
        self.assertEqual(self.script.reader.refs[0].keep.tolist(), [0, 1, 2, 3])
        self.assertIn("(isnetis)", self.script.reader.refs[0].note)

    def test_api_calls_send_base64_pictures(self):
        import base64
        import io
        buffer = io.BytesIO()
        image = Image.new("RGBA", (64, 48), (255, 0, 0, 255))
        image.putalpha(Image.fromarray(np.where(np.arange(64)[None, :].repeat(48, 0) < 16, 255, 0).astype(np.uint8)))
        image.save(buffer, "PNG")
        text = base64.b64encode(buffer.getvalue()).decode()
        for value in (text, "data:image/png;base64," + text):
            pic = self.mod.picture(value, 0.5, "reference 1")
            self.assertEqual((pic.rgb.mode, pic.rgb.size, pic.weight), ("RGB", (64, 48), 0.5))
            self.assertEqual(int((pic.alpha > 0).sum()), 16 * 48)          # the transparency came through
            self.assertEqual(pic.rgb.getpixel((40, 10)), (255, 255, 255))  # what was transparent is white
        with self.assertRaisesRegex(ValueError, "Reference must be an image or a base64-encoded image"):
            self.mod.picture("not base64", 1.0, "reference 1")
        with self.assertRaisesRegex(ValueError, "Invalid reference image"):
            self.mod.picture(123, 1.0, "reference 1")

    def test_nothing_to_do(self):
        for kwargs in (dict(enabled=False), dict(strength=0.0), dict(pictures=()), dict(weights=[0.0, 1.0, 1.0, 1.0])):
            with self.subTest(**kwargs):
                p, unet, dm, vae = self.sample(**kwargs)
                self.assertIs(p.sd_model.forge_objects.unet, unet)
                self.assertIsNone(self.script.reader)
                self.assertEqual((vae.sizes, p.extra_generation_params), ([], {}))
                self.assertTrue(all("forward" not in block.__dict__ for block in dm.layers))

    def test_errors_come_before_any_encoding(self):
        class Anima:
            pass
        other, _ = load_moss_script(reference="ai-toolkit")
        cases = [
            (dict(dm=Anima()), "SnapRef Moss works with MOSS-Image checkpoints only; the loaded model is Anima. "
                               "(For Anima use the SnapRef panel.)"),
            (dict(strength=3.0), "SnapRef Moss: Strength must be between 0 and 2"),
            (dict(fidelity=-0.1), "SnapRef Moss: Fidelity must be between 0 and 1"),
            (dict(background="blur"), "SnapRef Moss: Background must be one of auto, remove, keep"),
            (dict(adapter="snapref_moss_missing.safetensors"), "SnapRef Moss: Download the selected SnapRef Moss adapter, then refresh."),
            (dict(dm=fake.MOSSImage(layers=2)), "SnapRef Moss: snapref_moss_test.safetensors was trained for a model with 3 "
                                               "layers (the model has 2). Use it with the MOSS-Image checkpoint it was made for."),
            (dict(mod=other, script=other.SnapRefMossScript()), "SnapRef Moss: Set Settings → Stable Diffusion → [Moss-Image] "
                                                                "Reference Method to Disable while using SnapRef Moss."),
        ]
        for kwargs, message in cases:
            with self.subTest(message=message):
                vae = VAE()
                mod = kwargs.get("mod", self.mod)
                with self.assertRaises(mod.gr.Error) as caught:
                    self.sample(vae=vae, **kwargs)
                self.assertEqual(str(caught.exception), message)
                self.assertEqual(vae.sizes, [])
                self.assertIsNone(kwargs.get("script", self.script).reader)

    def test_a_wrong_vae_is_named(self):
        with self.assertRaises(self.mod.gr.Error) as caught:
            self.sample(vae=VAE(channels=6, down=8))
        self.assertEqual(str(caught.exception), "SnapRef Moss: the VAE gave a latent of shape (1, 6, 6, 8) for a 64x48 picture; "
                                                "MOSS-Image needs 6 channels on a 4x3 grid. Select the VAE that belongs to MOSS-Image.")
        p, _, _, _ = self.sample(vae=VAE(channels=4))      # fewer channels are padded, as Forge's own reference does
        latent = self.script.reader.refs[0].latent
        self.assertEqual(tuple(latent.shape), (1, 6, 3, 4))
        self.assertEqual(float(latent[:, 4:].abs().max()), 0.0)

    def test_the_reference_is_the_mean_of_the_vae_posterior(self):
        # Forge's KL autoencoders sample in encode(); the reference must be the mean (as in the ComfyUI node)
        from types import ModuleType
        module = ModuleType("fake_forge_vae")

        class DiagonalGaussianDistribution:
            def __init__(self, mean):
                self.mean = mean

            def sample(self):
                return self.mean + 0.3 * torch.randn(self.mean.shape)

        class Autoencoder:
            process_in = staticmethod(lambda sample: sample * 2.0)

            def encode(self, pixels, fail=False):
                if fail:
                    raise RuntimeError("out of memory")
                mean = torch.full((1, 6, pixels.shape[1] // 16, pixels.shape[2] // 16), float(pixels.mean()))
                return DiagonalGaussianDistribution(mean).sample()
        Autoencoder.__module__ = "fake_forge_vae"
        module.DiagonalGaussianDistribution = DiagonalGaussianDistribution
        fsm = Autoencoder()
        vae = SimpleNamespace(first_stage_model=fsm, encode=fsm.encode)
        ref = Image.new("RGB", (64, 48), (51, 102, 204))
        mean = float(np.asarray(ref, dtype=np.float32).mean() / 255.0)
        original = DiagonalGaussianDistribution.sample
        with patch.dict(sys.modules, {"fake_forge_vae": module}):
            self.assertGreater(float((fsm.encode(torch.zeros(1, 48, 64, 3)) - 0.0).abs().max()), 0.01)   # it does sample
            latent = self.mod.encode_reference(vae, fake.MOSSImage(), ref)
            self.assertTrue(torch.allclose(latent, torch.full((1, 6, 3, 4), 2.0 * mean), atol=1e-6))
            self.assertIs(DiagonalGaussianDistribution.sample, original)                                # put back
            vae.encode = lambda pixels: fsm.encode(pixels, fail=True)
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.mod.encode_reference(vae, fake.MOSSImage(), ref)
            self.assertIs(DiagonalGaussianDistribution.sample, original)                                # also after a failure
        plain = VAE()                                                                                     # no such class: untouched
        self.assertEqual(tuple(self.mod.encode_reference(plain, fake.MOSSImage(), ref).shape), (1, 6, 3, 4))

    def test_a_failed_generation_is_cleaned_up(self):
        from snapref_forge.integration import cleanup_after
        p, unet, dm, _ = self.sample()

        def failing(p, *args):
            raise RuntimeError("sampler failed")
        guarded = cleanup_after(failing, self.mod.CLEANUP, "_snapref_moss_guard")
        self.assertTrue(guarded._snapref_moss_guard)
        with self.assertRaisesRegex(RuntimeError, "sampler failed"):
            guarded(p)
        self.assertIs(p.sd_model.forge_objects.unet, unet)
        self.assertFalse(hasattr(p, self.mod.CLEANUP))
        self.assertTrue(all("forward" not in block.__dict__ for block in dm.layers))
        processing = self.modules["modules.processing"]
        self.assertTrue(processing.process_images_inner._snapref_moss_guard)   # the panel wrapped Forge's function once

    def test_a_refused_generation_ends_with_the_panels_message(self):
        # Forge only logs an error raised in a script callback and goes on with the interrupted job; whatever that job
        # runs into (or nothing at all), the generation must end with the panel's own message
        from snapref_forge.integration import cleanup_after
        vae = VAE()
        with self.assertRaises(self.mod.gr.Error):
            p, _, _, _ = self.sample(vae=vae, strength=3.0)
        p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=fake.Patcher(fake.MOSSImage()), vae=vae)),
                            extra_generation_params={})
        with patch.dict(sys.modules, self.modules), patch.object(self.mod, "model_files", return_value=self.found), \
                self.assertRaises(self.mod.gr.Error):
            self.script.process_before_every_sampling(p, True, self.adapter.name, 3.0, 1.0, "keep", Image.new("RGB", (64, 48)), 1.0)
        self.assertEqual(p._snapref_error, "SnapRef Moss: Strength must be between 0 and 2")

        def interrupted(p, *args):               # what Forge 2.34 does next: the sampler gave nothing
            for _ in None:
                pass
        with self.assertRaises(RuntimeError) as caught:
            cleanup_after(interrupted, self.mod.CLEANUP, "_snapref_moss_guard")(p)
        self.assertEqual(str(caught.exception), "SnapRef Moss: Strength must be between 0 and 2")
        self.assertIsInstance(caught.exception.__cause__, TypeError)
        self.assertFalse(hasattr(p, "_snapref_error"))
        p._snapref_error = "SnapRef: refused"     # a Forge that ends the interrupted job quietly: still an error
        with self.assertRaisesRegex(RuntimeError, "^SnapRef: refused$"):
            cleanup_after(lambda p, *args: "result", self.mod.CLEANUP, "_snapref_moss_guard")(p)
        self.assertEqual(cleanup_after(lambda p, *args: "result")(p), "result")             # nothing refused: untouched
        with self.assertRaisesRegex(ValueError, "^other$"):                                # other errors pass as they are
            cleanup_after(lambda p, *args: (_ for _ in ()).throw(ValueError("other")))(p)
        inner = cleanup_after(interrupted)                                                  # both panels' wrappers, nested
        p._snapref_error = "SnapRef: refused"
        with self.assertRaises(RuntimeError) as caught:
            cleanup_after(inner, self.mod.CLEANUP, "_snapref_moss_guard")(p)
        self.assertEqual(str(caught.exception), "SnapRef: refused")


if __name__ == "__main__":
    unittest.main()
