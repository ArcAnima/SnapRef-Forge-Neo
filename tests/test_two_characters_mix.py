"""Two characters (SnapRef v3) and Mix in the Forge extension, as the ComfyUI SnapRef node.

Two characters: the pictures are read as before, only the mode changes: cs -> duo (the adapter's own embedding row
with its reference and target branches), char -> char_duo (the char row with the same branches). Two pictures at
most, never side by side, nothing in Style.

Mix: every picture has its own mode; a style picture is read from first_block on and left out of the calls before.

The tiny model in tiny_anima.py stands in for Forge's Anima; the real Adapter, Session and scripts/snapref.py run."""
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from snapref_forge import core, integration
from snapref_forge.core import Adapter, check_duo, duo_mode, first_block, has_duo, read_meta
from snapref_forge.integration import OFF, Session

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tiny_anima as tiny  # noqa: E402
from test_script_args import Component, load_script  # noqa: E402


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory(dir=HERE, ignore_cleanup_errors=True)
        cls.dir = Path(cls._dir.name)
        cls.paths = {kind: tiny.write_adapter(cls.dir / f"snapref_{kind}.safetensors", kind) for kind in ("v2a", "v2s", "v3")}

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def rewrite(self, name, change, src="v3"):
        """A copy of a synthetic file with change(tensors, meta) applied."""
        tensors = load_file(str(self.paths[src]))
        with safe_open(str(self.paths[src]), "pt") as f:
            meta = json.loads(f.metadata()["anima_ref_kv"])
        change(tensors, meta)
        path = self.dir / name
        save_file(tensors, str(path), metadata={"anima_ref_kv": json.dumps(meta)})
        return path


def references(count):
    """count different reference latents and the caption context"""
    _, _, _, ref, cap = tiny.inputs()
    return [ref * (1 + i) for i in range(count)], cap[0]


def run(adapter, mode, refs=1, weights=None, flags=(0, 1), fidelity=1.0, off=False, mix=False, order=None):
    """One sampling pass on a fresh tiny model. mode: a mode or one per reference; order: the references in another
    order (indices). Returns (output, the session's K/V per block, the session)."""
    x, t, ctx, _, _ = tiny.inputs(len(flags))
    latents, cap = references(refs)
    weights = list(weights or [1.0] * refs)
    modes = [mode] * refs if isinstance(mode, str) else list(mode)
    if order is not None:
        latents, weights, modes = ([seq[i] for i in order] for seq in (latents, weights, modes))
    session = Session(adapter, latents, cap, mode if isinstance(mode, str) else modes, weights, fidelity, mix=mix)
    with tiny.forge_backend(), torch.inference_mode():
        m = session.patch(tiny.Patcher(tiny.Anima()))
        options = {**m.options, "cond_or_uncond": list(flags)}
        if off:
            options[OFF] = True
        out = m.apply()(x, t, ctx, transformer_options=options)
        kv = next((v for k, v in session.cache.items() if k[0] == "kv"), None)
    return out, kv, session


def kv_equal(a, b):
    """(K/V per block, sizes) of two sessions"""
    return a[1] == b[1] and len(a[0]) == len(b[0]) and all(
        torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a[0], b[0]))


class RuleTests(Files):
    def test_the_check_turns_character_modes_into_duo_modes(self):
        self.assertEqual([duo_mode(m) for m in ("cs", "char", "style")], ["duo", "char_duo", "style"])
        self.assertEqual([duo_mode(m, False) for m in ("cs", "char", "style")], ["cs", "char", "style"])
        check_duo(0), check_duo(1), check_duo(2)
        with self.assertRaisesRegex(ValueError, "one picture per character, 2 at most \\(3 given\\)"):
            check_duo(3)

    def test_a_style_picture_starts_at_ten_twentyeighths_of_the_depth(self):
        self.assertEqual([first_block("style", n) for n in (28, 40, 2, 1)], [10, 14, 1, 0])
        self.assertEqual([first_block(mode, 28) for mode in ("cs", "char", "duo", "char_duo")], [0, 0, 0, 0])

    def test_adapter_knows_its_two_character_branches(self):
        v3, v2s = Adapter(self.paths["v3"]), Adapter(self.paths["v2s"])
        self.assertEqual(v3.modes, ["cs", "char", "style", "duo"])
        self.assertEqual(v3.branches_for("duo"), ("duo_ref", "duo_tgt"))
        self.assertEqual(v3.branches_for("char_duo"), ("duo_ref", "duo_tgt"))
        self.assertEqual((v3.branches_for("cs"), v3.branches_for("char"), v3.branches_for("style")), ((), (), ("style",)))
        self.assertEqual([v3.row_mode(m) for m in ("cs", "char", "style", "duo", "char_duo")],
                         ["cs", "char", "style", "duo", "char"])
        for mode in ("cs", "char", "style", "duo", "char_duo"):
            v3.check_mode(mode)
        for mode in ("duo", "char_duo"):
            with self.assertRaises(ValueError) as caught:
                v2s.check_mode(mode, "snapref_v2s.safetensors")
            self.assertEqual(str(caught.exception),
                             "SnapRef: snapref_v2s.safetensors has no 2-character branch (its modes: cs, char, style). "
                             "Turn Two characters off, or use an adapter that has one (SnapRef v3 or later).")
        self.assertTrue(has_duo(read_meta(self.paths["v3"])))
        self.assertFalse(has_duo(read_meta(self.paths["v2s"])))
        self.assertFalse(has_duo(read_meta(self.paths["v2a"])))

    def test_a_duo_mode_without_branch_weights_is_an_error(self):
        def strip(tensors, meta):
            for key in [k for k in tensors if ".branch.duo_" in k]:
                del tensors[key]
        with self.assertRaisesRegex(ValueError, "has no 2-character branch"):
            Adapter(self.rewrite("snapref_nobranch.safetensors", strip)).check_mode("duo")


class TwoCharacterTests(Files):
    def test_duo_is_the_cs_read_with_its_own_row_and_branches(self):
        # zero duo branches and a duo row equal to the cs row: nothing is left that tells duo from cs
        def neutral(tensors, meta):
            for key in tensors:
                if ".branch.duo_" in key and key.endswith(".up"):
                    tensors[key] = torch.zeros_like(tensors[key])
            rows = tensors["anima_ref_kv.mode_embed"].clone()
            rows[3] = rows[0]
            tensors["anima_ref_kv.mode_embed"] = rows
        ad = Adapter(self.rewrite("snapref_neutral.safetensors", neutral))
        for duo, plain in (("duo", "cs"), ("char_duo", "char")):   # char_duo reads the char row: no row to copy
            with self.subTest(mode=duo):
                a, kv_a, _ = run(ad, duo, refs=2)
                b, kv_b, _ = run(ad, plain, refs=2)
                self.assertTrue(torch.equal(a, b))
                self.assertTrue(kv_equal(kv_a, kv_b))

    def test_char_duo_reads_the_char_row_with_the_duo_branches(self):
        v3 = Adapter(self.paths["v3"])
        _, kv_duo, _ = run(v3, "duo")
        _, kv_char_duo, _ = run(v3, "char_duo")
        _, kv_char, _ = run(v3, "char")
        self.assertFalse(kv_equal(kv_duo, kv_char_duo))    # another embedding row
        self.assertFalse(kv_equal(kv_char, kv_char_duo))   # the reference branch is on

        def same_row(tensors, meta):   # the char row made equal to the duo row: now the two modes read the same
            rows = tensors["anima_ref_kv.mode_embed"].clone()
            rows[1] = rows[3]
            tensors["anima_ref_kv.mode_embed"] = rows
        ad = Adapter(self.rewrite("snapref_samerow.safetensors", same_row))
        a, kv_a, _ = run(ad, "duo")
        b, kv_b, _ = run(ad, "char_duo")
        self.assertTrue(kv_equal(kv_a, kv_b))
        self.assertTrue(torch.equal(a, b))

    def test_the_target_branch_runs_only_in_rows_that_read_the_pictures(self):
        v3 = Adapter(self.paths["v3"])
        cases = [((0, 1), 1.0, False, [0]), ((1, 0), 1.0, False, [1]), ((0, 1), 0.5, False, [0, 1]),
                 ((0, 1), 1.0, True, [])]
        for flags, fidelity, off, rows in cases:
            with self.subTest(flags=flags, fidelity=fidelity, off=off):
                a, _, session = run(v3, "duo", refs=2, flags=flags, fidelity=fidelity, off=off)
                b, _, _ = run(v3, "cs", refs=2, flags=flags, fidelity=fidelity, off=off)
                self.assertEqual(session.mode_branches, ("duo_ref", "duo_tgt"))
                for r in range(a.shape[0]):
                    # a row that does not read gets the target LoRA alone, exactly as in cs
                    self.assertEqual(torch.equal(a[r], b[r]), r not in rows, r)

    def test_an_adapter_without_the_branch_stops_before_patching(self):
        latents, cap = references(2)
        with self.assertRaisesRegex(ValueError, "has no 2-character branch"):
            Session(Adapter(self.paths["v2s"]), latents, cap, "duo", [1.0, 1.0])


class MixTests(Files):
    def test_mix_of_one_character_mode_is_the_single_mode_read(self):
        v2s = Adapter(self.paths["v2s"])
        for mode in ("cs", "char"):
            a, kv_a, session = run(v2s, [mode, mode], refs=2, weights=[1.0, 0.4], mix=True)
            b, kv_b, _ = run(v2s, mode, refs=2, weights=[1.0, 0.4])
            self.assertEqual(session.firsts, [0, 0])
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(kv_equal(kv_a, kv_b))

    def test_every_picture_is_encoded_in_its_own_mode(self):
        v2s = Adapter(self.paths["v2s"])
        _, (kv, sizes), session = run(v2s, ["char", "style"], refs=2, mix=True)
        _, (kv_char, _), _ = run(v2s, "char", refs=2)
        _, (kv_style, _), _ = run(v2s, "style", refs=2)
        self.assertEqual((session.modes, session.mode_branches), (["char", "style"], ("style",)))
        n = sizes[0]
        for block in range(tiny.BLOCKS):
            for part in (0, 1):   # keys, values
                self.assertTrue(torch.equal(kv[block][part][:, :n], kv_char[block][part][:, :n]))
                self.assertTrue(torch.equal(kv[block][part][:, n:], kv_style[block][part][:, n:]))

    def test_a_style_picture_is_left_out_before_its_first_block(self):
        v2s = Adapter(self.paths["v2s"])
        seen = []
        real = integration.attention

        def spy(q, k, v, kv, sizes, biases, rows, row_biases):
            seen.append((list(sizes), kv[0].shape[1], list(biases)))
            return real(q, k, v, kv, sizes, biases, rows, row_biases)

        with patch.object(integration, "attention", spy):
            _, (kv, sizes), session = run(v2s, ["char", "style"], refs=2, weights=[1.0, 0.5], mix=True)
        self.assertEqual(session.firsts, [0, first_block("style", tiny.BLOCKS)])
        self.assertEqual(session.firsts[1], 1)                     # two blocks: block 0 reads the character alone
        self.assertEqual(seen, [([sizes[0]], sizes[0], [0.0]), (sizes, sum(sizes), [0.0, math.log(0.5)])])
        seen.clear()
        with patch.object(integration, "attention", spy):          # style pictures alone: block 0 is the plain attention
            run(v2s, ["style"], mix=True)
        self.assertEqual(len(seen), 1)
        seen.clear()
        with patch.object(integration, "attention", spy):          # the single Style mode reads from block 0, as before
            run(v2s, "style")
        self.assertEqual(len(seen), tiny.BLOCKS)

    def test_pictures_are_ordered_by_first_block(self):
        v2s = Adapter(self.paths["v2s"])
        a, _, session = run(v2s, ["char", "style"], refs=2, weights=[1.0, 0.5], mix=True, order=[1, 0])
        b, _, _ = run(v2s, ["char", "style"], refs=2, weights=[1.0, 0.5], mix=True)
        self.assertEqual(session.modes, ["char", "style"])
        self.assertEqual(session.biases, [0.0, math.log(0.5)])
        self.assertTrue(torch.equal(a, b))

    def test_mix_with_two_characters_and_a_style_picture(self):
        v3 = Adapter(self.paths["v3"])
        a, (kv, sizes), session = run(v3, ["char_duo", "char_duo", "style"], refs=3, mix=True)
        self.assertEqual(session.mode_branches, ("style", "duo_ref", "duo_tgt"))   # metadata order
        _, (kv_duo, _), _ = run(v3, "char_duo", refs=3)
        n = sizes[0] + sizes[1]
        for block in range(tiny.BLOCKS):
            self.assertTrue(torch.equal(kv[block][0][:, :n], kv_duo[block][0][:, :n]))
        plain, _, _ = run(v3, ["char", "char", "style"], refs=3, mix=True)
        self.assertFalse(torch.equal(a[0], plain[0]))   # the reading row differs
        self.assertTrue(torch.equal(a[1], plain[1]))    # the other row gets no target branch: as without the check

    def test_modes_and_strengths_must_match_the_pictures(self):
        latents, cap = references(2)
        with self.assertRaisesRegex(ValueError, "One mode and one strength per reference"):
            Session(Adapter(self.paths["v2s"]), latents, cap, ["char"], [1.0, 1.0], mix=True)
        with self.assertRaisesRegex(ValueError, "has no 'style' mode"):
            Session(Adapter(self.paths["v2a"]), latents, cap, ["char", "style"], [1.0, 1.0], mix=True)


class PanelTests(Files):
    def setUp(self):
        Component.created = []
        self.mod = load_script()
        self.script = self.mod.SnapRefScript()
        self.found = {f"snapref_{kind}.safetensors": path for kind, path in self.paths.items()}

    def sample(self, adapter, mode, pictures=1, two=False, roles=(), layout="Separate references", encoded=None, slots=None):
        """pictures: how many of the first slots hold a picture, or slots: the 0-based slots that do."""
        encoded = [] if encoded is None else encoded
        slots = list(range(pictures)) if slots is None else slots
        unet = tiny.Patcher(tiny.Anima())
        p = SimpleNamespace(sd_model=SimpleNamespace(
            forge_objects=SimpleNamespace(unet=unet, vae=None),
            get_learned_conditioning=lambda cond: [torch.zeros(2, tiny.DIM)]), extra_generation_params={})
        pairs = [v for i in range(8) for v in ((Image.new("RGB", (16, 16), (40 * i, 0, 0)) if i in slots else None), 1.0)]
        args = [True, adapter, mode, layout, 1.0, 1.0, *pairs[:8], "", False, False, 4.5, 1.0, "apg", 0.5,
                *pairs[8:], two, *roles]
        with patch.object(self.mod, "model_files", return_value=self.found), \
                patch.object(self.mod, "SdConditioning", lambda texts, is_negative_prompt=False: texts), \
                patch.object(self.mod, "encode_image", lambda image, vae, mp: encoded.append(mp) or torch.zeros(1, 4, 1, 2, 2)):
            self.script.process_before_every_sampling(p, *args)
        return p

    def test_picture_modes(self):
        modes = self.mod.picture_modes
        self.assertEqual(modes("cs", [0, 1], [], False), ["cs", "cs"])
        self.assertEqual(modes("cs", [0, 1], [], True), ["duo", "duo"])
        self.assertEqual(modes("char", [2], [], True), ["char_duo"])
        self.assertEqual(modes("style", [0, 1, 2], [], True), ["style"] * 3)   # no character picture to count
        with self.assertRaisesRegex(ValueError, "one picture per character, 2 at most"):
            modes("cs", [0, 1, 2], [], True)
        self.assertEqual(modes("mix", [0, 1, 2], [], False), ["char", "style", "style"])   # the slots' defaults
        self.assertEqual(modes("mix", [1, 2], [], False), ["style", "style"])
        roles = ["Character & Style", "Character", "Style", "nonsense"]
        self.assertEqual(modes("mix", [0, 1, 2, 3], roles, False), ["cs", "char", "style", "style"])
        self.assertEqual(modes("mix", [0, 1, 2], roles, True), ["duo", "char_duo", "style"])
        with self.assertRaisesRegex(ValueError, "2 at most"):
            modes("mix", [0, 1, 2], ["Character"] * 3, True)

    def test_hint_under_the_mode(self):
        hint = self.mod.mode_hint
        self.assertEqual(hint("Character & Style", None, False, None), self.mod.MODE_HINTS["Character & Style"])
        self.assertEqual(hint("Character & Style", None, True, True), self.mod.MODE_HINTS["Character & Style"] + self.mod.DUO_HINT)
        self.assertEqual(hint("Character", None, True, None), self.mod.MODE_HINTS["Character"] + self.mod.DUO_HINT)
        self.assertEqual(hint("Character", None, True, False), self.mod.DUO_MISSING)
        self.assertEqual(hint("Style", True, True, False), self.mod.MODE_HINTS["Style"])   # the check does nothing in Style
        self.assertEqual(hint("Mix", False, False, None), self.mod.STYLE_MISSING)
        self.assertEqual(hint("Mix", True, True, True), self.mod.MODE_HINTS["Mix"] + self.mod.DUO_HINT)
        self.assertIn("2girls", self.mod.DUO_HINT)
        with patch.object(self.mod, "model_files", return_value=self.found):
            self.assertEqual(self.mod.update_hint("Character", "snapref_v2s.safetensors", True), {"value": self.mod.DUO_MISSING})
            self.assertEqual(self.mod.update_hint("Character", "snapref_v3.safetensors", True),
                             {"value": self.mod.MODE_HINTS["Character"] + self.mod.DUO_HINT})
            self.assertEqual(self.mod.update_hint("Mix", "snapref_v2a.safetensors"), {"value": self.mod.STYLE_MISSING})
        support = lambda name: self.mod.duo_support(name, self.found)   # noqa: E731
        self.assertTrue(support("snapref_v3.safetensors"))
        self.assertFalse(support("snapref_v2s.safetensors"))
        self.assertTrue(support("snapref_v3_fp8.safetensors"))          # released, not installed
        self.assertFalse(support("snapref_v2s_pre1.safetensors"))
        self.assertIsNone(support("snapref_unknown.safetensors"))

    def test_the_mix_roles_show_only_in_mix(self):
        with patch.object(self.mod, "model_files", return_value={}):
            self.script.ui(False)
        roles = [c for c in Component.created if str(c.kwargs.get("label", "")).startswith("Mix role")]
        self.assertEqual([c.kwargs["value"] for c in roles], ["Character"] + ["Style"] * 7)
        self.assertTrue(all(c.kwargs["visible"] is False and c.args[0] == list(self.mod.ROLES) for c in roles))
        mode = next(c for c in Component.created if c.kwargs.get("label") == "Mode")
        show = next(e for e in mode.events if e[2].get("outputs") == roles)[1]
        self.assertEqual(show("Mix"), [{"visible": True}] * 8)
        self.assertEqual(show("Character"), [{"visible": False}] * 8)

    def test_two_characters_reaches_the_session(self):
        for label, modes in (("Character & Style", ["duo", "duo"]), ("Character", ["char_duo", "char_duo"])):
            with self.subTest(mode=label):
                p = self.sample("snapref_v3.safetensors", label, pictures=2, two=True)
                session = self.script.session
                self.assertEqual((session.modes, session.mix), (modes, False))
                self.assertEqual(session.mode_branches, ("duo_ref", "duo_tgt"))
                self.assertIs(p.extra_generation_params["SnapRef Two characters"], True)
                self.script.release(p)
        p = self.sample("snapref_v3.safetensors", "Character & Style", pictures=1, two=True)   # the other one: the prompt
        self.assertEqual(self.script.session.modes, ["duo"])
        self.script.release(p)
        p = self.sample("snapref_v3.safetensors", "Style", pictures=3, two=True)   # nothing to do in Style
        self.assertEqual(self.script.session.modes, ["style"] * 3)
        self.assertNotIn("SnapRef Two characters", p.extra_generation_params)
        self.script.release(p)
        p = self.sample("snapref_v3.safetensors", "Character", pictures=3)   # off: three views of one character
        self.assertEqual(self.script.session.modes, ["char"] * 3)
        self.assertNotIn("SnapRef Two characters", p.extra_generation_params)
        self.script.release(p)

    def test_two_characters_errors_come_before_any_encoding(self):
        cases = [(dict(adapter="snapref_v3.safetensors", mode="Character & Style", pictures=3, two=True),
                  "SnapRef: with Two characters on, give one picture per character, 2 at most (3 given). "
                  "Several pictures of the same character work only with it off."),
                 (dict(adapter="snapref_v3.safetensors", mode="Character", pictures=2, two=True, layout="Side by side"),
                  "SnapRef: Two characters reads every picture on its own; set Combine references to Separate references."),
                 (dict(adapter="snapref_v2s.safetensors", mode="Character & Style", pictures=2, two=True),
                  "SnapRef: snapref_v2s.safetensors has no 2-character branch (its modes: cs, char, style). "
                  "Turn Two characters off, or use an adapter that has one (SnapRef v3 or later).")]
        for kwargs, message in cases:
            with self.subTest(**kwargs):
                encoded = []
                with self.assertRaises(self.mod.gr.Error) as caught:
                    self.sample(encoded=encoded, **kwargs)
                self.assertEqual(str(caught.exception), message)
                self.assertEqual(encoded, [])
                self.assertIsNone(self.script.session)

    def test_mix_reaches_the_session(self):
        p = self.sample("snapref_v2s.safetensors", "Mix", pictures=2)
        session = self.script.session
        self.assertEqual((session.modes, session.mix, session.firsts), (["char", "style"], True, [0, 1]))
        self.assertEqual({k: v for k, v in p.extra_generation_params.items() if "Mix role" in k},
                         {"SnapRef Mix role 1": "Character", "SnapRef Mix role 2": "Style"})
        self.script.release(p)
        roles = ["Style", "Character & Style", "Style", "Style", "Style", "Style", "Style", "Character"]
        p = self.sample("snapref_v2s.safetensors", "Mix", slots=[0, 1, 7], roles=roles)
        self.assertEqual(self.script.session.modes, ["cs", "char", "style"])   # ordered by first block
        self.assertEqual({k: v for k, v in p.extra_generation_params.items() if "Mix role" in k},
                         {"SnapRef Mix role 1": "Style", "SnapRef Mix role 2": "Character & Style",
                          "SnapRef Mix role 8": "Character"})
        self.script.release(p)
        p = self.sample("snapref_v3.safetensors", "Mix", pictures=3, two=True, roles=["Character", "Character", "Style"])
        self.assertEqual(self.script.session.modes, ["char_duo", "char_duo", "style"])
        self.assertIs(p.extra_generation_params["SnapRef Two characters"], True)
        self.assertEqual(p.extra_generation_params["SnapRef Mix role 1"], "Character")
        self.script.release(p)
        with self.assertRaisesRegex(self.mod.gr.Error, "^SnapRef: Mix reads every picture on its own; set Combine "):
            self.sample("snapref_v2s.safetensors", "Mix", pictures=2, layout="Side by side")
        with self.assertRaisesRegex(self.mod.gr.Error, "has no 'style' mode"):
            self.sample("snapref_v2a.safetensors", "Mix", pictures=2)
        self.sample("snapref_v2a.safetensors", "Mix", pictures=1)   # a character picture alone needs no style branch
        self.assertEqual(self.script.session.modes, ["char"])


if __name__ == "__main__":
    unittest.main()
