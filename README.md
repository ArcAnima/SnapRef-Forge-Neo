# SnapRef for Forge Neo

[![Civitai](https://img.shields.io/badge/Civitai-SnapRef-1769ff?style=for-the-badge)](https://civitai.com/models/3028191/snapref?modelVersionId=3513887)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Weights-ffcc4d?style=for-the-badge)](https://huggingface.co/0ppxnhximxr/snapref-v3)
[![Original SnapRef GitHub](https://img.shields.io/badge/GitHub-Original_SnapRef-24292f?style=for-the-badge&logo=github)](https://github.com/ArcAnima/SnapRef)
[![Discord](https://img.shields.io/badge/Discord-Join_SnapRef-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/9JfBRpAmPZ)

Official native Forge Neo extension for SnapRef, maintained alongside ArcAnima/SnapRef.
No ComfyUI installation or third-party reference extension is required.

Two panels, one per base model:

- **SnapRef** for Anima: SnapRef v3 (two characters, Mix, Style), v2s PRE1, v2a and v1.
- **SnapRef Moss** for MOSS-Image: SnapRef Moss PRE1.

## Install

Use the `neo` branch of https://github.com/Haoming02/sd-webui-forge-classic.
The extension adds a **SnapRef** panel and a **SnapRef Moss** panel in txt2img and img2img.

In Forge Neo, open **Extensions → Install from URL** and paste:

```text
https://github.com/ArcAnima/SnapRef-Forge-Neo
```

Click **Install**, then restart Forge Neo from the **Installed** tab.
For updates, use **Extensions → Installed → Check for updates**, apply the update, and restart.
For manual installation, copy this repository into `<Forge Neo>/extensions/snapref` and restart.

1. Set up an Anima checkpoint, Qwen3-0.6B text encoder and Qwen-Image VAE as usual.
2. Enable the SnapRef panel and select an adapter. Download with the panel's button, or put
   a released `snapref*.safetensors` file in this extension's `models/` or Forge's `models/Lora/` and refresh.
   The panel preselects an installed v3, v2s PRE1 or v2a file (newest first, FP8 first), otherwise
   `snapref_v3_fp8.safetensors`. (Forge remembers the adapter a panel showed before an update; choose the v3 file
   once.)
3. Add up to eight pictures (5–8 under **More references**) and choose the mode. In **Character & Style** and
   **Character**, describe only the scene in your prompt; in **Style**, write the character and the scene.
   The line under Mode repeats what to write for the selected mode.
4. Keep Forge's **[Anima] Enable Reference** setting off. Do not add SnapRef as a normal `<lora:...>` tag.

## Two characters (SnapRef v3)

SnapRef v3 puts two characters in one picture: give one picture of each, tick **Two characters** and write only the
scene. No masks, no regions.

1. Select `snapref_v3.safetensors` or `snapref_v3_fp8.safetensors`.
2. Put one picture of each character into Reference 1 and Reference 2 and tick **Two characters**. With one picture,
   describe the other character in the prompt.
3. Keep a people tag in the prompt: `2girls`, `2boys` or `1girl, 1boy`.

The check works in Character & Style, Character and Mix, with **Separate references**; it does nothing in Style.
Without the tick, every picture is a view of the same character, as before. With an adapter that has no 2-character
branch (v2s and older), generation stops with an error that names the adapter before any picture is encoded.

Limits: two characters at most, one picture each. Outfits can move between the two characters; hair and faces are
more stable, so try a few seeds. The order of the pictures does not decide who stands on the left.

| file | size | SHA-256 |
|---|---|---|
| `snapref_v3.safetensors` | 763,737,160 bytes | `bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655` |
| `snapref_v3_fp8.safetensors` | 391,988,064 bytes | `453284ed07ca4ffc3e7f51ab1f141d8f08c8cd5e4341fdc74f65a292c209bec8` |

Both files are published at https://huggingface.co/0ppxnhximxr/snapref-v3. v3 is one file for every mode.

## Mix: a character picture and a style picture

**Mix** gives every picture its own role, chosen under its Strength: **Character**, **Character & Style** or
**Style**. The first slot starts as Character, the others as Style. Write only the scene; with Style pictures alone,
write the character too.

- A Style picture is read from 10/28 of the model's depth on, as in the ComfyUI node.
- Tick **Two characters** to read two Character pictures as two different characters in the style of a third.
- Mix needs an adapter with a style branch (v3 or v2s PRE1) and **Separate references**.
- A character picture together with a style picture was never trained; it works because the target side is the
  same in every mode.

## Style mode (v3, v2s PRE1)

Style takes only the art style of the pictures: line weight, color palette, lighting and shading. The character
comes from your prompt. SnapRef v3 has it, and so does v2s PRE1 (v2a stable plus Style as a preview; its Character &
Style and Character results are bit-identical to v2a).

1. Select a v3 file, `snapref_v2s_pre1.safetensors` or `snapref_v2s_pre1_fp8.safetensors`.
2. Choose **Style** and put one or more pictures in the art style you want into the reference slots. Several
   pictures should be by the same artist; each keeps its own Strength.
3. Write the character and the scene in the prompt, as you would without a reference. Leave Reference caption empty.
4. Keep Strength at `1.0` to start; lower a picture's Strength (for example `0.35`) when it pulls too much of its
   own look into the result. Fidelity, Reference in negative branch and extra reference guidance are available in
   Style too.

With a v2a or older adapter, the line under Mode warns that the adapter has no Style mode, and generation stops
with an error that names the adapter before any picture is encoded. Choose a v2s file or another mode.

| file | size | SHA-256 |
|---|---|---|
| `snapref_v2s_pre1.safetensors` | 543,395,968 bytes | `95f91797827cbf5efd86e29fac5b2646df1505d46acb20f913877b3c9a429609` |
| `snapref_v2s_pre1_fp8.safetensors` | 278,127,904 bytes | `55a429f078d74f3e144a89d14aaaaedbd9f51c2ac598728f8f0135a6e67a1600` |

Both files are published at https://huggingface.co/0ppxnhximxr/snapref-v2s. The Download button checks their size
and SHA-256 and removes a download that does not match. While that repository is not public, Download reports an
error; put the file in `models/` yourself and refresh.

The FP8 file stores the Style branch as FP8 too. Its Character & Style and Character results are identical to the
v2a FP8 file (the same tensors); Style results can differ slightly from the BF16 file.

Style limits:

- Style is a preview. Some pictures change the palette, lighting and line quality more than the way faces are drawn.
- A little of a picture's coloring can carry over, such as a dark outfit or a skin tone. Name colors in the prompt
  when they matter.
- Strength above `1.0` brings in more of the pictures' character and follows the prompt less.
- For a character reference and a style reference together, use Mix.
- Use pictures you have the right to use. Text or signature-like marks in a picture can be copied; inspect outputs
  before sharing them.

## SnapRef Moss (MOSS-Image)

The **SnapRef Moss** panel is the character reference for MOSS-Image checkpoints, with the read of the ComfyUI
SnapRef Moss node.

1. Set up MOSS-Image as usual: a MOSS-Image checkpoint, the Qwen3.5-9B text encoder and the Flux2 VAE.
2. Enable the panel and select an adapter. Download with the panel's button, or put `snapref_moss_v1_pre1.safetensors`
   (or its FP8 file) in this extension's `models/`, Forge's `models/snapref_moss/` or `models/Lora/` and refresh.
3. Add one to four pictures of the same character and write the scene in the prompt.
4. Keep **Settings → Stable Diffusion → [Moss-Image] Reference Method** at Disable.

| control | default | meaning |
|---|---|---|
| Strength | 1 | How strongly the pictures are read: 1 = as trained, 0 = off, up to 2. |
| Fidelity | 1 | 1 keeps every detail. Lower gives the prompt more room (the negative pass reads the pictures too); 0.5 to 0.75 frees the outfit while the character holds. |
| Background | auto | `auto`: the character only (the picture's transparency when it has one, else isnetis). `remove`: the same, but an error when no mask can be made. `keep`: the whole picture. |
| Weight 1–4 | 1 | How much a picture counts against the others. The total stays what Strength says. |

- Pictures are shrunk to at most 0.5 megapixels, as in training.
- Background removal uses [isnetis](https://huggingface.co/skytnt/anime-seg) (about 170 MB, downloaded once, or put
  `isnetis.onnx` in `models/snapref_moss/`) and needs `onnxruntime` in Forge's Python. Without it, `auto` reads the
  whole picture and says so in the console.
- A reference is encoded as the mean of the VAE's posterior, as in training. (Forge's own VAE encode returns a sample.)
- Forge's skip-layer guidance for MOSS-Image, Hires fix, img2img and batches work with the panel.
- The references' keys and values and the adapter's copy on the GPU are released when a generation ends.
- Tested on Forge Neo 2.34 (`a8d7cd2`) with `moss_image_base_bf16`: the same pictures, prompt and seed give the same
  picture as the ComfyUI node, up to the differences the two UIs have without a reference. Quantized checkpoints
  were not tested.

| file | size | SHA-256 |
|---|---|---|
| `snapref_moss_v1_pre1.safetensors` | 363,411,912 bytes | `6cb398e06bdf58772c2632e1677078ae18ec94d4caaca69c6bc7895b65e7a1ad` |
| `snapref_moss_v1_pre1_fp8.safetensors` | 188,261,888 bytes | `b16bf3e9b7770bcb98caa2cfc5b565465b92d30857f518d9071ed923803baf80` |

Both files are published at https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1.

## Supported controls (Anima panel)

- SnapRef v3 (two characters, Mix, Style), v2s PRE1 (v2a stable + Style), v2a stable, v1a and v1b, including
  row-scaled FP8 adapter files. FP8 adapters are dequantized to the current inference dtype; this reduces
  download/storage size, not necessarily inference VRAM.
- Up to eight separately weighted references of one character (or, in Style, by one artist), or a side-by-side
  composite for multiple characters. Side by side uses equal strengths for all nonzero references.
- Character & Style / Character / Style / Mix, Two characters, Fidelity (0–1), per-reference Strength (0–2), reference
  resolution and caption.
- Mode-gated branch LoRAs as in the ComfyUI node: a reference-side branch runs only while the reference is encoded in
  its mode, a target-side branch only in the batch rows that read the reference.
- Advanced reference in negative branch, extra reference guidance, guidance end, APG / rescale / no correction.
  Extra guidance overrides Fidelity and requires an additional model call per step.
- Native 28-block Anima and the known 28-to-40-block Anima-2.9B layout. Other layouts fail explicitly.
- Normal CFG, CFG=1, mixed positive/negative batches and Hires resolution changes. At CFG=1, Fidelity has
  no effect because the negative branch is skipped. PNG Info restores settings; reference pictures must be reloaded.

Reference K/V and GPU adapter copies are scoped to a sampling pass and released afterwards, on failures,
and before a new request. Four 1MP references use substantially more VRAM than one; lower Reference size
to 0.5 MP on smaller GPUs. Style also keeps the Style branch on the GPU during sampling (about 160 MB at BF16).
Changes to Forge's attention internals can require an extension update.

Run the CPU checks with `python -m unittest discover -s tests -v`.

When a panel refuses a generation (a missing adapter, the wrong checkpoint, three pictures with Two characters), the
generation ends with the panel's message in the UI and in the API response.

Code: Apache-2.0. Model weights remain subject to their own licenses (the Anima adapters: CircleStone-derived; the
Moss adapter: Apache-2.0, the license of MOSS-Image). See NOTICE and the model cards at
https://huggingface.co/0ppxnhximxr/snapref-v3, https://huggingface.co/0ppxnhximxr/snapref-v2s,
https://huggingface.co/0ppxnhximxr/snapref-v2a and https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1.
