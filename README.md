<div align="center">

# Genome

**Parametric, riggable human heads in Blender, powered by Google's [GNM Head](https://github.com/google/gnm) model.**

![Five generated GNM heads](docs/images/hero.png)

[Install](#install) · [Quick start](#quick-start) · [Features](#features) · [Python interop](#working-with-the-gnm-python-package) · [How it works](#how-it-works)

</div>

Genome turns [GNM Head](https://arxiv.org/abs/2607.23687), a high-fidelity 3D morphable model of the human head with eyes, teeth and tongue, into **native Blender rigs**. Generate a face from a few sliders, give it any of 20 expressions, pose the neck, head and eyes, then render, animate or export it like any other character. Nothing depends on the add-on once a head exists: no drivers, no Python handlers at playback, no external runtime.

> [!NOTE]
> Genome is an independent, community-made integration. It is not affiliated with or endorsed by Google. The GNM model and its sampler weights are released by Google under Apache 2.0.

## Features

- **Generate faces**: GNM's semantic identity generator, steered by gender and ethnicity blend weights, a seed and a variation amount. You can also randomize the PCA components directly or edit all 253 of them by hand.
- **Caricature**: the identity is a single shape key, so its value is the face's strength. Below 1 the face trends to average; above 1 it exaggerates what makes it distinctive.
- **20 expressions** from GNM's expression sampler (Happy, Surprise, Pucker, Wink, Snarl, Tongue…) as ordinary shape keys, plus pupil dilation and a custom 383-D expression. Re-roll any expression for a different take on it, or save the current mix as a new key.
- **Rig**: a neck / head / eye.L / eye.R armature with GNM's exact skinning weights, ring controls, and a gaze target the eyes follow. Bones move onto the identity's joints automatically.
- **Sculpt → GNM**: sculpt the identity freely, then *Project to GNM* to turn the sculpt back into clean coefficients. Optionally keep what GNM can't represent in a `sculpt_detail` key. It also fits any mesh with GNM topology (a scan registration, a fit from another tool).
- **Symmetrize** a face as far as GNM can express, with a strength control.
- **Python interop**: import and export `identity / expression / rotations / translation` as JSON or NPZ, exactly as `gnm.shape` uses them. A sequence with a frame axis imports as **animation**, with expressions compressed by PCA into a handful of keyframed shape keys.
- **Realistic procedural skin and eyes**: subsurface scattering, pores, mottling, freckles and hair-like eyebrows, with flush, lip colour and an oily T-zone placed using GNM's own anatomical regions. Fitzpatrick I–VI tone presets, no textures required. Irises get radial fibres and limbal rings. Detail is sized in real millimetres and never swims when the face moves.
- **Production-ready mesh**: 17,821 vertices of clean quads, **UDIM UVs** (tiles 1001–1007) plus GNM's legacy per-region UVs, 46 semantic vertex groups (lips, brows, cheeks, eyes, teeth…), and region materials (skin, sclera, iris, pupil, cornea, teeth, gums, tongue, mouth). *Load UDIM Textures* wires a texture set into every material at once; on skin and iris the procedural detail stays on top.
- **Crowds**: a grid of distinct heads in one click, each one still editable.
- **Export anywhere**: FBX, glTF and USD carry the shape keys and armature, so heads work in Unreal, Unity, Godot and three.js.

![The same identity with six expressions](docs/images/expressions.png)

## Install

Requires **Blender 4.2 or newer**. Genome is developed and tested on Blender 5.2.

1. Download `genome-<version>.zip` from [Releases](../../releases), or [build it yourself](#development).
2. In Blender, open **Edit › Preferences › Get Extensions**, then use the **⌄** menu › **Install from Disk…** and pick the zip. Dragging the zip into Blender also works.
3. **Get the model** (~50 MB, downloaded once):
   - If you've used the `gnm` Python package, nothing to do. Genome reads the same cache (`~/.cache/gnm/models/v3_0/gnm_head.npz`, or `$GNM_CACHE_DIR`).
   - Otherwise click **Download GNM Model** in the Genome panel. This needs *Preferences › System › Network › Allow Online Access*.
   - Or download [`gnm_head.npz`](https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz) yourself and point the add-on preferences at it.

Everything else ships with the add-on. The semantic samplers run in NumPy, so you don't need TensorFlow, PyTorch or `pip install`.

## Quick start

1. **Add › Mesh › GNM Head** (or **Add Head** in the sidebar). The redo panel lets you start from the average face, a generated face or a random one.
2. Open the **Genome** tab in the 3D viewport sidebar (`N`).

![The Genome sidebar](docs/images/ui.jpg)

| Panel | What it does |
| :--- | :--- |
| **Identity** | The generator (live by default: drag a slider and the face updates), strength, randomize, symmetrize, reset. *Components* exposes the raw PCA coefficients, grouped into head, eyes and teeth. |
| **Expression** | One slider per semantic expression, each with a re-roll button. *Neutral*, *Random* and *Save* act on the whole mix. *Custom Expression Components* edits the raw 383 coefficients. |
| **Pose & Gaze** | Jump into pose mode, reset the pose, blend the gaze constraint, move the gaze target. |
| **Materials** | Skin tone presets (Fitzpatrick I–VI) and skin controls, iris colour, per-region colours, and *Load UDIM Textures*. |
| **Sculpt & Fit** | *Sculpt Identity* opens sculpt mode on the identity key; *Project to GNM* fits it back. |
| **Import / Export** | GNM parameters as `.json` / `.npz`, single frames or animations. |

Expression and pose are ordinary shape key values and bone transforms, so you keyframe them as usual (hover a slider and press `I`).

## Working with the GNM Python package

Exported parameters reproduce the Blender mesh in [`gnm.shape`](https://github.com/google/gnm) to within a few micrometres (checked by `tests/test_interop.py`):

```python
import json
import numpy as np
from gnm.shape import gnm_numpy

gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)

p = json.load(open("params.json"))          # Genome › Export Parameters
vertices = gnm(*(np.float32(p[k]) for k in
                 ("identity", "expression", "rotations", "translation")))
```

Going the other way, write what your pipeline produces (a face tracker, a fitting script, a generative model) and use **Import Parameters**:

```python
np.savez("performance.npz",
         identity=identity,        # (253,)
         expression=expressions,   # (frames, 383)
         rotations=rotations,      # (frames, 4, 3) axis-angle: neck, head, left eye, right eye
         translation=translation)  # (frames, 3)
```

A leading frame axis becomes keyframes, starting at the frame you choose. Expressions are compressed with PCA into at most 48 shape keys (configurable), which keeps files small and playback fast. The import reports how much of the variance it kept.

Coordinates follow GNM: metres, Y-up, face toward +Z. Genome converts to Blender's Z-up on the way in and out.

## How it works

GNM is linear before skinning:

```
bind-pose vertices = template + B_identity · identity + B_expression · expression
posed vertices     = LBS(bind-pose vertices, joints(identity), rotations, translation)
```

That maps directly onto Blender:

| GNM | Blender |
| :--- | :--- |
| `template` | the `Basis` shape key |
| `B_identity · identity` | the `gnm_identity` shape key (rewritten when you change the identity) |
| `B_expression · e` per expression | `exp_*` shape keys (written once) |
| any other expression | the `gnm_custom_expression` shape key |
| skinning weights, joints | vertex groups `neck`, `head`, `eye.L`, `eye.R` and the armature |
| LBS | the Armature modifier |

Blender's shape-key sum and armature deform give exactly GNM's output. The add-on only computes when you edit an identity or expression (one matrix product, ~3 ms) or when bones need to move onto new joints. Measured on an Apple M5 with Blender 5.2:

| | |
| :--- | :--- |
| Add a fully rigged head | 0.09 s |
| Identity or expression slider update | ~3 ms |
| Crowd of 9 heads | 0.16 s |
| Import a 24-frame performance | 0.02 s |
| Posed Blender mesh vs. GNM | max error 2 µm |

### UDIM tiles

| Tile | Region |
| :--- | :--- |
| 1001 | Skin |
| 1002 / 1003 | Left eye interior / cornea |
| 1004 / 1005 | Right eye interior / cornea |
| 1006 | Teeth and gums |
| 1007 | Tongue |

## Exporting to game engines

- **glTF / GLB**: enable *Shape Keys* and *Skinning*. Expressions become morph targets. glTF has no UDIMs, so Blender's exporter splits the mesh into one primitive per tile.
- **FBX**: shape keys survive as long as the only modifier is the armature, so leave the optional subdivision off when exporting.
- The mesh is quads; engines triangulate on import.

## Development

```text
addon/              the extension (this folder is what gets zipped)
  core/             pure-NumPy GNM: model, semantic samplers (no bpy)
  data/             semantic sampler weights converted from google/gnm
  icons/            UI pictograms (generated)
tests/              parity, interop and headless-Blender integration tests
tools/              weight converter, icon generator, README renders
```

```bash
# Build an installable zip
blender --command extension build --source-dir addon --output-dir dist

# Core parity and Python interop (needs the gnm package: pip install -e gnm/shape)
python -m pytest tests -q

# End-to-end checks inside Blender (isolated user directory, headless)
tests/run_blender_tests.sh

# Regenerate assets
python tools/make_icons.py
python tools/convert_semantic_sampler.py --gnm-shape-dir <gnm>/gnm/shape --out addon/data/semantic_sampler.npz
tools/render_readme_images.sh
tools/screenshot_ui.sh
```

Every integration check compares the mesh Blender evaluates against the GNM math: neutral, posed, caricatured, symmetrized, projected, round-tripped through JSON, and animated.

## Limitations and responsible use

- GNM Head models the head and neck; there is no hair, body or texture model yet. The roadmap of the [GNM ecosystem](https://github.com/google/gnm) includes more.
- The identity generator was trained with binary gender labels and four broad demographic groups. These categories don't represent the full range of human identity and appearance. See the [technical report](https://arxiv.org/abs/2607.23687) for the dataset and its limitations.
- Generated faces are synthetic. Please don't use them to impersonate real people.

## License and citation

Apache 2.0, see [LICENSE](LICENSE). The GNM model and the semantic-sampler weights in `addon/data` are © Google LLC, also Apache 2.0.

If you use GNM in research, please cite the GNM Head technical report:

```bibtex
@article{ploumpis2026gnmhead,
  title={GNM Head: A Generative aNthropometric Model of the human head},
  author={Ploumpis, S. and Bednarik, J. and Zoss, G. and others},
  year={2026},
  eprint={2607.23687},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2607.23687},
}
```
