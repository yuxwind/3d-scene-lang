# Box check: rules

You check the 3D object boxes that an automatic pipeline (SAM 3 masks lifted to 3D with a SLAM point map) found in one
indoor video. You decide by LOOKING at the images. You have no code tools and need none.

## Input (in the scene folder)

- `boxes.json`
  - `boxes`: one entry per box: `id`, `label`, `score` (detector confidence, 0-1), `center` / `size` (metres, x y z,
    z up), `mask_keyframes` (keyframes with a mask of it), `neighbours` (ids of boxes that overlap it), `views`.
  - `views`: the images picked for this box. Each was picked because it adds something the others lack:
    - `FULL`: whole object in frame;
    - `CLOSE`: closest view, most detail;
    - `CLEAR`: least hidden;
    - `SIDE`: another side of the object.

    `sees` is the share of the object's 3D points visible in that image, `adds` the share no earlier image shows,
    `cut_off` = the mask touches the image border.

    In every view image the box's own SAM 3 mask is outlined in **red**. Judge the object inside the red outline, not
    the whole picture.
  - `pairs`: overlapping box pairs `a` < `b`, with the evidence:
    - `iou_3d`, `bev_overlap` (footprint overlap / smaller footprint);
    - `mask_overlap_2d` (overlap / smaller mask in a shared keyframe).

    `img` is one keyframe that has masks of both: `a` = thick **red** outline + red tint, `b` = thin **cyan** outline +
    cyan tint. Where the two masks cover the same pixels the tints mix.
  - `groups`: connected sets of overlapping boxes (context only).
  - `label_vocabulary`: the only labels you may assign.
- `bev.jpg`: top-down map. Grey = point cloud, coloured rectangles = box footprints with their id, light grid = 1 m.
- `img/`: the images named in `boxes.json`.

## What to decide

### 1. Pairs: same object or not (do this first)

For every entry of `pairs`, decide whether `a` and `b` are the SAME physical object.

- Look at the pair image and at both boxes' own views.
- Two masks that cover clearly different things in the same image are two objects, even with the same label and
  close boxes. For example, two chairs side by side.
- Masks that cover the same thing, or one inside the other (a seat vs the whole chair), are the same object. So are
  two boxes of one object seen from different sides.
- A chair pushed under a table overlaps the table's box in 3D but is a different object.

If they are the same, keep the box that fits the object better:
- the mask covers the whole object and not its neighbours;
- the box size is plausible for the object;
- more mask keyframes.

The other box gets `verdict: "duplicate"`, `duplicate_of: <kept id>`.

### 2. Every box: label and extent

Use all of its views; prefer FULL and CLOSE for the identity.

| verdict | when |
|---|---|
| `keep` | the red outline is an object of this label (same-meaning names count: trash can = trash bin) |
| `relabel` | it is a real object but another label fits; set `label` to a word from `label_vocabulary` |
| `drop` | not an object of any vocabulary label: wall or floor patch, reflection, shadow, a part of another object that is not itself an object (a table leg), or the outline covers nothing recognisable |
| `duplicate` | from step 1 |

Also set `multiple: true` when the outline in its views clearly covers MORE THAN ONE object of the label (two chairs
inside one outline). Keep the verdict about the label as usual.

Be conservative:
- Relabel or drop only when the images show it.
- A small, blurry or cut-off view is a reason for `conf: "low"`, not for dropping.
- The detector score is a hint, not evidence.

## Output

Write exactly one file, `decisions.json` in the scene folder:

```json
{
  "scene": "<scene>",
  "pairs": [
    {"a": 3, "b": 29, "same": false, "keep": null, "reason": "two different chairs, side by side in pair image"}
  ],
  "boxes": [
    {"id": 3, "verdict": "keep", "label": "chair", "multiple": false, "conf": "high", "reason": "office chair, all views"},
    {"id": 29, "verdict": "duplicate", "duplicate_of": 3, "label": "chair", "multiple": false, "conf": "medium", "reason": "..."}
  ]
}
```

- One `pairs` entry per input pair. `keep` = the kept id when `same` is true, else `null`.
- One `boxes` entry per input box, in input order.
- `label` = the final label (unchanged for keep / duplicate).
- `conf` is `high`, `medium` or `low`.
- `reason`: at most 20 words, naming what you saw.
- Verdicts must agree with the pairs: a box is `duplicate` only if a pair with `same: true` keeps the other box.
