---
name: sam-perception
description: SAM 3.1 segmentation, depth and 3D localisation. Use when objects are not found, positions are wrong, phrases or cameras change, or when working on perception providers.
---

# Perception with SAM 3.1

`localize_object` sends an image and phrases to SAM 3.1, then turns each mask and the depth into
a world position, size and grasp point. Code: `perception/sam31.py`, `perception/spatial.py`.

## Object not found

1. Look at the frame: `scripts/trajectories.py phrases --tasks <id> --frames out --phrases ...`.
   Is the object visible, large enough and not behind the arm?
2. Try short, common words, then colour and shape: "black plug", "white box", "rectangular
   device". Technical names often fail.
3. Judge by the distance to the target, not the score. A confident mask can be on another object.
4. Try another camera. Many phrases work from only one side.
5. Do not lower the threshold until something appears. That adds wrong objects.

## Position wrong

Check in this order: image and depth have the same size and time; camera pose convention (OpenGL,
looking along -Z); depth in metres along the optical axis; mask includes background at its edge.
The point is on the visible surface, not at the centre of the object.

## Rules

- `auto` uses SAM 3.1 or fails. Never add another model to that chain.
- The revision is pinned in `sam31.py`. Changing it means rebuilding observations and measuring
  phrases again. Trajectories stay.
- On CPU load float32, not bfloat16: bfloat16 is far slower without hardware support.
- One SAM process at a time. It needs about 4 GB.
- Simulator segmentation is only for scoring in tests.
