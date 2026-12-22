# Vendored code

`insta360-stitch` is commit 99962f5 (2026-12-22, after 0.0.4) of <https://github.com/rgryta/insta360-stitch>, MIT or
Apache-2.0, without its neural network features. It has one change, which the repository does not have in any form: the
GPU stitch can give a flat view directly from the two lenses, without a panorama between them.

- `src/video.rs`: `FrameStitcher::flat`, a separate `height`, and `FlatView` with the Panini projection.
- `src/video/gpu.rs`: `FrameStitcher::stitch_flat_gpu`, a camera in the frame buffer, and a test.
- `src/video.wgsl`: the grid of a flat view, a Catmull-Rom filter for the luma, and the mean of the pixel area where
  the lens has more detail than the picture.

The panorama output does not change.
