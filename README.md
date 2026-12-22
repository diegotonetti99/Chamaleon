# Chamaleon

A small, fast 360 video editor for Linux and the Insta360 X5, in Rust with egui.

- Stitches `.insv` recordings into 360 videos, with a level horizon.
- Exports flat videos with any direction and field of view, and camera moves between keys.
- Opens the 30-minute files of a long recording as one video.
- Keeps people at the sides of a wide view in shape (*Natural edges*), and filters noise.
- Decodes, stitches and encodes on the GPU, with 1 to 2 GB of memory for a recording of any length.

## Install

You need Rust 1.95 or later, and `ffmpeg` and `ffprobe` on the `PATH`. VAAPI makes it fast, but is not necessary.

```sh
cargo install --path .
chamaleon VID_....insv                  # the window
chamaleon export VID_....insv out.mp4   # without a window; `chamaleon --help` has the options
```

## Use

| | |
|---|---|
| Drag, scroll | Look around, change the field of view |
| `Space` | Play or stop |
| `←` `→` | One frame, or one second with `Shift` |
| `I` `O` | Start and end of the export |
| `K` | Add or remove a camera key |
| `M` | Mute |

**Keys.** The camera moves smoothly from key to key. When there are keys, each change of the camera sets one at the
playhead. The camera turns the short way: for more than 180°, add a key in the middle.

**Natural edges.** A normal flat picture keeps all lines straight, but makes people at the sides wide: 1.4 times at 90°,
2 times at 120°. At 100% (a Panini projection) they keep their shape. Vertical lines stay straight, level lines above and
below the middle become curves, and the picture shows less at the top and the bottom.

**Saved settings.** Keys and settings are saved in a small file next to the recording, `VID_....insv.chamaleon.json`, and
come back when you open it again. Delete the file to start again. The recording itself is never changed, and
`chamaleon export` does not read the file.

**Long recordings.** Open any file of the recording. The others must be in the same folder with their original names. The
camera records no sound for 50 to 80 ms between two files.

## Limits

- Only the Insta360 X5, without a lens guard or with the premium one. Stitched 360 videos (2:1) of any camera also open.
- H.265 from the GPU has the tag `hev1`, which Apple players refuse. For them, use H.264 or the CPU encoder.

## Speed

Export of a 5.7K recording at 30 fps on a Radeon RX 6600 with 12 threads, in frames per second:

| | | With the noise filter |
|---|---|---|
| Flat 1080p | 59 (36 across the seam of the lenses) | 55 |
| 360 video | 31 | 24 |

## Code

| File | Content |
|---|---|
| `src/source.rs` | An open file: calibration, motion data, decoder settings |
| `src/recording.rs` | The files of a divided recording, joined to one |
| `src/media.rs` | The ffmpeg processes |
| `src/reframe.rs` | The flat view of an equirectangular frame |
| `src/camera.rs` | The keys of the camera and the movement between them |
| `src/saved.rs` | The file with the keys and settings of a recording |
| `src/export.rs` | The export pipeline: bounded queues, thus constant memory |
| `src/audio.rs` | The sound of the preview, which is also its clock (libpulse or PipeWire, loaded at run time) |
| `src/preview.rs` | The thread for playback and seeking |
| `src/render.rs`, `src/shader.glsl` | The preview on the GPU: stitch, view and colours in one pass |
| `src/app.rs`, `src/cli.rs` | The window and the command line |

## Credits

- [insta360-stitch](https://github.com/rgryta/insta360-stitch) by Radosław Gryta (MIT or Apache-2.0) is the core: it
  reads the `.insv` data, and does the lens model, the stabilization, the seam, the colour matching, the noise filter
  and the GPU stitch. `vendor/` has a copy with a flat view for the GPU stitch: see
  [vendor/README.md](vendor/README.md). Its seam alignment has parts of [OpenCV](https://opencv.org): see
  [NOTICE](vendor/insta360-stitch/NOTICE).
- [Venturi](https://github.com/VenturiVideo/Venturi) (GPL-3.0-or-later) gave ideas for the preview and its performance.
- [FFmpeg](https://ffmpeg.org) decodes and encodes, as a separate program.

## Licence

Copyright (C) 2026 Diego Tonetti

[GPL-3.0-or-later](LICENSE). The code in `vendor/` keeps its own licences. Insta360 is a trademark of Arashi Vision Inc.;
this project has no relation to it.
