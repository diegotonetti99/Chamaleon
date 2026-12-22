# Chamaleon

A small 360 video editor for Linux, in Rust with egui.

- Stitches Insta360 `.insv` recordings into 360 (equirectangular) videos.
- Opens the files of a long recording as one video: the camera starts a new file after 30 minutes.
- Exports flat videos with a field of view and a camera direction, from the `.insv` directly or from a stitched video.
- Moves the camera smoothly between keys: pan, tilt, roll and zoom.

## Use

```sh
cargo run --release                     # or: cargo run --release -- VID_....insv
chamaleon export VID.insv out.mp4       # without a window; `chamaleon --help` has the options
```

Drag the picture to look around and scroll to change the field of view. `Space` plays, the arrow keys step (with
`Shift`: one second), `M` mutes, `I` and `O` set the start and the end of the export.

`K` adds or removes a key for the camera at the playhead. When there are keys, each change of the camera sets a key at
the playhead. Between two keys the camera takes the short way: for a turn of more than 180°, add a key in the middle.
Two equal keys hold the camera. On the command line, use `--key SECONDS:YAW,PITCH,ROLL,FOV` for each key.

**Natural edges** is for a wide field of view. A normal flat picture keeps all lines straight, but makes people at the sides
wide: 1.4 times at 90°, 2 times at 120°. At 100% (a Panini projection) they keep their shape and more detail, vertical
lines stay straight, and level lines above and below the middle become curves. The horizontal field of view stays the
same, and the vertical one becomes smaller. On the command line: `--natural-edges PERCENT`.

It needs `ffmpeg` and `ffprobe` on the `PATH`. VAAPI decodes and encodes on the GPU when it works; each encoder must
pass a test encode before the window offers it.

### Saved keys and settings

The window saves the keys, the camera, the range and the export settings of a recording about a second after each change,
in a small file next to it: `VID_....insv.chamaleon.json`. For a recording with more files, it is next to the first one.
Opening the recording again brings them back. A recording that you only look at gets no file. Delete the file to start
again. The recording itself is never changed. `chamaleon export` does not read this file.

### Long recordings

Open any file of the recording: `VID_<date>_<time>_00_<number>.insv` files with the same start time and consecutive
numbers in one folder open together, if the camera data shows that no time is missing between them. Thin lines on the
timeline show where a file starts. The picture and the view direction continue without a step. The sound has a short
silence there (50 to 80 ms), because the camera does not record it. On the command line, `--single` opens only the given
file.

## Limits

- Cameras: the Insta360 X5, without a lens guard or with the premium one (the limit of the stitch library).
- H.265 from the GPU has the tag `hev1`, which Apple players refuse. For them, use H.264 or the CPU encoder.

## Speed

A flat export goes from the two lenses to the picture in one step on the GPU. On a Radeon RX 6600 with 12 threads, a
5.7K recording at 30 fps gives 59 frames/s, 36 when the view shows the seam between the lenses, and 31 as a full 360
video.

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

The lens model, the stabilization and the seam come from
[insta360-stitch](https://github.com/rgryta/insta360-stitch) (MIT or Apache-2.0), with a flat view for the GPU
stitch (see [vendor/README.md](vendor/README.md)). The preview follows ideas of
[Venturi](https://github.com/VenturiVideo/Venturi).

## Licence

GPL-3.0-or-later. Insta360 is a trademark of Arashi Vision Inc.; this project has no relation to it.
