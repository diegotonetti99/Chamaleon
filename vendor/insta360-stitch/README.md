# insta360-stitch

This library stitches Insta360 dual-fisheye photos (`.insp`) and videos (`.insv`) into
equirectangular panoramas. The result is very near to the result from Insta360 Studio, but you do
not need Insta360 Studio. All the necessary data comes from the file: the factory lens
calibration of each camera, the state of the lens guard, and the motion sensor data. The library
uses the motion sensor data to make the horizon level and, for videos, to stabilize each frame.

![The file from the camera with two round lens images, and below it the panorama from insta360-stitch](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/lenses-to-panorama.jpg)

## Compared with Insta360 Studio

The same photo from this library and from Insta360 Studio 6.0.8:

![Mist between mountains and pine trees, from insta360-stitch and from Insta360 Studio](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/panorama-mist.jpg)

### At the seam

The seam between the two lenses is the difficult part. These crops have the full size of the photo or the video. The left
picture has no seam correction.

A pine branch near the camera:

![Pine needles: no seam correction, insta360-stitch, Insta360 Studio](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/seam-pine.jpg)

The brake lever of a motorcycle, from an 8K video. Without the correction, the lever has a gap:

![A brake lever: no seam correction, insta360-stitch, Insta360 Studio](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/clip-lever.webp)

A shoe on the seam. Here Studio is better: with this library, the toe of the shoe on the right has a double edge.

![Two shoes: no seam correction, insta360-stitch, Insta360 Studio](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/seam-shoe.jpg)

### Video

A stabilized 8K video from a motorcycle, with the seam at the mirror:

![A view to the side of a motorcycle ride: insta360-stitch on the left, Insta360 Studio on the right](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/ride.webp)

The edge of the mirror and the paving behind it, at half speed:

![A mirror and paving: no seam correction, insta360-stitch, Insta360 Studio](https://raw.githubusercontent.com/rgryta/insta360-stitch/main/docs/images/clip-paving.webp)

### Measured difference

The mean difference to the Studio export, in levels (0 to 255; lower is nearer). "At the seam" is the area that the seam
correction changes.

| Photo | Full image | At the seam, no correction | At the seam, this library |
|---|---|---|---|
| Terrace (the first picture) | 0.80 | 7.78 | 1.68 |
| Mist | 0.72 | 6.83 | 1.44 |
| Shoes | 2.06 | 11.09 | 2.17 |

[Comparison](https://github.com/rgryta/insta360-stitch/blob/main/docs/comparison.md) gives the settings, the value for the video and more pictures.

## Packages

There is one Rust core. You can use it in these ways:

| Package | Installation | Use |
|---|---|---|
| CLI | Release binaries, `cargo install --locked insta360-stitch-cli` | Stitch files manually or in scripts |
| Node.js | `npm i @cradgear/insta360-stitch` | Applications, for example [Immich](https://immich.app) |
| Python | `pip install insta360-stitch` or `uv add insta360-stitch` | Scripts and photo tools |
| Kotlin / Java | Gradle: `eu.gryta:insta360-stitch`, Maven: `eu.gryta:insta360-stitch-jvm` | Android, JVM and iOS (Kotlin) applications |
| Rust | `cargo add insta360-stitch` | All other applications |

Requirements: Rust 1.91 or later (to build the core or the CLI), Node.js 18 or later, Python 3.11 or later, Java 21 or
later, Android 16 (API level 36) or later.

The CLI and the packages for Node.js, Python, Kotlin and Java stitch on the GPU when there is one (Vulkan, DirectX 12
or Metal). The Rust library does this only with the feature `gpu`: `cargo add insta360-stitch --features gpu`. The
iOS library has no GPU path.

## Supported cameras

The library supports the **Insta360 X5** without a lens guard and with the premium guard, in all
its photo and video modes. For all other cameras and accessories, it gives an "unsupported" error.
The [validated camera matrix](https://github.com/rgryta/insta360-stitch/blob/main/docs/cameras.md)
gives the tested modes and the measured difference to Insta360 Studio.

## Quick start

```sh
insta360-stitch gpx VID_20260101_100000_00_001.insv track.gpx   # Writes the GPS track as a GPX file
insta360-stitch info VID_20260101_100000_00_001.insv      # Shows the trailer data as JSON
insta360-stitch photo IMG_20260101_100000_00_002.insp out.jpg
insta360-stitch preview VID_20260101_100000_00_001.insv poster.jpg   # Writes the small preview from the camera
insta360-stitch video VID_20260101_100000_00_001.insv out.mp4 --preset veryfast
```

The `video` command needs `ffmpeg` and `ffprobe`. Put them on the `PATH`, or give their paths with `--ffmpeg` and
`--ffprobe`. By default, the command does these steps as Insta360 Studio does:

- It stabilizes the video: the horizon is level and the view direction does not change. For a TimeShift recording,
  the view turns with the camera (`follow`).
- It removes the start and the end that the camera marks for a cut (the camera trim). Use `--no-camera-trim` to keep
  all frames.

The CLI also merges HDR brackets, writes the flat view of a Bullet Time clip, filters the noise as Studio (by default; `--no-denoise` turns it off),
filters the wind noise of the audio (`--wind-filter`) and stitches a part of a video (`--start`, `--end`). See [CLI](https://github.com/rgryta/insta360-stitch/blob/main/docs/cli.md).

```js
import { Insta360File } from '@cradgear/insta360-stitch';
const file = await Insta360File.open('IMG_20260101_100000_00_002.insp');
const stitched = await file.stitchPhoto(rgb, width, height, 3); // decoded pixels in, stitched pixels out
```

```python
from insta360_stitch import Insta360File
file = Insta360File("IMG_20260101_100000_00_002.insp")
stitched = file.stitch_photo(rgb, width, height)  # decoded pixels in, stitched pixels out
```

## How it works

1. The library reads the lens calibration, the state of the lens guard and the motion sensor data from the end of the
   file.
2. For each output pixel, the lens model gives the position in the two lenses. The motion sensor data makes the horizon
   level and stabilizes a video.
3. At the seam, the two lenses see near objects from different positions. The library measures this difference (optical
   flow), moves the pixels so that the lenses agree, makes their colours equal and blends them.
4. A video also gets a noise filter.

[How it works](https://github.com/rgryta/insta360-stitch/blob/main/docs/how-it-works.md) gives the details of each step.

## Performance

| Task | Desktop, 24 threads, RTX 4070 Ti | Intel Core 3 N355 |
|---|---|---|
| Photo, 72 MP | 1.5 s (2.1 s without the GPU) | - |
| Video, 8K at 24 fps | 8.1 frames/s (2.7 without the GPU) | 0.8 frames/s |
| Video, 5.7K at 60 fps | 14.2 frames/s (4.6 without the GPU) | 6.8 to 6.9 frames/s at a width of 1920 |

[Performance](https://github.com/rgryta/insta360-stitch/blob/main/docs/performance.md) gives the conditions, the memory and the time without the noise filter.

## Documentation

- [Comparison](https://github.com/rgryta/insta360-stitch/blob/main/docs/comparison.md): pictures from this library and from Insta360 Studio, side by side.
- [CLI](https://github.com/rgryta/insta360-stitch/blob/main/docs/cli.md): the commands, the GPX track, the HDR
  bracket, the video options, the denoise and the output.
- [Seam model](https://github.com/rgryta/insta360-stitch/blob/main/docs/seam-model.md): the neural network
  of this project for the seam flow of a video, and the ONNX file that you can supply in its place.
- [Hardware encoding](https://github.com/rgryta/insta360-stitch/blob/main/docs/hardware-encoding.md):
  commands for Intel VAAPI and NVIDIA NVENC, memory and threads.
- [Library](https://github.com/rgryta/insta360-stitch/blob/main/docs/library.md): the Rust, Node.js,
  Python, Kotlin and Java APIs, the GPU, the errors and the platforms.
- [Validated camera matrix](https://github.com/rgryta/insta360-stitch/blob/main/docs/cameras.md):
  the cameras, accessories and modes, and the measured difference to Insta360 Studio.
- [How it works](https://github.com/rgryta/insta360-stitch/blob/main/docs/how-it-works.md): each step from the file to the panorama.
- [Performance](https://github.com/rgryta/insta360-stitch/blob/main/docs/performance.md): time and memory on two computers.
- [Development](https://github.com/rgryta/insta360-stitch/blob/main/docs/development.md): build,
  tests and contributing.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/rgryta/insta360-stitch/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/rgryta/insta360-stitch/blob/main/LICENSE-MIT) at your option.

Insta360 is a trademark of Arashi Vision Inc. This project has no relation to Insta360, and
Insta360 does not endorse it.
