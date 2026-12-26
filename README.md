# framepool

**Compress Blender render time.** framepool renders each Cycles frame with fewer light samples and shares them between neighboring frames, so an animation finishes in the time you give it.

It compresses render time, not files.

```bash
blender -b scene.blend --python framepool.py -- --minutes 60
```

[![The same frame at 16 samples, at 16 samples with framepool, and at up to 96 samples](comparison.jpg)](comparison.jpg)

## Why it works

In the scene this was built for, 98% of the render time went to light samples. Cycles discards them after every frame, even though the next frame shows nearly the same surfaces.

framepool keeps them:

1. **Render** every frame with a low sample count, along with position, object and denoising passes.
2. **Follow** each pixel into the four frames before and after it. The camera and object transforms are known exactly, so nothing is guessed from the picture.
3. **Average** the samples that show the same surface. Neighbors that are hidden, bending, moving fast or a different color count for less or nothing.
4. **Denoise** once with Open Image Denoise, then run the scene's own compositor and color management.

Frames that move too fast to share get up to 2.5 times as many samples. framepool finds them before it starts.

## Results

Measured on a detailed Manhattan street at 1920 × 1080, from [Eagle NYC](https://github.com/nullrime/eagle-nyc).

| Render | Error | Flicker |
|---|---:|---:|
| Up to 96 samples, plain Cycles | 10.3 | 4.9 |
| **32 samples, framepool** | 10.6 | 2.2 |
| **16 samples, framepool** | 12.7 | 2.8 |
| **10 samples, framepool** | 14.4 | 3.1 |
| 16 samples, plain Cycles | 17.7 | 7.1 |

Lower is better. Error is the RMS difference from a 640-sample reference. Flicker is the median change between frames after following the motion, measured with three shared frames on each side. Both are in thousandths of the display range. All rows are denoised. They come from one 480 × 270 crop of one shot.

**This is not lossless.** At 32 samples the frame nearly matches 96. At 10 it is steadier in motion, but thin edges are softer when paused. In a fast close-up, 48 samples with sharing scored 9.3 against 7.6 for the 96-sample render.

Expect the most from detailed scenes with a moving camera. Simple scenes gain little, because the denoiser already cleans them up. In the small checkerboard scene in `tests`, the error only fell from 4.6 to 4.5.

## Use it

You need Blender 4.2 or newer. The first run downloads OpenCV into `.deps` next to the script. Your `.blend` file is never changed.

```bash
# Fit the whole animation into an hour
blender -b scene.blend --python framepool.py -- --minutes 60

# Set the samples yourself
blender -b scene.blend --python framepool.py -- --samples 32

# Try a few frames first
blender -b scene.blend --python framepool.py -- --samples 16 --start 100 --end 110 --out test
```

On a Mac, Blender is at `/Applications/Blender.app/Contents/MacOS/Blender`.

Frames are saved as 16-bit PNGs in a `framepool` folder next to your scene. Run the same command again to resume. Turn them into a video with Blender or FFmpeg.

| Option | Meaning |
|---|---|
| `--minutes N` | Time this machine, then choose the samples that fit |
| `--samples N` | Samples per frame, before the extra for fast frames |
| `--start`, `--end` | Frame range. Default: the scene's |
| `--out` | Output folder |
| `--device` | `auto`, `scene`, `cpu`, `metal`, `optix`, `cuda`, `hip` or `oneapi` |
| `--workers N` | Processes that merge frames. Default: 3 |

`--minutes` is an estimate, not a hard stop.

## Limits

- Cycles only, with one perspective camera view, one view layer and a solid background.
- The compositor can use the Image, Alpha and Mist passes. framepool stops with a message if it finds something it cannot handle.
- Skies, bending meshes and moving instances keep only their own samples.
- Reflections of moving objects can blur slightly.
- It replaces object pass indices while rendering. Materials that read them will change.
- Tested on Linux CPUs with Blender 4.3 and 5.3. GPU rendering, including Metal, has not been tested yet.

## Test

```bash
blender -b --python tests/make_scene.py -- test.blend
blender -b test.blend --python framepool.py -- --samples 8
```

## Credits

The comparison image contains map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) and NYC Open Data, and a character adapted from [Sig Piccolo Low Def](https://sketchfab.com/3d-models/sig-piccolo-low-def-0e27fc9592af46f6b82d2ce7255ef1d8) by De Artis Digitale under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
