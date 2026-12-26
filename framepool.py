"""framepool: render Blender animations with fewer samples by sharing them between frames.

    blender -b scene.blend --python framepool.py -- --minutes 60

Cycles throws its light samples away after every frame. The camera and object transforms are
known, so a pixel can be followed exactly into the frames before and after it. framepool
renders each frame with few samples, averages the ones that show the same surface, then
denoises. The .blend file is never changed.

The main process renders the passes. Separate Blender processes merge, denoise and composite.
"""

import argparse, json, os, subprocess, sys, time, warnings
from functools import cached_property
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEPS = ROOT / ".deps"
CV = "opencv-python-headless==4.10.0.84"
RADIUS = 4  # Frames shared on each side.
SIGMA = 0.2  # Tolerated change in log color before a neighbor is rejected.
REACH = 1 / 64  # Motion, in image widths, that cuts a neighbor's weight to a third.
BOOST = 2.5  # Most extra samples a frame can get when it has little to share.


# Blender 5 says this property goes away in 6. It is the only way to reach the tree until then.
warnings.filterwarnings("ignore", message=".*compositing_node_group.*")


def log(*a):
    print("framepool |", *a, flush=True)


def need_cv2(install=False):
    sys.path.append(str(DEPS))
    try:
        import cv2
    except ImportError:
        if not install:
            raise
        print(f"framepool | First run: installing {CV} into {DEPS}", flush=True)
        name = f"python{sys.version_info.major}.{sys.version_info.minor}"
        near = [Path(sys.prefix) / "bin" / name, Path(sys.executable)]
        python = next((p for p in near if p.is_file() and "python" in p.name), None)
        if python is None:
            raise RuntimeError(f"Blender's Python not found. Install {CV} into {DEPS}")
        subprocess.run([python, "-m", "ensurepip"], capture_output=True)
        subprocess.run(
            [python, "-m", "pip", "install", "--no-deps", "--target", DEPS, CV],
            check=True,
        )
        import importlib

        importlib.invalidate_caches()
        import cv2
    return cv2


# Passes on disk


def read_exr(path):
    """Memory-map an uncompressed scanline EXR. Returns {channel: H x W float array}."""
    raw = np.memmap(path, np.uint8, "r")
    head = raw[: 1 << 16].tobytes()
    if head[:4] != b"\x76\x2f\x31\x01":
        raise ValueError(f"Not an EXR: {path}")
    at, attrs = 8, {}
    while head[at] != 0:
        end = head.index(b"\0", at)
        name = head[at:end].decode()
        kind = head.index(b"\0", end + 1)
        size = int.from_bytes(head[kind + 1 : kind + 5], "little")
        attrs[name] = head[kind + 5 : kind + 5 + size]
        at = kind + 5 + size
    at += 1
    if attrs["compression"][0] != 0:
        raise ValueError("Expected an uncompressed EXR")
    x0, y0, x1, y1 = np.frombuffer(attrs["dataWindow"], "<i4")
    w, h = int(x1 - x0 + 1), int(y1 - y0 + 1)
    fields, c, p = [("y", "<i4"), ("size", "<i4")], attrs["channels"], 0
    while c[p] != 0:
        end = c.index(b"\0", p)
        fields.append(
            (c[p:end].decode(), {0: "<u4", 1: "<f2", 2: "<f4"}[c[end + 1]], (w,))
        )
        p = end + 17
    row = np.dtype(fields)
    first = int.from_bytes(raw[at : at + 8].tobytes(), "little")
    if len(raw) < first + h * row.itemsize:
        raise ValueError(f"Truncated EXR: {path}")
    rows = np.frombuffer(raw, row, h, first)
    return {name: rows[name] for name in row.names[2:]}


class Frame:
    """Decoded passes of one frame."""

    def __init__(self, work, i):
        self.ch = read_exr(work / f"pass_{i:04d}.exr")
        with np.load(work / f"pass_{i:04d}.npz") as f:
            self.vp, self.obj = f["vp"], f["obj"]
            self.soft, self.shape = f["soft"], f["shape"]
            self.samples, self.layer = int(f["samples"]), str(f["layer"])

    def one(self, *names):
        for name in names:
            if f"{self.layer}.{name}" in self.ch:
                return self.ch[f"{self.layer}.{name}"]
        raise KeyError(f"Pass {names[0]} is missing from the render")

    def get(self, name, order="RGB"):
        a = np.stack([self.one(f"{name}.{c}") for c in order], -1)
        return a.astype(np.float32)

    def forget(self):
        for name in ("color", "clean", "position", "ids", "mist"):
            self.__dict__.pop(name, None)

    color = cached_property(lambda s: s.get("Noisy Image"))
    clean = cached_property(lambda s: s.get("Combined"))
    albedo = cached_property(lambda s: s.get("Denoising Albedo"))
    normal = cached_property(lambda s: s.get("Denoising Normal", "XYZ"))
    position = cached_property(lambda s: s.get("Position", "XYZ"))
    ids = cached_property(
        lambda s: np.rint(s.one("IndexOB.X", "Object Index.X")).astype(np.int32)
    )
    mist = cached_property(lambda s: np.array(s.one("Mist.Z"), np.float32))


# Merge


def project(X, vp, w, h):
    q = X @ vp[:3, :3].T + vp[:3, 3]
    z = X @ vp[3, :3] + vp[3, 3]
    s = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return (q[..., 0] / s * 0.5 + 0.5) * w - 0.5, (0.5 - q[..., 1] / s * 0.5) * h - 0.5, z


def follow(f, o, rel, moved, X0, ids, fixed, normal, top):
    """Where a strip of frame f lands in frame o, and whether the same surface is there."""
    h, w = o.ids.shape
    n = len(ids)
    moving = moved[ids] & ~fixed
    X = X0
    if moving.any():
        X = X0.copy()
        R = rel[ids[moving]]
        X[moving] = np.einsum("nij,nj->ni", R[:, :3, :3], X0[moving]) + R[:, :3, 3]
    u0, v0, _ = project(X0, f.vp, w, h)
    u, v, z = project(X, o.vp, w, h)
    yy, xx = np.mgrid[top : top + n, :w]
    # The position pass is jittered inside the pixel. Its offset cancels here.
    mx = np.clip(xx + u - u0, -9, w + 9).astype(np.float32)
    my = np.clip(yy + v - v0, -9, h + 9).astype(np.float32)
    ok = (z > 0) & (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1) & ~fixed
    todo = np.flatnonzero(ok)
    cx, cy = np.rint(mx.ravel()[todo]).astype(int), np.rint(my.ravel()[todo]).astype(int)
    X, z, normal, ids = X.reshape(-1, 3), z.ravel(), normal.reshape(-1, 3), ids.ravel()
    seen = np.zeros(n * w, bool)
    # Almost every pixel passes on the first look. Only the misses try their neighbors.
    for dx, dy in [(0, 0)] + [
        (a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)
    ]:
        px, py = np.clip(cx + dx, 0, w - 1), np.clip(cy + dy, 0, h - 1)
        gap = o.position[py, px] - X[todo]
        hit = (o.ids[py, px] == ids[todo]) & (
            np.abs(np.einsum("ij,ij->i", gap, normal[todo])) < 0.02 * np.abs(z[todo])
        )
        seen[todo[hit]] = True
        todo, cx, cy = todo[~hit], cx[~hit], cy[~hit]
    pace = np.hypot(u - u0, v - v0) / f.width
    return mx, my, seen.reshape(n, w), pace


def tone(c, gain):
    return np.log1p(gain * np.maximum(c, 0))


def merge(frames, i, gain=8, strip=48):
    """Average the noisy color of frame i with every neighbor that sees the same surface."""
    import cv2

    f = frames[i]
    h, w = f.ids.shape
    f.width = w
    undo = np.linalg.inv(f.obj)
    own = tone(f.clean, gain)
    normal = cv2.blur(f.normal, (3, 3))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    sky = (f.ids == 0) & (np.abs(f.position).sum(-1) < 1e-6)
    C, mist, W = f.color.copy(), f.mist.copy(), np.ones((h, w), np.float32)
    mx, my = np.empty((2, h, w), np.float32)
    seen, change = np.empty((h, w), bool), np.empty((h, w), np.float32)
    pace = np.empty((h, w), np.float32)
    for k, o in frames.items():
        if k == i:
            continue
        rel = o.obj @ undo
        moved = np.abs(rel - np.eye(4)).max((1, 2)) > 1e-7
        # Bending meshes and the sky have no rigid motion to follow.
        bends = np.zeros(len(rel), bool)
        bends[f.soft] = np.abs(o.shape - f.shape).max((1, 2)) > 1e-4
        fixed = sky | bends[f.ids]
        for a in range(0, h, strip):
            s = slice(a, min(h, a + strip))
            mx[s], my[s], seen[s], pace[s] = follow(
                f, o, rel, moved, f.position[s], f.ids[s], fixed[s], normal[s], a
            )
            there = cv2.remap(
                o.clean, mx[s], my[s], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            change[s] = np.abs(tone(there, gain) - own[s]).mean(-1)
        soft = cv2.blur(change, (3, 3))
        for a in range(0, h, strip):
            s = slice(a, min(h, a + strip))
            # Fast motion brings a different blur and size, so it counts for less.
            wt = seen[s] * np.exp(-((soft[s] / SIGMA) ** 2) - (pace[s] / REACH) ** 2)
            wt *= o.samples / f.samples
            at = lambda im: cv2.remap(
                im, mx[s], my[s], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
            )
            W[s] += wt
            C[s] += wt[..., None] * at(o.color)
            mist[s] += wt * at(o.mist)
        o.forget()
    return np.maximum(C / W[..., None], 0), np.clip(mist / W, 0, 1), W


# Scene


def size(r):
    k = r.resolution_percentage
    return r.resolution_x * k // 100, r.resolution_y * k // 100


def compositor(sc):
    """The active compositor tree, or None. Blender 5 moved it."""
    if hasattr(sc, "compositing_node_group"):
        return sc.compositing_node_group
    return sc.node_tree if sc.use_nodes else None


def problems(sc):
    """Reasons this scene cannot be shared correctly."""
    r, out = sc.render, []
    if r.engine != "CYCLES":
        out.append("The render engine must be Cycles.")
    if sc.camera is None or sc.camera.data.type != "PERSP":
        out.append("The scene needs a perspective camera.")
    if len([v for v in sc.view_layers if v.use]) != 1:
        out.append("Only one view layer can be enabled.")
    if r.film_transparent:
        out.append("Transparent film is not supported.")
    if r.use_border or r.use_multiview:
        out.append("Render regions and stereo are not supported.")
    tree = compositor(sc) if r.use_compositing else None
    for node in tree.nodes if tree else ():
        if node.type == "GROUP" and node.node_tree:
            if any(n.type == "R_LAYERS" for n in node.node_tree.nodes):
                out.append("Move Render Layers nodes out of compositor groups.")
        if node.type == "R_LAYERS":
            for s in node.outputs:
                if s.is_linked and s.name not in ("Image", "Alpha", "Mist"):
                    out.append(
                        f"The compositor uses the {s.name} pass. "
                        "Only Image, Alpha and Mist work."
                    )
    return out


def use_device(sc, choice):
    import bpy

    if choice == "scene":
        return
    sc.cycles.device = "CPU"
    if choice == "cpu":
        return log("CPU")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    kinds = ["METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"]
    for kind in kinds if choice == "auto" else [choice.upper()]:
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except (TypeError, RuntimeError, ValueError):
            continue
        names = [d.name for d in prefs.devices if d.type == kind]
        if names:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            return log(kind, names)
    if choice != "auto":
        raise SystemExit(f"No {choice} device found.")
    log("CPU")


def passes(sc):
    """Set up the low-sample pass render. Returns the objects that can be tracked."""
    r, c = sc.render, sc.cycles
    vl = next(v for v in sc.view_layers if v.use)
    c.use_adaptive_sampling = False
    try:
        c.sampling_pattern = "BLUE_NOISE"
        c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    except TypeError:
        raise SystemExit("framepool needs Blender 4.2 or newer with Open Image Denoise.")
    vl.cycles.use_denoising = True
    vl.cycles.denoising_store_passes = True
    vl.use_pass_position = vl.use_pass_object_index = vl.use_pass_mist = True
    r.use_compositing = r.use_sequencer = False
    r.use_persistent_data = True
    s = r.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "MULTI_LAYER_IMAGE"
    s.file_format = "OPEN_EXR_MULTILAYER"
    s.color_depth, s.exr_codec = "32", "NONE"
    if hasattr(s, "use_exr_interleave"):
        s.use_exr_interleave = True
    objects = []
    for o in sc.objects:
        if o.type in ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES"):
            try:
                o.pass_index = len(objects) + 1
            except (AttributeError, RuntimeError):
                continue  # Linked data. It is shared only while it stands still.
            objects.append(o)
    return objects


def shapes(objects, dg):
    """Sampled points of everything that can bend, to tell when it really does."""
    soft, shape = [], []
    for i, o in enumerate(objects, 1):
        if o.type == "MESH":
            if not (o.data.shape_keys or o.modifiers or o.data.animation_data):
                continue
            verts = o.evaluated_get(dg).data.vertices
            co = np.zeros(3 * max(1, len(verts)), np.float32)
            if len(verts):
                verts.foreach_get("co", co)
            co = co.reshape(-1, 3)
        else:
            co = np.array(o.evaluated_get(dg).bound_box, np.float32)
        soft.append(i)
        shape.append(co[np.linspace(0, len(co) - 1, 256).astype(int)])
    return np.array(soft, int), np.array(shape, np.float32).reshape(-1, 256, 3)


def state(sc, objects):
    """Camera matrix, object matrices and shapes at the current frame."""
    import bpy

    r, cam = sc.render, sc.camera
    dg = bpy.context.evaluated_depsgraph_get()
    w, h = size(r)
    P = cam.calc_matrix_camera(
        dg, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y
    )
    vp = np.array(P) @ np.array(cam.matrix_world.inverted())
    obj = np.array([np.eye(4)] + [np.array(o.matrix_world) for o in objects])
    return vp, obj, *shapes(objects, dg)


def save_pass(sc, objects, work, i, samples):
    import bpy

    sc.frame_set(i)
    sc.cycles.samples = samples
    sc.cycles.use_animated_seed = False
    sc.cycles.seed = i * 7919 % 2**31  # Neighbors must not repeat the same noise.
    tmp = work / f"pass_{i:04d}.partial.exr"
    sc.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    vp, obj, soft, shape = state(sc, objects)
    np.savez(
        work / f"pass_{i:04d}.npz",
        vp=vp,
        obj=obj,
        soft=soft,
        shape=shape,
        samples=samples,
        layer=next(v.name for v in sc.view_layers if v.use),
    )
    os.replace(tmp, work / f"pass_{i:04d}.exr")


# Planning


def clear(work):
    for p in work.glob("pass_*.*"):
        p.unlink()


def weigh(sc, objects, work, first, last):
    """Find frames that move too fast to share. They need more samples of their own."""
    r = sc.render
    keep = r.resolution_percentage
    r.resolution_percentage = max(1, min(keep, 32000 // r.resolution_x))
    spots = np.unique(np.linspace(first, last, min(24, last - first + 1)).astype(int))
    need = []
    for i in map(int, spots):
        save_pass(sc, objects, work, i, 1)
        f = Frame(work, i)
        X, ids = f.position, f.ids
        h, w = ids.shape
        sky = (ids == 0) & (np.abs(X).sum(-1) < 1e-6)
        undo = np.linalg.inv(f.obj)
        u0, v0, _ = project(X, f.vp, w, h)
        have, asked = np.ones((h, w)), 0
        for step in (-4, -2, -1, 1, 2, 4):
            if not first <= i + step <= last:
                continue
            asked += 1
            sc.frame_set(i + step)
            vp, obj, _, shape = state(sc, objects)
            R = (obj @ undo)[ids]
            Y = np.einsum("...ij,...j->...i", R[..., :3, :3], X) + R[..., :3, 3]
            u, v, z = project(Y, vp, w, h)
            bends = np.zeros(len(obj), bool)
            if len(f.soft):
                bends[f.soft] = np.abs(shape - f.shape).max((1, 2)) > 1e-4
            see = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h) & ~bends[ids]
            have += see * np.exp(-((np.hypot(u - u0, v - v0) / w / REACH) ** 2))
        # Scale the tested neighbors up to all of them.
        n = 1 + (have[~sky].mean() - 1) * 2 * RADIUS / max(asked, 1) if (~sky).any() else 9
        need.append(float(np.clip(5.5 / n, 1, BOOST)))
    r.resolution_percentage = keep
    clear(work)
    return {i: float(np.interp(i, spots, need)) for i in range(first, last + 1)}


def choose(sc, objects, work, todo, weight, minutes):
    """Time this machine, then return the most samples that fit the budget."""
    hard = max(todo, key=weight.get)
    spots = sorted({todo[len(todo) // 4], todo[3 * len(todo) // 4], hard})
    fixed, each = [], []
    for spot in spots:
        save_pass(sc, objects, work, spot, 1)  # Load the scene before timing.
        took = []
        for n in (4, 16):
            start = time.monotonic()
            save_pass(sc, objects, work, spot, n)
            took.append(time.monotonic() - start)
        each.append(max((took[1] - took[0]) / 12, 1e-4))
        fixed.append(max(took[0] - 4 * each[-1], 0))
        log(f"Frame {spot}: {fixed[-1]:.2f}s fixed + {each[-1]:.3f}s per sample")
    clear(work)
    # Leave a tenth for heat and slower frames.
    spare = minutes * 60 * 0.9 - np.interp(todo, spots, fixed).sum()
    rate = (np.interp(todo, spots, each) * [weight[k] for k in todo]).sum()
    fit = int(spare / rate)
    log(f"{minutes:.1f} minutes allow {fit} samples per frame")
    if fit < 12:
        log("Below 12 samples, expect softer detail. Allow more minutes if you can.")
    return min(256, max(4, fit))


# Worker: merge, denoise and composite


def grade(sc):
    """Feed merged images to the scene's own compositor in place of its Render Layers."""
    import bpy

    r = sc.render
    images = {}
    for name in ("color", "albedo", "normal", "mist"):
        im = bpy.data.images.new(name, *size(r), alpha=False, float_buffer=True)
        im.colorspace_settings.name = "Non-Color"
        images[name] = im
    tree = compositor(sc) if r.use_compositing else None
    plain = tree is None
    if plain and hasattr(r, "compositor_device"):
        r.compositor_device = "CPU"  # Do not require a display the scene never needed.
    if plain and hasattr(sc, "compositing_node_group"):
        tree = bpy.data.node_groups.new("framepool", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        sc.compositing_node_group = tree
    elif plain:
        sc.use_nodes = True
        tree = sc.node_tree
        tree.nodes.clear()
    new, link = tree.nodes.new, tree.links.new
    source = {}
    for name, im in images.items():
        node = new("CompositorNodeImage")
        node.image = im
        source[name] = node.outputs["Image"]
    dn = new("CompositorNodeDenoise")
    if hasattr(dn, "use_hdr"):
        dn.use_hdr, dn.prefilter = True, "ACCURATE"
    else:
        dn.inputs["HDR"].default_value = True
        dn.inputs["Prefilter"].default_value = "Accurate"
    link(source["color"], dn.inputs["Image"])
    link(source["albedo"], dn.inputs["Albedo"])
    link(source["normal"], dn.inputs["Normal"])
    picture = dn.outputs["Image"]
    if plain:
        grouped = hasattr(sc, "compositing_node_group")
        end = new("NodeGroupOutput" if grouped else "CompositorNodeComposite")
        link(picture, end.inputs["Image"])
    for node in [n for n in tree.nodes if n.type in ("R_LAYERS", "OUTPUT_FILE")]:
        for s in node.outputs if node.type == "R_LAYERS" else ():
            for wire in list(s.links):
                target = wire.to_socket
                if s.name == "Alpha":
                    tree.links.remove(wire)
                    if hasattr(target, "default_value"):
                        target.default_value = 1
                else:
                    link(source["mist"] if s.name == "Mist" else picture, target)
        tree.nodes.remove(node)
    r.use_compositing, r.use_sequencer = True, False
    s = r.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "IMAGE"
    s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "16"
    # The geometry has already been rendered.
    heavy = ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "VOLUME", "POINTCLOUD")
    bpy.data.batch_remove([o for o in bpy.data.objects if o.type in heavy])
    bpy.data.batch_remove([m for m in bpy.data.meshes if m.users == 0])
    return images


def worker(sc, out, index, count):
    import bpy

    need_cv2()
    import cv2

    work = out / "passes"
    spec = json.loads((work / "spec.json").read_text())
    cv2.setNumThreads(max(1, (os.cpu_count() or 4) // (count + 1)))
    images = grade(sc)
    w, h = size(sc.render)
    gain = 8 * 2**sc.view_settings.exposure
    parent = os.getppid()
    for i in spec["frames"][index::count]:
        near = range(max(spec["first"], i - RADIUS), min(spec["last"], i + RADIUS) + 1)
        while not all((work / f"pass_{k:04d}.exr").exists() for k in near):
            if os.getppid() != parent:
                return  # The renderer stopped.
            time.sleep(0.2)
        start = time.monotonic()
        frames = {k: Frame(work, k) for k in near}
        color, mist, W = merge(frames, i, gain)
        data = dict(color=color, albedo=frames[i].albedo, normal=frames[i].normal)
        data["mist"] = np.repeat(mist[..., None], 3, -1)
        for name, a in data.items():
            rgba = np.ones((h, w, 4), np.float32)
            rgba[..., :3] = a[::-1]
            images[name].pixels.foreach_set(rgba.ravel())
            images[name].update()
        sc.frame_set(i)
        tmp = out / f"{i:04d}.partial.png"
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        os.replace(tmp, out / f"{i:04d}.png")
        log(
            f"{i} merged {time.monotonic() - start:.2f}s, "
            f"{W.mean() * frames[i].samples:.0f} samples per pixel after sharing"
        )


# Renderer


def spawn(scene, out, count):
    import bpy

    exe = bpy.app.binary_path
    if exe:
        head = [exe, "-b", str(scene), "--python-exit-code", "1", "--python", __file__]
        head.append("--")
    else:
        head = [sys.executable, __file__, "--", "--scene", str(scene)]
    return [
        subprocess.Popen(
            [*head, "--out", str(out), "--worker", str(n), str(count)],
            stdin=subprocess.DEVNULL,
        )
        for n in range(count)
    ]


def render(sc, scene, out, args):
    need_cv2(install=True)
    work = out / "passes"
    work.mkdir(parents=True, exist_ok=True)
    clear(work)
    done = lambda i: (out / f"{i:04d}.png").exists()
    first, last = args.start or sc.frame_start, args.end or sc.frame_end
    ids = [i for i in range(first, last + 1) if not done(i)]
    info = scene.stat()
    plan = dict(scene=[scene.name, info.st_size, info.st_mtime], first=first, last=last)
    saved = out / "plan.json"
    old = json.loads(saved.read_text()) if saved.exists() else None
    if old and {k: old[k] for k in plan} != plan:
        raise SystemExit(f"{out} holds a different render. Choose another --out.")
    if not ids:
        return log("Every frame is finished.")
    window = lambda i: range(max(first, i - RADIUS), min(last, i + RADIUS) + 1)
    todo = sorted({k for i in ids for k in window(i)})
    objects = passes(sc)
    began = time.monotonic()
    if old:  # A resumed render keeps its sample counts so the shot stays consistent.
        plan = old
    else:
        weight = weigh(sc, objects, work, first, last)
        if args.minutes:
            left = max(args.minutes - (time.monotonic() - began) / 60, 0)
            base = choose(sc, objects, work, todo, weight, left)
        else:
            base = args.samples
        plan["samples"] = {k: max(1, round(base * v)) for k, v in weight.items()}
        saved.write_text(json.dumps(plan))
    samples = {int(k): v for k, v in plan["samples"].items()}
    log(
        f"{len(ids)} frames left, "
        f"{min(samples.values())}-{max(samples.values())} samples each"
    )
    (work / "spec.json").write_text(json.dumps(dict(frames=ids, first=first, last=last)))
    team = spawn(scene, out, min(args.workers, len(ids)))
    began = time.monotonic()

    def check():
        if any(p.poll() not in (None, 0) for p in team):
            raise SystemExit("A merge worker failed. See the message above.")

    def tidy():
        """Drop passes that no unfinished frame needs."""
        left = {k for i in ids if not done(i) for k in window(i)}
        for p in work.glob("pass_*.*"):
            if "partial" not in p.name and int(p.name[5:].split(".")[0]) not in left:
                p.unlink(missing_ok=True)
        return left

    try:
        for n, k in enumerate(todo, 1):
            while True:
                check()
                left = tidy()
                stored = len(list(work.glob("pass_*.exr")))
                if stored < 2 * RADIUS + 1 + 4 * len(team):
                    break
                time.sleep(0.2)
            if k not in left:
                continue
            start = time.monotonic()
            save_pass(sc, objects, work, k, samples[k])
            load = lambda ks: sum(samples[j] for j in ks)
            wait = (time.monotonic() - began) * load(todo[n:]) / load(todo[:n])
            log(
                f"{k}/{last} rendered {time.monotonic() - start:.2f}s, "
                f"about {wait / 60:.0f} min left"
            )
        while any(p.poll() is None for p in team):
            check()
            time.sleep(0.2)
        check()
    finally:
        for p in team:
            if p.poll() is None:
                p.terminate()
    tidy()
    log(f"Finished in {(time.monotonic() - began) / 60:.1f} min. Frames are in {out}")


def main():
    import bpy

    p = argparse.ArgumentParser(prog="framepool.py", description=__doc__.split("\n")[0])
    p.add_argument("--minutes", type=float, help="Choose samples to fit this time")
    p.add_argument("--samples", type=int, help="Or set the samples per frame")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--out", type=Path, help="Default: framepool/ next to the .blend")
    p.add_argument("--workers", type=int, default=3, help="Merge processes")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "scene", "cpu", "metal", "optix", "cuda", "hip", "oneapi"],
    )
    p.add_argument("--scene", type=Path, help="Only for Blender as a Python module")
    p.add_argument("--worker", type=int, nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.scene:
        bpy.ops.wm.open_mainfile(filepath=str(args.scene.resolve()))
    if not bpy.data.filepath:
        p.error("Open a saved .blend: blender -b scene.blend --python framepool.py -- ...")
    sc, scene = bpy.context.scene, Path(bpy.data.filepath)
    out = (args.out or scene.parent / "framepool").resolve()
    if args.worker:
        return worker(sc, out, *args.worker)
    if (args.minutes is None) == (args.samples is None):
        p.error("Choose --minutes or --samples")
    if min(args.workers, args.minutes or args.samples or 0) <= 0:
        p.error("--minutes, --samples and --workers must be positive")
    if (args.start or sc.frame_start) > (args.end or sc.frame_end):
        p.error("The frame range is empty")
    wrong = problems(sc)
    if wrong:
        raise SystemExit("framepool cannot render this scene:\n- " + "\n- ".join(wrong))
    use_device(sc, args.device)
    render(sc, scene, out, args)


if __name__ == "__main__":
    main()
