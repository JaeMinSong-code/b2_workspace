"""Touchdown on a new tread. Distances are measured on the generated mesh in world XY."""

import numpy as np
import torch
import warp as wp

from isaaclab.utils.warp import raycast_mesh


def _box_segments(triangles):
    # Axis-aligned rectangle sides only. Split where the central platform overlaps a box
    # so that a visibility test can discard the hidden portion of its side.
    xy = triangles[:, :, :2]
    sides = []
    for axis in (0, 1):
        cuts = np.unique(xy[:, :, axis])
        for a, b in ((0, 1), (1, 2), (2, 0)):
            mask = xy[:, a, 1 - axis] == xy[:, b, 1 - axis]
            for start, end in xy[mask][:, [a, b]]:
                lo, hi = sorted((start[axis], end[axis]))
                ticks = cuts[(cuts >= lo) & (cuts <= hi)]
                pts = np.repeat(start[None, :], len(ticks), axis=0)
                pts[:, axis] = ticks
                sides.extend(zip(pts[:-1], pts[1:]))
    return np.asarray(sides, dtype=np.float32).reshape(-1, 2, 2)


def _treads(mesh, cfg, column_names, min_height):
    vertices = mesh.points.numpy()
    faces = mesh.indices.numpy().reshape(-1, 3)
    # Group triangles by their physical tile, including feet that walk out of their spawn tile.
    centre = (vertices[faces[:, 0], :2] + vertices[faces[:, 1], :2] + vertices[faces[:, 2], :2]) / 3
    ij = np.floor(centre / cfg.size + np.array([cfg.num_rows, cfg.num_cols]) / 2).astype(int)
    valid = ((ij >= 0) & (ij < [cfg.num_rows, cfg.num_cols])).all(axis=1)
    tile = np.where(valid, ij[:, 0] * cfg.num_cols + ij[:, 1], -1)
    order = np.argsort(tile)
    # 0 = neutral ground, -1 = riser, positive = unique supporting tread.
    labels = np.zeros(len(faces), dtype=np.int32)
    heights = [0.0]
    sides = []
    for ids in np.split(order, np.flatnonzero(np.diff(tile[order])) + 1):
        key = tile[ids[0]]
        if key < 0:
            continue
        name = column_names[key % cfg.num_cols]
        if name not in ("pyramid_stairs", "pyramid_stairs_inv", "boxes"):
            continue
        tri = vertices[faces[ids]]
        z = tri[:, :, 2]
        next_id = len(heights)
        if name == "boxes":
            up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] > 0
            levels, inverse = np.unique(z[up, 0], return_inverse=True)
            labels[ids] = -1
            labels[ids[up]] = np.where(levels[inverse] == 0, 0, next_id + inverse)
            heights.extend(levels)
            sides.append(_box_segments(tri[up]))
        else:
            # Roughness is quantized at 5 mm; successive stair levels have disjoint height bands.
            # Keep rough triangles of one tread together, including their internal diagonals.
            values = np.unique(z)
            levels = values[np.r_[True, np.diff(values) > cfg.vertical_scale * 1.5]]
            band = np.searchsorted(levels, z, side="right") - 1
            top = (band == band[:, :1]).all(axis=1)
            neutral = np.searchsorted(levels, 0.0, side="right") - 1
            # The generator adds symmetric quantized roughness to equally spaced treads.
            # Fit their common spacing in integer height-field units across the whole tile.
            if len(levels) < 2:
                continue
            ends = values[np.r_[np.diff(values) > cfg.vertical_scale * 1.5, True]]
            centres = (levels + ends) * 0.5
            step_units = round(np.median(np.diff(centres)) / cfg.vertical_scale)
            step_height = step_units * cfg.vertical_scale
            if step_height + 1e-6 < min_height:
                continue
            heights.extend((np.arange(len(levels)) - neutral) * step_height)
            labels[ids] = -1
            labels[ids[top]] = np.where(band[top, 0] == neutral, 0, next_id + band[top, 0])
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                rim = (band[:, a] == band[:, b]) & (band[:, a] != band[:, c])
                sides.append(tri[rim][:, [a, b], :2])
    heights = np.asarray(heights, dtype=np.float32)
    if not sides:
        return labels, heights, np.empty((0, 2, 2), np.float32)
    edges = np.concatenate(sides)
    reverse = ((edges[:, 0, 0] > edges[:, 1, 0]) |
               ((edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] > edges[:, 1, 1])))
    edges[reverse] = edges[reverse, ::-1]
    return labels, heights, np.unique(edges, axis=0)


def _visible_rims(mesh, labels, heights, edges, min_height):
    # Probe the two sides of each segment on the original top surface. Interior box sides
    # under the spawn platform and coplanar seams have the same exposed tread on both sides.
    delta = edges[:, 1] - edges[:, 0]
    length = delta.norm(dim=1)
    edges, delta, length = edges[length > 1e-5], delta[length > 1e-5], length[length > 1e-5]
    if not len(edges):
        return None
    normal = torch.stack((-delta[:, 1], delta[:, 0]), dim=1) / length[:, None]
    mid = edges.mean(dim=1)
    starts = edges.new_full((len(edges), 2, 3), 100.0)
    starts[:, 0, :2] = mid + 0.0001 * normal
    starts[:, 1, :2] = mid - 0.0001 * normal
    down = torch.zeros_like(starts)
    down[..., 2] = -1
    face = raycast_mesh(starts, down, mesh, return_face_id=True)[3].long()
    sides = torch.where(face >= 0, labels[face.clamp_min(0)], -1)
    z = heights[sides.clamp_min(0).long()]
    # A stair segment bordering a sloped riser was already checked against the nominal rise.
    riser = (sides < 0).any(dim=1)
    step = (z[:, 0] - z[:, 1]).abs() + 1e-6 >= min_height
    edges = edges[(sides[:, 0] != sides[:, 1]) & (sides.amax(dim=1) > 0) & (riser | step)]
    if not len(edges):
        return None
    # Extruding each XY segment across z=0 makes a Warp closest-point query at z=0
    # exactly a horizontal point-to-segment distance, including at corners.
    xyz = edges.new_empty((len(edges), 4, 3))
    xyz[:, :, :2] = edges[:, [0, 1, 1, 0]]
    xyz[:, :, 2] = edges.new_tensor([-1, -1, 1, 1])
    ids = torch.arange(len(edges), device=edges.device, dtype=torch.int32)[:, None] * 4
    indices = ids + ids.new_tensor([0, 1, 2, 0, 2, 3])
    return wp.Mesh(wp.from_torch(xyz.reshape(-1, 3), dtype=wp.vec3), wp.from_torch(indices.flatten()))


@wp.kernel(enable_backward=False)
def _touchdown(mesh: wp.uint64, rims: wp.uint64, labels: wp.array(dtype=wp.int32),
               heights: wp.array(dtype=wp.float32), min_height: float,
               feet: wp.array(dtype=wp.vec3), forces: wp.array(dtype=wp.vec3),
               moving: wp.array(dtype=wp.bool), radius: float, near: float, full: float,
               supported: wp.array(dtype=wp.bool), previous: wp.array(dtype=wp.int32),
               bonus: wp.array(dtype=float)):
    i = wp.tid()
    if forces[i][2] <= 1.0:
        supported[i] = False
        return
    if supported[i]:
        return
    p = feet[i]
    hit = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], 100.0), wp.vec3(0.0, 0.0, -1.0), 200.0)
    if not hit.result:
        return
    surface = labels[hit.face]
    # A side impact may generate upward friction before the sole reaches the upper tread.
    ground = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    if surface < 0 or wp.abs(p[2] - radius - ground[2]) > 0.015:
        return
    supported[i] = True
    old = previous[i]
    previous[i] = surface
    if old < 0 or old == surface or surface == 0 or not moving[i // 4]:
        return
    if wp.abs(heights[surface] - heights[old]) + 1.0e-6 < min_height:
        return
    xy = wp.vec3(p[0], p[1], 0.0)
    nearest = wp.mesh_query_point_no_sign(rims, xy, full)
    score = float(1.0)
    if nearest.result:
        point = wp.mesh_eval_position(rims, nearest.face, nearest.u, nearest.v)
        score = wp.clamp((wp.length(xy - point) - near) / (full - near), 0.0, 1.0)
    bonus[i] += score


class LandingReward:
    def __init__(self, mesh, cfg, names, n, device, near, full, min_height):
        if not 0 <= near < full:
            raise ValueError("Landing distances must satisfy 0 <= near < full")
        self.near, self.full = near, full
        self.mesh = mesh
        self.min_height = min_height
        labels, heights, edges = _treads(mesh, cfg, names, min_height)
        self.heights = torch.as_tensor(heights, device=device)
        self.labels = torch.as_tensor(labels, device=device)
        self.rims = _visible_rims(mesh, self.labels, self.heights, torch.as_tensor(edges, device=device), min_height)
        self.previous = torch.full((n, 4), -1, dtype=torch.int32, device=device)
        self.supported = torch.zeros_like(self.previous, dtype=torch.bool)
        self.bonus = torch.zeros_like(self.previous, dtype=torch.float32)

    def reset(self, ids):
        self.previous[ids] = -1
        self.supported[ids] = False
        self.bonus[ids] = 0

    def update(self, feet, forces, moving, radius):
        if self.rims is None:
            return
        wp.launch(_touchdown, dim=self.previous.numel(), inputs=[
            self.mesh.id, self.rims.id, wp.from_torch(self.labels), wp.from_torch(self.heights), self.min_height,
            wp.from_torch(feet.reshape(-1, 3).contiguous(), dtype=wp.vec3),
            wp.from_torch(forces.reshape(-1, 3).contiguous(), dtype=wp.vec3), wp.from_torch(moving),
            radius, self.near, self.full, wp.from_torch(self.supported.flatten()),
            wp.from_torch(self.previous.flatten()), wp.from_torch(self.bonus.flatten())],
            device=self.mesh.device, stream=wp.stream_from_torch(torch.cuda.current_stream(feet.device))
            if feet.is_cuda else None)
