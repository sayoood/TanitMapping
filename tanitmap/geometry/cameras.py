"""Camera models. Every camera is reduced to a projection function pi: R^3 (camera frame) -> pixels plus a valid
mask, and its inverse (pixel -> unit ray).  The network never sees camera identity; geometry only enters
through these functions, which is what makes the model rig-agnostic.

Camera frame: OpenCV convention, +x right, +y down, +z forward (optical axis).
Pixel convention: (u, v) with pixel centres at integer coordinates, origin at the top-left pixel centre.

Models
  FTheta  : r = fw(theta) polynomial (PhysicalAI-AV / NVIDIA DriveWorks f-theta), theta = angle to axis
  Pinhole : r = f * tan(theta)  (with fx, fy)
  Equidistant (a special FTheta with fw = [0, f])
All models are batched torch modules over cameras: parameters are tensors with a leading camera dim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

POLY_DEG = 5  # fw/bw coefficients 0..4 (degree 4) padded to 6 (degree 5)


@dataclass
class CameraBatch:
    """A set of N cameras (any mix of models) in one rig.

    kind      : (N,) int  0 = f-theta, 1 = pinhole
    size      : (N, 2) float  (width, height) in pixels
    principal : (N, 2) float  (cx, cy)
    fw        : (N, 6) float  f-theta forward poly theta->r  (pinhole: fw[1] = fx, fw[2] = fy aspect)
    bw        : (N, 6) float  f-theta backward poly r->theta (unused for pinhole)
    max_theta : (N,) float  valid half-FOV (radians) measured from the optical axis
    T_rig_cam : (N, 4, 4) float  camera-to-rig transform
    """

    kind: torch.Tensor
    size: torch.Tensor
    principal: torch.Tensor
    fw: torch.Tensor
    bw: torch.Tensor
    max_theta: torch.Tensor
    T_rig_cam: torch.Tensor
    names: list = field(default_factory=list)

    # ------------------------------------------------------------------ basic ops
    @property
    def n(self) -> int:
        return int(self.kind.shape[0])

    def to(self, device=None, dtype=None) -> "CameraBatch":
        def cv(t):
            if t.dtype in (torch.int64, torch.int32):
                return t.to(device)
            return t.to(device=device, dtype=dtype or t.dtype)

        return CameraBatch(*(cv(getattr(self, k)) for k in
                             ("kind", "size", "principal", "fw", "bw", "max_theta", "T_rig_cam")), names=list(self.names))

    def index(self, idx) -> "CameraBatch":
        idx = torch.as_tensor(idx, dtype=torch.long)
        return CameraBatch(self.kind[idx], self.size[idx], self.principal[idx], self.fw[idx], self.bw[idx],
                           self.max_theta[idx], self.T_rig_cam[idx], names=[self.names[i] for i in idx.tolist()]
                           if self.names else [])

    @staticmethod
    def cat(cams: list["CameraBatch"]) -> "CameraBatch":
        return CameraBatch(*(torch.cat([getattr(c, k) for c in cams]) for k in
                             ("kind", "size", "principal", "fw", "bw", "max_theta", "T_rig_cam")),
                           names=sum([c.names for c in cams], []))

    def scaled(self, s: float | torch.Tensor) -> "CameraBatch":
        """Camera after resizing the image by factor s (pixel-centre convention u' = (u + .5) s - .5)."""
        s = torch.as_tensor(s, dtype=self.size.dtype, device=self.size.device)
        s = s.expand(self.n) if s.ndim == 0 else s
        fw_ft = self.fw * s[:, None]
        fw_ph = self.fw.clone()
        fw_ph[:, 1] = fw_ph[:, 1] * s           # pinhole: fx scales, fw[2] is the fy/fx aspect (unchanged)
        fw = torch.where((self.kind == 0)[:, None], fw_ft, fw_ph)
        bw = self.bw.clone()
        # theta = sum b_k r^k ; with r = r'/s -> coefficients b_k / s^k
        k = torch.arange(bw.shape[1], device=bw.device, dtype=bw.dtype)
        bw = bw / s[:, None] ** k[None]
        return CameraBatch(self.kind, self.size * s[:, None], (self.principal + 0.5) * s[:, None] - 0.5, fw, bw,
                           self.max_theta, self.T_rig_cam, names=list(self.names))

    def cropped(self, x0: torch.Tensor | float, y0: torch.Tensor | float, w: float, h: float) -> "CameraBatch":
        x0 = torch.as_tensor(x0, dtype=self.size.dtype, device=self.size.device).expand(self.n)
        y0 = torch.as_tensor(y0, dtype=self.size.dtype, device=self.size.device).expand(self.n)
        size = torch.stack([torch.full_like(x0, w), torch.full_like(y0, h)], -1)
        pp = self.principal - torch.stack([x0, y0], -1)
        return CameraBatch(self.kind, size, pp, self.fw, self.bw, self.max_theta, self.T_rig_cam, names=list(self.names))

    def with_extrinsics(self, T_rig_cam: torch.Tensor) -> "CameraBatch":
        return CameraBatch(self.kind, self.size, self.principal, self.fw, self.bw, self.max_theta, T_rig_cam,
                           names=list(self.names))

    # ------------------------------------------------------------------ projection
    def project_cam(self, p: torch.Tensor):
        """p: (N, ..., 3) points in each camera frame -> (uv (N,...,2), valid (N,...), theta (N,...)).

        valid = in front of the camera's valid cone and inside the image.
        """
        x, y, z = p.unbind(-1)
        rho = torch.sqrt(x * x + y * y).clamp_min(1e-9)
        theta = torch.atan2(rho, z)
        shp = [self.n] + [1] * (p.ndim - 2)
        kind = self.kind.view(shp)
        fw = self.fw.view(self.n, *([1] * (p.ndim - 2)), -1)
        # f-theta radius
        r_ft = torch.zeros_like(theta)
        tp = torch.ones_like(theta)
        for k in range(fw.shape[-1]):
            r_ft = r_ft + fw[..., k] * tp
            tp = tp * theta
        # pinhole radius direction handled per axis
        zc = z.clamp_min(1e-6)
        fx = fw[..., 1]
        fy = fw[..., 1] * torch.where(fw[..., 2] > 0, fw[..., 2], torch.ones_like(fw[..., 2]))
        pp = self.principal.view(self.n, *([1] * (p.ndim - 2)), 2)
        u_ft = pp[..., 0] + r_ft * x / rho
        v_ft = pp[..., 1] + r_ft * y / rho
        u_ph = pp[..., 0] + fx * x / zc
        v_ph = pp[..., 1] + fy * y / zc
        is_ft = kind == 0
        u = torch.where(is_ft, u_ft, u_ph)
        v = torch.where(is_ft, v_ft, v_ph)
        size = self.size.view(self.n, *([1] * (p.ndim - 2)), 2)
        maxt = self.max_theta.view(shp)
        in_cone = (theta < maxt) & torch.where(is_ft, torch.ones_like(z, dtype=torch.bool), z > 1e-3)
        in_img = (u >= -0.5) & (u <= size[..., 0] - 0.5) & (v >= -0.5) & (v <= size[..., 1] - 0.5)
        return torch.stack([u, v], -1), in_cone & in_img, theta

    def project_rig(self, p_rig: torch.Tensor):
        """p_rig: (..., 3) points in the rig frame (shared by all cameras) or (N, ..., 3) -> project_cam outputs."""
        if p_rig.ndim < 2 or p_rig.shape[0] != self.n:
            p_rig = p_rig.unsqueeze(0).expand(self.n, *p_rig.shape)
        T = torch.linalg.inv(self.T_rig_cam)  # cam <- rig
        R = T[:, :3, :3]
        t = T[:, :3, 3]
        shp = (self.n,) + (1,) * (p_rig.ndim - 2)
        pc = torch.einsum("nij,n...j->n...i", R, p_rig) + t.view(*shp, 3)
        return self.project_cam(pc)

    def unproject(self, uv: torch.Tensor) -> torch.Tensor:
        """uv: (N, ..., 2) pixels -> unit rays (N, ..., 3) in the camera frame."""
        pp = self.principal.view(self.n, *([1] * (uv.ndim - 2)), 2)
        d = uv - pp
        r = torch.linalg.norm(d, dim=-1).clamp_min(1e-9)
        bw = self.bw.view(self.n, *([1] * (uv.ndim - 2)), -1)
        fw = self.fw.view(self.n, *([1] * (uv.ndim - 2)), -1)
        theta = torch.zeros_like(r)
        rp = torch.ones_like(r)
        for k in range(bw.shape[-1]):
            theta = theta + bw[..., k] * rp
            rp = rp * r
        # Newton refinement of fw(theta) = r for f-theta (bw is an approximation)
        for _ in range(3):
            f = torch.zeros_like(theta)
            df = torch.zeros_like(theta)
            tp = torch.ones_like(theta)
            for k in range(fw.shape[-1]):
                f = f + fw[..., k] * tp
                if k + 1 < fw.shape[-1]:
                    df = df + (k + 1) * fw[..., k + 1] * tp
                tp = tp * theta
            theta = theta - (f - r) / df.clamp_min(1e-6)
        kind = self.kind.view(self.n, *([1] * (uv.ndim - 2)))
        ray_ft = torch.stack([torch.sin(theta) * d[..., 0] / r, torch.sin(theta) * d[..., 1] / r, torch.cos(theta)], -1)
        fx = fw[..., 1]
        fy = fw[..., 1] * torch.where(fw[..., 2] > 0, fw[..., 2], torch.ones_like(fw[..., 2]))
        ray_ph = torch.stack([d[..., 0] / fx, d[..., 1] / fy, torch.ones_like(r)], -1)
        ray_ph = ray_ph / torch.linalg.norm(ray_ph, dim=-1, keepdim=True)
        return torch.where((kind == 0)[..., None], ray_ft, ray_ph)


# ---------------------------------------------------------------------- constructors
def ftheta(width, height, cx, cy, fw, bw, T_rig_cam, max_theta=None, name="cam") -> CameraBatch:
    fw = list(fw) + [0.0] * (6 - len(fw))
    bw = list(bw) + [0.0] * (6 - len(bw))
    if max_theta is None:
        # half-FOV: the largest theta whose radius still reaches an image corner, capped where fw stays monotonic
        rmax = math.hypot(max(cx, width - cx), max(cy, height - cy))
        th = torch.linspace(0, math.radians(110), 2201, dtype=torch.float64)
        r = sum(c * th ** k for k, c in enumerate(fw))
        dr = r[1:] - r[:-1]
        mono = int(torch.nonzero(dr <= 0)[0]) if bool((dr <= 0).any()) else len(th) - 1
        reach = int(torch.nonzero(r >= rmax)[0]) if bool((r >= rmax).any()) else len(th) - 1
        max_theta = float(th[min(mono, reach)])
    return CameraBatch(
        kind=torch.tensor([0]), size=torch.tensor([[float(width), float(height)]], dtype=torch.float64),
        principal=torch.tensor([[float(cx), float(cy)]], dtype=torch.float64),
        fw=torch.tensor([fw], dtype=torch.float64), bw=torch.tensor([bw], dtype=torch.float64),
        max_theta=torch.tensor([float(max_theta)], dtype=torch.float64),
        T_rig_cam=torch.as_tensor(T_rig_cam, dtype=torch.float64)[None], names=[name])


def pinhole(width, height, fx, fy, cx, cy, T_rig_cam, name="pinhole") -> CameraBatch:
    max_theta = math.atan(math.hypot(max(cx, width - cx) / fx, max(cy, height - cy) / fy))
    return CameraBatch(
        kind=torch.tensor([1]), size=torch.tensor([[float(width), float(height)]], dtype=torch.float64),
        principal=torch.tensor([[float(cx), float(cy)]], dtype=torch.float64),
        fw=torch.tensor([[0.0, float(fx), float(fy) / float(fx), 0, 0, 0]], dtype=torch.float64),
        bw=torch.zeros(1, 6, dtype=torch.float64), max_theta=torch.tensor([max_theta], dtype=torch.float64),
        T_rig_cam=torch.as_tensor(T_rig_cam, dtype=torch.float64)[None], names=[name])


def quat_to_R(qx, qy, qz, qw) -> torch.Tensor:
    q = torch.tensor([qw, qx, qy, qz], dtype=torch.float64)
    q = q / q.norm()
    w, x, y, z = q.tolist()
    return torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=torch.float64)


def se3(R: torch.Tensor, t) -> torch.Tensor:
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3] = R
    T[:3, 3] = torch.as_tensor(t, dtype=torch.float64)
    return T


def rot_xyz(roll=0.0, pitch=0.0, yaw=0.0) -> torch.Tensor:
    """Rotation about rig axes (x fwd roll, y left pitch, z up yaw), radians, R = Rz Ry Rx."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rx = torch.tensor([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=torch.float64)
    Ry = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=torch.float64)
    Rz = torch.tensor([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=torch.float64)
    return Rz @ Ry @ Rx
