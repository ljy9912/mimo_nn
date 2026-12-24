import math
import torch
import torch.nn as nn


def _project_onto_soc(
    x: torch.Tensor,
    angle_tan,
    cone_dim: int,
    dim: int = -1,
) -> torch.Tensor:
    """Orthogonal projection onto a `cone_dim`-dimensional second-order cone.

    The cone axis is `(1 / sqrt(cone_dim)) * 1` and its half-apex angle `alpha`
    satisfies `tan(alpha) = angle_tan > 0`.
    """
    dim = dim % x.ndim
    x_perm = x.movedim(dim, -1) if dim != x.ndim - 1 else x

    orig_feat_dim = x_perm.size(-1)
    rem = orig_feat_dim % cone_dim
    pad = (cone_dim - rem) % cone_dim
    if pad > 0:
        zeros = torch.zeros(
            x_perm.shape[:-1] + (pad,),
            dtype=x_perm.dtype,
            device=x_perm.device,
        )
        x_padded = torch.cat([x_perm, zeros], dim=-1)
    else:
        x_padded = x_perm

    grouped_shape = x_padded.shape[:-1] + (x_padded.size(-1) // cone_dim, cone_dim)
    x_reshape = x_padded.reshape(grouped_shape)

    inv_sqrt_d = 1.0 / math.sqrt(cone_dim)
    s = inv_sqrt_d * torch.sum(x_reshape, dim=-1)
    y = x_reshape - s.unsqueeze(-1) * inv_sqrt_d

    # Gradient-safe Euclidean norm of y (avoids 0/0 NaN backward gradient at y == 0)
    y_sq = torch.sum(y * y, dim=-1)
    y_nonzero = y_sq > 0
    y_norm = torch.where(
        y_nonzero,
        torch.sqrt(torch.where(y_nonzero, y_sq, torch.ones_like(y_sq))),
        torch.zeros_like(y_sq),
    )

    if isinstance(angle_tan, torch.Tensor):
        angle_tan = torch.clamp(angle_tan.to(device=x.device, dtype=x.dtype), min=1e-4)
    else:
        if angle_tan <= 0:
            raise ValueError(f"angle_tan must be positive, got {angle_tan}")
        angle_tan = float(angle_tan)

    # Three mutually exclusive regions for orthogonal projection onto the SOC:
    # 1) Inside the cone: ||y|| <= s * tan(alpha) -> identity
    # 2) Boundary projection: -||y|| < s / tan(alpha) and s * tan(alpha) < ||y||
    # 3) Inside the negative dual cone: s / tan(alpha) <= -||y|| -> 0
    mask_boundary = torch.logical_and(
        s / angle_tan > -y_norm,
        s * angle_tan < y_norm,
    ).unsqueeze(-1)
    mask_inside = (y_norm <= s * angle_tan).unsqueeze(-1)

    s1 = (s + y_norm * angle_tan) / (angle_tan ** 2 + 1.0)
    coeff = (s1 / (y_norm + 1e-9)) * angle_tan
    y1 = coeff.unsqueeze(-1) * y
    x_boundary = s1.unsqueeze(-1) * inv_sqrt_d + y1

    x_proj = torch.where(
        mask_inside,
        x_reshape,
        torch.where(mask_boundary, x_boundary, torch.zeros_like(x_reshape)),
    )

    out = x_proj.reshape(x_padded.shape)
    if pad > 0:
        out = out[..., :-pad]
    if dim != x.ndim - 1:
        out = out.movedim(-1, dim)
    return out


class soc_with_angle(nn.Module):
    def __init__(self, angle_tan=1.19, cone_dim=2, dim=-1):
        """Fixed-angle second-order cone projection.

        Args:
            angle_tan: Tangent of the cone's half-apex angle (default: 1.19 ≈ tan(50 deg)).
            cone_dim: Dimension of each cone projection group (e.g., 2 or 3).
            dim: Feature dimension along which cone projection is applied.
        """
        super().__init__()
        if angle_tan <= 0:
            raise ValueError(f"angle_tan must be positive, got {angle_tan}")
        self.cone_dim = cone_dim
        self.angle_tan = float(angle_tan)
        self.dim = dim

    def forward(self, x):
        return _project_onto_soc(x, self.angle_tan, self.cone_dim, dim=self.dim)


class soc(nn.Module):
    def __init__(self, angle_tan=1.19, cone_dim=2, dim=-1):
        """Learnable-angle second-order cone projection (GeMU).

        Args:
            angle_tan: Initial tangent of the cone's half-apex angle (default: 1.19 ≈ tan(50 deg)).
            cone_dim: Dimension of each cone projection group (e.g., 2 or 3).
            dim: Feature dimension along which cone projection is applied.
        """
        super().__init__()
        if angle_tan <= 0:
            raise ValueError(f"angle_tan must be positive, got {angle_tan}")
        self.cone_dim = cone_dim
        self.dim = dim
        self.angle_tan = nn.Parameter(torch.tensor([float(angle_tan)], dtype=torch.float32))

    def forward(self, x):
        return _project_onto_soc(x, self.angle_tan, self.cone_dim, dim=self.dim)


class soc_leaky(nn.Module):
    def __init__(self, angle_tan=1.19, cone_dim=2, dim=-1, negative_slope=0.01):
        """Leaky learnable-angle second-order cone projection (Leaky GeMU).

        Args:
            angle_tan: Initial tangent of the cone's half-apex angle (default: 1.19 ≈ tan(50 deg)).
            cone_dim: Dimension of each cone projection group (e.g., 2 or 3).
            dim: Feature dimension along which cone projection is applied.
            negative_slope: Leaky residual weight (default: 0.01, analogous to LeakyReLU).
        """
        super().__init__()
        if angle_tan <= 0:
            raise ValueError(f"angle_tan must be positive, got {angle_tan}")
        self.cone_dim = cone_dim
        self.dim = dim
        self.negative_slope = float(negative_slope)
        self.angle_tan = nn.Parameter(torch.tensor([float(angle_tan)], dtype=torch.float32))

    def forward(self, x):
        proj = _project_onto_soc(x, self.angle_tan, self.cone_dim, dim=self.dim)
        return (1.0 - self.negative_slope) * proj + self.negative_slope * x
