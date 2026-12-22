#!/usr/bin/env python3
"""Generate a material uber-shader for compile-time profiling.

The shader is a compute pass of the kind engines run over a visibility
buffer: each thread is a pixel with a material ID, it evaluates that material
(a large switch over generated material functions), lights the result and
writes a tone-mapped colour.

Materials are random graphs of nodes from a fixed library (noise, blends,
colour ramps, UV warps, detail normals, parallax). The node library and
lighting are written twice, in HLSL and as a Python mirror; the material
graphs are generated once and emitted in both languages. The generator
evaluates the Python mirror to produce the expected output, which the tests
check with a tolerance (GPUs compute in float32 with their own sin/pow
implementations, Python in float64).

To keep that comparison stable, everything is continuous: no floor, frac,
atan2 or branches on computed floats. Discontinuous choices (material IDs,
table indices, light types) only depend on integers.

The generated shader and pipelines are committed: this script writes the
complete .test files listed in TESTS below, each holding the shader
(source.hlsl; -DLITE selects the reduced permutation) and a pipeline with
expected results for each permutation (full.yaml, lite.yaml).

Usage:
  python3 gen_uber_shader.py           # rewrite the .test files
  python3 gen_uber_shader.py --check   # exit 1 if any .test file is stale

Only the Python standard library is used.
"""

import argparse
import math
import os
import random
import sys

WIDTH = 32  # pixels per side; one thread per pixel
PIXELS = WIDTH * WIDTH
PARAMS_PER_MATERIAL = 4
EPSILON = 0.01

# --------------------------------------------------------------------------
# HLSL node library and lighting.

HLSL_LIBRARY = r"""
#ifdef LITE
#define NUM_LIGHTS 1
#define PCF_RADIUS 1
#define CLEARCOAT 0
#else
#define NUM_LIGHTS 4
#define PCF_RADIUS 2
#define CLEARCOAT 1
#endif

#define PI 3.14159265

[[vk::binding(0)]] StructuredBuffer<uint> Visibility : register(t0);
[[vk::binding(1)]] StructuredBuffer<float4> Params : register(t1);
[[vk::binding(2)]] RWStructuredBuffer<float4> Out : register(u0);

struct Surface {
  float2 UV;
  float3 Position;
  float3 Normal;
  float3 Tangent;
  float3 View;
};

struct MaterialResult {
  float3 BaseColor;
  float Roughness;
  float Metallic;
  float3 Normal;
  float3 Emissive;
  float Occlusion;
  float ClearCoat;
  float Opacity;

  float3 DiffuseColor() { return BaseColor * (1.0 - Metallic); }
  float3 SpecularColor() { return lerp((float3)0.04, BaseColor, (float3)Metallic); }
};

uint Hash(uint X) {
  X ^= X >> 16;
  X *= 0x7feb352du;
  X ^= X >> 15;
  X *= 0x846ca68bu;
  X ^= X >> 16;
  return X;
}

float Unorm(uint H) { return float(H & 0xFFFFu) / 65536.0; }

float2 Rotate(float2 P, float A) {
  float S = sin(A);
  float C = cos(A);
  return mul(float2x2(C, -S, S, C), P);
}

// Generic nodes.
template <typename T> T Remap(T X, T A, T B) { return A + X * (B - A); }
template <typename T> T Contrast(T X, float C) {
  return saturate((X - (T)0.5) * C + (T)0.5);
}
template <typename T> T Bias(T X, float G) {
  return pow(saturate(X) * 0.95 + (T)0.05, (T)G);
}
template <typename T> T Mix(T A, T B, float W) {
  return lerp(A, B, (T)saturate(W));
}
template <typename T> T Overlay(T A, T B) {
  A = saturate(A);
  B = saturate(B);
  return lerp(2.0 * A * B, (T)1.0 - 2.0 * ((T)1.0 - A) * ((T)1.0 - B),
              step((T)0.5, A));
}
template <typename T> T Screen(T A, T B) {
  return (T)1.0 - ((T)1.0 - saturate(A)) * ((T)1.0 - saturate(B));
}
template <typename T> T SoftLight(T A, T B) {
  A = saturate(A);
  B = saturate(B);
  return ((T)1.0 - 2.0 * B) * A * A + 2.0 * B * A;
}

// Scalar and UV nodes.
float SineWave(float X, float Freq, float Phase) {
  return 0.5 + 0.5 * sin(X * Freq + Phase);
}

float SineNoise(float2 P, float Scale, uint Seed) {
  float Sum = 0;
  float Total = 0;
  [unroll] for (uint I = 0; I < 3; ++I) {
    float4 B = NoiseBasis[(Seed * 3 + I) % 64];
    Sum += B.w * sin(dot(P, B.xy) * Scale + B.z);
    Total += B.w;
  }
  return 0.5 + 0.5 * Sum / Total;
}

float Fbm(float2 P, float Scale, uint Seed) {
  float Sum = 0;
  float Amp = 0.5;
  [unroll] for (uint I = 0; I < 4; ++I) {
    Sum += Amp * SineNoise(P, Scale, Seed + I);
    P = Rotate(P, 0.7);
    Scale *= 2.0;
    Amp *= 0.5;
  }
  return Sum / 0.9375;
}

float2 Swirl(float2 P, float2 Center, float Strength) {
  float2 D = P - Center;
  return Center + Rotate(D, Strength * exp(-4.0 * dot(D, D)));
}

float2 Warp(float2 P, float S, float Amount) {
  return P + Amount * (S - 0.5) * float2(0.8, -0.6);
}

float2 Parallax(float2 UV, float3 V, float Scale, uint Seed) {
  [unroll] for (uint I = 0; I < 6; ++I)
    UV += V.xy * (SineNoise(UV, 3.0, Seed) - 0.5) * Scale;
  return UV;
}

float Band(float X, float Lo, float Hi) { return smoothstep(Lo, Hi, X); }

float Luma(float3 C) { return dot(C, float3(0.2126, 0.7152, 0.0722)); }

float Fresnel(float3 N, float3 V, float Power) {
  return pow(1.0 - saturate(dot(N, V)), Power);
}

float Triplanar(float3 P, float3 N, float Scale, uint Seed) {
  float3 W = pow(abs(N), (float3)4.0);
  W /= W.x + W.y + W.z;
  return W.x * SineNoise(P.yz, Scale, Seed) +
         W.y * SineNoise(P.xz, Scale, Seed + 1) +
         W.z * SineNoise(P.xy, Scale, Seed + 2);
}

// Colour nodes.
float3 Ramp(float T, float3 C0, float3 C1, float3 C2, float3 C3) {
  T = saturate(T);
  float3 C = lerp(C0, C1, (float3)smoothstep(0.0, 0.33, T));
  C = lerp(C, C2, (float3)smoothstep(0.33, 0.66, T));
  return lerp(C, C3, (float3)smoothstep(0.66, 1.0, T));
}

float3 HueShift(float3 C, float Angle) {
  const float3 K = float3(0.57735, 0.57735, 0.57735);
  float CosA = cos(Angle);
  return saturate(C * CosA + cross(K, C) * sin(Angle) +
                  K * dot(K, C) * (1.0 - CosA));
}

float3 Saturation(float3 C, float S) {
  return saturate(lerp((float3)Luma(C), C, (float3)S));
}

float3 Tint(float3 C, uint Index) { return C * Palette[Index % 32]; }

float3 Combine(float A, float B, float C) { return float3(A, B, C); }

// Normal nodes. Inputs are unit vectors; the perturbation is bounded so the
// result never gets close to zero length.
float3 DetailNormal(float3 N, float3 T, float2 P, float Strength, uint Seed) {
  const float E = 0.01;
  float H = SineNoise(P, 4.0, Seed);
  float GX = clamp((SineNoise(P + float2(E, 0), 4.0, Seed) - H) / E, -1.0, 1.0);
  float GY = clamp((SineNoise(P + float2(0, E), 4.0, Seed) - H) / E, -1.0, 1.0);
  float3 B = cross(N, T);
  return normalize(N - Strength * (GX * T + GY * B));
}

// Lighting.
Surface MakeSurface(uint2 XY, uint Pixel) {
  uint H0 = Hash(Pixel * 4 + 0);
  uint H1 = Hash(Pixel * 4 + 1);
  uint H2 = Hash(Pixel * 4 + 2);
  uint H3 = Hash(Pixel * 4 + 3);
  Surface S;
  S.UV = (float2(XY) + 0.5) / float(WIDTH);
  S.Position = float3(S.UV * 4.0 - 2.0, Unorm(H0) - 0.5);
  S.Normal = normalize(float3(Unorm(H1) - 0.5, Unorm(H2) - 0.5, 1.0));
  S.Tangent = normalize(float3(S.Normal.z, 0, -S.Normal.x));
  S.View = normalize(float3(Unorm(H3) - 0.5, Unorm(H3 >> 16) - 0.5, 1.5));
  return S;
}

float Occluder(float2 P) { return smoothstep(0.35, 0.65, SineNoise(P, 2.5, 7)); }

float ShadowPCF(float3 Position, float3 L) {
  float2 Center = Position.xy + L.xy * 0.3;
  float Sum = 0;
  [unroll] for (int Y = -PCF_RADIUS; Y <= PCF_RADIUS; ++Y)
    [unroll] for (int X = -PCF_RADIUS; X <= PCF_RADIUS; ++X)
      Sum += Occluder(Center + float2(float(X), float(Y)) * 0.05);
  const float Taps = float((2 * PCF_RADIUS + 1) * (2 * PCF_RADIUS + 1));
  return 1.0 - 0.8 * Sum / Taps;
}

float3 SpecularGGX(float3 N, float3 V, float3 L, float Roughness, float3 F0) {
  float3 H = normalize(L + V);
  float NoL = saturate(dot(N, L));
  float NoV = max(dot(N, V), 0.05);
  float NoH = saturate(dot(N, H));
  float VoH = saturate(dot(V, H));
  float A = Roughness * Roughness;
  float A2 = A * A;
  float Denom = NoH * NoH * (A2 - 1.0) + 1.0;
  float D = A2 / (PI * Denom * Denom);
  float K = A * 0.5;
  float G = NoL / (NoL * (1.0 - K) + K) * NoV / (NoV * (1.0 - K) + K);
  float3 F = F0 + ((float3)1.0 - F0) * pow(1.0 - VoH, 5.0);
  return D * G * F / (4.0 * NoV);
}

float3 ACES(float3 X) {
  return saturate(X * (2.51 * X + 0.03) / (X * (2.43 * X + 0.59) + 0.14));
}

float3 Shade(Surface In, MaterialResult M, uint Pixel) {
  float3 N = normalize(M.Normal);
  float3 V = In.View;
  float3 Color = M.DiffuseColor() * 0.03 + M.Emissive;
  [unroll] for (uint I = 0; I < NUM_LIGHTS; ++I) {
    uint Index = (Pixel + I * 5) % 16;
    float4 Light = LightTable[Index];
    float3 Radiance = LightColors[Index];
    float3 L;
    if (Light.w > 0.5) {
      float3 D = Light.xyz - In.Position;
      L = normalize(D);
      Radiance /= 1.0 + dot(D, D);
    } else {
      L = normalize(Light.xyz);
    }
    float NoL = saturate(dot(N, L));
    float3 Lit = M.DiffuseColor() / PI * NoL +
                 SpecularGGX(N, V, L, M.Roughness, M.SpecularColor());
#if CLEARCOAT
    float Fc = 0.04 + 0.96 * pow(1.0 - saturate(dot(V, normalize(L + V))), 5.0);
    Lit = Lit * (1.0 - M.ClearCoat * Fc) +
          M.ClearCoat * SpecularGGX(In.Normal, V, L, 0.3, (float3)0.04);
#endif
    Color += Lit * Radiance * ShadowPCF(In.Position, L);
  }
  Color *= 0.3 + 0.7 * M.Occlusion;
  return ACES(Color);
}
"""

HLSL_MAIN = r"""
[numthreads(8, 8, 1)]
void main(uint3 DTID : SV_DispatchThreadID) {
  const uint Pixel = DTID.y * WIDTH + DTID.x;
  Surface In = MakeSurface(DTID.xy, Pixel);
  const uint Id = (Visibility[Pixel] + Pixel * 7 + MATERIAL_OFFSET) % MATERIALS;
  MaterialResult M;
  switch (Id) {
@CASES@
  }
  Out[Pixel] = float4(Shade(In, M, Pixel), M.Opacity);
}
"""

# --------------------------------------------------------------------------
# Python mirror of the HLSL library.


class V:
    """A float2/3/4 with HLSL-style component-wise arithmetic."""

    __slots__ = ("c",)

    def __init__(self, *c):
        self.c = tuple(float(x) for x in c)

    def _map(self, other, f):
        if isinstance(other, V):
            return V(*(f(a, b) for a, b in zip(self.c, other.c)))
        return V(*(f(a, other) for a in self.c))

    def __add__(self, o): return self._map(o, lambda a, b: a + b)
    def __radd__(self, o): return self._map(o, lambda a, b: b + a)
    def __sub__(self, o): return self._map(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._map(o, lambda a, b: b - a)
    def __mul__(self, o): return self._map(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._map(o, lambda a, b: b * a)
    def __truediv__(self, o): return self._map(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._map(o, lambda a, b: b / a)
    def __neg__(self): return V(*(-a for a in self.c))

    x = property(lambda s: s.c[0])
    y = property(lambda s: s.c[1])
    z = property(lambda s: s.c[2])
    w = property(lambda s: s.c[3])
    xy = property(lambda s: V(s.c[0], s.c[1]))
    xz = property(lambda s: V(s.c[0], s.c[2]))
    yz = property(lambda s: V(s.c[1], s.c[2]))
    xyz = property(lambda s: V(s.c[0], s.c[1], s.c[2]))


def ew(f, *args):
    """Apply f component-wise, broadcasting scalars like HLSL."""
    n = max((len(a.c) for a in args if isinstance(a, V)), default=0)
    if n == 0:
        return f(*args)
    return V(*(f(*(a.c[i] if isinstance(a, V) else a for a in args)) for i in range(n)))


def sin(x): return ew(math.sin, x)
def cos(x): return ew(math.cos, x)
def exp(x): return ew(math.exp, x)
def abs_(x): return ew(abs, x)
def pow_(x, y): return ew(math.pow, x, y)
def saturate(x): return ew(lambda a: min(max(a, 0.0), 1.0), x)
def clamp(x, lo, hi): return ew(lambda a, l, h: min(max(a, l), h), x, lo, hi)
def step(e, x): return ew(lambda e, x: 1.0 if x >= e else 0.0, e, x)
def lerp(a, b, t): return a + (b - a) * t


def smoothstep(e0, e1, x):
    def f(e0, e1, x):
        t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
    return ew(f, e0, e1, x)


def dot(a, b): return sum(p * q for p, q in zip(a.c, b.c))
def length(a): return math.sqrt(dot(a, a))
def normalize(a): return a / length(a)


def cross(a, b):
    return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


def hash32(x):
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def unorm(h): return (h & 0xFFFF) / 65536.0


def Rotate(p, a):
    s, c = math.sin(a), math.cos(a)
    return V(c * p.x - s * p.y, s * p.x + c * p.y)


def Remap(x, a, b): return a + x * (b - a)
def Contrast(x, c): return saturate((x - 0.5) * c + 0.5)
def Bias(x, g): return pow_(saturate(x) * 0.95 + 0.05, g)
def Mix(a, b, w): return lerp(a, b, saturate(w))


def Overlay(a, b):
    a, b = saturate(a), saturate(b)
    return lerp(2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b), step(0.5, a))


def Screen(a, b): return 1.0 - (1.0 - saturate(a)) * (1.0 - saturate(b))


def SoftLight(a, b):
    a, b = saturate(a), saturate(b)
    return (1.0 - 2.0 * b) * a * a + 2.0 * b * a


def SineWave(x, freq, phase): return 0.5 + 0.5 * math.sin(x * freq + phase)


def SineNoise(p, scale, seed):
    total = s = 0.0
    for i in range(3):
        b = NOISE_BASIS[(seed * 3 + i) % 64]
        s += b[3] * math.sin((p.x * b[0] + p.y * b[1]) * scale + b[2])
        total += b[3]
    return 0.5 + 0.5 * s / total


def Fbm(p, scale, seed):
    s, amp = 0.0, 0.5
    for i in range(4):
        s += amp * SineNoise(p, scale, seed + i)
        p = Rotate(p, 0.7)
        scale *= 2.0
        amp *= 0.5
    return s / 0.9375


def Swirl(p, center, strength):
    d = p - center
    return center + Rotate(d, strength * math.exp(-4.0 * dot(d, d)))


def Warp(p, s, amount): return p + amount * (s - 0.5) * V(0.8, -0.6)


def Parallax(uv, v, scale, seed):
    for _ in range(6):
        uv = uv + v.xy * (SineNoise(uv, 3.0, seed) - 0.5) * scale
    return uv


def Band(x, lo, hi): return smoothstep(lo, hi, x)
def Luma(c): return dot(c, V(0.2126, 0.7152, 0.0722))
def Fresnel(n, v, power): return math.pow(1.0 - saturate(dot(n, v)), power)


def Triplanar(p, n, scale, seed):
    w = pow_(abs_(n), 4.0)
    w = w / (w.x + w.y + w.z)
    return (w.x * SineNoise(p.yz, scale, seed) + w.y * SineNoise(p.xz, scale, seed + 1)
            + w.z * SineNoise(p.xy, scale, seed + 2))


def Ramp(t, c0, c1, c2, c3):
    t = saturate(t)
    c = lerp(c0, c1, smoothstep(0.0, 0.33, t))
    c = lerp(c, c2, smoothstep(0.33, 0.66, t))
    return lerp(c, c3, smoothstep(0.66, 1.0, t))


def HueShift(c, angle):
    k = V(0.57735, 0.57735, 0.57735)
    cos_a = math.cos(angle)
    return saturate(c * cos_a + cross(k, c) * math.sin(angle) + k * dot(k, c) * (1.0 - cos_a))


def Saturation(c, s): return saturate(lerp(V(*[Luma(c)] * 3), c, s))
def Tint(c, index): return c * V(*PALETTE[index % 32])
def Combine(a, b, c): return V(a, b, c)


def DetailNormal(n, t, p, strength, seed):
    e = 0.01
    h = SineNoise(p, 4.0, seed)
    gx = clamp((SineNoise(p + V(e, 0), 4.0, seed) - h) / e, -1.0, 1.0)
    gy = clamp((SineNoise(p + V(0, e), 4.0, seed) - h) / e, -1.0, 1.0)
    b = cross(n, t)
    return normalize(n - strength * (gx * t + gy * b))


class Surface:
    pass


class MaterialResult:
    def DiffuseColor(self): return self.BaseColor * (1.0 - self.Metallic)
    def SpecularColor(self): return lerp(V(0.04, 0.04, 0.04), self.BaseColor, self.Metallic)


def make_surface(x, y, pixel):
    h = [hash32(pixel * 4 + i) for i in range(4)]
    s = Surface()
    s.UV = (V(x, y) + 0.5) / WIDTH
    s.Position = V(s.UV.x * 4.0 - 2.0, s.UV.y * 4.0 - 2.0, unorm(h[0]) - 0.5)
    s.Normal = normalize(V(unorm(h[1]) - 0.5, unorm(h[2]) - 0.5, 1.0))
    s.Tangent = normalize(V(s.Normal.z, 0, -s.Normal.x))
    s.View = normalize(V(unorm(h[3]) - 0.5, unorm(h[3] >> 16) - 0.5, 1.5))
    return s


def Occluder(p): return smoothstep(0.35, 0.65, SineNoise(p, 2.5, 7))


def ShadowPCF(position, l, radius):
    center = position.xy + l.xy * 0.3
    total = 0.0
    for y in range(-radius, radius + 1):
        for x in range(-radius, radius + 1):
            total += Occluder(center + V(x, y) * 0.05)
    return 1.0 - 0.8 * total / ((2 * radius + 1) ** 2)


def SpecularGGX(n, v, l, roughness, f0):
    h = normalize(l + v)
    nol = saturate(dot(n, l))
    nov = max(dot(n, v), 0.05)
    noh = saturate(dot(n, h))
    voh = saturate(dot(v, h))
    a = roughness * roughness
    a2 = a * a
    denom = noh * noh * (a2 - 1.0) + 1.0
    d = a2 / (math.pi * denom * denom)
    k = a * 0.5
    g = nol / (nol * (1.0 - k) + k) * nov / (nov * (1.0 - k) + k)
    f = f0 + (1.0 - f0) * math.pow(1.0 - voh, 5.0)
    return d * g * f / (4.0 * nov)


def ACES(x): return saturate(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14))


def shade(s, m, pixel, lite):
    lights, radius, clearcoat = (1, 1, False) if lite else (4, 2, True)
    n = normalize(m.Normal)
    v = s.View
    color = m.DiffuseColor() * 0.03 + m.Emissive
    for i in range(lights):
        index = (pixel + i * 5) % 16
        light = LIGHT_TABLE[index]
        radiance = V(*LIGHT_COLORS[index])
        if light[3] > 0.5:
            d = V(*light[:3]) - s.Position
            l = normalize(d)
            radiance = radiance / (1.0 + dot(d, d))
        else:
            l = normalize(V(*light[:3]))
        nol = saturate(dot(n, l))
        lit = m.DiffuseColor() / math.pi * nol + SpecularGGX(n, v, l, m.Roughness, m.SpecularColor())
        if clearcoat:
            fc = 0.04 + 0.96 * math.pow(1.0 - saturate(dot(v, normalize(l + v))), 5.0)
            lit = lit * (1.0 - m.ClearCoat * fc) + m.ClearCoat * SpecularGGX(
                s.Normal, v, l, 0.3, V(0.04, 0.04, 0.04))
        color = color + lit * radiance * ShadowPCF(s.Position, l, radius)
    color = color * (0.3 + 0.7 * m.Occlusion)
    return ACES(color)


# --------------------------------------------------------------------------
# Tables shared by both languages. Filled in by make_tables() from the seed.

NOISE_BASIS = []   # (dir.x, dir.y, phase, amplitude)
PALETTE = []       # rgb
LIGHT_TABLE = []   # (xyz, type): type 0 is a direction, 1 a point position
LIGHT_COLORS = []  # rgb intensity


def make_tables(rng):
    NOISE_BASIS.clear()
    for _ in range(64):
        a = rng.uniform(0, 2 * math.pi)
        NOISE_BASIS.append((round(math.cos(a), 6), round(math.sin(a), 6),
                            round(rng.uniform(0, 2 * math.pi), 6), round(rng.uniform(0.3, 1.0), 6)))
    PALETTE[:] = [tuple(round(rng.uniform(0.2, 1.0), 6) for _ in range(3)) for _ in range(32)]
    LIGHT_TABLE.clear()
    LIGHT_COLORS.clear()
    for i in range(16):
        if i % 2:
            LIGHT_TABLE.append((round(rng.uniform(-2, 2), 6), round(rng.uniform(-2, 2), 6),
                                round(rng.uniform(1.0, 2.5), 6), 1.0))
        else:
            LIGHT_TABLE.append((round(rng.uniform(-1, 1), 6), round(rng.uniform(-1, 1), 6),
                                round(rng.uniform(0.5, 1.5), 6), 0.0))
        LIGHT_COLORS.append(tuple(round(rng.uniform(0.5, 2.5), 6) for _ in range(3)))


def hlsl_tables():
    def table(decl, rows):
        body = ",\n".join("  " + r for r in rows)
        return f"static const {decl} = {{\n{body}\n}};\n"
    f4 = lambda t: "float4(" + ", ".join(f"{v:.6f}" for v in t) + ")"
    f3 = lambda t: "float3(" + ", ".join(f"{v:.6f}" for v in t) + ")"
    return (table("float4 NoiseBasis[64]", [f4(t) for t in NOISE_BASIS])
            + table("float3 Palette[32]", [f3(t) for t in PALETTE])
            + table("float4 LightTable[16]", [f4(t) for t in LIGHT_TABLE])
            + table("float3 LightColors[16]", [f3(t) for t in LIGHT_COLORS]))


# --------------------------------------------------------------------------
# Material graph generation.

TYPES = {"float": 1, "float2": 2, "float3": 3}


class Lit:
    """A literal of an HLSL type, rendered for either language."""

    def __init__(self, values, ty):
        self.values, self.ty = [f"{v:.4f}" for v in values], ty

    def render(self, lang):
        if self.ty == "float":
            return self.values[0]
        if self.ty == "uint":
            return str(int(float(self.values[0])))
        ctor = self.ty if lang == "hlsl" else "V"
        return f"{ctor}({', '.join(self.values)})"


class Call:
    def __init__(self, fn, args, template=None):
        self.fn, self.args, self.template = fn, args, template

    def render(self, lang):
        name = self.fn
        if lang == "hlsl" and self.template:
            name += f"<{self.template}>"
        elif lang == "py" and self.fn in ("saturate", "pow"):
            name = {"pow": "pow_"}.get(self.fn, self.fn)
        args = ", ".join(a.render(lang) if hasattr(a, "render") else a for a in self.args)
        return f"{name}({args})"


class Material:
    def __init__(self, index, nodes, rng):
        self.index = index
        self.rng = rng
        self.lines = []  # (type, name, expr) statements
        self.pools = {"float": [], "float2": ["In.UV", "In.Position.xy"],
                      "float3": ["In.Position"], "normal": ["In.Normal"]}
        self.used = set()
        for k in range(PARAMS_PER_MATERIAL):
            name = f"P{k}"
            lit = Lit([rng.uniform(0, 1) for _ in range(4)], "float4")
            self.lines.append(("float4", name,
                               {"hlsl": f"Params[{index * PARAMS_PER_MATERIAL + k}] + {lit.render('hlsl')}",
                                "py": f"V(0, 0, 0, 0) + {lit.render('py')}"}))
            self.pools["float"] += [f"{name}.x", f"{name}.y", f"{name}.z", f"{name}.w"]
            self.pools["float3"].append(f"{name}.xyz")
        for i in range(nodes):
            self.add_node(f"t{i}")

    def pick(self, ty):
        pool = self.pools[ty]
        if len(pool) > 3 and self.rng.random() < 0.6:
            return self.rng.choice(pool[-3:])
        return self.rng.choice(pool)

    def u(self, lo, hi): return self.rng.uniform(lo, hi)
    def s(self, lo, hi): return Lit([self.u(lo, hi)], "float")
    def seed(self): return Lit([self.rng.randrange(64)], "uint")

    def add_node(self, name):
        r, kind = self.rng, None
        ty = r.choice(["float", "float", "float3"])
        options = [
            ("Remap", ty, lambda: Call("Remap", [self.pick(ty), Lit([self.u(0, 1)] * TYPES[ty], ty),
                                                 Lit([self.u(0, 1)] * TYPES[ty], ty)], ty)),
            ("Contrast", ty, lambda: Call("Contrast", [self.pick(ty), self.s(0.5, 3)], ty)),
            ("Bias", ty, lambda: Call("Bias", [self.pick(ty), self.s(0.5, 2.5)], ty)),
            ("Mix", ty, lambda: Call("Mix", [self.pick(ty), self.pick(ty), self.pick("float")], ty)),
            ("Overlay", ty, lambda: Call("Overlay", [self.pick(ty), self.pick(ty)], ty)),
            ("Screen", ty, lambda: Call("Screen", [self.pick(ty), self.pick(ty)], ty)),
            ("SoftLight", ty, lambda: Call("SoftLight", [self.pick(ty), self.pick(ty)], ty)),
            ("SineWave", "float", lambda: Call("SineWave", [self.pick("float"), self.s(1, 8), self.s(0, 6.28)])),
            ("SineNoise", "float", lambda: Call("SineNoise", [self.pick("float2"), self.s(1, 6), self.seed()])),
            ("Fbm", "float", lambda: Call("Fbm", [self.pick("float2"), self.s(1, 3), self.seed()])),
            ("Swirl", "float2", lambda: Call("Swirl", [self.pick("float2"),
                                                       Lit([self.u(0, 1), self.u(0, 1)], "float2"),
                                                       self.s(-3, 3)])),
            ("Warp", "float2", lambda: Call("Warp", [self.pick("float2"), self.pick("float"), self.s(0.1, 0.6)])),
            ("Parallax", "float2", lambda: Call("Parallax", [self.pick("float2"), "In.View",
                                                             self.s(0.01, 0.08), self.seed()])),
            ("Band", "float", lambda: self.band()),
            ("Luma", "float", lambda: Call("Luma", [self.pick("float3")])),
            ("Fresnel", "float", lambda: Call("Fresnel", [self.pick("normal"), "In.View", self.s(1, 5)])),
            ("Triplanar", "float", lambda: Call("Triplanar", [self.pick("float3"), self.pick("normal"),
                                                              self.s(1, 4), self.seed()])),
            ("Ramp", "float3", lambda: Call("Ramp", [self.pick("float")] +
                                            [Lit([self.u(0, 1) for _ in range(3)], "float3") for _ in range(4)])),
            ("HueShift", "float3", lambda: Call("HueShift", [self.pick("float3"), self.s(0, 6.28)])),
            ("Saturation", "float3", lambda: Call("Saturation", [self.pick("float3"), self.s(0, 1.5)])),
            ("Tint", "float3", lambda: Call("Tint", [self.pick("float3"), Lit([r.randrange(32)], "uint")])),
            ("Combine", "float3", lambda: Call("Combine", [self.pick("float"), self.pick("float"), self.pick("float")])),
            ("DetailNormal", "normal", lambda: Call("DetailNormal", [self.pick("normal"), "In.Tangent",
                                                                     self.pick("float2"), self.s(0.05, 0.4),
                                                                     self.seed()])),
        ]
        weights = [3, 2, 2, 2, 2, 2, 2, 3, 4, 2, 2, 2, 1, 2, 2, 1, 1, 3, 2, 2, 2, 2, 1]
        if not self.pools["float"]:
            options, weights = options[7:], weights[7:]
        kind, out, make = r.choices(options, weights)[0]
        expr = make()
        self.used.add(kind)
        decl = "float3" if out == "normal" else out
        self.lines.append((decl, name, {"hlsl": expr.render("hlsl"), "py": expr.render("py")}))
        self.pools[out].append(name)

    def band(self):
        lo = self.u(0, 0.6)
        return Call("Band", [self.pick("float"), Lit([lo], "float"), Lit([lo + self.u(0.1, 0.4)], "float")])

    def outputs(self):
        """Assignments to the MaterialResult fields, as (field, hlsl, py)."""
        p, s = self.pick, lambda lo, hi: Lit([self.u(lo, hi)], "float")
        lo, hi = self.u(0.3, 0.5), self.u(0.6, 0.9)
        out = [
            ("BaseColor", Call("saturate", [p("float3")])),
            ("Roughness", Call("Remap", [Call("saturate", [p("float")]), Lit([lo], "float"),
                                         Lit([hi], "float")], "float")),
            ("Metallic", Call("Band", [Call("saturate", [p("float")]), Lit([0.3], "float"), Lit([0.7], "float")])),
            ("Normal", self.pools["normal"][-1]),
            ("Emissive", Call("Remap", [Call("saturate", [p("float3")]), Lit([0, 0, 0], "float3"),
                                        Lit([self.u(0, 0.4)] * 3, "float3")], "float3")),
            ("Occlusion", Call("Remap", [Call("saturate", [p("float")]), s(0.5, 0.6), s(0.9, 1.0)], "float")),
            ("ClearCoat", Call("Remap", [Call("saturate", [p("float")]), s(0, 0.2), s(0.3, 1.0)], "float")),
            ("Opacity", Call("Remap", [Call("saturate", [p("float")]), s(0.6, 0.7), s(0.9, 1.0)], "float")),
        ]
        return [(f, e if isinstance(e, str) else e.render("hlsl"),
                 e if isinstance(e, str) else e.render("py")) for f, e in out]

    def hlsl(self, outputs):
        body = [f"  {ty} {name} = {expr['hlsl']};" for ty, name, expr in self.lines]
        body += ["  MaterialResult M;"] + [f"  M.{f} = {h};" for f, h, _ in outputs] + ["  return M;"]
        return f"MaterialResult Material{self.index}(Surface In) {{\n" + "\n".join(body) + "\n}\n"

    def python(self, outputs):
        body = [f"    {name} = {expr['py']}" for _, name, expr in self.lines]
        body += ["    M = MaterialResult()"] + [f"    M.{f} = {py}" for f, _, py in outputs] + ["    return M"]
        return f"def Material{self.index}(In):\n" + "\n".join(body) + "\n"


# --------------------------------------------------------------------------


def pipeline_yaml(materials, expected):
    data = ",\n".join("      " + ", ".join(f"{v:.6f}" for v in px) for px in expected)
    return f"""---
Shaders:
  - Stage: Compute
    Entry: main
DispatchParameters:
  DispatchGroupCount: [{WIDTH // 8}, {WIDTH // 8}, 1]
Buffers:
  - Name: Visibility
    Format: UInt32
    FillSize: {PIXELS * 4}
  - Name: Params
    Format: Float32
    Channels: 4
    FillSize: {materials * PARAMS_PER_MATERIAL * 16}
  - Name: Out
    Format: Float32
    Channels: 4
    FillSize: {PIXELS * 16}
  - Name: Expected
    Format: Float32
    Channels: 4
    Data: [
{data}
    ]
Results:
  - Result: Out
    Rule: BufferFloatEpsilon
    Epsilon: {EPSILON}
    Actual: Out
    Expected: Expected
DescriptorSets:
  - Resources:
    - Name: Visibility
      Kind: StructuredBuffer
      DirectXBinding:
        Register: 0
        Space: 0
      VulkanBinding:
        Binding: 0
    - Name: Params
      Kind: StructuredBuffer
      DirectXBinding:
        Register: 1
        Space: 0
      VulkanBinding:
        Binding: 1
    - Name: Out
      Kind: RWStructuredBuffer
      DirectXBinding:
        Register: 0
        Space: 0
      VulkanBinding:
        Binding: 2
...
"""


TESTS = {
    "UberShader.test": dict(materials=64, nodes=24, seed=1, about="""\
This test uses 64 materials of 24 nodes, about 3,000 lines of HLSL."""),
    "UberShader.large.test": dict(materials=128, nodes=32, seed=1, about="""\
This test uses 128 materials of 32 nodes, about 6,800 lines of HLSL: twice the
source of UberShader.test. Compile time grows much faster than that: with DXC
1.9.2609 on a two-core x86-64 machine, UberShader.test compiles to DXIL in
about 7 seconds and this test in about 80, nearly all of it in loop unrolling.
256 materials took over 7 minutes, past lit's time limit."""),
}

TEST_HEADER = """\
# Profiling workload: compile time of a material uber-shader.
#
# GENERATED by gen_uber_shader.py; do not edit. To change it, edit the
# generator and run: python3 gen_uber_shader.py
#
# A compute shader in the style of an engine's visibility-buffer material pass:
# a switch over generated material functions (each a graph of noise, blend,
# colour, UV-warp and detail-normal nodes from a shared library), PBR lighting
# with a filtered shadow, and a tone-mapped colour per pixel.
{about}
#
# The shader is compiled twice, as engines compile permutations: the full
# shader, and -DLITE (1 light instead of 4, a 3x3 shadow filter instead of 5x5,
# no clear coat). Both run on 32x32 pixels, covering every material.
#
# The expected colours come from the generator evaluating the same shader in
# Python. Results are compared within {epsilon}; the shader avoids
# discontinuous functions so that float32 differences between devices stay far
# below that.

"""

TEST_FOOTER = """\
#--- end

# Bug: TODO file an issue: Clang's DXIL fails validation ("Instructions must
# be of an allowed type", "ExtractValue should only be used on dxil struct
# types and cmpxchg"): sin and cos of the same value are combined into
# llvm.sincos, and the DXIL backend lowers that to separate sin and cos ops
# but leaves insertvalue and extractvalue on a { float, float }.
# XFAIL: Clang && DirectX

# Bug: TODO file an issue: Clang's SPIR-V fails spirv-val. UberShader.test
# fails with "Expected input to have the same dimension as Result Type:
# ConvertSToF": pow(abs(N), (float3)4.0) becomes an integer power, and the
# SPIR-V backend converts the scalar exponent straight to a float3.
# UberShader.large.test fails with "variables can only allocate a storage
# buffer pointer if the VariablePointersStorageBuffer capability is
# declared", for a function-local variable holding a pointer into Params.
# XFAIL: Clang && Vulkan

# RUN: split-file %s %t
# RUN: %dxc_target -T cs_6_0 -Fo %t/full.o %t/source.hlsl
# RUN: %offloader %t/full.yaml %t/full.o
# RUN: %dxc_target -T cs_6_0 -DLITE -Fo %t/lite.o %t/source.hlsl
# RUN: %offloader %t/lite.yaml %t/lite.o
"""


def generate(name, materials, nodes, seed, about):
    """Return the complete text of a .test file."""
    rng = random.Random(seed)
    make_tables(rng)
    mats = [Material(i, nodes, rng) for i in range(materials)]
    outputs = [m.outputs() for m in mats]
    offset = rng.randrange(materials)

    cases = "\n".join(f"  case {m.index}: M = Material{m.index}(In); break;" for m in mats)
    cases += "\n  default: M = Material0(In); break;"
    source = (
        f"// Generated by gen_uber_shader.py for {name}: {materials} materials, "
        f"{nodes} nodes each, seed {seed}.\n\n"
        f"#define WIDTH {WIDTH}\n#define MATERIALS {materials}\n#define MATERIAL_OFFSET {offset}\n\n"
        + hlsl_tables() + HLSL_LIBRARY + "\n"
        + "\n".join(m.hlsl(o) for m, o in zip(mats, outputs))
        + HLSL_MAIN.replace("@CASES@", cases))

    # Evaluate the Python mirror for every pixel.
    scope = dict(globals())
    exec("\n".join(m.python(o) for m, o in zip(mats, outputs)), scope)
    results = {False: [], True: []}
    for pixel in range(PIXELS):
        x, y = pixel % WIDTH, pixel // WIDTH
        surface = make_surface(x, y, pixel)
        m = scope[f"Material{(pixel * 7 + offset) % materials}"](surface)
        for lite in (False, True):
            c = shade(surface, m, pixel, lite)
            results[lite].append((c.x, c.y, c.z, m.Opacity))

    about = "\n".join("# " + line if line else "#" for line in about.splitlines())
    return (TEST_HEADER.format(about="#\n" + about, epsilon=EPSILON)
            + "#--- source.hlsl\n" + source
            + "#--- full.yaml\n" + pipeline_yaml(materials, results[False])
            + "#--- lite.yaml\n" + pipeline_yaml(materials, results[True])
            + TEST_FOOTER)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="don't write; exit 1 if stale")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    stale = False
    for name, config in TESTS.items():
        path = os.path.join(here, name)
        text = generate(name, **config)
        old = open(path).read() if os.path.exists(path) else None
        if text != old:
            stale = True
            if not args.check:
                with open(path, "w") as f:
                    f.write(text)
        print(f"{name}: {'up to date' if text == old else 'stale' if args.check else 'written'}",
              file=sys.stderr)
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
