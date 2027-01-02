// A5BoundaryDevice.hpp — allocation-free C++17 port of A5 cell->boundary geometry.
// Generated/reference-derived constants are exact IEEE doubles emitted as hexfloats
// from the pure-Python A5 implementation. No STL containers, exceptions, or dynamic
// allocation are used. Self-contained: only <cstdint> and <cmath> are required.
#ifndef A5_BOUNDARY_DEVICE_HPP
#define A5_BOUNDARY_DEVICE_HPP

#include <cstdint>
#include <cmath>

#if defined(__CUDACC__)
#define A5DEV_HD __host__ __device__
#else
#define A5DEV_HD
#endif

// CUDA cannot runtime-index host constexpr arrays in device code. nvcc preprocesses
// host and device passes separately; in the device pass use __device__ constexpr
// storage (CUDA 11.3+), while ordinary C++ uses static constexpr. The initializers
// are identical in both passes.
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
#define A5DEV_DATA __device__ constexpr
#else
#define A5DEV_DATA static constexpr
#endif

namespace a5bd {

using u64 = std::uint64_t;
using i64 = std::int64_t;

static constexpr u64 A5_WORLD_CELL = 0;
static constexpr u64 A5_INVALID_CELL = ~u64(0);
static constexpr int A5_MAX_RESOLUTION = 30;
static constexpr int A5_FIRST_CURVE_RESOLUTION = 2;
static constexpr int A5_QUINTANT_SHIFT = 58;
static constexpr u64 A5_S_MASK = (u64(1) << A5_QUINTANT_SHIFT) - 1;
static constexpr u64 A5_QUINTANT_SLOTS = u64(1) << A5_QUINTANT_SHIFT;
static constexpr u64 A5_WORLD_SLOTS = 60 * A5_QUINTANT_SLOTS;
static constexpr int A5_RES30_QUINTANTS = 42;
static constexpr u64 A5_RES30_TAG_BITS = 0x15; // bits 4,2,0

namespace bdetail {

struct Vec2 { double x, y; };
struct Vec3 { double x, y, z; };
struct Triple { int x, y, z; };

// Numeric constants matching core/constants.py.
A5DEV_DATA double PI = 0x1.921fb54442d18p+1;
A5DEV_DATA double PI_OVER_5 = 0x1.41b2f769cf0e0p-1;
A5DEV_DATA double TWO_PI_OVER_5 = 0x1.41b2f769cf0e0p+0;
A5DEV_DATA double DISTANCE_TO_EDGE = 0x1.3c6ef372fe950p-1; // (sqrt(5)-1)/2
A5DEV_DATA double LONGITUDE_OFFSET_DEG = 93.0;
A5DEV_DATA double DEG_TO_RAD = 0x1.1df46a2529d39p-6; // pi/180
A5DEV_DATA double TIE_EPS = 0x1p-44;

// BEGIN generated exact constants (pure-Python A5 reference)
A5DEV_DATA double ORIGIN_AXIS[12][2] = {
  {0x0.0p+0, 0x0.0p+0},
  {0x0.0p+0, 0x1.1b6e192ebbe44p+0},
  {0x1.41b2f769cf0e0p-1, 0x1.0468a8ace4df6p+1},
  {0x1.e28c731eb6950p+0, 0x1.0468a8ace4df6p+1},
  {0x1.41b2f769cf0e0p+0, 0x1.1b6e192ebbe44p+0},
  {0x1.41b2f769cf0e0p+1, 0x1.1b6e192ebbe44p+0},
  {0x1.e28c731eb6950p+1, 0x1.1b6e192ebbe44p+0},
  {0x1.197c987c952c4p+2, 0x1.0468a8ace4df6p+1},
  {0x1.921fb54442d18p+1, 0x1.0468a8ace4df6p+1},
  {0x0.0p+0, 0x1.921fb54442d18p+1},
  {0x1.69e9565708efcp+2, 0x1.0468a8ace4df6p+1},
  {0x1.41b2f769cf0e0p+2, 0x1.1b6e192ebbe44p+0},
};
A5DEV_DATA double ORIGIN_INV_QUAT[12][4] = {
  {0x0.0p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0},
  {0x0.0p+0, -0x1.0d2ca0da1530dp-1, 0x0.0p+0, 0x1.b38880b4603e4p-1},
  {0x1.0000000000000p-1, -0x1.605a90c73ab79p-1, 0x0.0p+0, 0x1.0d2ca0da1530dp-1},
  {0x1.9e3779b97f4a8p-1, 0x1.0d2ca0da1530dp-2, 0x0.0p+0, 0x1.0d2ca0da1530dp-1},
  {0x1.0000000000000p-1, -0x1.4cb7bfb4961adp-3, 0x0.0p+0, 0x1.b38880b4603e4p-1},
  {0x1.3c6ef372fe94fp-2, 0x1.b38880b4603e4p-2, 0x0.0p+0, 0x1.b38880b4603e4p-1},
  {-0x1.3c6ef372fe94fp-2, 0x1.b38880b4603e4p-2, 0x0.0p+0, 0x1.b38880b4603e4p-1},
  {-0x1.9e3779b97f4a8p-1, 0x1.0d2ca0da1530dp-2, 0x0.0p+0, 0x1.0d2ca0da1530dp-1},
  {0x0.0p+0, 0x1.b38880b4603e4p-1, 0x0.0p+0, 0x1.0d2ca0da1530dp-1},
  {0x0.0p+0, 0x1.0000000000000p+0, 0x0.0p+0, 0x0.0p+0},
  {-0x1.0000000000000p-1, -0x1.605a90c73ab79p-1, 0x0.0p+0, 0x1.0d2ca0da1530dp-1},
  {-0x1.0000000000000p-1, -0x1.4cb7bfb4961adp-3, 0x0.0p+0, 0x1.b38880b4603e4p-1},
};
A5DEV_DATA double ORIGIN_ANGLE[12] = {
    0x0.0p+0, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1,
    0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1, 0x0.0p+0, 0x1.41b2f769cf0e0p-1, 0x1.41b2f769cf0e0p-1
};
A5DEV_DATA int ORIGIN_FIRST_QUINTANT[12] = {
    4, 2, 2, 0, 2, 4, 2, 1, 3, 0, 3, 0
};
// row-major [origin][quintant]
A5DEV_DATA int QUINTANT_SEGMENT[12][5] = {
  {3, 2, 1, 0, 4},
  {0, 1, 2, 3, 4},
  {0, 1, 2, 3, 4},
  {0, 1, 2, 3, 4},
  {4, 3, 2, 1, 0},
  {0, 1, 2, 3, 4},
  {4, 3, 2, 1, 0},
  {2, 1, 0, 4, 3},
  {0, 1, 2, 3, 4},
  {0, 1, 2, 3, 4},
  {0, 1, 2, 3, 4},
  {0, 4, 3, 2, 1},
};
A5DEV_DATA int QUINTANT_ORIENTATION[12][5] = {
  {2, 1, 4, 2, 3},
  {3, 2, 1, 0, 5},
  {3, 2, 1, 0, 5},
  {1, 0, 5, 3, 2},
  {4, 2, 3, 2, 1},
  {0, 5, 3, 2, 1},
  {4, 2, 3, 0, 1},
  {2, 3, 2, 1, 4},
  {5, 3, 2, 1, 0},
  {1, 0, 5, 3, 2},
  {5, 3, 2, 1, 0},
  {3, 0, 1, 4, 2},
};
A5DEV_DATA double FACE_TRIANGLES[2][10][3][2] = {
  {
    {{0x0.0p+0, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2}},
    {{0x0.0p+0, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2}, {0x1.8722191a02d62p-3, 0x1.2cf2304755a5ep-1}},
    {{0x0.0p+0, 0x0.0p+0}, {0x1.8722191a02d62p-3, 0x1.2cf2304755a5ep-1}, {-0x1.e3779b97f4a7ap-3, 0x1.73fd61d9df543p-1}},
    {{-0x0.0p+0, 0x0.0p+0}, {-0x1.e3779b97f4a7ap-3, 0x1.73fd61d9df544p-1}, {-0x1.0000000000000p-1, 0x1.73fd61d9df545p-2}},
    {{-0x0.0p+0, 0x0.0p+0}, {-0x1.0000000000000p-1, 0x1.73fd61d9df545p-2}, {-0x1.8722191a02d62p-1, 0x1.8000000000000p-53}},
    {{0x0.0p+0, -0x0.0p+0}, {-0x1.8722191a02d62p-1, 0x1.0000000000000p-54}, {-0x1.0000000000002p-1, -0x1.73fd61d9df542p-2}},
    {{0x0.0p+0, -0x0.0p+0}, {-0x1.0000000000002p-1, -0x1.73fd61d9df542p-2}, {-0x1.e3779b97f4a82p-3, -0x1.73fd61d9df542p-1}},
    {{0x0.0p+0, 0x0.0p+0}, {-0x1.e3779b97f4a81p-3, -0x1.73fd61d9df543p-1}, {0x1.8722191a02d5ep-3, -0x1.2cf2304755a5fp-1}},
    {{0x0.0p+0, 0x0.0p+0}, {0x1.8722191a02d5ep-3, -0x1.2cf2304755a5fp-1}, {0x1.3c6ef372fe94fp-1, -0x1.cbcdfd6997ef6p-2}},
    {{0x0.0p+0, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, -0x1.cbcdfd6997ef2p-2}, {0x1.3c6ef372fe950p-1, 0x0.0p+0}},
  },
  {
    {{0x1.3c6ef372fe950p+0, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2}, {0x1.3c6ef372fe950p-1, 0x0.0p+0}},
    {{0x1.8722191a02d62p-2, 0x1.2cf2304755a5ep+0}, {0x1.8722191a02d62p-3, 0x1.2cf2304755a5ep-1}, {0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2}},
    {{0x1.8722191a02d62p-2, 0x1.2cf2304755a5ep+0}, {-0x1.e3779b97f4a7ap-3, 0x1.73fd61d9df543p-1}, {0x1.8722191a02d62p-3, 0x1.2cf2304755a5ep-1}},
    {{-0x1.0000000000000p+0, 0x1.73fd61d9df545p-1}, {-0x1.0000000000000p-1, 0x1.73fd61d9df545p-2}, {-0x1.e3779b97f4a7ap-3, 0x1.73fd61d9df544p-1}},
    {{-0x1.0000000000000p+0, 0x1.73fd61d9df545p-1}, {-0x1.8722191a02d62p-1, 0x1.8000000000000p-53}, {-0x1.0000000000000p-1, 0x1.73fd61d9df545p-2}},
    {{-0x1.0000000000002p+0, -0x1.73fd61d9df542p-1}, {-0x1.0000000000002p-1, -0x1.73fd61d9df542p-2}, {-0x1.8722191a02d62p-1, 0x1.0000000000000p-54}},
    {{-0x1.0000000000002p+0, -0x1.73fd61d9df542p-1}, {-0x1.e3779b97f4a82p-3, -0x1.73fd61d9df542p-1}, {-0x1.0000000000002p-1, -0x1.73fd61d9df542p-2}},
    {{0x1.8722191a02d5ep-2, -0x1.2cf2304755a5fp+0}, {0x1.8722191a02d5ep-3, -0x1.2cf2304755a5fp-1}, {-0x1.e3779b97f4a81p-3, -0x1.73fd61d9df543p-1}},
    {{0x1.8722191a02d5ep-2, -0x1.2cf2304755a5fp+0}, {0x1.3c6ef372fe94fp-1, -0x1.cbcdfd6997ef6p-2}, {0x1.8722191a02d5ep-3, -0x1.2cf2304755a5fp-1}},
    {{0x1.3c6ef372fe950p+0, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, 0x0.0p+0}, {0x1.3c6ef372fe950p-1, -0x1.cbcdfd6997ef2p-2}},
  },
};
A5DEV_DATA double SPHERICAL_TRIANGLES[2][12][10][3][3] = {
  {
    {
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}},
    },
    {
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}},
    },
    {
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}},
    },
    {
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}},
    },
    {
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}},
    },
    {
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}},
    },
    {
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}},
    },
    {
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}},
    },
    {
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}},
    },
    {
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}},
    },
    {
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}},
    },
    {
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}},
    },
  },
  {
    {
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
    },
    {
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.0d2ca0da1530ep-1, 0x0.0p+0, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
    },
    {
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.e6f0e13445500p-1, 0x1.3c6ef372fe951p-2, 0x0.0p+0}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
    },
    {
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da1530ap-2, 0x1.9e3779b97f4a8p-1, -0x1.0d2ca0da1530dp-1}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
    },
    {
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}, {0x1.36d0d489e25eap-2, 0x1.de4bd6e524e1fp-1, -0x1.80307ba95e820p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.ffffffffffffep-56, 0x1.0000000000000p+0, 0x0.0p+0}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961b0p-3, 0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}, {0x1.f6e9125e919f6p-2, 0x1.6d62c51843605p-2, 0x1.96dcf37439ff1p-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}, {0x1.605a90c73ab78p-1, 0x1.0000000000002p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.2cf2304755a5ep-1, 0x1.9e3779b97f4aap-1, 0x0.0p+0}, {0x1.96dcf37439ff0p-1, 0x1.279a74590331cp-1, 0x1.80307ba95e81ep-3}},
    },
    {
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, 0x1.de4bd6e524e20p-1, 0x1.80307ba95e810p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.2cf2304755a5fp-1, 0x1.9e3779b97f4a8p-1, 0x0.0p+0}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e5p-2, 0x1.3c6ef372fe952p-2, 0x1.b38880b4603e4p-1}},
      {{0x1.1b06d1d200915p-2, 0x1.b38880b4603e6p-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15312p-2, 0x1.9e3779b97f4a9p-1, 0x1.0d2ca0da1530dp-1}, {-0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
    },
    {
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}, {-0x1.36d0d489e25e9p-1, 0x1.56d97e7fd4fecp-54, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.b38880b4603e6p-1, -0x1.2000000000001p-52, 0x1.0d2ca0da1530ep-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, 0x1.b38880b4603e4p-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
    },
    {
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a9p-1, 0x0.0p+0}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
    },
    {
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}, {-0x1.96dcf37439feep-1, 0x1.279a74590331dp-1, -0x1.80307ba95e822p-3}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.605a90c73ab79p-1, 0x1.fffffffffffffp-2, -0x1.0d2ca0da1530fp-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}, {-0x1.605a90c73ab7ap-1, -0x1.ffffffffffffep-2, -0x1.0d2ca0da1530ep-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}, {-0x1.96dcf37439ff2p-1, -0x1.279a74590331cp-1, -0x1.80307ba95e812p-3}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}, {-0x1.e6f0e13445500p-1, -0x1.3c6ef372fe94dp-2, 0x1.0000000000001p-53}},
      {{-0x1.727c9716ffb76p-1, 0x1.0d2ca0da1530fp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94fp-2, 0x0.0p+0}, {-0x1.f6e9125e919f8p-1, 0x1.2000000000001p-54, 0x1.80307ba95e81ep-3}},
    },
    {
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}, {-0x1.f6e9125e919f4p-2, 0x1.6d62c51843606p-2, -0x1.96dcf37439ff2p-1}},
      {{-0x1.1b06d1d200912p-2, 0x1.b38880b4603e5p-1, -0x1.c9f25c5bfedd9p-2}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {-0x1.4cb7bfb4961a9p-3, 0x1.ffffffffffffep-2, -0x1.b38880b4603e5p-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}, {0x1.80307ba95e818p-3, 0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e2p-2, 0x1.3c6ef372fe94cp-2, -0x1.b38880b4603e6p-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}, {-0x1.4cb7bfb4961acp-3, -0x1.ffffffffffffcp-2, -0x1.b38880b4603e6p-1}},
      {{-0x1.c9f25c5bfeddbp-1, 0x1.f924f9f58fd99p-54, -0x1.c9f25c5bfeddbp-2}, {-0x1.0d2ca0da1530ep-1, 0x1.28ea9c91dfea8p-54, -0x1.b38880b4603e4p-1}, {-0x1.f6e9125e919f8p-2, -0x1.6d62c51843606p-2, -0x1.96dcf37439ff1p-1}},
    },
    {
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}, {0x1.f6e9125e919f8p-1, -0x1.56d97e7fd4fecp-53, -0x1.80307ba95e812p-3}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.e6f0e13445500p-1, -0x1.3c6ef372fe954p-2, 0x1.0000000000001p-54}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
      {{0x1.1b06d1d200910p-2, -0x1.b38880b4603e5p-1, 0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}, {0x1.0d2ca0da15310p-2, -0x1.9e3779b97f4a7p-1, -0x1.0d2ca0da15310p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}, {0x1.80307ba95e813p-3, -0x1.279a74590331cp-1, -0x1.96dcf37439ff0p-1}},
      {{0x1.1a62633145c07p-53, 0x0.0p+0, -0x1.0000000000000p+0}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}, {0x1.b38880b4603e6p-2, -0x1.3c6ef372fe950p-2, -0x1.b38880b4603e4p-1}},
      {{0x1.727c9716ffb77p-1, 0x1.0d2ca0da1530ep-1, -0x1.c9f25c5bfeddbp-2}, {0x1.b38880b4603e6p-1, -0x1.c000000000002p-53, -0x1.0d2ca0da1530dp-1}, {0x1.36d0d489e25ebp-1, -0x1.0000000000000p-54, -0x1.96dcf37439fefp-1}},
    },
    {
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}, {0x1.f6e9125e919f5p-2, -0x1.6d62c51843608p-2, 0x1.96dcf37439ff1p-1}},
      {{0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}, {0x1.4cb7bfb4961acp-3, -0x1.0000000000001p-1, 0x1.b38880b4603e4p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}, {-0x1.80307ba95e81cp-3, -0x1.279a74590331cp-1, 0x1.96dcf37439ff1p-1}},
      {{-0x1.727c9716ffb77p-1, -0x1.0d2ca0da1530dp-1, 0x1.c9f25c5bfedddp-2}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}, {-0x1.0d2ca0da15309p-2, -0x1.9e3779b97f4aap-1, 0x1.0d2ca0da1530ep-1}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}, {-0x1.36d0d489e25ecp-2, -0x1.de4bd6e524e20p-1, 0x1.80307ba95e81ep-3}},
      {{-0x1.1b06d1d200916p-2, -0x1.b38880b4603e6p-1, -0x1.c9f25c5bfeddbp-2}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}, {0x1.8000000000000p-54, -0x1.0000000000000p+0, 0x0.0p+0}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}, {0x1.36d0d489e25e9p-2, -0x1.de4bd6e524e20p-1, -0x1.80307ba95e828p-3}},
      {{0x1.727c9716ffb75p-1, -0x1.0d2ca0da1530fp-1, -0x1.c9f25c5bfedd9p-2}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}, {0x1.2cf2304755a5ep-1, -0x1.9e3779b97f4a8p-1, 0x1.0000000000000p-52}},
      {{0x1.c9f25c5bfedd9p-1, 0x0.0p+0, 0x1.c9f25c5bfeddbp-2}, {0x1.605a90c73ab78p-1, -0x1.0000000000001p-1, 0x1.0d2ca0da1530ep-1}, {0x1.96dcf37439ff0p-1, -0x1.279a74590331cp-1, 0x1.80307ba95e822p-3}},
    },
  },
};
A5DEV_DATA double AREA_ABC = 0x1.acee9f37bebd5p-4;
A5DEV_DATA double VOLUME_ABC = 0x1.80307ba95e81ap-3;
// row-major basis entries B00,B01,B10,B11 and inverse in the same order
A5DEV_DATA double BASIS_M[4] = {0x1.3c6ef372fe950p-1, 0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2, -0x1.cbcdfd6997ef2p-2};
A5DEV_DATA double BASIS_INV_M[4] = {0x1.9e3779b97f4a8p-1, 0x1.1d0f6890b56b6p+0, 0x1.9e3779b97f4a8p-1, -0x1.1d0f6890b56b6p+0};
A5DEV_DATA double FLAVOR_PENTAGONS[4][10] = {
  {0x0.0p+0, 0x0.0p+0, 0x1.985582911027fp-3, 0x1.806c7b268cd17p-2, 0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2, 0x1.a2845417429f0p-1, 0x1.2d86090c2c774p-4, 0x1.acb3259d7515fp-2, -0x1.2d86090c2c76ep-4},
  {-0x0.0p+0, -0x0.0p+0, -0x1.985582911027fp-3, -0x1.806c7b268cd17p-2, -0x1.3c6ef372fe950p-1, -0x1.cbcdfd6997ef2p-2, -0x1.a2845417429f0p-1, -0x1.2d86090c2c774p-4, -0x1.acb3259d7515fp-2, 0x1.2d86090c2c76ep-4},
  {0x1.acb3259d7515fp-2, 0x1.2d86090c2c76ep-4, 0x1.a2845417429f0p-1, -0x1.2d86090c2c774p-4, 0x1.3c6ef372fe950p-1, -0x1.cbcdfd6997ef2p-2, 0x1.985582911027fp-3, -0x1.806c7b268cd17p-2, 0x0.0p+0, -0x0.0p+0},
  {-0x1.acb3259d7515fp-2, -0x1.2d86090c2c76ep-4, -0x1.a2845417429f0p-1, 0x1.2d86090c2c774p-4, -0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2, -0x1.985582911027fp-3, 0x1.806c7b268cd17p-2, -0x0.0p+0, 0x0.0p+0},
};
A5DEV_DATA int CURVE_CHILD_TOKEN[56] = {
    4, 5, 0, 1, 1, 4, 5, 0, 4, 6, 3, 8, 12, 5,
    2, 8, 4, 11, 1, 1, 4, 5, 2, 8, 8, 7, 12, 5,
    8, 7, 12, 11, 7, 12, 11, 8, 1, 10, 13, 11, 1, 9,
    12, 5, 8, 8, 4, 11, 1, 9, 12, 11, 12, 5, 0, 1
};
A5DEV_DATA int CURVE_CHILD_FLIP[56] = {
    0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0,
    0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0
};
A5DEV_DATA double CURVE_CHILD_OFF_A[56] = {
    0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+4, 0x0.0p+0, 0x0.0p+0, -0x1.0000000000000p+3,
    -0x1.0000000000000p+3, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.8000000000000p+3, 0x1.0000000000000p+4, 0x0.0p+0, 0x0.0p+0,
    0x0.0p+0, -0x1.0000000000000p+3, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+4, 0x1.0000000000000p+4, 0x0.0p+0,
    0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0, 0x0.0p+0, -0x1.0000000000000p+3, -0x1.0000000000000p+3,
    0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+3,
    0x0.0p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0,
    -0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+3, 0x0.0p+0,
    0x0.0p+0, -0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0, 0x0.0p+0, -0x1.0000000000000p+3
};
A5DEV_DATA double CURVE_CHILD_OFF_B[56] = {
    0x0.0p+0, -0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.8000000000000p+3,
    0x1.0000000000000p+4, 0x0.0p+0, -0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x0.0p+0, -0x1.0000000000000p+2,
    -0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0, -0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0,
    -0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+2,
    0x0.0p+0, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+2, 0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+2,
    0x1.0000000000000p+3, 0x0.0p+0, -0x1.0000000000000p+3, -0x1.8000000000000p+3, -0x1.8000000000000p+3, 0x0.0p+0, 0x1.0000000000000p+3,
    0x1.0000000000000p+4, 0x1.8000000000000p+3, 0x0.0p+0, -0x1.0000000000000p+3, 0x0.0p+0, -0x1.0000000000000p+2, 0x0.0p+0,
    -0x1.0000000000000p+3, 0x0.0p+0, -0x1.0000000000000p+2, 0x0.0p+0, -0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+3
};
A5DEV_DATA double CURVE_LEAF_SUM[224] = {
    0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+4, -0x1.0000000000000p+3, 0x1.4000000000000p+4, -0x1.0000000000000p+4, 0x1.4000000000000p+4,
    -0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.0000000000000p+4, 0x1.0000000000000p+3, -0x1.4000000000000p+4, 0x1.0000000000000p+4,
    -0x1.4000000000000p+4, 0x1.0000000000000p+2, -0x1.0000000000000p+2, 0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x1.0000000000000p+4, -0x1.0000000000000p+4,
    0x1.4000000000000p+4, -0x1.0000000000000p+2, 0x1.4000000000000p+4, 0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+3, -0x1.0000000000000p+4,
    0x1.0000000000000p+4, -0x1.4000000000000p+4, 0x1.0000000000000p+2, -0x1.4000000000000p+4, 0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+4,
    -0x1.0000000000000p+3, 0x1.4000000000000p+4, -0x1.0000000000000p+2, 0x1.4000000000000p+4, -0x1.0000000000000p+4, -0x1.0000000000000p+3, 0x1.0000000000000p+2,
    -0x1.0000000000000p+4, 0x1.0000000000000p+3, -0x1.4000000000000p+4, 0x1.0000000000000p+2, -0x1.4000000000000p+4, 0x1.0000000000000p+4, -0x1.0000000000000p+2,
    -0x1.0000000000000p+2, 0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x1.0000000000000p+2,
    0x1.0000000000000p+2, 0x1.0000000000000p+2, -0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+3,
    -0x1.0000000000000p+2, 0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+4, -0x1.0000000000000p+3, 0x1.4000000000000p+4, -0x1.0000000000000p+2,
    0x1.c000000000000p+4, -0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.0000000000000p+4, 0x1.0000000000000p+3, -0x1.4000000000000p+4,
    0x1.0000000000000p+2, -0x1.c000000000000p+4, 0x1.0000000000000p+3, 0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+4, -0x1.0000000000000p+3,
    0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.0000000000000p+4,
    0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+2,
    -0x1.0000000000000p+2, 0x1.0000000000000p+3, -0x1.0000000000000p+4, 0x1.0000000000000p+3, -0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.0000000000000p+2,
    -0x1.0000000000000p+2, 0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+4, -0x1.0000000000000p+3, 0x1.0000000000000p+3, -0x1.0000000000000p+2,
    0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+4, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+4,
    0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+4, -0x1.0000000000000p+3, -0x1.0000000000000p+3,
    -0x1.0000000000000p+4, -0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p+4, 0x1.0000000000000p+2, 0x1.0000000000000p+3,
    0x1.0000000000000p+3, 0x1.0000000000000p+2, 0x1.0000000000000p+4, -0x1.0000000000000p+2, -0x1.0000000000000p+2, -0x1.0000000000000p+4, -0x1.0000000000000p+2,
    -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+2, -0x1.0000000000000p+4, 0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+2,
    -0x1.4000000000000p+4, 0x1.0000000000000p+3, -0x1.0000000000000p+4, 0x1.0000000000000p+4, -0x1.4000000000000p+4, -0x1.0000000000000p+2, 0x1.0000000000000p+3,
    -0x1.0000000000000p+2, 0x1.4000000000000p+4, -0x1.0000000000000p+3, 0x1.0000000000000p+4, -0x1.0000000000000p+4, 0x1.4000000000000p+4, -0x1.0000000000000p+2,
    0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.4000000000000p+4, -0x1.0000000000000p+4, 0x1.4000000000000p+4, -0x1.0000000000000p+3, 0x1.0000000000000p+4,
    0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.4000000000000p+4, 0x1.0000000000000p+4, -0x1.4000000000000p+4, 0x1.0000000000000p+3,
    -0x1.0000000000000p+4, -0x1.0000000000000p+2, -0x1.0000000000000p+2, 0x1.0000000000000p+2, -0x1.0000000000000p+3, 0x1.0000000000000p+3, -0x1.0000000000000p+2,
    0x1.0000000000000p+4, -0x1.0000000000000p+3, 0x1.0000000000000p+2, 0x1.0000000000000p+2, -0x1.0000000000000p+2, 0x1.0000000000000p+3, -0x1.0000000000000p+3,
    0x1.0000000000000p+2, -0x1.0000000000000p+4, 0x1.0000000000000p+3, 0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+2, -0x1.0000000000000p+2,
    -0x1.0000000000000p+4, -0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x1.0000000000000p+2,
    0x1.0000000000000p+2, 0x1.0000000000000p+4, 0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x1.0000000000000p+3, -0x1.0000000000000p+2, -0x1.0000000000000p+2,
    0x1.0000000000000p+2, -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+3, -0x1.0000000000000p+4, -0x1.0000000000000p+2, 0x1.0000000000000p+2,
    0x1.0000000000000p+2, -0x1.0000000000000p+2, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+3, 0x1.0000000000000p+4, 0x1.0000000000000p+2
};
A5DEV_DATA int CURVE_LEAF_FLAVOR[112] = {
    0, 1, 2, 2, 1, 0, 3, 3, 2, 1, 0, 2, 3, 0, 1, 3, 0, 1, 2, 2, 1, 0, 3, 3, 0, 1, 3, 3,
    1, 0, 2, 2, 0, 1, 2, 3, 1, 0, 3, 2, 0, 1, 3, 2, 1, 0, 2, 3, 3, 2, 0, 1, 2, 3, 1, 0,
    3, 3, 0, 1, 2, 2, 1, 0, 3, 1, 0, 3, 2, 0, 1, 2, 3, 3, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1,
    3, 3, 1, 0, 2, 3, 0, 1, 3, 2, 1, 0, 3, 2, 0, 1, 2, 3, 1, 0, 0, 1, 3, 2, 1, 0, 2, 3
};
A5DEV_DATA double CURVE_CLASS_SEP[252] = {
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.b000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.b000000000000p+9,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x0.0p+0,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x0.0p+0,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x1.8000000000000p+4, -0x0.0p+0, -0x1.2000000000000p+10,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x0.0p+0, -0x1.2000000000000p+10,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, 0x0.0p+0,
    -0x1.8000000000000p+4, -0x0.0p+0, 0x0.0p+0,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, 0x0.0p+0,
    0x1.8000000000000p+4, -0x0.0p+0, -0x0.0p+0,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x0.0p+0, 0x0.0p+0,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, -0x0.0p+0,
    0x0.0p+0, -0x1.8000000000000p+4, 0x1.2000000000000p+8,
    0x1.8000000000000p+4, -0x0.0p+0, -0x0.0p+0,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, -0x0.0p+0,
    0x0.0p+0, 0x1.8000000000000p+4, 0x1.2000000000000p+8,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, 0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, 0x1.2000000000000p+8,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.b000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.b000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, 0x1.b000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, 0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, 0x1.b000000000000p+9,
    0x1.8000000000000p+4, -0x0.0p+0, -0x0.0p+0,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, -0x0.0p+0,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x0.0p+0, 0x0.0p+0,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, -0x0.0p+0,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x0.0p+0, 0x0.0p+0,
    -0x1.8000000000000p+4, -0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x1.8000000000000p+4, -0x0.0p+0, -0x0.0p+0,
    0x1.8000000000000p+4, 0x1.8000000000000p+4, -0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8,
    -0x1.8000000000000p+3, -0x1.8000000000000p+3, -0x1.2000000000000p+8,
    -0x1.8000000000000p+4, -0x0.0p+0, -0x1.2000000000000p+9,
    0x0.0p+0, -0x1.8000000000000p+4, -0x1.2000000000000p+8,
    0x1.8000000000000p+3, 0x1.8000000000000p+3, -0x1.2000000000000p+8,
    0x1.8000000000000p+4, -0x0.0p+0, -0x1.2000000000000p+9,
    0x0.0p+0, 0x1.8000000000000p+4, -0x1.2000000000000p+8
};
A5DEV_DATA int CURVE_CLASS_LUT[224] = {
    0, 3, 1, 3, 0, 3, 2, 3, 0, 3, 1, 3, 0, 3, 2, 3,
    0, 1, 0, 3, 0, 2, 0, 3, 0, 1, 0, 3, 0, 2, 0, 3,
    0, 2, 1, 2, 0, 2, 3, 2, 0, 2, 1, 2, 0, 2, 3, 2,
    0, 2, 1, 2, 3, 2, 1, 2, 0, 2, 1, 2, 3, 2, 1, 2,
    0, 2, 0, 3, 1, 2, 1, 3, 0, 2, 0, 3, 1, 2, 1, 3,
    0, 2, 0, 3, 1, 2, 1, 3, 0, 2, 0, 3, 1, 2, 1, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3,
    0, 2, 0, 3, 1, 2, 1, 3, 0, 2, 0, 3, 1, 2, 1, 3
};
// END generated exact constants

// Additional exact constants needed only by the inverse (cell -> boundary) chain.
A5DEV_DATA double ALPHA_TRANSFORM[6] = {
  0x1.e2913b3465f54p-2, 0x1.d9c4405a301f2p-52, -0x1.4c1934b00dbfcp-1,
  0x1.63800d170abbcp-1, -0x1.9a7f0baf0f1ccp-2, -0x1.d9c4405a301f2p-52
};
A5DEV_DATA double ADOTB_EVEN = 0x1.b38880b4603e4p-1;
A5DEV_DATA double ADOTC_MIRROR = 0x1.96dcf37439ff1p-1;
A5DEV_DATA double GEODETIC_TO_AUTHALIC_COEF[6] = {
  -0x1.257f6a0d50af0p-9, 0x1.1dffd081a495cp-19, -0x1.5fbddfed02cadp-29,
  0x1.da502067601d9p-39, -0x1.5055038aa310cp-48, 0x1.ec85d69dde707p-58
};
A5DEV_DATA double AUTHALIC_TO_GEODETIC_COEF[6] = {
  0x1.257f62d106291p-9, 0x1.82f9ec17cd9c4p-19, 0x1.5d85bdd44ab56p-28,
  0x1.66f1c1c0b0bffp-37, 0x1.8abf496e6478dp-46, 0x1.c6911c632c55ap-55
};
A5DEV_DATA double QUINTANT_ROTATIONS[5][2][2] = {
  {{0x1.0000000000000p+0, -0x0.0p+0}, {0x0.0p+0, 0x1.0000000000000p+0}},
  {{0x1.3c6ef372fe950p-2, -0x1.e6f0e134454ffp-1}, {0x1.e6f0e134454ffp-1, 0x1.3c6ef372fe950p-2}},
  {{-0x1.9e3779b97f4a7p-1, -0x1.2cf2304755a5fp-1}, {0x1.2cf2304755a5fp-1, -0x1.9e3779b97f4a7p-1}},
  {{-0x1.9e3779b97f4a8p-1, 0x1.2cf2304755a5dp-1}, {-0x1.2cf2304755a5dp-1, -0x1.9e3779b97f4a8p-1}},
  {{0x1.3c6ef372fe94cp-2, 0x1.e6f0e13445500p-1}, {-0x1.e6f0e13445500p-1, 0x1.3c6ef372fe94cp-2}},
};
// get_face_vertices() after PentagonShape winding normalization.
A5DEV_DATA double FACE_VERTICES[5][2] = {
  {0x1.3c6ef372fe94fp-1, -0x1.cbcdfd6997ef6p-2},
  {-0x1.e3779b97f4a82p-3, -0x1.73fd61d9df542p-1},
  {-0x1.8722191a02d62p-1, 0x1.8000000000000p-53},
  {-0x1.e3779b97f4a7ap-3, 0x1.73fd61d9df543p-1},
  {0x1.3c6ef372fe950p-1, 0x1.cbcdfd6997ef2p-2}
};
A5DEV_DATA double RAD_TO_DEG = 0x1.ca5dc1a63c1f8p+5;

// ---------------- inverse-chain helpers ----------------

// Keep sine and cosine calls independent. Some optimizing host compilers otherwise
// merge adjacent sin(x)/cos(x) into a sincos library call; that is a good optimization
// but not bit-identical to the Python reference, which invokes sin and cos separately.
// Separate volatile materializations make the inputs non-provable-identical without
// changing their values, and are legal in CUDA device code.
A5DEV_HD inline double ref_sin(double x) {
  volatile double xv = x;
  return std::sin(xv);
}
A5DEV_HD inline double ref_cos(double x) {
  volatile double xv = x;
  return std::cos(xv);
}

A5DEV_HD inline double dot3(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

A5DEV_HD inline double len3(const Vec3& a) {
  return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

A5DEV_HD inline Vec3 to_cartesian(Vec2 spherical) {
  const double theta = spherical.x, phi = spherical.y;
  return {ref_sin(phi) * ref_cos(theta),
          ref_sin(phi) * ref_sin(theta),
          ref_cos(phi)};
}

A5DEV_HD inline Vec2 to_spherical(const Vec3& v) {
  const double theta = std::atan2(v.y, v.x);
  const double rxy = std::sqrt(v.x * v.x + v.y * v.y);
  const double phi = std::atan2(rxy, v.z);
  return {theta, phi};
}

A5DEV_HD inline double apply_authalic_coefficients(double phi, const double C[6]) {
  const double sin_phi = ref_sin(phi);
  const double cos_phi = ref_cos(phi);
  const double X = 2 * (cos_phi - sin_phi) * (cos_phi + sin_phi);
  double u0 = X * C[5] + C[4];
  double u1 = X * u0 + C[3];
  u0 = X * u1 - u0 + C[2];
  u1 = X * u0 - u1 + C[1];
  u0 = X * u1 - u0 + C[0];
  return phi + 2 * sin_phi * cos_phi * u0;
}

A5DEV_HD inline double authalic_to_geodetic(double phi) {
  return apply_authalic_coefficients(phi, AUTHALIC_TO_GEODETIC_COEF);
}
A5DEV_HD inline double geodetic_to_authalic(double phi) {
  return apply_authalic_coefficients(phi, GEODETIC_TO_AUTHALIC_COEF);
}

A5DEV_HD inline double py_round(double x) { return std::nearbyint(x); }

A5DEV_HD inline double normalize_gamma(double gamma) {
  const double segment = gamma / TWO_PI_OVER_5;
  const double s_center = py_round(segment);
  const double s_offset = segment - s_center;
  return s_offset * TWO_PI_OVER_5;
}

A5DEV_HD inline int positive_mod10(int x) {
  int r = x % 10;
  return r < 0 ? r + 10 : r;
}

// Python floating-point `%` with a positive divisor. Boundary theta values are
// already near principal range, so this loop-free form is sufficient and exact.
A5DEV_HD inline double py_mod_positive(double x, double y) {
  return x - std::floor(x / y) * y;
}

A5DEV_HD inline double normalize_longitude(double lon) {
  return py_mod_positive(py_mod_positive(lon + 180.0, 360.0) + 360.0, 360.0) - 180.0;
}

A5DEV_HD inline Vec2 to_lonlat(Vec2 spherical) {
  const double longitude = normalize_longitude(spherical.x * RAD_TO_DEG - LONGITUDE_OFFSET_DEG);
  const double authalic_lat = PI / 2 - spherical.y;
  const double geodetic_lat = authalic_to_geodetic(authalic_lat);
  return {longitude, geodetic_lat * RAD_TO_DEG};
}

A5DEV_HD inline Vec2 from_lonlat_spherical(double lon_deg, double lat_deg) {
  const double theta = (lon_deg + LONGITUDE_OFFSET_DEG) * DEG_TO_RAD;
  const double geodetic_lat = lat_deg * DEG_TO_RAD;
  const double authalic_lat = geodetic_to_authalic(geodetic_lat);
  return {theta, PI / 2 - authalic_lat};
}

A5DEV_HD inline void face_to_barycentric(Vec2 p, const double tri[3][2], double b[3]) {
  const double d31x = tri[0][0] - tri[2][0];
  const double d31y = tri[0][1] - tri[2][1];
  const double d23x = tri[2][0] - tri[1][0];
  const double d23y = tri[2][1] - tri[1][1];
  const double d3px = p.x - tri[2][0];
  const double d3py = p.y - tri[2][1];
  const double det = d23x * d31y - d23y * d31x;
  const double b0 = (d23x * d3py - d23y * d3px) / det;
  const double b1 = (d31x * d3py - d31y * d3px) / det;
  b[0] = b0;
  b[1] = b1;
  b[2] = 1 - (b0 + b1);
}

A5DEV_HD inline Vec3 equal_area_inverse(Vec2 face_point, const double ftri[3][2], const double stri[3][3]) {
  const Vec3 A{stri[0][0], stri[0][1], stri[0][2]};
  const Vec3 B{stri[1][0], stri[1][1], stri[1][2]};
  const Vec3 C{stri[2][0], stri[2][1], stri[2][2]};
  double b[3];
  face_to_barycentric(face_point, ftri, b);

  const double threshold = 1 - 1e-14;
  if (b[0] > threshold) return A;
  if (b[1] > threshold) return B;
  if (b[2] > threshold) return C;

  const double face_adotb = dot3(A, B);
  const bool odd = std::fabs(face_adotb - ADOTB_EVEN) > std::fabs(face_adotb - ADOTC_MIRROR);
  const Vec3 B_n = odd ? C : B;
  const Vec3 C_n = odd ? B : C;
  const double b2 = odd ? b[1] : b[2];

  const double rho = 1 - b[0];
  const double alpha = (b2 / rho) * AREA_ABC;
  const double cos_a = ref_cos(alpha);
  const double sin_a = ref_sin(alpha);
  const double weight_b = ALPHA_TRANSFORM[0] * cos_a + ALPHA_TRANSFORM[2] * sin_a + ALPHA_TRANSFORM[4];
  const double weight_c = ALPHA_TRANSFORM[1] * cos_a + ALPHA_TRANSFORM[3] * sin_a + ALPHA_TRANSFORM[5];

  Vec3 P{B_n.x * weight_b, B_n.y * weight_b, B_n.z * weight_b};
  P.x += C_n.x * weight_c;
  P.y += C_n.y * weight_c;
  P.z += C_n.z * weight_c;
  const double len_sq = P.x * P.x + P.y * P.y + P.z * P.z;
  if (len_sq > 0) {
    const double inv_len = 1.0 / std::sqrt(len_sq);
    P.x *= inv_len;
    P.y *= inv_len;
    P.z *= inv_len;
  } else {
    P.x = 0; P.y = 0; P.z = 0;
  }

  const double s = dot3(A, P);
  const double t = 1 + rho * rho * (s - 1);
  const double weight_p = rho * std::sqrt((1 + t) / (1 + s));
  const double weight_a = t - s * weight_p;
  Vec3 out{A.x * weight_a, A.y * weight_a, A.z * weight_a};
  out.x += P.x * weight_p;
  out.y += P.y * weight_p;
  out.z += P.z * weight_p;
  return out;
}

A5DEV_HD inline Vec2 dodecahedron_inverse(Vec2 face, int origin_id) {
  const double rho = std::sqrt(face.x * face.x + face.y * face.y);
  const double gamma = std::atan2(face.y, face.x);
  const int ft_index = positive_mod10(static_cast<int>(std::floor(gamma / PI_OVER_5)) + 10);
  const double beta = normalize_gamma(gamma);
  const bool reflected = rho * ref_cos(beta) > DISTANCE_TO_EDGE;
  const Vec3 unprojected = equal_area_inverse(face,
      FACE_TRIANGLES[reflected ? 1 : 0][ft_index],
      SPHERICAL_TRIANGLES[reflected ? 1 : 0][origin_id][ft_index]);
  return to_spherical(unprojected);
}

// ---------- serialization inverse ----------

A5DEV_HD inline int trailing_zero_bit(u64 x) {
  if (x == 0) return -1;
  int n = 0;
  while ((x & 1) == 0) { x >>= 1; ++n; }
  return n;
}

A5DEV_HD inline int get_resolution(u64 index) {
  if (index == 0) return -1;
  const int bit = trailing_zero_bit(index);
  if (bit == 57) return 0;
  if (bit == 56) return 1;
  if (bit <= 4 && (bit & 1) == 0) return A5_MAX_RESOLUTION;
  return (59 - bit) >> 1;
}

A5DEV_HD inline bool is_valid_cell(u64 cell) {
  if (cell == 0) return true;
  const int bit = trailing_zero_bit(cell);
  if (bit < 56) {
    if ((bit & 1) != 0) return cell < A5_WORLD_SLOTS;
    return bit <= 4;
  }
  const u64 top = cell >> A5_QUINTANT_SHIFT;
  return (bit == 57 && top < 12) || (bit == 56 && top < 60);
}

A5DEV_HD inline bool is_compaction_marker(u64 value) {
  const u64 prefix = u64(60) << A5_QUINTANT_SHIFT;
  const u64 end = u64(61) << A5_QUINTANT_SHIFT;
  return prefix <= value && value < end &&
         (value & 0x7f) == 0x40 &&
         ((value >> 48) & 0xff) <= u64(A5_MAX_RESOLUTION);
}

struct BoundaryCellParts {
  int origin_id;
  int segment;
  int resolution;
  u64 S;
};

A5DEV_HD inline bool deserialize_cell(u64 index, BoundaryCellParts& out) {
  if (!is_valid_cell(index) || index == 0 || is_compaction_marker(index)) return false;
  const int resolution = get_resolution(index);
  u64 slot;
  if (resolution == 30) {
    if (index & 1) slot = ((index >> 59) << A5_QUINTANT_SHIFT) | ((index >> 1) & A5_S_MASK);
    else if (index & 4) slot = (((index >> 61) + 32) << A5_QUINTANT_SHIFT) | ((index >> 3) & A5_S_MASK);
    else slot = (((index >> 63) + 40) << A5_QUINTANT_SHIFT) | ((index >> 5) & A5_S_MASK);
  } else if (resolution == 0) {
    slot = (u64(5) * (index >> A5_QUINTANT_SHIFT)) << A5_QUINTANT_SHIFT;
  } else if (resolution == 1) {
    slot = (index >> A5_QUINTANT_SHIFT) << A5_QUINTANT_SHIFT;
  } else {
    const u64 tag = index & (u64(0) - index);
    slot = index - tag;
  }
  const int quintant_global = static_cast<int>(slot >> A5_QUINTANT_SHIFT);
  const int origin_id = quintant_global / 5;
  out.origin_id = origin_id;
  out.resolution = resolution;
  if (resolution == 0) {
    out.segment = 0;
    out.S = 0;
    return true;
  }
  out.segment = (quintant_global + ORIGIN_FIRST_QUINTANT[origin_id]) % 5;
  if (resolution < A5_FIRST_CURVE_RESOLUTION) {
    out.S = 0;
  } else {
    const int shift = 60 - 2 * resolution;
    out.S = (slot & A5_S_MASK) >> shift;
  }
  return true;
}

// ---------- forward L-system decode: curve position s -> triple + flavor ----------

A5DEV_HD inline i64 floor_div_i64(i64 a, i64 b) {
  // b positive. C++ division truncates; Python uses floor division.
  const i64 q = a / b;
  return (a % b != 0 && a < 0) ? q - 1 : q;
}

A5DEV_HD inline int positive_mod3_i64(i64 x) {
  int r = static_cast<int>(x % 3);
  return r < 0 ? r + 3 : r;
}

A5DEV_HD inline bool ab_to_triple(double sum_a_d, double sum_b_d, Triple& out) {
  const i64 sa = static_cast<i64>(py_round(sum_a_d));
  const i64 sb = static_cast<i64>(py_round(sum_b_d));
  if ((2 * sa + sb) % 12 != 0 || sb % 4 != 0) return false;
  const int parity = positive_mod3_i64(-floor_div_i64(sb + 4, 4));
  const i64 x = floor_div_i64(floor_div_i64(sb + 4, 4) + parity, 3);
  const i64 r = parity - x;
  const i64 yz = floor_div_i64(2 * sa + sb - 12, 12);
  out.x = static_cast<int>(x);
  out.y = static_cast<int>(floor_div_i64(r + yz, 2));
  out.z = static_cast<int>(floor_div_i64(r - yz, 2));
  return true;
}

A5DEV_HD inline void orientation_params(int orientation, int& axiom, bool& reverse, bool& is_b) {
  // Orientation indexes match gen_tables.py: uv,vu,uw,wu,vw,wv = 0..5.
  // A,A,C,C,B,B in sorted motif order; written as immediate constants so no
  // static local storage is needed in CUDA device code.
  axiom = (orientation <= 1) ? 0 : ((orientation <= 3) ? 2 : 1);
  reverse = (orientation == 1 || orientation == 3 || orientation == 4);
  is_b = (orientation >= 4);
}

A5DEV_HD inline bool s_to_cell_geometry(u64 s, int curve_level, int orientation, Triple& triple, int& flavor) {
  if (curve_level == 0) {
    triple = {0, 0, 0};
    flavor = 2;
    return true;
  }
  int axiom;
  bool reverse, is_b;
  orientation_params(orientation, axiom, reverse, is_b);
  const u64 ncells = u64(1) << (2 * curve_level);
  const u64 s_axiom = reverse ? (ncells - 1 - s) : s;

  int motif = axiom;
  int flip = 0;
  double pos_a = 0.0;
  double pos_b = 0.0;
  for (int level = curve_level; level > 1; --level) {
    const int idx = level - 1;
    const int d = static_cast<int>((s_axiom >> (idx * 2)) & 3);
    const int ci = motif * 4 + d;
    const double mag = static_cast<double>(u64(1) << (level - 2));
    const double scale = flip ? -mag : mag;
    pos_a += CURVE_CHILD_OFF_A[ci] * scale;
    pos_b += CURVE_CHILD_OFF_B[ci] * scale;
    flip ^= CURVE_CHILD_FLIP[ci];
    motif = CURVE_CHILD_TOKEN[ci];
  }
  const int d0 = static_cast<int>(s_axiom & 3);
  const int base = motif * 2 + flip;
  const double sum_a = 3.0 * pos_a + CURVE_LEAF_SUM[base * 8 + d0 * 2];
  const double sum_b = 3.0 * pos_b + CURVE_LEAF_SUM[base * 8 + d0 * 2 + 1];
  flavor = CURVE_LEAF_FLAVOR[base * 4 + d0];
  if (!ab_to_triple(sum_a, sum_b, triple)) return false;
  if (is_b) {
    const int p = 1 << curve_level;
    triple.x -= p;
    triple.y += p;
  }
  return true;
}

// Invert segment -> face-relative quintant by scanning the exact integer table.
A5DEV_HD inline bool segment_to_quintant_inverse(int origin_id, int segment, int& quintant, int& orientation) {
  for (int q = 0; q < 5; ++q) {
    if (QUINTANT_SEGMENT[origin_id][q] == segment) {
      quintant = q;
      orientation = QUINTANT_ORIENTATION[origin_id][q];
      return true;
    }
  }
  return false;
}

// Constructs the five face-coordinate vertices exactly in the reference operation order.
A5DEV_HD inline bool cell_face_pentagon(const BoundaryCellParts& cell, double pent[5][2]) {
  if (cell.resolution == A5_FIRST_CURVE_RESOLUTION - 2) { // resolution 0
    for (int i = 0; i < 5; ++i) {
      pent[i][0] = FACE_VERTICES[i][0];
      pent[i][1] = FACE_VERTICES[i][1];
    }
    return true;
  }
  int quintant, orientation;
  if (!segment_to_quintant_inverse(cell.origin_id, cell.segment, quintant, orientation)) return false;
  const int curve_level = cell.resolution - A5_FIRST_CURVE_RESOLUTION + 1;
  Triple triple;
  int flavor;
  if (!s_to_cell_geometry(cell.S, curve_level, orientation, triple, flavor)) return false;

  const double rx = static_cast<double>(triple.x + triple.y);
  const double ry = static_cast<double>(-triple.x + (flavor & 1));
  const double tx = BASIS_M[0] * rx + BASIS_M[1] * ry;
  const double ty = BASIS_M[2] * rx + BASIS_M[3] * ry;
  const double scale = 1.0 / static_cast<double>(u64(1) << curve_level);
  const double (*rot)[2] = QUINTANT_ROTATIONS[quintant];
  for (int i = 0; i < 5; ++i) {
    double x = FLAVOR_PENTAGONS[flavor][2 * i] + tx;
    double y = FLAVOR_PENTAGONS[flavor][2 * i + 1] + ty;
    x *= scale;
    y *= scale;
    pent[i][0] = rot[0][0] * x + rot[0][1] * y;
    pent[i][1] = rot[1][0] * x + rot[1][1] * y;
  }
  return true;
}

// Maximum output of the exact Python-reference default: 5 * 64 edge samples + closure.
static constexpr int A5BD_MAX_BOUNDARY_VERTICES = 321;

// Generalized reference implementation. segments follows Python options['segments']
// for positive values; segments==0 selects Python's 'auto'. closed_ring follows the
// eponymous Python option. Writes lon/lat pairs. Returns count, or negative status.
A5DEV_HD inline int cell_boundary_impl(u64 cell_bits, double* xy_out, int max_vertices,
                                       int segments, bool closed_ring) {
  if (xy_out == 0 || max_vertices < 0) return -2;
  if (cell_bits == 0 || is_compaction_marker(cell_bits)) return 0;
  BoundaryCellParts cell;
  if (!deserialize_cell(cell_bits, cell)) return -1;
  if (segments == 0) {
    segments = cell.resolution >= 6 ? 1 : (1 << (6 - cell.resolution));
  }
  if (segments < 1 || segments > 64) return -1;
  const int nbase = 5 * segments;
  const int nout = nbase + (closed_ring ? 1 : 0);
  if (max_vertices < nout) return -2;

  double pent[5][2];
  if (!cell_face_pentagon(cell, pent)) return -1;

  // Split edges in face coordinates, then unproject. The split lattice is regular,
  // so no large ring buffer is needed: ring index = edge*segments + subedge. The
  // center pass and the reversed emit pass each recompute the same deterministic
  // vertex math; this doubles projection work at very low resolutions but keeps
  // device local memory small (only the five base pentagon vertices are live).

  // First pass: normalize_longitudes(contour)'s Cartesian center. This must use
  // the lon/lat values re-entered through from_lonlat exactly as the reference does.
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (int idx = 0; idx < nbase; ++idx) {
    const int edge = idx / segments;
    const int sub = idx - edge * segments;
    const double v1x = pent[edge][0];
    const double v1y = pent[edge][1];
    const int ni = (edge + 1) % 5;
    const double v2x = pent[ni][0];
    const double v2y = pent[ni][1];
    double fx, fy;
    if (sub == 0) {
      fx = v1x;
      fy = v1y;
    } else {
      const double t = static_cast<double>(sub) / static_cast<double>(segments);
      fx = v1x + t * (v2x - v1x);
      fy = v1y + t * (v2y - v1y);
    }
    const Vec2 sph = dodecahedron_inverse({fx, fy}, cell.origin_id);
    const Vec2 ll = to_lonlat(sph);
    const Vec2 back_sph = from_lonlat_spherical(ll.x, ll.y);
    const Vec3 cart = to_cartesian(back_sph);
    cx += cart.x;
    cy += cart.y;
    cz += cart.z;
  }
  const double len_sq = cx * cx + cy * cy + cz * cz;
  if (len_sq > 0) {
    const double inv_len = 1.0 / std::sqrt(len_sq);
    cx *= inv_len;
    cy *= inv_len;
    cz *= inv_len;
  } else {
    cx = 0; cy = 0; cz = 0;
  }
  Vec2 center_ll = to_lonlat(to_spherical({cx, cy, cz}));
  double center_lon = center_ll.x;
  if (center_ll.y > 89.99 || center_ll.y < -89.99) {
    // Reference fallback: first contour point's longitude.
    const Vec2 first_sph = dodecahedron_inverse({pent[0][0], pent[0][1]}, cell.origin_id);
    center_lon = to_lonlat(first_sph).x;
  }
  center_lon = normalize_longitude(center_lon);

  // Python appends the closure and then reverses the whole list. Emit in that
  // reversed order directly; virtual source index nbase denotes the closure copy
  // of ring vertex 0.
  for (int k = 0; k < nout; ++k) {
    int src = nout - 1 - k;
    if (closed_ring && src == nbase) src = 0;
    const int edge = src / segments;
    const int sub = src - edge * segments;
    const double v1x = pent[edge][0];
    const double v1y = pent[edge][1];
    const int ni = (edge + 1) % 5;
    const double v2x = pent[ni][0];
    const double v2y = pent[ni][1];
    double fx, fy;
    if (sub == 0) {
      fx = v1x;
      fy = v1y;
    } else {
      const double t = static_cast<double>(sub) / static_cast<double>(segments);
      fx = v1x + t * (v2x - v1x);
      fy = v1y + t * (v2y - v1y);
    }
    const Vec2 sph = dodecahedron_inverse({fx, fy}, cell.origin_id);
    const Vec2 ll = to_lonlat(sph);
    double longitude = ll.x;
    while (longitude - center_lon > 180.0) longitude -= 360.0;
    while (longitude - center_lon < -180.0) longitude += 360.0;
    xy_out[2 * k] = longitude;
    xy_out[2 * k + 1] = ll.y;
  }
  return nout;
}

} // namespace bdetail

// Required integration API: geometric corner vertices only, as requested for a
// fixed-size pentagon boundary (equivalent to the Python reference with options
// {'segments': 1, 'closed_ring': True}). xy_out is lon/lat pairs. Returns 6 for
// every valid non-world cell when capacity permits. Negative returns:
// -1 invalid cell/data, -2 insufficient capacity/null output.
A5DEV_HD inline int a5_cell_boundary(u64 cell_bits, double* xy_out, int max_vertices) {
  return bdetail::cell_boundary_impl(cell_bits, xy_out, max_vertices, 1, true);
}

// Same geometric-corner behavior, under an explicit name.
A5DEV_HD inline int a5_cell_boundary_corners(u64 cell_bits, double* xy_out, int max_vertices) {
  return bdetail::cell_boundary_impl(cell_bits, xy_out, max_vertices, 1, true);
}

// Exact Python-reference default behavior (segments='auto', closed_ring=True).
// Vertex count is 5*max(1,2^(6-resolution))+1, up to 321 at resolution 0.
A5DEV_HD inline int a5_cell_boundary_reference(u64 cell_bits, double* xy_out, int max_vertices) {
  return bdetail::cell_boundary_impl(cell_bits, xy_out, max_vertices, 0, true);
}

// Explicit control mirroring the Python options. segments==0 means 'auto'.
A5DEV_HD inline int a5_cell_boundary_options(u64 cell_bits, double* xy_out, int max_vertices,
                                             bool closed_ring, int segments) {
  return bdetail::cell_boundary_impl(cell_bits, xy_out, max_vertices, segments, closed_ring);
}

} // namespace a5bd

#endif // A5_BOUNDARY_DEVICE_HPP
