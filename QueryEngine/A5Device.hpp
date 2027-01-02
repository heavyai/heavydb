// A5Device.hpp — allocation-free C++17 prototype port of A5 lonlat->cell indexing.
// Generated/reference-derived constants are exact IEEE doubles emitted as hexfloats
// from the pure-Python A5 implementation. No STL containers, exceptions, or dynamic
// allocation are used in the indexing path.
#ifndef A5_DEVICE_HPP
#define A5_DEVICE_HPP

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

namespace a5dev {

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

namespace detail {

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


A5DEV_DATA int NEIGHBOR_DELTAS[4][7][3] = {
  {{0,0,1},{0,1,-1},{0,1,0},{1,-1,0},{1,0,0},{1,-1,1},{1,1,-1}},
  {{0,0,-1},{0,-1,1},{0,-1,0},{-1,1,0},{-1,0,0},{-1,1,-1},{-1,-1,1}},
  {{-1,1,0},{0,-1,1},{0,0,1},{0,1,0},{1,0,0},{-1,1,1},{1,-1,1}},
  {{1,-1,0},{0,1,-1},{0,0,-1},{0,-1,0},{-1,0,0},{1,-1,-1},{-1,1,-1}}
};

// The elementary vector operations deliberately preserve the reference implementation's
// operation ordering. Compile without aggressive FP contraction for closest agreement.
A5DEV_HD inline double dot3(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
A5DEV_HD inline Vec3 cross3(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y,
          a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}
A5DEV_HD inline double len3(const Vec3& a) {
  return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}
A5DEV_HD inline double triple_product3(const Vec3& a, const Vec3& b, const Vec3& c) {
  return a.x * (b.y * c.z - b.z * c.y)
       + a.y * (b.z * c.x - b.x * c.z)
       + a.z * (b.x * c.y - b.y * c.x);
}
A5DEV_HD inline Vec3 transform_quat(const Vec3& a, const double q[4]) {
  const double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const double x = a.x, y = a.y, z = a.z;
  double uvx = qy * z - qz * y;
  double uvy = qz * x - qx * z;
  double uvz = qx * y - qy * x;
  double uuvx = qy * uvz - qz * uvy;
  double uuvy = qz * uvx - qx * uvz;
  double uuvz = qx * uvy - qy * uvx;
  const double w2 = qw * 2;
  uvx *= w2; uvy *= w2; uvz *= w2;
  uuvx *= 2; uuvy *= 2; uuvz *= 2;
  return {x + uvx + uuvx, y + uvy + uuvy, z + uvz + uuvz};
}

A5DEV_DATA double GEODETIC_TO_AUTHALIC_COEF[6] = {
  -2.2392098386786394e-03, 2.1308606513250217e-06,
  -2.5592576864212742e-09, 3.3701965267802837e-12,
  -4.6675453126112487e-15, 6.6749287038481596e-18
};

A5DEV_HD inline double apply_authalic_coefficients(double phi, const double C[6]) {
  const double sin_phi = std::sin(phi);
  const double cos_phi = std::cos(phi);
  const double X = 2 * (cos_phi - sin_phi) * (cos_phi + sin_phi);
  double u0 = X * C[5] + C[4];
  double u1 = X * u0 + C[3];
  u0 = X * u1 - u0 + C[2];
  u1 = X * u0 - u1 + C[1];
  u0 = X * u1 - u0 + C[0];
  return phi + 2 * sin_phi * cos_phi * u0;
}

A5DEV_HD inline double geodetic_to_authalic(double phi) {
  return apply_authalic_coefficients(phi, GEODETIC_TO_AUTHALIC_COEF);
}

A5DEV_HD inline Vec2 from_lonlat_spherical(double lon_deg, double lat_deg) {
  const double theta = (lon_deg + LONGITUDE_OFFSET_DEG) * DEG_TO_RAD;
  const double geodetic_lat = lat_deg * DEG_TO_RAD;
  const double authalic_lat = geodetic_to_authalic(geodetic_lat);
  return {theta, PI / 2 - authalic_lat}; // theta, phi
}

A5DEV_HD inline Vec3 to_cartesian(Vec2 spherical) {
  const double theta = spherical.x, phi = spherical.y;
  return {std::sin(phi) * std::cos(theta),
          std::sin(phi) * std::sin(theta),
          std::cos(phi)};
}

A5DEV_HD inline Vec2 to_spherical(const Vec3& v) {
  const double theta = std::atan2(v.y, v.x);
  const double rxy = std::sqrt(v.x * v.x + v.y * v.y);
  const double phi = std::atan2(rxy, v.z);
  return {theta, phi};
}

A5DEV_HD inline double haversine(Vec2 point, const double axis[2]) {
  const double dtheta = axis[0] - point.x;
  const double dphi = axis[1] - point.y;
  const double a1 = std::sin(dphi / 2);
  const double a2 = std::sin(dtheta / 2);
  return a1 * a1 + a2 * a2 * std::sin(point.y) * std::sin(axis[1]);
}

// Stable-sort helper matching Python sorted(origins, key=haversine) for equal keys.
A5DEV_HD inline void nearest_origin_order(Vec2 point, int order_out[12], double dist_out[12]) {
  for (int i = 0; i < 12; ++i) {
    order_out[i] = i;
    dist_out[i] = haversine(point, ORIGIN_AXIS[i]);
  }
  for (int i = 1; i < 12; ++i) {
    const int oi = order_out[i];
    const double di = dist_out[i];
    int j = i - 1;
    while (j >= 0 && dist_out[j] > di) {
      order_out[j + 1] = order_out[j];
      dist_out[j + 1] = dist_out[j];
      --j;
    }
    order_out[j + 1] = oi;
    dist_out[j + 1] = di;
  }
}

// Python round() is round-to-even for exact halves; nearbyint has that behavior in
// the default IEEE rounding mode.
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

A5DEV_HD inline double spherical_triangle_area(const Vec3& v1, const Vec3& v2, const Vec3& v3) {
  const double norm = 1
      + (v1.x * v2.x + v1.y * v2.y + v1.z * v2.z)
      + (v2.x * v3.x + v2.y * v3.y + v2.z * v3.z)
      + (v3.x * v1.x + v3.y * v1.y + v3.z * v1.z);
  return 2 * std::atan2(triple_product3(v1, v2, v3), norm);
}

A5DEV_HD inline Vec2 barycentric_to_face(double b0, double b1, double b2, const double tri[3][2]) {
  return {b0 * tri[0][0] + b1 * tri[1][0] + b2 * tri[2][0],
          b0 * tri[0][1] + b1 * tri[1][1] + b2 * tri[2][1]};
}

A5DEV_HD inline Vec2 equal_area_forward(const Vec3& V, const double stri[3][3], const double ftri[3][2]) {
  const Vec3 A{stri[0][0], stri[0][1], stri[0][2]};
  const Vec3 B{stri[1][0], stri[1][1], stri[1][2]};
  const Vec3 C{stri[2][0], stri[2][1], stri[2][2]};
  const Vec3 BxC = cross3(B, C);
  const double volume_vbc = dot3(V, BxC);
  Vec3 P{V.x * VOLUME_ABC, V.y * VOLUME_ABC, V.z * VOLUME_ABC};
  P.x += A.x * -volume_vbc;
  P.y += A.y * -volume_vbc;
  P.z += A.z * -volume_vbc;
  const double D = len3(P);
  const double ooD = D > 0 ? 1 / D : 1;
  P.x *= ooD; P.y *= ooD; P.z *= ooD;

  double area_abp = spherical_triangle_area(A, B, P);
  if (area_abp < 0) area_abp = 0;
  const double alpha = area_abp / AREA_ABC;
  const double rho = (D / VOLUME_ABC) * std::sqrt((1 + dot3(A, P)) / (1 + dot3(A, V)));
  return barycentric_to_face(1 - rho, rho * (1 - alpha), rho * alpha, ftri);
}

A5DEV_HD inline Vec2 dodecahedron_forward(int origin_id, const Vec3& unprojected) {
  Vec3 out = transform_quat(unprojected, ORIGIN_INV_QUAT[origin_id]);
  const Vec2 ps = to_spherical(out);
  double rho = std::tan(ps.y);
  double gamma = ps.x - ORIGIN_ANGLE[origin_id];

  const int ft_index = positive_mod10(static_cast<int>(std::floor(gamma / PI_OVER_5)) + 10);
  const double beta = normalize_gamma(gamma);
  const bool reflected = rho * std::cos(beta) > DISTANCE_TO_EDGE;
  return equal_area_forward(unprojected,
                            SPHERICAL_TRIANGLES[reflected ? 1 : 0][origin_id][ft_index],
                            FACE_TRIANGLES[reflected ? 1 : 0][ft_index]);
}

A5DEV_HD inline Vec2 face_to_ij(Vec2 p) {
  return {BASIS_INV_M[0] * p.x + BASIS_INV_M[1] * p.y,
          BASIS_INV_M[2] * p.x + BASIS_INV_M[3] * p.y};
}

A5DEV_HD inline int get_quintant_polar(Vec2 polar) {
  const int q = static_cast<int>(py_round(polar.y / TWO_PI_OVER_5));
  int r = (q + 5) % 5;
  return r < 0 ? r + 5 : r;
}

A5DEV_HD inline Triple round_to_triple(Vec2 ij, int resolution) {
  const int max_row = (1 << resolution) - 1;
  const double fi_d = std::floor(ij.x);
  const double fj_d = std::floor(ij.y);
  int m = static_cast<int>(fi_d);
  int n = static_cast<int>(fj_d);
  int parity = ((ij.x - fi_d) + (ij.y - fj_d) >= 1.0) ? 1 : 0;
  if (m < 0) m = 0;
  if (n < 0) n = 0;
  if (m + n + parity > max_row) {
    parity = 0;
    if (m + n > max_row) {
      const int over = m + n - max_row;
      const int dm = m < over ? m : over;
      m -= dm;
      n -= over - dm;
    }
  }
  return {-n, m + n + parity, -m};
}

A5DEV_HD inline bool triple_in_bounds(Triple t, int max_row) {
  const int s = t.x + t.y + t.z;
  if (s != 0 && s != 1) return false;
  const int limit = t.y - s;
  return t.x <= 0 && t.z <= 0 && t.y >= 0 && t.y <= max_row && t.x >= -limit && t.z >= -limit;
}

A5DEV_HD inline int triple_flavor(Triple t, int max_row) {
  return (t.x + t.y + t.z) | (((max_row + 1 + t.x + t.z) & 1) << 1);
}

A5DEV_HD inline double cell_margin_scaled(double px, double py, int x, int y, int flavor) {
  const int rx = x + y;
  const int ry = -x + (flavor & 1);
  const double tx = BASIS_M[0] * rx + BASIS_M[1] * ry;
  const double ty = BASIS_M[2] * rx + BASIS_M[3] * ry;
  const double* pent = FLAVOR_PENTAGONS[flavor];
  double margin = HUGE_VAL;
  for (int i = 0; i < 5; ++i) {
    const int j = (i == 4) ? 0 : i + 1;
    const double v1x = pent[i * 2] + tx;
    const double v1y = pent[i * 2 + 1] + ty;
    const double v2x = pent[j * 2] + tx;
    const double v2y = pent[j * 2 + 1] + ty;
    const double cross = (v1x - v2x) * (py - v1y) - (v1y - v2y) * (px - v1x);
    if (cross < margin) margin = cross;
  }
  return margin;
}

A5DEV_HD inline double pow2i(int n) {
  return std::ldexp(1.0, n);
}

A5DEV_HD inline int curve_classify(int state, double rel_a, double rel_b, double scale) {
  const int b = state * 9;
  const double* s = CURVE_CLASS_SEP;
  const int b0 = (s[b]     * rel_a + s[b + 1] * rel_b + s[b + 2] * scale) >= -1 ? 1 : 0;
  const int b1 = (s[b + 3] * rel_a + s[b + 4] * rel_b + s[b + 5] * scale) >= -1 ? 1 : 0;
  const int b2 = (s[b + 6] * rel_a + s[b + 7] * rel_b + s[b + 8] * scale) >= -1 ? 1 : 0;
  return CURVE_CLASS_LUT[state * 8 + (b0 | (b1 << 1) | (b2 << 2))];
}

A5DEV_HD inline bool axiom_target_to_s(double ta, double tb, int R, int axiom, u64& out_s) {
  int motif = axiom;
  int flip = 0;
  double pos_a = 0.0, pos_b = 0.0;
  u64 s_val = 0;
  for (int level = R; level > 1; --level) {
    const double scale = pow2i(level - 2);
    const int best_d = curve_classify(motif * 2 + flip, ta - 3.0 * pos_a, tb - 3.0 * pos_b, scale);
    const double signscale = flip ? -scale : scale;
    const int ci = motif * 4 + best_d;
    pos_a += CURVE_CHILD_OFF_A[ci] * signscale;
    pos_b += CURVE_CHILD_OFF_B[ci] * signscale;
    flip ^= CURVE_CHILD_FLIP[ci];
    motif = CURVE_CHILD_TOKEN[ci];
    s_val += u64(best_d) << (2 * (level - 1));
  }
  const int base = motif * 2 + flip;
  const double rel_a = ta - 3.0 * pos_a;
  const double rel_b = tb - 3.0 * pos_b;
  int d0 = -1;
  for (int d = 0; d < 4; ++d) {
    if (CURVE_LEAF_SUM[base * 8 + d * 2] == rel_a &&
        CURVE_LEAF_SUM[base * 8 + d * 2 + 1] == rel_b) {
      d0 = d;
      break;
    }
  }
  if (d0 < 0) return false;
  out_s = s_val + u64(d0);
  return true;
}

// orientation enum: uv=0, vu=1, uw=2, wu=3, vw=4, wv=5
A5DEV_HD inline bool triple_to_s(Triple t, int resolution, int orientation, u64& out_s) {
  const int total = t.x + t.y + t.z;
  if (total != 0 && total != 1) return false;
  int axiom = 0, reverse = 0, is_b = 0;
  switch (orientation) {
    case 0: axiom = 0; reverse = 0; is_b = 0; break; // uv -> A
    case 1: axiom = 0; reverse = 1; is_b = 0; break; // vu -> A reversed
    case 2: axiom = 2; reverse = 0; is_b = 0; break; // uw -> C
    case 3: axiom = 2; reverse = 1; is_b = 0; break; // wu -> C reversed
    case 4: axiom = 1; reverse = 1; is_b = 1; break; // vw -> B reversed/shifted
    case 5: axiom = 1; reverse = 0; is_b = 1; break; // wv -> B shifted
    default: return false;
  }

  const i64 x = t.x, y = t.y, z = t.z;
  const i64 bi = 4 * (2 * x - y - z) - 4;
  // The numerator is always even for valid triples, so truncating division is exact here.
  const i64 ai = (12 * (y - z) + 12 - bi) / 2;
  const double tau_sum = is_b ? 12.0 * pow2i(resolution) : 0.0;
  u64 s_axiom = 0;
  if (!axiom_target_to_s(double(ai) - tau_sum, double(bi) + tau_sum, resolution, axiom, s_axiom)) return false;
  if (reverse) {
    const u64 n = u64(1) << (2 * resolution);
    out_s = (n - 1) - s_axiom;
  } else {
    out_s = s_axiom;
  }
  return true;
}

A5DEV_HD inline u64 slot_to_res30(u64 slot) {
  const u64 q = slot >> A5_QUINTANT_SHIFT;
  const u64 s = slot & A5_S_MASK;
  if (q < 32) return (q << 59) | (s << 1) | 1;
  if (q < 40) return ((q - 32) << 61) | (s << 3) | u64(4);
  return ((q - 40) << 63) | (s << 5) | u64(16);
}

A5DEV_HD inline u64 slot_to_cell(u64 slot, int resolution) {
  if (resolution < 0) return A5_WORLD_CELL;
  if (resolution > 0 && resolution < A5_MAX_RESOLUTION) {
    const int tagbit = resolution == 1 ? 56 : 59 - 2 * resolution;
    return slot + (u64(1) << tagbit);
  }
  if (resolution == 0) {
    return (((slot >> A5_QUINTANT_SHIFT) / 5) << A5_QUINTANT_SHIFT) | (u64(1) << 57);
  }
  return slot_to_res30(slot);
}

A5DEV_HD inline u64 serialize_cell(int origin_id, int segment, u64 S, int resolution) {
  if (resolution > A5_MAX_RESOLUTION) return A5_INVALID_CELL;
  if (resolution == -1) return A5_WORLD_CELL;
  if (resolution == 0) {
    return slot_to_cell(5 * u64(origin_id) * A5_QUINTANT_SLOTS, 0);
  }
  u64 offset = 0;
  if (resolution >= A5_FIRST_CURVE_RESOLUTION) {
    const int shift = 60 - 2 * resolution;
    offset = S * (u64(1) << shift);
  }
  if (offset >= A5_QUINTANT_SLOTS) return A5_INVALID_CELL;
  const int fq = ORIGIN_FIRST_QUINTANT[origin_id];
  const int qrel = (segment - fq + 5) % 5;
  const int quintant = 5 * origin_id + qrel;
  if (resolution == A5_MAX_RESOLUTION && quintant >= A5_RES30_QUINTANTS) {
    return serialize_cell(origin_id, segment, S >> 2, A5_MAX_RESOLUTION - 1);
  }
  return slot_to_cell((u64(quintant) << A5_QUINTANT_SHIFT) + offset, resolution);
}

A5DEV_DATA int BOUNDARY_DQ[5] = {0, 1, 4, 2, 3};

struct Candidate {
  double margin;
  u64 cell_id;
  Triple triple;
  int flavor;
  int quintant;
  int curve_level;
  int origin_id;
  int resolution;
  bool valid;
};

A5DEV_HD inline Candidate invalid_candidate() {
  return {0.0, A5_INVALID_CELL, {0,0,0}, 0, 0, 0, -1, 0, false};
}

A5DEV_HD inline Candidate lookup_in_quintant(Vec2 dodec_point, int origin_id, int quintant, int resolution_in) {
  int resolution = resolution_in;
  const int segment = QUINTANT_SEGMENT[origin_id][quintant];
  const int orientation = QUINTANT_ORIENTATION[origin_id][quintant];

  // res-30 partial coverage: unsupported quintants 42..59 answer with the containing
  // res-29 cell, not with a truncated res-30 child.
  const int fq = ORIGIN_FIRST_QUINTANT[origin_id];
  const int qid = 5 * origin_id + (segment - fq + 5) % 5;
  if (resolution == A5_MAX_RESOLUTION && qid >= A5_RES30_QUINTANTS) resolution = A5_MAX_RESOLUTION - 1;

  double px = dodec_point.x;
  double py = dodec_point.y;
  if (quintant != 0) {
    const double extra = 2 * PI_OVER_5 * quintant;
    const double c = std::cos(-extra);
    const double s = std::sin(-extra);
    const double nx = c * px - s * py;
    const double ny = s * px + c * py;
    px = nx; py = ny;
  }
  const int curve_level = 1 + resolution - A5_FIRST_CURVE_RESOLUTION;
  const double scale = double(u64(1) << curve_level);
  px *= scale;
  py *= scale;
  const Vec2 ij = face_to_ij({px, py});

  const Triple base = round_to_triple(ij, curve_level);
  Triple triple = base;
  const int max_row = int(u64(1) << curve_level) - 1;
  int flavor = triple_flavor(base, max_row);
  const int base_flavor = flavor;
  double margin = cell_margin_scaled(px, py, base.x, base.y, flavor);
  if (margin <= 0) {
    // Python evaluates NEIGHBOR_DELTAS[flavor].all once, before the loop:
    // all deltas are from the rounded triple's ORIGINAL flavor even if the best
    // candidate changes flavor during the walk.
    for (int k = 0; k < 7; ++k) {
      Triple neighbor{base.x + NEIGHBOR_DELTAS[base_flavor][k][0],
                      base.y + NEIGHBOR_DELTAS[base_flavor][k][1],
                      base.z + NEIGHBOR_DELTAS[base_flavor][k][2]};
      if (!triple_in_bounds(neighbor, max_row)) continue;
      const int nflavor = triple_flavor(neighbor, max_row);
      const double nmargin = cell_margin_scaled(px, py, neighbor.x, neighbor.y, nflavor);
      if (nmargin > margin) {
        triple = neighbor;
        flavor = nflavor;
        margin = nmargin;
        if (margin > 0) break;
      }
    }
  }
  u64 S = 0;
  if (!triple_to_s(triple, curve_level, orientation, S)) return invalid_candidate();
  const u64 cell = serialize_cell(origin_id, segment, S, resolution);
  return {margin, cell, triple, flavor, quintant, curve_level, origin_id, resolution, true};
}

A5DEV_HD inline int trailing_zero_bit(u64 x) {
  if (x == 0) return -1;
  int n = 0;
  while ((x & 1) == 0) { x >>= 1; ++n; }
  return n;
}

} // namespace detail

A5DEV_HD inline u64 a5_spherical_to_cell(double theta, double phi, int resolution) {
  using namespace detail;
  if (resolution == -1) return A5_WORLD_CELL;
  if (resolution < -1 || resolution > A5_MAX_RESOLUTION) return A5_INVALID_CELL;
  const Vec2 spherical{theta, phi};
  const Vec3 cart = to_cartesian(spherical);

  int order[12];
  double dist[12];
  nearest_origin_order(spherical, order, dist);
  const int nearest_oid = order[0];

  if (resolution == 0) {
    const Vec2 dp = dodecahedron_forward(nearest_oid, cart);
    const Vec2 polar{std::sqrt(dp.x * dp.x + dp.y * dp.y), std::atan2(dp.y, dp.x)};
    const int quintant = get_quintant_polar(polar);
    const int segment = QUINTANT_SEGMENT[nearest_oid][quintant];
    return serialize_cell(nearest_oid, segment, 0, 0);
  }

  const Vec2 first_dp = dodecahedron_forward(nearest_oid, cart);
  const Vec2 first_polar{std::sqrt(first_dp.x * first_dp.x + first_dp.y * first_dp.y),
                         std::atan2(first_dp.y, first_dp.x)};
  const int first_quintant = get_quintant_polar(first_polar);
  Candidate first = lookup_in_quintant(first_dp, nearest_oid, first_quintant, resolution);
  if (first.valid && first.margin > 0) return first.cell_id;

  // Boundary/seam deterministic resolution: scan the five quintants of the three
  // nearest faces in the reference order; strict containment wins immediately,
  // otherwise choose the lowest-ID near-best candidate.
  Candidate candidates[16];
  int count = 0;
  if (first.valid) candidates[count++] = first;
  for (int oi = 0; oi < 3; ++oi) {
    const int oid = order[oi];
    const Vec2 dp = dodecahedron_forward(oid, cart);
    const Vec2 polar{std::sqrt(dp.x * dp.x + dp.y * dp.y), std::atan2(dp.y, dp.x)};
    const int q0 = get_quintant_polar(polar);
    for (int dqi = 0; dqi < 5; ++dqi) {
      const int q = (q0 + BOUNDARY_DQ[dqi]) % 5;
      if (oid == nearest_oid && q == first_quintant) continue;
      Candidate c = lookup_in_quintant(dp, oid, q, resolution);
      if (!c.valid) continue;
      if (c.margin > 0) return c.cell_id;
      if (count < 16) candidates[count++] = c;
    }
  }
  if (count == 0) return A5_INVALID_CELL;
  double best = candidates[0].margin;
  for (int i = 1; i < count; ++i) if (candidates[i].margin > best) best = candidates[i].margin;
  const int shift = 1 + resolution - A5_FIRST_CURVE_RESOLUTION;
  const double eps = TIE_EPS * double(u64(1) << shift);
  u64 winner = A5_INVALID_CELL;
  bool have = false;
  for (int i = 0; i < count; ++i) {
    if (candidates[i].margin >= best - eps && (!have || candidates[i].cell_id < winner)) {
      winner = candidates[i].cell_id;
      have = true;
    }
  }
  return have ? winner : A5_INVALID_CELL;
}

A5DEV_HD inline u64 a5_lonlat_to_cell(double lon, double lat, int resolution) {
  const detail::Vec2 spherical = detail::from_lonlat_spherical(lon, lat);
  return a5_spherical_to_cell(spherical.x, spherical.y, resolution);
}

// SQL signed representation is a bit reinterpretation, not numeric conversion.
A5DEV_HD inline i64 a5_cell_bits_as_i64(u64 cell) {
  return static_cast<i64>(cell);
}
A5DEV_HD inline u64 a5_i64_as_cell_bits(i64 sql) {
  return static_cast<u64>(sql);
}

A5DEV_HD inline int a5_get_resolution(u64 index) {
  if (index == 0) return -1;
  const int bit = detail::trailing_zero_bit(index);
  if (bit == 57) return 0;
  if (bit == 56) return 1;
  if (bit <= 4 && (bit & 1) == 0) return A5_MAX_RESOLUTION;
  return (59 - bit) >> 1;
}

A5DEV_HD inline u64 a5_res30_to_slot(u64 index) {
  if (index & 1) return ((index >> 59) << A5_QUINTANT_SHIFT) | ((index >> 1) & A5_S_MASK);
  if (index & 4) return (((index >> 61) + 32) << A5_QUINTANT_SHIFT) | ((index >> 3) & A5_S_MASK);
  return (((index >> 63) + 40) << A5_QUINTANT_SHIFT) | ((index >> 5) & A5_S_MASK);
}

A5DEV_HD inline u64 a5_normalize_res30_to_res29(u64 index) {
  return (a5_res30_to_slot(index) & ~u64(3)) | u64(2);
}

A5DEV_HD inline bool a5_is_max_resolution(u64 index) {
  return (index & (u64(0) - index) & A5_RES30_TAG_BITS) != 0;
}

// Returns A5_INVALID_CELL when the requested parent is finer than the input or out of range.
A5DEV_HD inline u64 a5_cell_to_parent(u64 index, int parent_resolution) {
  const bool check = true;
  if (parent_resolution == -1) return A5_WORLD_CELL;
  if (parent_resolution < -1 || parent_resolution > A5_MAX_RESOLUTION) return A5_INVALID_CELL;
  if (index == A5_WORLD_CELL) return A5_INVALID_CELL;

  u64 c = index;
  if (a5_is_max_resolution(index)) {
    if (parent_resolution == A5_MAX_RESOLUTION) return index;
    c = a5_normalize_res30_to_res29(index);
    if (parent_resolution == A5_MAX_RESOLUTION - 1) return c;
  }

  if (parent_resolution >= A5_FIRST_CURVE_RESOLUTION) {
    const int keep_shift = 60 - 2 * parent_resolution;
    const u64 kept = (c >> keep_shift) << keep_shift;
    if (check && kept == c) return A5_INVALID_CELL;
    return kept | (u64(1) << (59 - 2 * parent_resolution));
  }

  const bool is_res0 = (c & ((u64(1) << 57) - 1)) == 0;
  if (parent_resolution == 1) {
    if (is_res0) return A5_INVALID_CELL;
    return ((c >> 58) << 58) | (u64(1) << 56);
  }
  if (parent_resolution == 0) {
    if (is_res0) return c;
    return (((c >> 58) / 5) << 58) | (u64(1) << 57);
  }
  return A5_INVALID_CELL;
}

A5DEV_HD inline u64 a5_cell_parent(u64 index) {
  const int r = a5_get_resolution(index);
  if (r == -1) return A5_INVALID_CELL;
  return a5_cell_to_parent(index, r - 1);
}

} // namespace a5dev

#endif // A5_DEVICE_HPP
