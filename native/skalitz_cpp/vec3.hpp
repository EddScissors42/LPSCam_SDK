/*
 * Skalitz C++20 Engine — Core 3D/2D Vector & Torso Basis Math
 * Zero external dependencies (pure C++20 standard library).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace skalitz {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr Vec3() = default;
    constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    double& operator[](size_t i) { return i == 0 ? x : (i == 1 ? y : z); }
    double  operator[](size_t i) const { return i == 0 ? x : (i == 1 ? y : z); }

    Vec3 operator+(const Vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
    Vec3 operator-(const Vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
    Vec3 operator*(double s) const { return { x * s, y * s, z * s }; }
    Vec3 operator/(double s) const { return { x / s, y / s, z / s }; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(double s) { x *= s; y *= s; z *= s; return *this; }

    double norm_sq() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm_sq()); }
};

inline Vec3 operator*(double s, const Vec3& v) { return v * s; }

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline bool try_unit(const Vec3& v, Vec3& out, double eps = 1e-5) {
    const double n = v.norm();
    if (!std::isfinite(n) || n < eps) return false;
    out = v / n;
    return true;
}

inline Vec3 lerp(const Vec3& a, const Vec3& b, double t) {
    return a + (b - a) * t;
}

inline Vec3 slerp_unit(const Vec3& u0, const Vec3& u1, double t) {
    const double d = std::clamp(dot(u0, u1), -1.0, 1.0);
    if (d > 0.999999) return u1;
    const double theta = std::acos(d);
    const double sin_t = std::sin(theta);
    Vec3 out;
    if (sin_t < 1e-6) {
        out = u0 + (u1 - u0) * t;
    } else {
        out = (std::sin((1.0 - t) * theta) * u0 + std::sin(t * theta) * u1) / sin_t;
    }
    Vec3 unit_out;
    return try_unit(out, unit_out, 1e-6) ? unit_out : u1;
}

struct TorsoBasis {
    Vec3 u_right{ 1.0, 0.0, 0.0 };
    Vec3 u_up   { 0.0, 1.0, 0.0 };
    Vec3 u_fwd  { 0.0, 0.0, -1.0 };

    Vec3 to_local(const Vec3& v) const {
        return { dot(u_right, v), dot(u_up, v), dot(u_fwd, v) };
    }

    Vec3 to_world(const Vec3& local) const {
        return u_right * local.x + u_up * local.y + u_fwd * local.z;
    }
};

/*
 * Builds an orthonormal (right, up, forward) torso basis matching
 * `skalitz.kinematics.energy_meter._torso_basis`.
 */
inline TorsoBasis build_torso_basis(
    const Vec3& spine_base,
    const Vec3& spine_shoulder,
    const Vec3& shoulder_left,
    const Vec3& shoulder_right
) {
    TorsoBasis b;
    if (!try_unit(spine_shoulder - spine_base, b.u_up)) {
        b.u_up = { 0.0, 1.0, 0.0 };
    }

    const Vec3 sh_vec = shoulder_right - shoulder_left;
    const Vec3 sh_proj = sh_vec - b.u_up * dot(sh_vec, b.u_up);
    if (!try_unit(sh_proj, b.u_right)) {
        const Vec3 alt = (std::fabs(b.u_up.x) < 0.85) ? Vec3{ 1.0, 0.0, 0.0 } : Vec3{ 0.0, 0.0, 1.0 };
        if (!try_unit(cross(b.u_up, alt), b.u_right)) {
            b.u_right = { 1.0, 0.0, 0.0 };
        }
    }

    if (!try_unit(cross(b.u_right, b.u_up), b.u_fwd)) {
        b.u_fwd = { 0.0, 0.0, -1.0 };
    }
    return b;
}

/* BlazePose 33-landmark indices */
namespace lm {
    constexpr int NOSE            = 0;
    constexpr int LEFT_EYE        = 2;
    constexpr int RIGHT_EYE       = 5;
    constexpr int LEFT_EAR        = 7;
    constexpr int RIGHT_EAR       = 8;
    constexpr int MOUTH_LEFT      = 9;
    constexpr int MOUTH_RIGHT     = 10;
    constexpr int LEFT_SHOULDER   = 11;
    constexpr int RIGHT_SHOULDER  = 12;
    constexpr int LEFT_ELBOW      = 13;
    constexpr int RIGHT_ELBOW     = 14;
    constexpr int LEFT_WRIST      = 15;
    constexpr int RIGHT_WRIST     = 16;
    constexpr int LEFT_PINKY      = 17;
    constexpr int RIGHT_PINKY     = 18;
    constexpr int LEFT_INDEX      = 19;
    constexpr int RIGHT_INDEX     = 20;
    constexpr int LEFT_THUMB      = 21;
    constexpr int RIGHT_THUMB     = 22;
    constexpr int LEFT_HIP        = 23;
    constexpr int RIGHT_HIP       = 24;
    constexpr int LEFT_KNEE       = 25;
    constexpr int RIGHT_KNEE      = 26;
    constexpr int LEFT_ANKLE      = 27;
    constexpr int RIGHT_ANKLE     = 28;
    constexpr int LEFT_HEEL       = 29;
    constexpr int RIGHT_HEEL      = 30;
    constexpr int LEFT_FOOT_INDEX = 31;
    constexpr int RIGHT_FOOT_INDEX= 32;
    constexpr int COUNT           = 33;
} // namespace lm

struct Joint3D {
    Vec3  pos;
    float conf = 0.0f;
};

} // namespace skalitz
