// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room SIMD Harvey DIF/DIT Number Theoretic Transform (NTT) for fast
//! polynomial multiplication over `Z/mZ[x]` and `Z[x]`.
//!
//! Two exact backends selected at compile time:
//! 1. **49-bit FMA SIMD NTT** (on x86_64 AVX2+FMA and AArch64 NEON): uses up to
//!    four 49-bit NTT primes `P_i < 2^49` with `2^24 | (P_i - 1)`. Every centered
//!    modular multiply `a * w mod P` is 100% bit-exact in IEEE-754 `f64` via
//!    hardware FMA (`@mulAdd`) in 4-wide SIMD (`@Vector(4, f64)`):
//!    - 1 prime covers `m <= 2^18` (e.g. `65537`),
//!    - 3 primes (`~2^147`) cover all 60-bit moduli up to `N = 2^24`,
//!    - 4 primes (`~2^196`) cover all 64-bit moduli up to `N = 2^24`.
//! 2. **30-bit Integer SIMD NTT** (portable fallback for `wasm32` / non-FMA targets):
//!    uses up to six 30-bit primes `P_i < 2^30` with `4*P_i < 2^32` and `2^23 | (P_i - 1)`.
//!
//! Both backends apply wrap-around folding when `out_len` slightly exceeds a power of 2
//! (e.g. `deg = 256, 1024, 4096`), avoiding 2x transform size doubling, and have
//! zero mutable global state (100% thread-safe and reentrant).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Modulus = @import("../Modulus.zig").Modulus;
const IntegerCoeff = @import("../Integer.zig").Integer;

const has_fast_fma: bool = switch (builtin.cpu.arch) {
    .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma) and
        std.Target.x86.featureSetHas(builtin.cpu.features, .avx2),
    .aarch64 => std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon),
    else => false,
};

// =============================================================================
// Backend 1: 49-bit Hardware-FMA SIMD NTT (x86_64 AVX2+FMA, AArch64 NEON)
// =============================================================================

const Vec4f64 = @Vector(4, f64);

const NttPrime49 = struct {
    p: u64,
    p_f: f64,
    inv_p_f: f64,
    half_p: u64,
    g: u64,
    stage_roots: [25]u64,

    fn make(comptime p: u64, comptime g: u64) NttPrime49 {
        @setEvalBranchQuota(200_000);
        if (p >= (@as(u64, 1) << 49)) @compileError("49-bit FMA prime must be < 2^49");
        var roots: [25]u64 = undefined;
        const exp: u64 = (p - 1) >> 24;
        roots[24] = powComptime(g, exp, p);
        var k: usize = 24;
        while (k > 0) {
            k -= 1;
            roots[k] = mulComptime(roots[k + 1], roots[k + 1], p);
        }
        if (roots[0] != 1) @compileError("49-bit NTT prime root order mismatch");
        if (roots[1] != p - 1) @compileError("49-bit NTT prime primitive root invalid");
        return .{
            .p = p,
            .p_f = @floatFromInt(p),
            .inv_p_f = 1.0 / @as(f64, @floatFromInt(p)),
            .half_p = p >> 1,
            .g = g,
            .stage_roots = roots,
        };
    }

    fn mulComptime(a: u64, b: u64, p: u64) u64 {
        return @intCast((@as(u128, a) * @as(u128, b)) % @as(u128, p));
    }

    fn powComptime(base: u64, exp: u64, p: u64) u64 {
        var r: u64 = 1;
        var b = base % p;
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) r = mulComptime(r, b, p);
            if (e > 1) b = mulComptime(b, b, p);
        }
        return r;
    }

    /// Fast pseudo-Mersenne reduction `x mod p` for `p = 2^49 - c` (`c < 2^23`):
    /// zero divisions — 1 shift, 1 mask, 1 multiply, 1 add, 1 conditional subtract!
    inline fn modU64(comptime self: NttPrime49, x: u64) u64 {
        const c: u64 = (@as(u64, 1) << 49) - self.p;
        const mask49: u64 = (@as(u64, 1) << 49) - 1;
        const r: u64 = (x & mask49) + (x >> 49) * c;
        return if (r >= self.p) r - self.p else r;
    }

    /// Map canonical `x in [0, p)` to centered integer `f64` in `[-p/2, p/2]`.
    inline fn toCentered(comptime self: NttPrime49, x: u64) f64 {
        if (x > self.half_p) {
            return -@as(f64, @floatFromInt(self.p - x));
        }
        return @floatFromInt(x);
    }

    /// Map centered integer `f64` in `(-2p, 2p)` to canonical `u64` in `[0, p)`.
    inline fn fromCentered(comptime self: NttPrime49, x: f64) u64 {
        var y = @mulAdd(f64, -@round(x * self.inv_p_f), self.p_f, x);
        if (y < 0.0) y += self.p_f;
        const u: u64 = @intFromFloat(y);
        return if (u >= self.p) u - self.p else u;
    }

    /// Exact centered FMA multiply `a * w mod p` in `(-p, p)` for `|a| <= 4p`, `|w| <= p/2`.
    inline fn mulFmaScalar(comptime self: NttPrime49, a: f64, w: f64, w_inv_p: f64) f64 {
        const q = @round(a * w_inv_p);
        const hi = a * w;
        const lo = @mulAdd(f64, a, w, -hi);
        const r_hi = @mulAdd(f64, -q, self.p_f, hi);
        return r_hi + lo;
    }

    /// 4-wide SIMD exact centered FMA multiply `a * w mod p` in `(-p, p)`.
    inline fn mulFmaVec(comptime self: NttPrime49, a: Vec4f64, w: Vec4f64, w_inv_p: Vec4f64) Vec4f64 {
        const vp: Vec4f64 = @splat(self.p_f);
        const q = @round(a * w_inv_p);
        const hi = a * w;
        const lo = @mulAdd(Vec4f64, a, w, -hi);
        const r_hi = @mulAdd(Vec4f64, -q, vp, hi);
        return r_hi + lo;
    }

    /// 4-wide SIMD exact centered FMA product `a * b mod p` in `(-p, p)` for arbitrary `|a|, |b| < 2p`.
    inline fn mulFmaPairVec(comptime self: NttPrime49, a: Vec4f64, b: Vec4f64) Vec4f64 {
        const vp: Vec4f64 = @splat(self.p_f);
        const vinvp: Vec4f64 = @splat(self.inv_p_f);
        const hi = a * b;
        const lo = @mulAdd(Vec4f64, a, b, -hi);
        const q = @round(hi * vinvp);
        const r_hi = @mulAdd(Vec4f64, -q, vp, hi);
        return r_hi + lo;
    }

    /// 4-wide SIMD reduction from `(-2p, 2p)` into `(-p, p)`.
    inline fn reduceVec(comptime self: NttPrime49, x: Vec4f64) Vec4f64 {
        const vp: Vec4f64 = @splat(self.p_f);
        const vinvp: Vec4f64 = @splat(self.inv_p_f);
        return @mulAdd(Vec4f64, -@round(x * vinvp), vp, x);
    }
};

const PRIMES49 = [4]NttPrime49{
    NttPrime49.make(562949869535233, 5), //  33554427 * 2^24 + 1
    NttPrime49.make(562949517213697, 10), // 33554406 * 2^24 + 1
    NttPrime49.make(562949282332673, 3), //  33554392 * 2^24 + 1
    NttPrime49.make(562949164892161, 7), //  33554385 * 2^24 + 1
};

const P49_PROD1: u128 = PRIMES49[0].p;
const P49_PROD2: u128 = P49_PROD1 * PRIMES49[1].p;

const CrtTables49 = struct {
    prod_mod: [4][4]u64,
    inv_prod: [4]u64,

    fn build() CrtTables49 {
        @setEvalBranchQuota(200_000);
        var pm = std.mem.zeroes([4][4]u64);
        var invp = std.mem.zeroes([4]u64);
        for (0..4) |j| {
            const pj = PRIMES49[j].p;
            var acc: u64 = 1;
            for (0..j) |i| {
                pm[j][i] = acc;
                acc = NttPrime49.mulComptime(acc, PRIMES49[i].p % pj, pj);
            }
            if (j > 0) {
                const inv = NttPrime49.powComptime(acc, pj - 2, pj);
                if (NttPrime49.mulComptime(acc, inv, pj) != 1) @compileError("49-bit CRT inverse failed");
                invp[j] = inv;
            }
        }
        return .{ .prod_mod = pm, .inv_prod = invp };
    }
};
const CRT49 = CrtTables49.build();

fn buildPackedRoots49(
    comptime prime: NttPrime49,
    log_n: u5,
    w_fwd: []f64,
    wp_fwd: []f64,
    w_inv: []f64,
    wp_inv: []f64,
) void {
    const n: usize = @as(usize, 1) << log_n;
    const top_half = n >> 1;
    if (top_half < 4) return;

    const inv_p = prime.inv_p_f;
    const wf_top = w_fwd[top_half .. 2 * top_half];
    const wpf_top = wp_fwd[top_half .. 2 * top_half];
    const wi_top = w_inv[top_half .. 2 * top_half];
    const wpi_top = wp_inv[top_half .. 2 * top_half];

    const omega_c = prime.toCentered(prime.stage_roots[log_n]);
    const omega_ip = omega_c * inv_p;

    wf_top[0] = 1.0;
    wpf_top[0] = inv_p;
    wi_top[0] = 1.0;
    wpi_top[0] = inv_p;

    // Seed first 4 roots sequentially, then advance 4-wide in SIMD!
    var cur: f64 = 1.0;
    const seed_end = @min(top_half, 4);
    for (1..seed_end) |j| {
        cur = prime.mulFmaScalar(cur, omega_c, omega_ip);
        wf_top[j] = cur;
        wpf_top[j] = cur * inv_p;
        const rev = top_half - j;
        wi_top[rev] = -cur;
        wpi_top[rev] = -cur * inv_p;
    }

    if (top_half > 4) {
        const step4 = prime.mulFmaScalar(cur, omega_c, omega_ip);
        const v_step4: Vec4f64 = @splat(step4);
        const v_step4_ip: Vec4f64 = @splat(step4 * inv_p);
        const v_inv_p: Vec4f64 = @splat(inv_p);

        var v_cur: Vec4f64 = wf_top[0..4].*;
        var j: usize = 4;
        while (j < top_half) : (j += 4) {
            v_cur = prime.mulFmaVec(v_cur, v_step4, v_step4_ip);
            const v_ip = v_cur * v_inv_p;
            wf_top[j..][0..4].* = v_cur;
            wpf_top[j..][0..4].* = v_ip;
            const rev_base = top_half - j;
            wi_top[rev_base - 0] = -v_cur[0];
            wi_top[rev_base - 1] = -v_cur[1];
            wi_top[rev_base - 2] = -v_cur[2];
            wi_top[rev_base - 3] = -v_cur[3];
            wpi_top[rev_base - 0] = -v_ip[0];
            wpi_top[rev_base - 1] = -v_ip[1];
            wpi_top[rev_base - 2] = -v_ip[2];
            wpi_top[rev_base - 3] = -v_ip[3];
        }
    }

    // Downsample into smaller contiguous stages (zero multiplies!)
    var half: usize = top_half >> 1;
    while (half >= 4) : (half >>= 1) {
        const src_f = w_fwd[2 * half .. 4 * half];
        const src_pf = wp_fwd[2 * half .. 4 * half];
        const src_i = w_inv[2 * half .. 4 * half];
        const src_pi = wp_inv[2 * half .. 4 * half];
        const dst_f = w_fwd[half .. 2 * half];
        const dst_pf = wp_fwd[half .. 2 * half];
        const dst_i = w_inv[half .. 2 * half];
        const dst_pi = wp_inv[half .. 2 * half];
        for (0..half) |j| {
            dst_f[j] = src_f[2 * j];
            dst_pf[j] = src_pf[2 * j];
            dst_i[j] = src_i[2 * j];
            dst_pi[j] = src_pi[2 * j];
        }
    }
}

fn forwardDif49(comptime prime: NttPrime49, a: []f64, w_fwd: []const f64, wp_fwd: []const f64) void {
    const n = a.len;
    var len: usize = n;
    var stage: usize = 0;
    while (len >= 8) : ({
        len >>= 1;
        stage += 1;
    }) {
        const half = len >> 1;
        const wf = w_fwd[half .. 2 * half];
        const wpf = wp_fwd[half .. 2 * half];
        if ((stage % 3) != 1) {
            // Lazy stage: |u|, |v| <= 2P (stage 0) or <= 1.02P (stage 2/3) -> outputs <= 2.04P, 0 reduceVec!
            var i: usize = 0;
            while (i < n) : (i += len) {
                var j: usize = 0;
                while (j < half) : (j += 4) {
                    const u: Vec4f64 = a[i + j ..][0..4].*;
                    const v: Vec4f64 = a[i + j + half ..][0..4].*;
                    const wv: Vec4f64 = wf[j..][0..4].*;
                    const wpv: Vec4f64 = wpf[j..][0..4].*;
                    a[i + j ..][0..4].* = u + v;
                    a[i + j + half ..][0..4].* = prime.mulFmaVec(u - v, wv, wpv);
                }
            }
        } else {
            // Reduction stage (every 3rd stage): |u|, |v| <= 2.04P -> |u ± v| <= 4.08P < 2^52.
            // Reduce only `u + v` (1 reduceVec instead of 2!); `mulFmaVec` reduces `u - v` directly!
            var i: usize = 0;
            while (i < n) : (i += len) {
                var j: usize = 0;
                while (j < half) : (j += 4) {
                    const u: Vec4f64 = a[i + j ..][0..4].*;
                    const v: Vec4f64 = a[i + j + half ..][0..4].*;
                    const wv: Vec4f64 = wf[j..][0..4].*;
                    const wpv: Vec4f64 = wpf[j..][0..4].*;
                    a[i + j ..][0..4].* = prime.reduceVec(u + v);
                    a[i + j + half ..][0..4].* = prime.mulFmaVec(u - v, wv, wpv);
                }
            }
        }
    }

    if (n >= 4) {
        const w4 = prime.toCentered(prime.stage_roots[2]);
        const w4p = w4 * prime.inv_p_f;
        const p_f = prime.p_f;
        const inv_p = prime.inv_p_f;
        var i: usize = 0;
        while (i < n) : (i += 4) {
            const a0 = @mulAdd(f64, -@round(a[i] * inv_p), p_f, a[i]);
            const a1 = @mulAdd(f64, -@round(a[i + 1] * inv_p), p_f, a[i + 1]);
            const a2 = @mulAdd(f64, -@round(a[i + 2] * inv_p), p_f, a[i + 2]);
            const a3 = @mulAdd(f64, -@round(a[i + 3] * inv_p), p_f, a[i + 3]);

            const s0 = a0 + a2;
            const s1 = a1 + a3;
            const d0 = a0 - a2;
            const d1 = prime.mulFmaScalar(a1 - a3, w4, w4p);

            a[i] = s0 + s1;
            a[i + 1] = s0 - s1;
            a[i + 2] = d0 + d1;
            a[i + 3] = d0 - d1;
        }
    } else if (n == 2) {
        const a0 = a[0];
        const a1 = a[1];
        a[0] = a0 + a1;
        a[1] = a0 - a1;
    }
}

fn inverseDit49(comptime prime: NttPrime49, a: []f64, log_n: u5, w_inv: []const f64, wp_inv: []const f64) void {
    const n = a.len;
    const p_f = prime.p_f;
    const inv_p = prime.inv_p_f;

    if (n >= 4) {
        const w4_inv = -prime.toCentered(prime.stage_roots[2]);
        const w4_inv_p = w4_inv * inv_p;
        var i: usize = 0;
        while (i < n) : (i += 4) {
            // Input from pointwise mulFmaPairVec has |a[k]| < P!
            const a0 = a[i];
            const a1 = a[i + 1];
            const a2 = a[i + 2];
            const a3 = a[i + 3];

            const s0 = @mulAdd(f64, -@round((a0 + a1) * inv_p), p_f, a0 + a1);
            const s1 = @mulAdd(f64, -@round((a0 - a1) * inv_p), p_f, a0 - a1);
            const t0 = @mulAdd(f64, -@round((a2 + a3) * inv_p), p_f, a2 + a3);
            const t1 = prime.mulFmaScalar(a2 - a3, w4_inv, w4_inv_p);

            // |s0|, |s1|, |t0| <= 0.5P, |t1| < 0.75P => outputs < 1.25P!
            a[i] = s0 + t0;
            a[i + 1] = s1 + t1;
            a[i + 2] = s0 - t0;
            a[i + 3] = s1 - t1;
        }
    } else if (n == 2) {
        const a0 = a[0];
        const a1 = a[1];
        a[0] = a0 + a1;
        a[1] = a0 - a1;
    }

    var len: usize = 8;
    var stage: usize = 0;
    while (len <= n) : ({
        len <<= 1;
        stage += 1;
    }) {
        const half = len >> 1;
        const wi = w_inv[half .. 2 * half];
        const wpi = wp_inv[half .. 2 * half];
        if ((stage & 3) != 3) {
            // Lazy stages 0, 1, 2: |u| <= 2.04P, |t| <= 0.51P => outputs <= 2.55P (0 reduceVec!)
            var i: usize = 0;
            while (i < n) : (i += len) {
                var j: usize = 0;
                while (j < half) : (j += 4) {
                    const u: Vec4f64 = a[i + j ..][0..4].*;
                    const wv: Vec4f64 = wi[j..][0..4].*;
                    const wpv: Vec4f64 = wpi[j..][0..4].*;
                    const t = prime.mulFmaVec(a[i + j + half ..][0..4].*, wv, wpv);
                    a[i + j ..][0..4].* = u + t;
                    a[i + j + half ..][0..4].* = u - t;
                }
            }
        } else {
            // Reduction stage (every 4th stage): reduce u to <= 0.5P, |t| <= 0.51P => outputs <= 1.01P!
            var i: usize = 0;
            while (i < n) : (i += len) {
                var j: usize = 0;
                while (j < half) : (j += 4) {
                    const u = prime.reduceVec(a[i + j ..][0..4].*);
                    const wv: Vec4f64 = wi[j..][0..4].*;
                    const wpv: Vec4f64 = wpi[j..][0..4].*;
                    const t = prime.mulFmaVec(a[i + j + half ..][0..4].*, wv, wpv);
                    a[i + j ..][0..4].* = u + t;
                    a[i + j + half ..][0..4].* = u - t;
                }
            }
        }
    }

    // Scale by n^-1 mod p using 4-wide SIMD (works for |a[k]| < 2P <= 4P!)
    const inv_n_u64: u64 = prime.p - ((prime.p - 1) >> log_n);
    const inv_n = prime.toCentered(inv_n_u64);
    const inv_n_ip = inv_n * inv_p;
    const v_inv_n: Vec4f64 = @splat(inv_n);
    const v_inv_n_ip: Vec4f64 = @splat(inv_n_ip);

    if (n >= 4) {
        var i: usize = 0;
        while (i < n) : (i += 4) {
            a[i..][0..4].* = prime.mulFmaVec(a[i..][0..4].*, v_inv_n, v_inv_n_ip);
        }
    } else {
        for (a) |*x| x.* = prime.mulFmaScalar(x.*, inv_n, inv_n_ip);
    }
}

fn loadFolded49(comptime prime: NttPrime49, buf: []f64, src: []const u64, n: usize, small_input: bool) void {
    const p_f = prime.p_f;
    const first_len = @min(src.len, n);
    if (small_input) {
        for (0..first_len) |i| buf[i] = @floatFromInt(src[i]);
    } else {
        for (0..first_len) |i| buf[i] = prime.toCentered(prime.modU64(src[i]));
    }
    if (first_len < n) {
        @memset(buf[first_len..n], 0.0);
    } else if (src.len > n) {
        // Fold wrap-around elements src[n..] into buf[0..n], keeping |buf[k]| <= P!
        var pos: usize = n;
        while (pos < src.len) : (pos += n) {
            const chunk = @min(n, src.len - pos);
            for (0..chunk) |k| {
                const add_v: f64 = if (small_input)
                    @floatFromInt(src[pos + k])
                else
                    prime.toCentered(prime.modU64(src[pos + k]));
                var s = buf[k] + add_v;
                if (s > p_f) s -= p_f else if (s < -p_f) s += p_f;
                buf[k] = s;
            }
        }
    }
}

fn convolvePrime49(
    comptime prime: NttPrime49,
    dst: []u64,
    a: []const u64,
    b: []const u64,
    n: usize,
    log_n: u5,
    buf_a: []f64,
    buf_b: []f64,
    w_fwd: []f64,
    wp_fwd: []f64,
    w_inv: []f64,
    wp_inv: []f64,
    is_square: bool,
    small_input: bool,
) void {
    buildPackedRoots49(prime, log_n, w_fwd, wp_fwd, w_inv, wp_inv);
    loadFolded49(prime, buf_a, a, n, small_input);
    forwardDif49(prime, buf_a[0..n], w_fwd, wp_fwd);

    if (is_square) {
        if (n >= 4) {
            var i: usize = 0;
            while (i < n) : (i += 4) {
                const va: Vec4f64 = buf_a[i..][0..4].*;
                buf_a[i..][0..4].* = prime.mulFmaPairVec(va, va);
            }
        } else {
            for (0..n) |i| buf_a[i] = prime.mulFmaScalar(buf_a[i], buf_a[i], buf_a[i] * prime.inv_p_f);
        }
    } else {
        loadFolded49(prime, buf_b, b, n, small_input);
        forwardDif49(prime, buf_b[0..n], w_fwd, wp_fwd);
        if (n >= 4) {
            var i: usize = 0;
            while (i < n) : (i += 4) {
                const va: Vec4f64 = buf_a[i..][0..4].*;
                const vb: Vec4f64 = buf_b[i..][0..4].*;
                buf_a[i..][0..4].* = prime.mulFmaPairVec(va, vb);
            }
        } else {
            for (0..n) |i| {
                const va = buf_a[i];
                const vb = buf_b[i];
                const hi = va * vb;
                const lo = @mulAdd(f64, va, vb, -hi);
                const q = @round(hi * prime.inv_p_f);
                buf_a[i] = @mulAdd(f64, -q, prime.p_f, hi) + lo;
            }
        }
    }

    inverseDit49(prime, buf_a[0..n], log_n, w_inv, wp_inv);
    for (0..dst.len) |i| {
        dst[i] = prime.fromCentered(buf_a[i]);
    }
}

fn cyclicMaxTerms(a_len: usize, b_len: usize, n: usize) u128 {
    if (a_len == 0 or b_len == 0) return 0;
    const na: u128 = a_len;
    const nb: u128 = b_len;
    const nn: u128 = n;
    return @min(((na + nn - 1) / nn) * nb, ((nb + nn - 1) / nn) * na);
}

fn primesNeeded49(m: u64, max_terms: u128) u8 {
    if (m <= 1 or max_terms == 0) return 1;
    const m1 = m - 1;
    if (m1 <= (@as(u64, 1) << 62)) {
        const m1_sq: u128 = @as(u128, m1) * @as(u128, m1);
        if (m1_sq <= (P49_PROD1 - 1) / max_terms) return 1;
        if (m1_sq <= (P49_PROD2 - 1) / max_terms) return 2;
    }
    const m1_bits: usize = 64 - @as(usize, @clz(m1));
    const len_bits: usize = 128 - @as(usize, @clz(max_terms));
    // P0*P1*P2 > 2^146.99, P0*P1*P2*P3 > 2^195.99
    if (2 * m1_bits + len_bits <= 146) return 3;
    std.debug.assert(2 * m1_bits + len_bits <= 195);
    return 4;
}

fn reconstructCrt49(comptime K: usize, mod: Modulus, dst: []u64, res: [K][]const u64) void {
    var basis: [K]u64 = undefined;
    basis[0] = 1;
    inline for (1..K) |i| {
        basis[i] = mod.mul(basis[i - 1], mod.reduceU64(PRIMES49[i - 1].p));
    }

    var p_mods: [K]Modulus = undefined;
    var inv_precons: [K]Modulus.Precon = undefined;
    inline for (0..K) |j| {
        p_mods[j] = Modulus.init(PRIMES49[j].p) catch unreachable;
        if (j > 0) inv_precons[j] = p_mods[j].initPrecon(CRT49.inv_prod[j]);
    }

    for (0..dst.len) |idx| {
        var c: [K]u64 = undefined;
        c[0] = res[0][idx];

        inline for (1..K) |j| {
            const pj = PRIMES49[j].p;
            const t: u64 = if (j == 1)
                (if (c[0] >= pj) c[0] - pj else c[0])
            else blk_t: {
                var sum: u128 = 0;
                inline for (0..j) |i| {
                    sum += @as(u128, c[i]) * @as(u128, CRT49.prod_mod[j][i]);
                }
                if (j == 2) {
                    // CRT49.prod_mod[2][0] == 1, prod_mod[2][1] == P0 - P2 < 2^30 => sum < 2^79:
                    // two-step pseudo-Mersenne reduction mod P2 = 2^49 - c2 (zero Modulus.reduceU128!).
                    const c2: u64 = (@as(u64, 1) << 49) - pj;
                    const mask49: u64 = (@as(u64, 1) << 49) - 1;
                    const lo: u64 = @truncate(sum & mask49);
                    const hi: u64 = @intCast(sum >> 49);
                    break :blk_t PRIMES49[2].modU64(lo + hi * c2);
                }
                break :blk_t p_mods[j].reduceU128(sum);
            };
            const rj = res[j][idx];
            const diff: u64 = if (rj >= t) rj - t else rj + pj - t;
            c[j] = p_mods[j].mulPrecon(diff, inv_precons[j]);
        }

        // Exact integer X = sum_{i=0}^{K-1} c[i] * prod_{t<i} P_t.
        // Each c[i] < 2^49, basis[i] < 2^64 => c[i] * basis[i] < 2^113; sum of <= 4 terms < 2^115 << 2^128!
        var acc: u128 = 0;
        inline for (0..K) |i| {
            acc += @as(u128, c[i]) * @as(u128, basis[i]);
        }
        dst[idx] = mod.reduceU128(acc);
    }
}

fn mulModNtt49(
    alloc: Allocator,
    mod: Modulus,
    dst: []u64,
    a: []const u64,
    b: []const u64,
    n: usize,
    log_n: u5,
) Allocator.Error!void {
    const out_len = dst.len;
    const k_primes = primesNeeded49(mod.m, cyclicMaxTerms(a.len, b.len, n));
    const is_square = (a.ptr == b.ptr and a.len == b.len);

    const ntt_f64_len: usize = @as(usize, if (is_square) 1 else 2) * n + 4 * n;
    const work_f64 = try alloc.alloc(f64, ntt_f64_len);
    defer alloc.free(work_f64);

    var off: usize = 0;
    const buf_a = work_f64[off .. off + n];
    off += n;
    const buf_b = if (is_square) work_f64[0..0] else blk: {
        const s = work_f64[off .. off + n];
        off += n;
        break :blk s;
    };
    const w_fwd = work_f64[off .. off + n];
    off += n;
    const wp_fwd = work_f64[off .. off + n];
    off += n;
    const w_inv = work_f64[off .. off + n];
    off += n;
    const wp_inv = work_f64[off .. off + n];

    const res_len = @min(out_len, n);
    if (k_primes == 1) {
        convolvePrime49(PRIMES49[0], dst[0..res_len], a, b, n, log_n, buf_a, buf_b, w_fwd, wp_fwd, w_inv, wp_inv, is_square, mod.m <= PRIMES49[0].p);
        for (dst[0..res_len]) |*v| v.* = mod.reduceU64(v.*);
        return;
    }

    const res_buf = try alloc.alloc(u64, @as(usize, k_primes) * res_len);
    defer alloc.free(res_buf);
    var res_slices: [4][]u64 = undefined;
    for (0..k_primes) |pi| {
        res_slices[pi] = res_buf[pi * res_len .. (pi + 1) * res_len];
    }

    inline for (0..4) |pi| {
        if (pi < k_primes) {
            convolvePrime49(
                PRIMES49[pi],
                res_slices[pi],
                a,
                b,
                n,
                log_n,
                buf_a,
                buf_b,
                w_fwd,
                wp_fwd,
                w_inv,
                wp_inv,
                is_square,
                mod.m <= PRIMES49[pi].p,
            );
        }
    }

    switch (k_primes) {
        2 => reconstructCrt49(2, mod, dst[0..res_len], .{ res_slices[0], res_slices[1] }),
        3 => reconstructCrt49(3, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2] }),
        else => reconstructCrt49(4, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2], res_slices[3] }),
    }
}

// =============================================================================
// Backend 2: 30-bit Integer SIMD NTT (Portable Fallback: wasm32, non-FMA)
// =============================================================================

const Vec4u32 = @Vector(4, u32);
const Vec4u64 = @Vector(4, u64);

const NttPrime32 = struct {
    p: u32,
    p2: u32,
    g: u32,
    stage_roots: [24]u32,

    fn make(comptime p: u32, comptime g: u32) NttPrime32 {
        @setEvalBranchQuota(200_000);
        if (@as(u64, p) * 4 >= (@as(u64, 1) << 32)) @compileError("4*p must fit in u32");
        var roots: [24]u32 = undefined;
        const exp: u32 = (p - 1) >> 23;
        roots[23] = powComptime(g, exp, p);
        var k: usize = 23;
        while (k > 0) {
            k -= 1;
            roots[k] = mulComptime(roots[k + 1], roots[k + 1], p);
        }
        return .{ .p = p, .p2 = 2 * p, .g = g, .stage_roots = roots };
    }

    fn mulComptime(a: u32, b: u32, p: u32) u32 {
        return @intCast((@as(u64, a) * @as(u64, b)) % @as(u64, p));
    }

    fn powComptime(base: u32, exp: u32, p: u32) u32 {
        var r: u32 = 1;
        var b = base % p;
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) r = mulComptime(r, b, p);
            if (e > 1) b = mulComptime(b, b, p);
        }
        return r;
    }

    inline fn precon(comptime self: NttPrime32, w: u32) u32 {
        return @intCast((@as(u64, w) << 32) / @as(u64, self.p));
    }

    inline fn mulLazy(comptime self: NttPrime32, a: u32, w: u32, wp: u32) u32 {
        const q: u64 = (@as(u64, a) * @as(u64, wp)) >> 32;
        return @truncate((@as(u64, a) * @as(u64, w)) -% (q * @as(u64, self.p)));
    }

    inline fn mulCanon(comptime self: NttPrime32, a: u32, w: u32, wp: u32) u32 {
        var r = self.mulLazy(a, w, wp);
        if (r >= self.p) r -= self.p;
        return r;
    }

    inline fn mulLazyVec(comptime self: NttPrime32, a: Vec4u32, w: Vec4u32, wp: Vec4u32) Vec4u32 {
        const a64: Vec4u64 = a;
        const w64: Vec4u64 = w;
        const wp64: Vec4u64 = wp;
        const vp64: Vec4u64 = @splat(self.p);
        const q64: Vec4u64 = (a64 * wp64) >> @splat(32);
        return @truncate((a64 * w64) -% (q64 * vp64));
    }
};

const PRIMES32 = [6]NttPrime32{
    NttPrime32.make(998244353, 3),
    NttPrime32.make(897581057, 3),
    NttPrime32.make(880803841, 26),
    NttPrime32.make(754974721, 11),
    NttPrime32.make(645922817, 3),
    NttPrime32.make(595591169, 3),
};

const P32_PROD1: u128 = PRIMES32[0].p;
const P32_PROD2: u128 = P32_PROD1 * PRIMES32[1].p;
const P32_PROD3: u128 = P32_PROD2 * PRIMES32[2].p;
const P32_PROD4: u128 = P32_PROD3 * PRIMES32[3].p;

const CrtTables32 = struct {
    prod_mod: [6][6]u32,
    inv_prod: [6]u32,
    inv_prod_precon: [6]u32,

    fn build() CrtTables32 {
        @setEvalBranchQuota(200_000);
        var pm = std.mem.zeroes([6][6]u32);
        var invp = std.mem.zeroes([6]u32);
        var invpp = std.mem.zeroes([6]u32);
        for (0..6) |j| {
            const pj = PRIMES32[j].p;
            var acc: u32 = 1;
            for (0..j) |i| {
                pm[j][i] = acc;
                acc = NttPrime32.mulComptime(acc, PRIMES32[i].p % pj, pj);
            }
            if (j > 0) {
                const inv = NttPrime32.powComptime(acc, pj - 2, pj);
                invp[j] = inv;
                invpp[j] = @intCast((@as(u64, inv) << 32) / @as(u64, pj));
            }
        }
        return .{ .prod_mod = pm, .inv_prod = invp, .inv_prod_precon = invpp };
    }
};
const CRT32 = CrtTables32.build();

fn buildPackedRoots32(
    comptime prime: NttPrime32,
    log_n: u5,
    w_fwd: []u32,
    wp_fwd: []u32,
    w_inv: []u32,
    wp_inv: []u32,
) void {
    const n: usize = @as(usize, 1) << log_n;
    const top_half = n >> 1;
    if (top_half < 4) return;
    const p = prime.p;
    const omega = prime.stage_roots[log_n];
    const omega_precon = prime.precon(omega);

    const wf_top = w_fwd[top_half .. 2 * top_half];
    const wpf_top = wp_fwd[top_half .. 2 * top_half];
    const wi_top = w_inv[top_half .. 2 * top_half];
    const wpi_top = wp_inv[top_half .. 2 * top_half];

    wf_top[0] = 1;
    wpf_top[0] = prime.precon(1);
    wi_top[0] = 1;
    wpi_top[0] = wpf_top[0];

    var cur: u32 = 1;
    for (1..top_half) |j| {
        cur = prime.mulCanon(cur, omega, omega_precon);
        const cp = prime.precon(cur);
        wf_top[j] = cur;
        wpf_top[j] = cp;
        const rev = top_half - j;
        wi_top[rev] = p - cur;
        wpi_top[rev] = ~cp;
    }

    var half: usize = top_half >> 1;
    while (half >= 4) : (half >>= 1) {
        const src_f = w_fwd[2 * half .. 4 * half];
        const src_pf = wp_fwd[2 * half .. 4 * half];
        const src_i = w_inv[2 * half .. 4 * half];
        const src_pi = wp_inv[2 * half .. 4 * half];
        const dst_f = w_fwd[half .. 2 * half];
        const dst_pf = wp_fwd[half .. 2 * half];
        const dst_i = w_inv[half .. 2 * half];
        const dst_pi = wp_inv[half .. 2 * half];
        for (0..half) |j| {
            dst_f[j] = src_f[2 * j];
            dst_pf[j] = src_pf[2 * j];
            dst_i[j] = src_i[2 * j];
            dst_pi[j] = src_pi[2 * j];
        }
    }
}

fn forwardDif32(comptime prime: NttPrime32, a: []u32, w_fwd: []const u32, wp_fwd: []const u32) void {
    const n = a.len;
    const p2 = prime.p2;
    const vp2: Vec4u32 = @splat(p2);

    var len: usize = n;
    while (len >= 8) : (len >>= 1) {
        const half = len >> 1;
        const wf = w_fwd[half .. 2 * half];
        const wpf = wp_fwd[half .. 2 * half];
        var i: usize = 0;
        while (i < n) : (i += len) {
            var j: usize = 0;
            while (j < half) : (j += 4) {
                const raw_u: Vec4u32 = a[i + j ..][0..4].*;
                const raw_v: Vec4u32 = a[i + j + half ..][0..4].*;
                const u = @min(raw_u, raw_u -% vp2);
                const v = @min(raw_v, raw_v -% vp2);
                a[i + j ..][0..4].* = u +% v;
                a[i + j + half ..][0..4].* = prime.mulLazyVec(u +% vp2 -% v, wf[j..][0..4].*, wpf[j..][0..4].*);
            }
        }
    }
    if (n >= 4) {
        const w4 = prime.stage_roots[2];
        const w4p = prime.precon(w4);
        var i: usize = 0;
        while (i < n) : (i += 4) {
            var a0 = a[i];
            if (a0 >= p2) a0 -= p2;
            var a1 = a[i + 1];
            if (a1 >= p2) a1 -= p2;
            var a2 = a[i + 2];
            if (a2 >= p2) a2 -= p2;
            var a3 = a[i + 3];
            if (a3 >= p2) a3 -= p2;
            var s0 = a0 + a2;
            if (s0 >= p2) s0 -= p2;
            var s1 = a1 + a3;
            if (s1 >= p2) s1 -= p2;
            var d0 = a0 + p2 - a2;
            if (d0 >= p2) d0 -= p2;
            const d1 = prime.mulLazy(a1 + p2 - a3, w4, w4p);
            a[i] = s0 + s1;
            a[i + 1] = s0 + p2 - s1;
            a[i + 2] = d0 + d1;
            a[i + 3] = d0 + p2 - d1;
        }
    } else if (n == 2) {
        var a0 = a[0];
        if (a0 >= p2) a0 -= p2;
        var a1 = a[1];
        if (a1 >= p2) a1 -= p2;
        a[0] = a0 + a1;
        a[1] = a0 + p2 - a1;
    }
}

fn inverseDit32(comptime prime: NttPrime32, a: []u32, log_n: u5, w_inv: []const u32, wp_inv: []const u32) void {
    const n = a.len;
    const p = prime.p;
    const p2 = prime.p2;
    const vp2: Vec4u32 = @splat(p2);

    if (n >= 4) {
        const w4_inv = p - prime.stage_roots[2];
        const w4_inv_p = prime.precon(w4_inv);
        var i: usize = 0;
        while (i < n) : (i += 4) {
            var a0 = a[i];
            if (a0 >= p2) a0 -= p2;
            var a1 = a[i + 1];
            if (a1 >= p2) a1 -= p2;
            var a2 = a[i + 2];
            if (a2 >= p2) a2 -= p2;
            var a3 = a[i + 3];
            if (a3 >= p2) a3 -= p2;
            var s0 = a0 + a1;
            if (s0 >= p2) s0 -= p2;
            var s1 = a0 + p2 - a1;
            if (s1 >= p2) s1 -= p2;
            var t0 = a2 + a3;
            if (t0 >= p2) t0 -= p2;
            const t1 = prime.mulLazy(a2 + p2 - a3, w4_inv, w4_inv_p);
            a[i] = s0 + t0;
            a[i + 1] = s1 + t1;
            a[i + 2] = s0 + p2 - t0;
            a[i + 3] = s1 + p2 - t1;
        }
    } else if (n == 2) {
        var a0 = a[0];
        if (a0 >= p2) a0 -= p2;
        var a1 = a[1];
        if (a1 >= p2) a1 -= p2;
        a[0] = a0 + a1;
        a[1] = a0 + p2 - a1;
    }

    var len: usize = 8;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const wi = w_inv[half .. 2 * half];
        const wpi = wp_inv[half .. 2 * half];
        var i: usize = 0;
        while (i < n) : (i += len) {
            var j: usize = 0;
            while (j < half) : (j += 4) {
                const raw_u: Vec4u32 = a[i + j ..][0..4].*;
                const u = @min(raw_u, raw_u -% vp2);
                const t = prime.mulLazyVec(a[i + j + half ..][0..4].*, wi[j..][0..4].*, wpi[j..][0..4].*);
                a[i + j ..][0..4].* = u +% t;
                a[i + j + half ..][0..4].* = u +% vp2 -% t;
            }
        }
    }

    const inv_n: u32 = p - ((p - 1) >> log_n);
    const inv_n_p = prime.precon(inv_n);
    const vp: Vec4u32 = @splat(p);
    const v_inv_n: Vec4u32 = @splat(inv_n);
    const v_inv_np: Vec4u32 = @splat(inv_n_p);
    if (n >= 4) {
        var i: usize = 0;
        while (i < n) : (i += 4) {
            const r = prime.mulLazyVec(a[i..][0..4].*, v_inv_n, v_inv_np);
            a[i..][0..4].* = @min(r, r -% vp);
        }
    } else {
        for (a) |*x| x.* = prime.mulCanon(x.*, inv_n, inv_n_p);
    }
}

fn loadFolded32(comptime prime: NttPrime32, buf: []u32, src: []const u64, n: usize, small_input: bool) void {
    const p = prime.p;
    const first_len = @min(src.len, n);
    if (small_input) {
        for (0..first_len) |i| buf[i] = @intCast(src[i]);
    } else {
        for (0..first_len) |i| buf[i] = @intCast(src[i] % @as(u64, p));
    }
    if (first_len < n) {
        @memset(buf[first_len..n], 0);
    } else if (src.len > n) {
        var pos: usize = n;
        while (pos < src.len) : (pos += n) {
            const chunk = @min(n, src.len - pos);
            for (0..chunk) |k| {
                const v: u32 = if (small_input) @intCast(src[pos + k]) else @intCast(src[pos + k] % @as(u64, p));
                var s = buf[k] + v;
                if (s >= p) s -= p;
                buf[k] = s;
            }
        }
    }
}

fn convolvePrime32(
    comptime prime: NttPrime32,
    dst: []u32,
    a: []const u64,
    b: []const u64,
    n: usize,
    log_n: u5,
    buf_a: []u32,
    buf_b: []u32,
    w_fwd: []u32,
    wp_fwd: []u32,
    w_inv: []u32,
    wp_inv: []u32,
    is_square: bool,
    small_input: bool,
) void {
    const p64: u64 = prime.p;
    buildPackedRoots32(prime, log_n, w_fwd, wp_fwd, w_inv, wp_inv);
    loadFolded32(prime, buf_a, a, n, small_input);
    forwardDif32(prime, buf_a[0..n], w_fwd, wp_fwd);

    if (is_square) {
        for (0..n) |i| {
            const x: u64 = buf_a[i];
            buf_a[i] = @intCast((x * x) % p64);
        }
    } else {
        loadFolded32(prime, buf_b, b, n, small_input);
        forwardDif32(prime, buf_b[0..n], w_fwd, wp_fwd);
        for (0..n) |i| {
            const x: u64 = buf_a[i];
            const y: u64 = buf_b[i];
            buf_a[i] = @intCast((x * y) % p64);
        }
    }
    inverseDit32(prime, buf_a[0..n], log_n, w_inv, wp_inv);
    @memcpy(dst, buf_a[0..dst.len]);
}

fn primesNeeded32(m: u64, max_terms: u128) u8 {
    if (m <= 1 or max_terms == 0) return 1;
    const m1 = m - 1;
    if (m1 <= (@as(u64, 1) << 62)) {
        const m1_sq: u128 = @as(u128, m1) * @as(u128, m1);
        if (m1_sq <= (P32_PROD1 - 1) / max_terms) return 1;
        if (m1_sq <= (P32_PROD2 - 1) / max_terms) return 2;
        if (m1_sq <= (P32_PROD3 - 1) / max_terms) return 3;
        if (m1_sq <= (P32_PROD4 - 1) / max_terms) return 4;
    }
    const m1_bits: usize = 64 - @as(usize, @clz(m1));
    const len_bits: usize = 128 - @as(usize, @clz(max_terms));
    // prod[:5] > 2^148.10, prod[:6] > 2^177.25
    if (2 * m1_bits + len_bits <= 148) return 5;
    std.debug.assert(2 * m1_bits + len_bits <= 177);
    return 6;
}

fn reconstructCrt32(comptime K: usize, mod: Modulus, dst: []u64, res: [K][]const u32) void {
    var basis: [K]u64 = undefined;
    basis[0] = 1;
    inline for (1..K) |i| {
        basis[i] = mod.mul(basis[i - 1], mod.reduceU64(PRIMES32[i - 1].p));
    }
    for (0..dst.len) |idx| {
        var c: [K]u32 = undefined;
        c[0] = res[0][idx];
        inline for (1..K) |j| {
            const pj = PRIMES32[j].p;
            var sum: u64 = 0;
            inline for (0..j) |i| {
                sum += @as(u64, c[i]) * @as(u64, CRT32.prod_mod[j][i]);
            }
            const t: u32 = @intCast(sum % @as(u64, pj));
            const rj = res[j][idx];
            const diff: u32 = if (rj >= t) rj - t else rj + pj - t;
            c[j] = PRIMES32[j].mulCanon(diff, CRT32.inv_prod[j], CRT32.inv_prod_precon[j]);
        }
        var acc: u128 = 0;
        inline for (0..K) |i| {
            acc += @as(u128, c[i]) * @as(u128, basis[i]);
        }
        dst[idx] = mod.reduceU128(acc);
    }
}

fn mulModNtt32(
    alloc: Allocator,
    mod: Modulus,
    dst: []u64,
    a: []const u64,
    b: []const u64,
    n: usize,
    log_n: u5,
) Allocator.Error!void {
    const res_len = @min(dst.len, n);
    const k_primes = primesNeeded32(mod.m, cyclicMaxTerms(a.len, b.len, n));
    const is_square = (a.ptr == b.ptr and a.len == b.len);

    const ntt_bufs: usize = @as(usize, if (is_square) 1 else 2) * n + 4 * n;
    const total_u32 = ntt_bufs + @as(usize, k_primes) * res_len;
    const work = try alloc.alloc(u32, total_u32);
    defer alloc.free(work);

    var off: usize = 0;
    const buf_a = work[off .. off + n];
    off += n;
    const buf_b = if (is_square) work[0..0] else blk: {
        const s = work[off .. off + n];
        off += n;
        break :blk s;
    };
    const w_fwd = work[off .. off + n];
    off += n;
    const wp_fwd = work[off .. off + n];
    off += n;
    const w_inv = work[off .. off + n];
    off += n;
    const wp_inv = work[off .. off + n];
    off += n;

    var res_slices: [6][]u32 = undefined;
    for (0..k_primes) |pi| {
        res_slices[pi] = work[off .. off + res_len];
        off += res_len;
    }

    inline for (0..6) |pi| {
        if (pi < k_primes) {
            convolvePrime32(PRIMES32[pi], res_slices[pi], a, b, n, log_n, buf_a, buf_b, w_fwd, wp_fwd, w_inv, wp_inv, is_square, mod.m <= PRIMES32[pi].p);
        }
    }

    switch (k_primes) {
        1 => for (0..res_len) |i| {
            dst[i] = mod.reduceU64(res_slices[0][i]);
        },
        2 => reconstructCrt32(2, mod, dst[0..res_len], .{ res_slices[0], res_slices[1] }),
        3 => reconstructCrt32(3, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2] }),
        4 => reconstructCrt32(4, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2], res_slices[3] }),
        5 => reconstructCrt32(5, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2], res_slices[3], res_slices[4] }),
        else => reconstructCrt32(6, mod, dst[0..res_len], .{ res_slices[0], res_slices[1], res_slices[2], res_slices[3], res_slices[4], res_slices[5] }),
    }
}

// =============================================================================
// Public Dispatch with Wrap-Around Folding (avoids 2x power-of-2 doubling!)
// =============================================================================

/// Compute cyclic convolution `(a * b) mod (x^n - 1)` where `n` is a power of 2 (`n >= 2`).
/// `dst.len` must equal `n`.
pub fn mulModCyclic(
    alloc: Allocator,
    mod: Modulus,
    dst: []u64,
    a: []const u64,
    b: []const u64,
) Allocator.Error!void {
    const n = dst.len;
    std.debug.assert(n >= 2 and (n & (n - 1)) == 0);
    if (mod.m == 1 or a.len == 0 or b.len == 0) {
        @memset(dst, 0);
        return;
    }
    const log_n: u5 = @intCast(@ctz(n));
    if (comptime has_fast_fma) {
        try mulModNtt49(alloc, mod, dst, a, b, n, log_n);
    } else {
        try mulModNtt32(alloc, mod, dst, a, b, n, log_n);
    }
}

/// Multiply modular polynomials `a` and `b` modulo `mod` via SIMD NTT.
/// `dst.len` must equal `a.len + b.len - 1`.
pub fn mulModNtt(
    alloc: Allocator,
    mod: Modulus,
    dst: []u64,
    a: []const u64,
    b: []const u64,
) Allocator.Error!void {
    if (mod.m == 1) {
        @memset(dst, 0);
        return;
    }
    const out_len = a.len + b.len - 1;
    std.debug.assert(dst.len == out_len);
    if (out_len == 1) {
        dst[0] = mod.mul(a[0], b[0]);
        return;
    }

    var n: usize = 2;
    var log_n: u5 = 1;
    while (n < out_len) {
        n <<= 1;
        log_n += 1;
    }

    // Wrap-around trick: if out_len barely exceeds n/2 (e.g. deg 256 -> 513, deg 1024 -> 2049,
    // deg 4096 -> 8193), compute cyclic convolution of length n/2 and peel off the top `extra` terms!
    const n_lo = n >> 1;
    const extra = out_len - n_lo;
    if (n_lo >= 64 and extra <= @min(n_lo >> 4, 48)) {
        // Compute top `extra` terms directly: dst[n_lo + k] for k in 0..extra
        const fits_u128 = (mod.m <= (@as(u64, 1) << 60) and extra <= 255);
        for (0..extra) |k| {
            const deg_k = n_lo + k;
            const i_lo: usize = if (deg_k >= b.len) deg_k - b.len + 1 else 0;
            const i_hi: usize = @min(deg_k + 1, a.len);
            if (fits_u128) {
                var acc: u128 = 0;
                for (i_lo..i_hi) |i| acc += @as(u128, a[i]) * @as(u128, b[deg_k - i]);
                dst[deg_k] = mod.reduceU128(acc);
            } else {
                var acc_lo: u128 = 0;
                var acc_hi: u64 = 0;
                for (i_lo..i_hi) |i| {
                    const ov = @addWithOverflow(acc_lo, @as(u128, a[i]) * @as(u128, b[deg_k - i]));
                    acc_lo = ov[0];
                    acc_hi += ov[1];
                }
                if (acc_hi == 0) {
                    dst[deg_k] = mod.reduceU128(acc_lo);
                } else {
                    const lo_hi: u64 = @truncate(acc_lo >> 64);
                    const lo_lo: u64 = @truncate(acc_lo);
                    var r = mod.reduceU64(acc_hi);
                    r = mod.reduceU128((@as(u128, r) << 64) | lo_hi);
                    dst[deg_k] = mod.reduceU128((@as(u128, r) << 64) | lo_lo);
                }
            }
        }

        // Cyclic convolution of length n_lo into dst[0..n_lo]
        if (comptime has_fast_fma) {
            try mulModNtt49(alloc, mod, dst[0..n_lo], a, b, n_lo, log_n - 1);
        } else {
            try mulModNtt32(alloc, mod, dst[0..n_lo], a, b, n_lo, log_n - 1);
        }

        // Subtract wrapped high terms: cyclic[k] = true[k] + true[n_lo + k]
        for (0..extra) |k| {
            dst[k] = mod.sub(dst[k], dst[n_lo + k]);
        }
        return;
    }

    if (comptime has_fast_fma) {
        try mulModNtt49(alloc, mod, dst, a, b, n, log_n);
    } else {
        try mulModNtt32(alloc, mod, dst, a, b, n, log_n);
    }
}

fn loadFoldedI64_49(comptime prime: NttPrime49, buf: []f64, src: []const i64, n: usize) void {
    const p_f = prime.p_f;
    const inv_p = prime.inv_p_f;
    const first_len = @min(src.len, n);
    for (0..first_len) |i| {
        const v: f64 = @floatFromInt(src[i]);
        // Inputs fit in |src[i]| <= 2^47 < P/2, so |v| < P/2 directly!
        buf[i] = v;
    }
    if (first_len < n) {
        @memset(buf[first_len..n], 0.0);
    } else if (src.len > n) {
        var pos: usize = n;
        while (pos < src.len) : (pos += n) {
            const chunk = @min(n, src.len - pos);
            for (0..chunk) |k| {
                const s = buf[k] + @as(f64, @floatFromInt(src[pos + k]));
                buf[k] = @mulAdd(f64, -@round(s * inv_p), p_f, s);
            }
        }
    }
}

fn convolveI64Prime49(
    comptime prime: NttPrime49,
    dst: []u64,
    a: []const i64,
    b: []const i64,
    n: usize,
    log_n: u5,
    buf_a: []f64,
    buf_b: []f64,
    w_fwd: []f64,
    wp_fwd: []f64,
    w_inv: []f64,
    wp_inv: []f64,
    is_square: bool,
) void {
    buildPackedRoots49(prime, log_n, w_fwd, wp_fwd, w_inv, wp_inv);
    loadFoldedI64_49(prime, buf_a, a, n);
    forwardDif49(prime, buf_a[0..n], w_fwd, wp_fwd);

    if (is_square) {
        var i: usize = 0;
        while (i < n) : (i += 4) {
            const va: Vec4f64 = buf_a[i..][0..4].*;
            buf_a[i..][0..4].* = prime.mulFmaPairVec(va, va);
        }
    } else {
        loadFoldedI64_49(prime, buf_b, b, n);
        forwardDif49(prime, buf_b[0..n], w_fwd, wp_fwd);
        var i: usize = 0;
        while (i < n) : (i += 4) {
            const va: Vec4f64 = buf_a[i..][0..4].*;
            const vb: Vec4f64 = buf_b[i..][0..4].*;
            buf_a[i..][0..4].* = prime.mulFmaPairVec(va, vb);
        }
    }

    inverseDit49(prime, buf_a[0..n], log_n, w_inv, wp_inv);
    for (0..dst.len) |i| {
        dst[i] = prime.fromCentered(buf_a[i]);
    }
}

/// Fast exact signed integer polynomial multiplication via 1- or 2-prime 49-bit FMA SIMD NTT.
/// Requires `has_fast_fma`, every `|a[i]|, |b[j]| < 2^47`, and `max_abs_bits <= 95`
/// (i.e. `2 * max_abs < P0 * P1 ≈ 2^98`). Returns `false` if preconditions are not met.
pub fn mulSignedI64Ntt(
    alloc: Allocator,
    dst: []IntegerCoeff,
    a: []const i64,
    b: []const i64,
    max_abs_bits: usize,
) Allocator.Error!bool {
    if (!comptime has_fast_fma) return false;
    const out_len = a.len + b.len - 1;
    if (out_len < 64 or out_len > (@as(usize, 1) << 24) or max_abs_bits > 95) return false;

    const is_square = (a.ptr == b.ptr and a.len == b.len);

    var n: usize = 2;
    var log_n: u5 = 1;
    while (n < out_len) {
        n <<= 1;
        log_n += 1;
    }

    // Wrap-around trick: avoid doubling N when out_len barely exceeds n/2!
    const n_lo = n >> 1;
    const extra = out_len - n_lo;
    const use_wrap = (n_lo >= 64 and extra <= @min(n_lo >> 4, 48));
    const eff_bits = max_abs_bits + @as(usize, if (use_wrap) 1 else 0);
    if (eff_bits > 95) return false;
    const k_primes: u8 = if (eff_bits <= 47) 1 else 2;
    const use_n = if (use_wrap) n_lo else n;
    const use_log_n: u5 = if (use_wrap) log_n - 1 else log_n;
    const res_len = if (use_wrap) n_lo else out_len;

    const ntt_f64_len: usize = @as(usize, if (is_square) 1 else 2) * use_n + 4 * use_n;
    const work_f64 = try alloc.alloc(f64, ntt_f64_len);
    defer alloc.free(work_f64);

    var off: usize = 0;
    const buf_a = work_f64[off .. off + use_n];
    off += use_n;
    const buf_b = if (is_square) work_f64[0..0] else blk: {
        const s = work_f64[off .. off + use_n];
        off += use_n;
        break :blk s;
    };
    const w_fwd = work_f64[off .. off + use_n];
    off += use_n;
    const wp_fwd = work_f64[off .. off + use_n];
    off += use_n;
    const w_inv = work_f64[off .. off + use_n];
    off += use_n;
    const wp_inv = work_f64[off .. off + use_n];

    const res_buf = try alloc.alloc(u64, @as(usize, k_primes) * res_len);
    defer alloc.free(res_buf);
    const r0 = res_buf[0..res_len];
    convolveI64Prime49(PRIMES49[0], r0, a, b, use_n, use_log_n, buf_a, buf_b, w_fwd, wp_fwd, w_inv, wp_inv, is_square);

    if (k_primes == 1) {
        const p0 = PRIMES49[0].p;
        const half0 = p0 >> 1;
        for (0..res_len) |i| {
            const v = r0[i];
            const signed: i64 = if (v > half0) -@as(i64, @intCast(p0 - v)) else @intCast(v);
            try dst[i].setI64(alloc, signed);
        }
    } else {
        const r1 = res_buf[res_len .. 2 * res_len];
        convolveI64Prime49(PRIMES49[1], r1, a, b, use_n, use_log_n, buf_a, buf_b, w_fwd, wp_fwd, w_inv, wp_inv, is_square);

        const p0 = PRIMES49[0].p;
        const p1 = PRIMES49[1].p;
        const mod1 = Modulus.init(p1) catch unreachable;
        const inv01_p = mod1.initPrecon(CRT49.inv_prod[1]);
        const half_prod: u128 = P49_PROD2 >> 1;

        for (0..res_len) |i| {
            const c0 = r0[i];
            const c0_mod_p1 = if (c0 >= p1) c0 - p1 else c0;
            const diff1 = if (r1[i] >= c0_mod_p1) r1[i] - c0_mod_p1 else r1[i] + p1 - c0_mod_p1;
            const c1 = mod1.mulPrecon(diff1, inv01_p);
            const x: u128 = @as(u128, c0) + @as(u128, c1) * @as(u128, p0);
            if (x <= half_prod) {
                try dst[i].setInt(alloc, x);
            } else {
                const mag: u128 = P49_PROD2 - x;
                const neg_s: i128 = -@as(i128, @intCast(mag));
                try dst[i].setInt(alloc, neg_s);
            }
        }
    }

    if (use_wrap) {
        // Compute top `extra` terms exactly in i128 and subtract from wrapped dst[0..extra]!
        for (0..extra) |k| {
            const deg_k = n_lo + k;
            const i_lo: usize = if (deg_k >= b.len) deg_k - b.len + 1 else 0;
            const i_hi: usize = @min(deg_k + 1, a.len);
            var acc: i128 = 0;
            for (i_lo..i_hi) |i| {
                acc += @as(i128, a[i]) * @as(i128, b[deg_k - i]);
            }
            try dst[deg_k].setInt(alloc, acc);
            try dst[k].sub(alloc, &dst[k], &dst[deg_k]);
        }
    }
    return true;
}
