// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense univariate polynomials over `Z / mZ` and prime fields `GF(p)` (`chert.polynomial.Modular`).
//!
//! ## Invariants
//! - Coefficients are stored little-endian (`coeffs[i]` is the coefficient of `x^i`).
//! - Every coefficient satisfies `0 <= coeffs[i] < mod.m`.
//! - Leading coefficient is non-zero (`coeffs.len == 0` iff the polynomial is zero).
//! - Value-returning primary API with explicit `std.mem.Allocator` and full OOM safety.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Modulus = @import("../Modulus.zig").Modulus;
const Integer = @import("../Integer.zig").Integer;
const primes = @import("../primes.zig");
const ntt = @import("ntt.zig");

const karatsuba_threshold: usize = 32;
const ntt_threshold_1p: usize = 64;
const ntt_threshold_3p: usize = 128;
const newton_div_threshold: usize = 320;

/// Dense univariate polynomial over `Z / mZ` (`chert.polynomial.Modular`).
pub const Modular = struct {
    mod: Modulus,
    coeffs: []u64 = &.{},

    pub const Error = Allocator.Error || error{
        ModulusMismatch,
        DivisionByZero,
        NotInvertible,
        NonExactDivision,
        NonPrimeModulus,
    };

    pub const DivRem = struct {
        q: Modular,
        r: Modular,

        pub fn deinit(self: *DivRem, alloc: Allocator) void {
            self.q.deinit(alloc);
            self.r.deinit(alloc);
        }
    };

    pub const GcdExt = struct {
        g: Modular,
        s: Modular,
        t: Modular,

        pub fn deinit(self: *GcdExt, alloc: Allocator) void {
            self.g.deinit(alloc);
            self.s.deinit(alloc);
            self.t.deinit(alloc);
        }
    };

    pub const Factor = struct {
        poly: Modular,
        exp: u32,
    };

    pub const Factorization = struct {
        leading: u64,
        factors: []Factor,

        pub fn deinit(self: *Factorization, alloc: Allocator) void {
            for (self.factors) |*f| f.poly.deinit(alloc);
            if (self.factors.len > 0) alloc.free(self.factors);
            self.factors = &.{};
            self.leading = 0;
        }
    };

    // -------------------------------------------------------------------------
    // Lifecycle & constructors
    // -------------------------------------------------------------------------

    pub fn initZero(mod: Modulus) Modular {
        return .{ .mod = mod, .coeffs = &.{} };
    }

    pub fn deinit(self: *Modular, alloc: Allocator) void {
        if (self.coeffs.len > 0) alloc.free(self.coeffs);
        self.coeffs = &.{};
    }

    pub fn clone(self: *const Modular, alloc: Allocator) Allocator.Error!Modular {
        if (self.coeffs.len == 0) return initZero(self.mod);
        const buf = try alloc.dupe(u64, self.coeffs);
        return .{ .mod = self.mod, .coeffs = buf };
    }

    pub fn fromU64(alloc: Allocator, mod: Modulus, c: u64) Allocator.Error!Modular {
        const v = mod.reduceU64(c);
        if (v == 0) return initZero(mod);
        const buf = try alloc.alloc(u64, 1);
        buf[0] = v;
        return .{ .mod = mod, .coeffs = buf };
    }

    pub fn fromI64(alloc: Allocator, mod: Modulus, c: i64) Allocator.Error!Modular {
        const v = mod.fromI64(c);
        if (v == 0) return initZero(mod);
        const buf = try alloc.alloc(u64, 1);
        buf[0] = v;
        return .{ .mod = mod, .coeffs = buf };
    }

    /// Construct polynomial from raw `u64` coefficients (reduced modulo `mod.m` and normalized).
    pub fn fromSlice(alloc: Allocator, mod: Modulus, raw: []const u64) Allocator.Error!Modular {
        var len = raw.len;
        while (len > 0 and mod.reduceU64(raw[len - 1]) == 0) len -= 1;
        if (len == 0) return initZero(mod);
        const buf = try alloc.alloc(u64, len);
        for (0..len) |i| buf[i] = mod.reduceU64(raw[i]);
        return .{ .mod = mod, .coeffs = buf };
    }

    /// Construct monomial `c * x^deg`.
    pub fn fromMonomial(alloc: Allocator, mod: Modulus, c: u64, deg: usize) Allocator.Error!Modular {
        const v = mod.reduceU64(c);
        if (v == 0) return initZero(mod);
        const buf = try alloc.alloc(u64, deg + 1);
        @memset(buf[0..deg], 0);
        buf[deg] = v;
        return .{ .mod = mod, .coeffs = buf };
    }

    /// Trim trailing zeros and shrink buffer to exact normalized length.
    fn fromOwnedNormalized(alloc: Allocator, mod: Modulus, buf: []u64) Allocator.Error!Modular {
        var len = buf.len;
        while (len > 0 and buf[len - 1] == 0) len -= 1;
        if (len == 0) {
            if (buf.len > 0) alloc.free(buf);
            return initZero(mod);
        }
        if (len == buf.len) return .{ .mod = mod, .coeffs = buf };
        const shrunk = try alloc.realloc(buf, len);
        return .{ .mod = mod, .coeffs = shrunk };
    }

    fn fromSliceCanonical(alloc: Allocator, mod: Modulus, raw: []const u64) Allocator.Error!Modular {
        var len = raw.len;
        while (len > 0 and raw[len - 1] == 0) len -= 1;
        if (len == 0) return initZero(mod);
        const buf = try alloc.dupe(u64, raw[0..len]);
        return .{ .mod = mod, .coeffs = buf };
    }

    // -------------------------------------------------------------------------
    // Queries & comparison
    // -------------------------------------------------------------------------

    pub inline fn isZero(self: Modular) bool {
        return self.coeffs.len == 0;
    }

    pub inline fn isOne(self: Modular) bool {
        return self.coeffs.len == 1 and self.coeffs[0] == 1;
    }

    pub inline fn isMonic(self: Modular) bool {
        return self.coeffs.len > 0 and self.coeffs[self.coeffs.len - 1] == 1;
    }

    /// Polynomial degree, or `null` for the zero polynomial.
    pub inline fn degree(self: Modular) ?usize {
        return if (self.coeffs.len == 0) null else self.coeffs.len - 1;
    }

    pub inline fn coeff(self: Modular, i: usize) u64 {
        return if (i < self.coeffs.len) self.coeffs[i] else 0;
    }

    pub inline fn leadingCoeff(self: Modular) u64 {
        return if (self.coeffs.len == 0) 0 else self.coeffs[self.coeffs.len - 1];
    }

    pub fn eql(self: Modular, other: Modular) bool {
        return self.mod.m == other.mod.m and std.mem.eql(u64, self.coeffs, other.coeffs);
    }

    /// Canonical total ordering for deterministic factor sorting: by degree, then coeffs[0..len].
    pub fn compareCanonical(a: Modular, b: Modular) std.math.Order {
        if (a.coeffs.len != b.coeffs.len) {
            return std.math.order(a.coeffs.len, b.coeffs.len);
        }
        for (0..a.coeffs.len) |i| {
            if (a.coeffs[i] != b.coeffs[i]) {
                return std.math.order(a.coeffs[i], b.coeffs[i]);
            }
        }
        return .eq;
    }

    fn checkMod(self: Modular, other: Modular) error{ModulusMismatch}!void {
        if (self.mod.m != other.mod.m) return error.ModulusMismatch;
    }

    // -------------------------------------------------------------------------
    // Basic arithmetic
    // -------------------------------------------------------------------------

    pub fn neg(self: *const Modular, alloc: Allocator) Allocator.Error!Modular {
        if (self.coeffs.len == 0) return initZero(self.mod);
        const buf = try alloc.alloc(u64, self.coeffs.len);
        for (self.coeffs, 0..) |c, i| buf[i] = self.mod.neg(c);
        return .{ .mod = self.mod, .coeffs = buf };
    }

    pub fn scale(self: *const Modular, alloc: Allocator, scalar: u64) Allocator.Error!Modular {
        const s = self.mod.reduceU64(scalar);
        if (self.coeffs.len == 0 or s == 0) return initZero(self.mod);
        if (s == 1) return self.clone(alloc);
        const buf = try alloc.alloc(u64, self.coeffs.len);
        errdefer alloc.free(buf);
        const sp = self.mod.initPrecon(s);
        for (self.coeffs, 0..) |c, i| buf[i] = self.mod.mulPrecon(c, sp);
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    pub fn add(self: *const Modular, alloc: Allocator, other: *const Modular) (Allocator.Error || error{ModulusMismatch})!Modular {
        try self.checkMod(other.*);
        const max_len = @max(self.coeffs.len, other.coeffs.len);
        if (max_len == 0) return initZero(self.mod);
        const buf = try alloc.alloc(u64, max_len);
        errdefer alloc.free(buf);
        const min_len = @min(self.coeffs.len, other.coeffs.len);
        for (0..min_len) |i| buf[i] = self.mod.add(self.coeffs[i], other.coeffs[i]);
        if (self.coeffs.len > min_len) {
            @memcpy(buf[min_len..], self.coeffs[min_len..]);
        } else if (other.coeffs.len > min_len) {
            @memcpy(buf[min_len..], other.coeffs[min_len..]);
        }
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    pub fn sub(self: *const Modular, alloc: Allocator, other: *const Modular) (Allocator.Error || error{ModulusMismatch})!Modular {
        try self.checkMod(other.*);
        const max_len = @max(self.coeffs.len, other.coeffs.len);
        if (max_len == 0) return initZero(self.mod);
        const buf = try alloc.alloc(u64, max_len);
        errdefer alloc.free(buf);
        const min_len = @min(self.coeffs.len, other.coeffs.len);
        for (0..min_len) |i| buf[i] = self.mod.sub(self.coeffs[i], other.coeffs[i]);
        if (self.coeffs.len > min_len) {
            @memcpy(buf[min_len..], self.coeffs[min_len..]);
        } else if (other.coeffs.len > min_len) {
            for (min_len..other.coeffs.len) |i| buf[i] = self.mod.neg(other.coeffs[i]);
        }
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    /// Multiply by `x^k`.
    pub fn shiftLeft(self: *const Modular, alloc: Allocator, k: usize) Allocator.Error!Modular {
        if (self.coeffs.len == 0) return initZero(self.mod);
        if (k == 0) return self.clone(alloc);
        const buf = try alloc.alloc(u64, self.coeffs.len + k);
        @memset(buf[0..k], 0);
        @memcpy(buf[k..], self.coeffs);
        return .{ .mod = self.mod, .coeffs = buf };
    }

    /// Floor divide by `x^k`.
    pub fn shiftRight(self: *const Modular, alloc: Allocator, k: usize) Allocator.Error!Modular {
        if (k >= self.coeffs.len) return initZero(self.mod);
        if (k == 0) return self.clone(alloc);
        const buf = try alloc.dupe(u64, self.coeffs[k..]);
        return .{ .mod = self.mod, .coeffs = buf };
    }

    /// Truncate modulo `x^n`.
    pub fn truncate(self: *const Modular, alloc: Allocator, n: usize) Allocator.Error!Modular {
        if (n == 0 or self.coeffs.len == 0) return initZero(self.mod);
        const take = @min(self.coeffs.len, n);
        const buf = try alloc.dupe(u64, self.coeffs[0..take]);
        errdefer alloc.free(buf);
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    // -------------------------------------------------------------------------
    // Multiplication (Delayed-Reduction Schoolbook + Flat-Scratch Karatsuba + 62-bit NTT)
    // -------------------------------------------------------------------------

    inline fn reduceU192(mod: Modulus, hi: u64, lo: u128) u64 {
        if (hi == 0) return mod.reduceU128(lo);
        const lo_hi: u64 = @truncate(lo >> 64);
        const lo_lo: u64 = @truncate(lo);
        var r = mod.reduceU64(hi);
        r = mod.reduceU128((@as(u128, r) << 64) | lo_hi);
        return mod.reduceU128((@as(u128, r) << 64) | lo_lo);
    }

    fn mulSchoolbook(mod: Modulus, dst: []u64, a: []const u64, b: []const u64) void {
        if (mod.m == 1) {
            @memset(dst, 0);
            return;
        }
        const alen = a.len;
        const blen = b.len;
        const out_len = alen + blen - 1;
        const min_len = @min(alen, blen);

        // Fast path: (m-1)^2 * min_len < 2^128 -> single u128 accumulator per output coefficient!
        const fits_u128 = (mod.m <= (@as(u64, 1) << 60) and min_len <= 255) or
            (mod.m <= (@as(u64, 1) << 32) and min_len <= 65535);
        if (fits_u128) {
            for (0..out_len) |k| {
                const i_lo: usize = if (k >= blen) k - blen + 1 else 0;
                const i_hi: usize = @min(k + 1, alen);
                var acc: u128 = 0;
                var i = i_lo;
                while (i < i_hi) : (i += 1) {
                    acc += @as(u128, a[i]) * @as(u128, b[k - i]);
                }
                dst[k] = mod.reduceU128(acc);
            }
            return;
        }

        // General path: 192-bit accumulator per output coefficient (exact for every u64 modulus).
        for (0..out_len) |k| {
            const i_lo: usize = if (k >= blen) k - blen + 1 else 0;
            const i_hi: usize = @min(k + 1, alen);
            var acc_lo: u128 = 0;
            var acc_hi: u64 = 0;
            var i = i_lo;
            while (i < i_hi) : (i += 1) {
                const prod: u128 = @as(u128, a[i]) * @as(u128, b[k - i]);
                const ov = @addWithOverflow(acc_lo, prod);
                acc_lo = ov[0];
                acc_hi += ov[1];
            }
            dst[k] = reduceU192(mod, acc_hi, acc_lo);
        }
    }

    fn mulLowSchoolbook(mod: Modulus, dst: []u64, a: []const u64, b: []const u64) void {
        const n = dst.len;
        if (n == 0 or mod.m == 1) {
            @memset(dst, 0);
            return;
        }
        const alen = @min(a.len, n);
        const blen = @min(b.len, n);
        const min_len = @min(alen, blen);
        const fits_u128 = (mod.m <= (@as(u64, 1) << 60) and min_len <= 255) or
            (mod.m <= (@as(u64, 1) << 32) and min_len <= 65535);
        if (fits_u128) {
            for (0..n) |k| {
                const i_lo: usize = if (k >= blen) k - blen + 1 else 0;
                const i_hi: usize = @min(k + 1, alen);
                if (i_lo >= i_hi) {
                    dst[k] = 0;
                    continue;
                }
                var acc: u128 = 0;
                var i = i_lo;
                while (i < i_hi) : (i += 1) {
                    acc += @as(u128, a[i]) * @as(u128, b[k - i]);
                }
                dst[k] = mod.reduceU128(acc);
            }
            return;
        }
        for (0..n) |k| {
            const i_lo: usize = if (k >= blen) k - blen + 1 else 0;
            const i_hi: usize = @min(k + 1, alen);
            if (i_lo >= i_hi) {
                dst[k] = 0;
                continue;
            }
            var acc_lo: u128 = 0;
            var acc_hi: u64 = 0;
            var i = i_lo;
            while (i < i_hi) : (i += 1) {
                const prod: u128 = @as(u128, a[i]) * @as(u128, b[k - i]);
                const ov = @addWithOverflow(acc_lo, prod);
                acc_lo = ov[0];
                acc_hi += ov[1];
            }
            dst[k] = reduceU192(mod, acc_hi, acc_lo);
        }
    }

    fn karatsubaScratchSize(la: usize, lb: usize) usize {
        const m = @max(la, lb);
        if (m < karatsuba_threshold) return 0;
        // Upper bound: geometric sum <= 4 * m + 64
        return 4 * m + 128;
    }

    fn mulKaratsubaScratch(mod: Modulus, dst: []u64, a: []const u64, b: []const u64, scratch: []u64) void {
        if (a.len == 0 or b.len == 0) {
            @memset(dst, 0);
            return;
        }
        if (a.len < karatsuba_threshold or b.len < karatsuba_threshold) {
            mulSchoolbook(mod, dst, a, b);
            return;
        }
        if (a.len < b.len) {
            mulKaratsubaScratch(mod, dst, b, a, scratch);
            return;
        }
        const half = (a.len + 1) / 2;
        if (b.len <= half) {
            @memset(dst, 0);
            const lo_len = half + b.len - 1;
            const hi_a = a[half..];
            const hi_len = hi_a.len + b.len - 1;
            const hi = scratch[0..hi_len];
            const sub_scratch = scratch[hi_len..];
            mulKaratsubaScratch(mod, dst[0..lo_len], a[0..half], b, sub_scratch);
            mulKaratsubaScratch(mod, hi, hi_a, b, sub_scratch);
            for (hi, 0..) |v, i| dst[half + i] = mod.add(dst[half + i], v);
            return;
        }

        const a0 = a[0..half];
        const a1 = a[half..];
        const b0 = b[0..half];
        const b1 = b[half..];

        const z0_len = a0.len + b0.len - 1;
        const z2_len = a1.len + b1.len - 1;
        const sa_len = half;
        const sb_len = half;
        const z1_len = sa_len + sb_len - 1;

        const sa = scratch[0..sa_len];
        const sb = scratch[sa_len .. sa_len + sb_len];
        const z1 = scratch[sa_len + sb_len .. sa_len + sb_len + z1_len];
        const sub_scratch = scratch[sa_len + sb_len + z1_len ..];

        // Compute z0 directly into dst[0..z0_len] and z2 directly into dst[2*half..2*half+z2_len]
        @memset(dst, 0);
        mulKaratsubaScratch(mod, dst[0..z0_len], a0, b0, sub_scratch);
        mulKaratsubaScratch(mod, dst[2 * half .. 2 * half + z2_len], a1, b1, sub_scratch);

        for (0..a1.len) |i| sa[i] = mod.add(a0[i], a1[i]);
        for (a1.len..half) |i| sa[i] = a0[i];
        for (0..b1.len) |i| sb[i] = mod.add(b0[i], b1[i]);
        for (b1.len..half) |i| sb[i] = b0[i];

        mulKaratsubaScratch(mod, z1, sa, sb, sub_scratch);

        // z1 = z1 - z0 - z2
        for (0..z0_len) |i| z1[i] = mod.sub(z1[i], dst[i]);
        for (0..z2_len) |i| z1[i] = mod.sub(z1[i], dst[2 * half + i]);

        // dst += x^half * z1
        for (0..z1_len) |i| dst[half + i] = mod.add(dst[half + i], z1[i]);
    }

    pub fn mulSlice(alloc: Allocator, mod: Modulus, dst: []u64, a: []const u64, b: []const u64) Allocator.Error!void {
        if (a.len == 0 or b.len == 0) {
            @memset(dst, 0);
            return;
        }
        const min_len = @min(a.len, b.len);
        if (min_len < karatsuba_threshold) {
            mulSchoolbook(mod, dst, a, b);
            return;
        }
        const ntt_thresh = if (mod.m <= (@as(u64, 1) << 30)) ntt_threshold_1p else ntt_threshold_3p;
        if (min_len >= ntt_thresh and a.len + b.len - 1 <= (@as(usize, 1) << 23)) {
            return ntt.mulModNtt(alloc, mod, dst, a, b);
        }
        const sc_len = karatsubaScratchSize(a.len, b.len);
        const scratch = try alloc.alloc(u64, sc_len);
        defer alloc.free(scratch);
        mulKaratsubaScratch(mod, dst, a, b, scratch);
    }

    fn mulLowSlice(alloc: Allocator, mod: Modulus, dst: []u64, a: []const u64, b: []const u64) Allocator.Error!void {
        const n = dst.len;
        if (n == 0 or a.len == 0 or b.len == 0) {
            @memset(dst, 0);
            return;
        }
        const aa = a[0..@min(a.len, n)];
        const bb = b[0..@min(b.len, n)];
        if (n < 48 or @min(aa.len, bb.len) < karatsuba_threshold) {
            mulLowSchoolbook(mod, dst, aa, bb);
            return;
        }
        const full_len = aa.len + bb.len - 1;
        if (full_len <= n) {
            try mulSlice(alloc, mod, dst[0..full_len], aa, bb);
            @memset(dst[full_len..n], 0);
            return;
        }
        const full = try alloc.alloc(u64, full_len);
        defer alloc.free(full);
        try mulSlice(alloc, mod, full, aa, bb);
        @memcpy(dst, full[0..n]);
    }

    pub fn mul(self: *const Modular, alloc: Allocator, other: *const Modular) (Allocator.Error || error{ModulusMismatch})!Modular {
        try self.checkMod(other.*);
        if (self.coeffs.len == 0 or other.coeffs.len == 0) return initZero(self.mod);
        const out_len = self.coeffs.len + other.coeffs.len - 1;
        const buf = try alloc.alloc(u64, out_len);
        errdefer alloc.free(buf);
        try mulSlice(alloc, self.mod, buf, self.coeffs, other.coeffs);
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    // -------------------------------------------------------------------------
    // Division (Shoup Basecase + Newton Inversion O(M(n)) + Precomputed Inverse)
    // -------------------------------------------------------------------------

    /// Power-series inverse `dst[0..n] = f^{-1} mod x^n` given `f[0]` invertible (`lc_inv = f[0]^{-1}`).
    fn invSeriesSlice(alloc: Allocator, mod: Modulus, dst: []u64, f: []const u64, lc_inv: u64) Allocator.Error!void {
        const n = dst.len;
        if (n == 0) return;
        dst[0] = lc_inv;
        if (n == 1) return;

        // Fast delayed-u128 basecase for first min(n, 32) terms (eliminates 5 Newton steps!).
        const base_n = @min(n, 32);
        const lc_inv_p = mod.initPrecon(lc_inv);
        const chunk: usize = blk_c: {
            if (mod.m <= 1) break :blk_c 1024;
            const m1: u128 = mod.m - 1;
            const mp = m1 * m1;
            break :blk_c @intCast(@min((std.math.maxInt(u128) - m1) / mp, @as(u128, 4096)));
        };
        for (1..base_n) |i| {
            const lim = @min(i, f.len - 1);
            var j: usize = 1;
            var acc_mod: u64 = 0;
            while (j <= lim) {
                const end = @min(j + chunk, lim + 1);
                var acc: u128 = acc_mod;
                while (j < end) : (j += 1) {
                    acc += @as(u128, f[j]) * @as(u128, dst[i - j]);
                }
                acc_mod = mod.reduceU128(acc);
            }
            dst[i] = mod.neg(if (lc_inv == 1) acc_mod else mod.mulPrecon(acc_mod, lc_inv_p));
        }
        if (n <= base_n) return;

        // Allocate reusable workspace (size nextPow2(n) for cyclic middle product).
        var max_m: usize = 2;
        while (max_m < n) max_m <<= 1;
        const tmp1 = try alloc.alloc(u64, max_m);
        defer alloc.free(tmp1);
        const tmp2 = try alloc.alloc(u64, n);
        defer alloc.free(tmp2);

        var k: usize = base_n;
        while (k < n) {
            const next_k = @min(2 * k, n);
            const flen = @min(f.len, next_k);
            // Compute tmp1[k..next_k] = (f[0..flen] * dst[0..k])[k..next_k].
            // Using cyclic convolution of length M = nextPow2(next_k) >= next_k:
            // wrapped indices >= M satisfy j - M <= flen + k - 2 - M < k, never touching [k..next_k)!
            var m_cyc: usize = 2;
            while (m_cyc < next_k) m_cyc <<= 1;
            if (k >= 64 and m_cyc <= (@as(usize, 1) << 23)) {
                try ntt.mulModCyclic(alloc, mod, tmp1[0..m_cyc], f[0..flen], dst[0..k]);
            } else {
                try mulLowSlice(alloc, mod, tmp1[0..next_k], f[0..flen], dst[0..k]);
            }
            const hi_len = next_k - k;
            // tmp2[0..hi_len] = (tmp1[k..next_k] * dst[0..min(k, hi_len)]) mod x^{hi_len}
            try mulLowSlice(alloc, mod, tmp2[0..hi_len], tmp1[k..next_k], dst[0..@min(k, hi_len)]);
            for (0..hi_len) |i| {
                dst[k + i] = mod.neg(tmp2[i]);
            }
            k = next_k;
        }
    }

    /// Basecase in-place remainder `r[0..r_len] mod b[0..b_len]` using Shoup precomputation.
    /// Optionally records quotient into `q_opt` (length `>= r_len - (b_len - 1)`).
    /// Returns normalized remainder length.
    fn divRemBasecaseInPlace(
        mod: Modulus,
        r: []u64,
        r_len_in: usize,
        b: []const u64,
        lc_inv: u64,
        q_opt: ?[]u64,
    ) usize {
        const d_deg = b.len - 1;
        if (r_len_in < b.len) return r_len_in;
        const q_len = r_len_in - d_deg;
        const is_monic = (lc_inv == 1);
        const lc_inv_p = if (is_monic) undefined else mod.initPrecon(lc_inv);

        var i: usize = q_len;
        while (i > 0) {
            i -= 1;
            const lead = r[i + d_deg];
            if (lead == 0) {
                if (q_opt) |qb| qb[i] = 0;
                continue;
            }
            const qi = if (is_monic) lead else mod.mulPrecon(lead, lc_inv_p);
            if (q_opt) |qb| qb[i] = qi;
            r[i + d_deg] = 0;
            const qi_p = mod.initPrecon(qi);
            const r_slice = r[i .. i + d_deg];
            for (0..d_deg) |j| {
                const sub_term = mod.mulPrecon(b[j], qi_p);
                r_slice[j] = mod.sub(r_slice[j], sub_term);
            }
        }
        var r_len: usize = d_deg;
        while (r_len > 0 and r[r_len - 1] == 0) r_len -= 1;
        return r_len;
    }

    /// Precomputed divisor context for repeated fast reductions modulo a monic polynomial `f` of degree `d >= 1`.
    const MonicPreinv = struct {
        mod: Modulus,
        f: []const u64, // monic, len = d + 1
        inv_rev_f: []u64, // len = d when d >= newton_div_threshold, else empty

        fn init(alloc: Allocator, f: *const Modular) Allocator.Error!MonicPreinv {
            std.debug.assert(f.coeffs.len >= 2 and f.leadingCoeff() == 1);
            const d = f.coeffs.len - 1;
            if (d < newton_div_threshold) {
                return .{ .mod = f.mod, .f = f.coeffs, .inv_rev_f = &.{} };
            }
            const rev_f = try alloc.alloc(u64, d);
            defer alloc.free(rev_f);
            for (0..d) |i| rev_f[i] = f.coeffs[d - i];
            const inv_rev = try alloc.alloc(u64, d);
            errdefer alloc.free(inv_rev);
            try invSeriesSlice(alloc, f.mod, inv_rev, rev_f, 1);
            return .{ .mod = f.mod, .f = f.coeffs, .inv_rev_f = inv_rev };
        }

        fn deinit(self: *MonicPreinv, alloc: Allocator) void {
            if (self.inv_rev_f.len > 0) alloc.free(self.inv_rev_f);
            self.inv_rev_f = &.{};
        }

        /// Reduce `a[0..a.len]` modulo monic `f` into `dst[0..d]`, returning normalized length.
        fn remSlice(self: *const MonicPreinv, alloc: Allocator, dst: []u64, a: []const u64) Allocator.Error!usize {
            const d = self.f.len - 1;
            var alen = a.len;
            while (alen > 0 and a[alen - 1] == 0) alen -= 1;
            if (alen <= d) {
                if (alen > 0) @memcpy(dst[0..alen], a[0..alen]);
                return alen;
            }
            if (self.inv_rev_f.len == 0 or alen - d < newton_div_threshold) {
                const r_tmp = try alloc.dupe(u64, a[0..alen]);
                defer alloc.free(r_tmp);
                const rlen = divRemBasecaseInPlace(self.mod, r_tmp, alen, self.f, 1, null);
                if (rlen > 0) @memcpy(dst[0..rlen], r_tmp[0..rlen]);
                return rlen;
            }
            if (alen > 2 * d) {
                const a_view = Modular{ .mod = self.mod, .coeffs = @constCast(a[0..alen]) };
                const f_view = Modular{ .mod = self.mod, .coeffs = @constCast(self.f) };
                var qr = try a_view.divRemNewton(alloc, &f_view, 1);
                defer qr.deinit(alloc);
                if (qr.r.coeffs.len > 0) @memcpy(dst[0..qr.r.coeffs.len], qr.r.coeffs);
                return qr.r.coeffs.len;
            }
            // Newton remainder for alen <= 2*d:
            const q_len = alen - d;
            std.debug.assert(q_len <= self.inv_rev_f.len);
            const work = try alloc.alloc(u64, 2 * q_len + d);
            defer alloc.free(work);
            const rev_a = work[0..q_len];
            const q = work[q_len .. 2 * q_len];
            const qb_lo = work[2 * q_len .. 2 * q_len + d];

            for (0..q_len) |i| rev_a[i] = a[alen - 1 - i];
            try mulLowSlice(alloc, self.mod, q, rev_a, self.inv_rev_f[0..q_len]);
            // Reverse q in place
            for (0..q_len / 2) |i| std.mem.swap(u64, &q[i], &q[q_len - 1 - i]);
            try mulLowSlice(alloc, self.mod, qb_lo, q, self.f[0..d]);
            for (0..d) |i| dst[i] = self.mod.sub(a[i], qb_lo[i]);
            var rlen = d;
            while (rlen > 0 and dst[rlen - 1] == 0) rlen -= 1;
            return rlen;
        }

        /// Multiply `a` and `b` modulo `f` (where `a.len, b.len <= d`), returning normalized length in `dst[0..d]`.
        fn mulModSlice(self: *const MonicPreinv, alloc: Allocator, dst: []u64, a: []const u64, b: []const u64, prod_buf: []u64) Allocator.Error!usize {
            if (a.len == 0 or b.len == 0) return 0;
            const plen = a.len + b.len - 1;
            try mulSlice(alloc, self.mod, prod_buf[0..plen], a, b);
            return self.remSlice(alloc, dst, prod_buf[0..plen]);
        }

        /// Shift `a` by `x` and reduce modulo monic `f` in-place in `buf[0..d]` (`O(d)`!).
        fn shiftXModInPlace(self: *const MonicPreinv, buf: []u64, len: usize) usize {
            if (len == 0) return 0;
            const d = self.f.len - 1;
            if (len < d) {
                var i: usize = len;
                while (i > 0) : (i -= 1) buf[i] = buf[i - 1];
                buf[0] = 0;
                return len + 1;
            }
            // len == d: top coeff becomes buf[d - 1], reduce by lead * f[0..d]
            const lead = buf[d - 1];
            const lp = self.mod.initPrecon(lead);
            var i: usize = d - 1;
            while (i > 0) : (i -= 1) {
                const sub_term = self.mod.mulPrecon(self.f[i], lp);
                buf[i] = self.mod.sub(buf[i - 1], sub_term);
            }
            buf[0] = self.mod.neg(self.mod.mulPrecon(self.f[0], lp));
            var nlen = d;
            while (nlen > 0 and buf[nlen - 1] == 0) nlen -= 1;
            return nlen;
        }
    };

    pub fn makeMonic(self: *const Modular, alloc: Allocator) (Allocator.Error || error{NotInvertible})!Modular {
        if (self.coeffs.len == 0) return initZero(self.mod);
        const lc = self.leadingCoeff();
        if (lc == 1) return self.clone(alloc);
        const lc_inv = try self.mod.inv(lc);
        return self.scale(alloc, lc_inv);
    }

    /// Delayed-`u128` basecase division (`O(q_len + d_deg)` modular reductions instead of `O(q_len * d_deg)`!).
    /// Computes `q[0..q_len]` and `r[0..d_deg]` such that `a == q * b + r`.
    fn divRemDelayedU128(
        alloc: Allocator,
        mod: Modulus,
        a: []const u64,
        b: []const u64,
        lc_inv: u64,
        q: []u64,
        r: []u64,
    ) Allocator.Error!void {
        const d_deg = b.len - 1;
        const q_len = a.len - d_deg;
        const is_monic = (lc_inv == 1);
        const lc_inv_p = if (is_monic) undefined else mod.initPrecon(lc_inv);
        const chunk: usize = blk_c: {
            if (mod.m <= 1) break :blk_c 1024;
            const m1: u128 = mod.m - 1;
            const mp = m1 * m1;
            break :blk_c @intCast(@min((std.math.maxInt(u128) - m1) / mp, @as(u128, 4096)));
        };

        // Reverse `b[0..d_deg]` into `b_rev[t] = b[d_deg - 1 - t]` for sequential dot products!
        var b_rev_stack: [384]u64 = undefined;
        const b_rev: []u64 = if (d_deg <= 384) b_rev_stack[0..d_deg] else try alloc.alloc(u64, d_deg);
        defer if (d_deg > 384) alloc.free(b_rev);
        for (0..d_deg) |t| b_rev[t] = b[d_deg - 1 - t];

        // Compute q top-down: q[i] = lc_inv * (a[i + d_deg] - sum_{t=0}^{cnt-1} q[i + 1 + t] * b_rev[t]).
        var i: usize = q_len;
        while (i > 0) {
            i -= 1;
            const cnt = @min(d_deg, q_len - 1 - i);
            var sub_mod: u64 = 0;
            if (cnt > 0) {
                const qs = q[i + 1 .. i + 1 + cnt];
                const bs = b_rev[0..cnt];
                if (chunk >= cnt) {
                    var acc0: u128 = 0;
                    var acc1: u128 = 0;
                    var acc2: u128 = 0;
                    var acc3: u128 = 0;
                    var t: usize = 0;
                    while (t + 4 <= cnt) : (t += 4) {
                        acc0 += @as(u128, qs[t]) * @as(u128, bs[t]);
                        acc1 += @as(u128, qs[t + 1]) * @as(u128, bs[t + 1]);
                        acc2 += @as(u128, qs[t + 2]) * @as(u128, bs[t + 2]);
                        acc3 += @as(u128, qs[t + 3]) * @as(u128, bs[t + 3]);
                    }
                    var sum: u128 = acc0 + acc1 + acc2 + acc3;
                    while (t < cnt) : (t += 1) sum += @as(u128, qs[t]) * @as(u128, bs[t]);
                    sub_mod = mod.reduceU128(sum);
                } else {
                    var t: usize = 0;
                    while (t < cnt) {
                        const end = @min(t + chunk, cnt);
                        var acc: u128 = sub_mod;
                        while (t < end) : (t += 1) acc += @as(u128, qs[t]) * @as(u128, bs[t]);
                        sub_mod = mod.reduceU128(acc);
                    }
                }
            }
            const diff = mod.sub(a[i + d_deg], sub_mod);
            q[i] = if (is_monic) diff else mod.mulPrecon(diff, lc_inv_p);
        }

        // Compute remainder r[k] = a[k] - sum_{j=0}^{min(k, q_len-1)} q[j] * b[k - j]
        // Note b[k - j] = b_rev[d_deg - 1 - k + j], which is ALSO sequential in j!
        for (0..d_deg) |k| {
            const cnt = @min(k + 1, q_len);
            const qs = q[0..cnt];
            const bs = b_rev[d_deg - 1 - k .. d_deg - 1 - k + cnt];
            var sub_mod: u64 = 0;
            if (chunk >= cnt) {
                var acc0: u128 = 0;
                var acc1: u128 = 0;
                var acc2: u128 = 0;
                var acc3: u128 = 0;
                var j: usize = 0;
                while (j + 4 <= cnt) : (j += 4) {
                    acc0 += @as(u128, qs[j]) * @as(u128, bs[j]);
                    acc1 += @as(u128, qs[j + 1]) * @as(u128, bs[j + 1]);
                    acc2 += @as(u128, qs[j + 2]) * @as(u128, bs[j + 2]);
                    acc3 += @as(u128, qs[j + 3]) * @as(u128, bs[j + 3]);
                }
                var sum: u128 = acc0 + acc1 + acc2 + acc3;
                while (j < cnt) : (j += 1) sum += @as(u128, qs[j]) * @as(u128, bs[j]);
                sub_mod = mod.reduceU128(sum);
            } else {
                var j: usize = 0;
                while (j < cnt) {
                    const end = @min(j + chunk, cnt);
                    var acc: u128 = sub_mod;
                    while (j < end) : (j += 1) acc += @as(u128, qs[j]) * @as(u128, bs[j]);
                    sub_mod = mod.reduceU128(acc);
                }
            }
            r[k] = mod.sub(a[k], sub_mod);
        }
    }

    pub fn divRem(self: *const Modular, alloc: Allocator, divisor: *const Modular) Error!DivRem {
        try self.checkMod(divisor.*);
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.coeffs.len < divisor.coeffs.len) {
            return .{ .q = initZero(self.mod), .r = try self.clone(alloc) };
        }
        const lc_inv = try self.mod.inv(divisor.leadingCoeff());
        const d_deg = divisor.coeffs.len - 1;
        const q_len = self.coeffs.len - d_deg;

        if (d_deg == 0) {
            const q = try self.scale(alloc, lc_inv);
            return .{ .q = q, .r = initZero(self.mod) };
        }

        if (q_len < newton_div_threshold or d_deg < newton_div_threshold) {
            var q_buf: ?[]u64 = try alloc.alloc(u64, q_len);
            errdefer if (q_buf) |qb| alloc.free(qb);
            var r_buf: ?[]u64 = try alloc.alloc(u64, d_deg);
            errdefer if (r_buf) |rb| alloc.free(rb);

            try divRemDelayedU128(alloc, self.mod, self.coeffs, divisor.coeffs, lc_inv, q_buf.?, r_buf.?);
            var q = try fromOwnedNormalized(alloc, self.mod, q_buf.?);
            q_buf = null;
            errdefer q.deinit(alloc);
            const r = try fromOwnedNormalized(alloc, self.mod, r_buf.?);
            r_buf = null;
            return .{ .q = q, .r = r };
        }
        return self.divRemNewton(alloc, divisor, lc_inv);
    }

    fn divRemNewton(self: *const Modular, alloc: Allocator, divisor: *const Modular, lc_inv: u64) Allocator.Error!DivRem {
        const d_deg = divisor.coeffs.len - 1;
        const q_len = self.coeffs.len - d_deg;

        const rev_a = try alloc.alloc(u64, q_len);
        defer alloc.free(rev_a);
        for (0..q_len) |i| rev_a[i] = self.coeffs[self.coeffs.len - 1 - i];

        const rev_b_len = @min(divisor.coeffs.len, q_len);
        const rev_b = try alloc.alloc(u64, rev_b_len);
        defer alloc.free(rev_b);
        for (0..rev_b_len) |i| rev_b[i] = divisor.coeffs[d_deg - i];

        const inv_rev_b = try alloc.alloc(u64, q_len);
        defer alloc.free(inv_rev_b);
        try invSeriesSlice(alloc, self.mod, inv_rev_b, rev_b, lc_inv);

        var q_buf: ?[]u64 = try alloc.alloc(u64, q_len);
        errdefer if (q_buf) |qb| alloc.free(qb);
        try mulLowSlice(alloc, self.mod, q_buf.?, rev_a, inv_rev_b);
        // Reverse rev_q in place to obtain q
        for (0..q_len / 2) |i| std.mem.swap(u64, &q_buf.?[i], &q_buf.?[q_len - 1 - i]);

        // r = a - q * b (deg(r) < d_deg).
        // When d_deg >= 64, compute (a - q * b) mod (x^M - 1) with M = nextPow2(d_deg)
        // in HALF the NTT size!
        var r_buf: ?[]u64 = try alloc.alloc(u64, d_deg);
        errdefer if (r_buf) |rb| alloc.free(rb);

        var m_cyc: usize = 2;
        while (m_cyc < d_deg) m_cyc <<= 1;
        if (d_deg >= 64 and m_cyc <= (@as(usize, 1) << 23)) {
            const cyc = try alloc.alloc(u64, m_cyc);
            defer alloc.free(cyc);
            try ntt.mulModCyclic(alloc, self.mod, cyc, q_buf.?, divisor.coeffs);
            @memcpy(r_buf.?, self.coeffs[0..d_deg]);
            var pos: usize = m_cyc;
            while (pos < self.coeffs.len) : (pos += m_cyc) {
                const lim = @min(d_deg, self.coeffs.len - pos);
                for (0..lim) |i| r_buf.?[i] = self.mod.add(r_buf.?[i], self.coeffs[pos + i]);
            }
            for (0..d_deg) |i| r_buf.?[i] = self.mod.sub(r_buf.?[i], cyc[i]);
        } else {
            try mulLowSlice(alloc, self.mod, r_buf.?, q_buf.?, divisor.coeffs[0..d_deg]);
            for (0..d_deg) |i| r_buf.?[i] = self.mod.sub(self.coeffs[i], r_buf.?[i]);
        }

        var q = try fromOwnedNormalized(alloc, self.mod, q_buf.?);
        q_buf = null;
        errdefer q.deinit(alloc);
        const r = try fromOwnedNormalized(alloc, self.mod, r_buf.?);
        r_buf = null;
        return .{ .q = q, .r = r };
    }

    pub fn divExact(self: *const Modular, alloc: Allocator, divisor: *const Modular) Error!Modular {
        var qr = try self.divRem(alloc, divisor);
        defer qr.r.deinit(alloc);
        errdefer qr.q.deinit(alloc);
        if (!qr.r.isZero()) return error.NonExactDivision;
        const q = qr.q;
        qr.q = initZero(self.mod);
        return q;
    }

    pub fn rem(self: *const Modular, alloc: Allocator, divisor: *const Modular) Error!Modular {
        try self.checkMod(divisor.*);
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.coeffs.len < divisor.coeffs.len) return self.clone(alloc);
        const d_deg = divisor.coeffs.len - 1;
        if (d_deg == 0) {
            _ = try self.mod.inv(divisor.leadingCoeff());
            return initZero(self.mod);
        }
        const q_len = self.coeffs.len - d_deg;
        if (q_len < newton_div_threshold or d_deg < newton_div_threshold) {
            const lc_inv = try self.mod.inv(divisor.leadingCoeff());
            const r_buf = try alloc.dupe(u64, self.coeffs);
            errdefer alloc.free(r_buf);
            _ = divRemBasecaseInPlace(self.mod, r_buf, self.coeffs.len, divisor.coeffs, lc_inv, null);
            return fromOwnedNormalized(alloc, self.mod, r_buf);
        }
        var qr = try self.divRem(alloc, divisor);
        qr.q.deinit(alloc);
        return qr.r;
    }

    pub fn derivative(self: *const Modular, alloc: Allocator) Allocator.Error!Modular {
        if (self.coeffs.len <= 1) return initZero(self.mod);
        const buf = try alloc.alloc(u64, self.coeffs.len - 1);
        errdefer alloc.free(buf);
        for (1..self.coeffs.len) |i| {
            const mult = self.mod.reduceU64(@intCast(i));
            buf[i - 1] = self.mod.mul(self.coeffs[i], mult);
        }
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    /// Evaluate `self(x)` via Horner's method.
    pub fn eval(self: *const Modular, x_raw: u64) u64 {
        if (self.coeffs.len == 0) return 0;
        const x = self.mod.reduceU64(x_raw);
        const xp = self.mod.initPrecon(x);
        var acc: u64 = self.coeffs[self.coeffs.len - 1];
        var i: usize = self.coeffs.len - 1;
        while (i > 0) {
            i -= 1;
            acc = self.mod.add(self.coeffs[i], self.mod.mulPrecon(acc, xp));
        }
        return acc;
    }

    /// Polynomial composition `self(g(x))` via Horner's method.
    pub fn compose(self: *const Modular, alloc: Allocator, g: *const Modular) (Allocator.Error || error{ModulusMismatch})!Modular {
        try self.checkMod(g.*);
        if (self.coeffs.len == 0) return initZero(self.mod);
        var acc = try fromU64(alloc, self.mod, self.coeffs[self.coeffs.len - 1]);
        errdefer acc.deinit(alloc);
        var i: usize = self.coeffs.len - 1;
        while (i > 0) {
            i -= 1;
            const prod = try acc.mul(alloc, g);
            acc.deinit(alloc);
            acc = prod;
            if (self.coeffs[i] != 0) {
                var c = try fromU64(alloc, self.mod, self.coeffs[i]);
                defer c.deinit(alloc);
                const next = try acc.add(alloc, &c);
                acc.deinit(alloc);
                acc = next;
            }
        }
        return acc;
    }

    pub fn pow(self: *const Modular, alloc: Allocator, exp: u64) Allocator.Error!Modular {
        if (exp == 0) return fromU64(alloc, self.mod, 1);
        if (self.isZero()) return initZero(self.mod);
        var result = try fromU64(alloc, self.mod, 1);
        errdefer result.deinit(alloc);
        var base = try self.clone(alloc);
        defer base.deinit(alloc);
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) {
                const next = result.mul(alloc, &base) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ModulusMismatch => unreachable,
                };
                result.deinit(alloc);
                result = next;
            }
            if (e > 1) {
                const sq = base.mul(alloc, &base) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ModulusMismatch => unreachable,
                };
                base.deinit(alloc);
                base = sq;
            }
        }
        return result;
    }

    /// Fast `x^exp mod f` where `f` is monic of degree `d >= 1` using left-to-right binary
    /// exponentiation (squaring + `O(d)` shift-by-`x`).
    fn xPowModPreinv(alloc: Allocator, exp: u64, preinv: *const MonicPreinv) Allocator.Error!Modular {
        const d = preinv.f.len - 1;
        if (exp == 0) return fromU64(alloc, preinv.mod, 1);
        if (exp < d) return fromMonomial(alloc, preinv.mod, 1, @intCast(exp));

        const work = try alloc.alloc(u64, 4 * d);
        defer alloc.free(work);
        var cur = work[0..d];
        var next = work[d .. 2 * d];
        const prod_buf = work[2 * d .. 4 * d];

        // Start from highest bit of exp; skip directly to x^k where k fits < d!
        const bits: u6 = @intCast(63 - @clz(exp));
        cur[0] = 1;
        var cur_len: usize = 1;
        var b_idx: usize = @as(usize, bits) + 1;
        while (b_idx > 0) {
            b_idx -= 1;
            if (cur_len == 0) return initZero(preinv.mod);
            if (cur_len > 1 or cur[0] != 1) {
                cur_len = try preinv.mulModSlice(alloc, next, cur[0..cur_len], cur[0..cur_len], prod_buf);
                std.mem.swap([]u64, &cur, &next);
            }
            if (((exp >> @intCast(b_idx)) & 1) != 0) {
                cur_len = preinv.shiftXModInPlace(cur, cur_len);
            }
        }
        return fromSliceCanonical(alloc, preinv.mod, cur[0..cur_len]);
    }

    /// Fast `base^exp mod f` where `f` is monic of degree `d >= 1` using `MonicPreinv`.
    fn powModPreinv(alloc: Allocator, base_in: *const Modular, exp: u64, preinv: *const MonicPreinv) Allocator.Error!Modular {
        const d = preinv.f.len - 1;
        if (exp == 0) return fromU64(alloc, preinv.mod, 1);
        if (base_in.isZero()) return initZero(preinv.mod);

        const work = try alloc.alloc(u64, 5 * d);
        defer alloc.free(work);
        var res = work[0..d];
        var base = work[d .. 2 * d];
        var tmp = work[2 * d .. 3 * d];
        const prod_buf = work[3 * d .. 5 * d];

        var b_len = try preinv.remSlice(alloc, base, base_in.coeffs);
        if (b_len == 0) return initZero(preinv.mod);

        var has_res = false;
        var r_len: usize = 0;
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) {
                if (!has_res) {
                    @memcpy(res[0..b_len], base[0..b_len]);
                    r_len = b_len;
                    has_res = true;
                } else {
                    r_len = try preinv.mulModSlice(alloc, tmp, res[0..r_len], base[0..b_len], prod_buf);
                    std.mem.swap([]u64, &res, &tmp);
                }
            }
            if (e > 1) {
                b_len = try preinv.mulModSlice(alloc, tmp, base[0..b_len], base[0..b_len], prod_buf);
                std.mem.swap([]u64, &base, &tmp);
            }
        }
        return fromSliceCanonical(alloc, preinv.mod, res[0..r_len]);
    }

    /// Compute `self^exp mod modulus_poly`.
    pub fn powMod(self: *const Modular, alloc: Allocator, exp: u64, modulus_poly: *const Modular) Error!Modular {
        try self.checkMod(modulus_poly.*);
        if (modulus_poly.isZero()) return error.DivisionByZero;
        if (modulus_poly.coeffs.len == 1) {
            _ = try self.mod.inv(modulus_poly.leadingCoeff());
            return initZero(self.mod);
        }
        if (exp == 0) return fromU64(alloc, self.mod, 1);

        var f_monic = try modulus_poly.makeMonic(alloc);
        defer f_monic.deinit(alloc);
        var preinv = try MonicPreinv.init(alloc, &f_monic);
        defer preinv.deinit(alloc);
        return powModPreinv(alloc, self, exp, &preinv);
    }

    /// Compute `self^exp mod modulus_poly` for an arbitrary non-negative `Integer` exponent.
    pub fn powModInteger(self: *const Modular, alloc: Allocator, exp: *const Integer, modulus_poly: *const Modular) Error!Modular {
        try self.checkMod(modulus_poly.*);
        if (modulus_poly.isZero()) return error.DivisionByZero;
        if (modulus_poly.coeffs.len == 1) {
            _ = try self.mod.inv(modulus_poly.leadingCoeff());
            return initZero(self.mod);
        }
        if (exp.isZero()) return fromU64(alloc, self.mod, 1);

        var f_monic = try modulus_poly.makeMonic(alloc);
        defer f_monic.deinit(alloc);
        var preinv = try MonicPreinv.init(alloc, &f_monic);
        defer preinv.deinit(alloc);

        const d = f_monic.coeffs.len - 1;
        const work = try alloc.alloc(u64, 5 * d);
        defer alloc.free(work);
        var res = work[0..d];
        var base = work[d .. 2 * d];
        var tmp = work[2 * d .. 3 * d];
        const prod_buf = work[3 * d .. 5 * d];

        const b_len = try preinv.remSlice(alloc, base, self.coeffs);
        if (b_len == 0) return initZero(self.mod);

        var scratch: [1]u64 = undefined;
        const big = exp.asBig(&scratch);
        const bit_len = big.bitLength();

        res[0] = 1;
        var r_len: usize = 1;
        var bit: usize = bit_len;
        while (bit > 0) {
            bit -= 1;
            if (r_len == 0) return initZero(self.mod);
            if (r_len > 1 or res[0] != 1) {
                r_len = try preinv.mulModSlice(alloc, tmp, res[0..r_len], res[0..r_len], prod_buf);
                std.mem.swap([]u64, &res, &tmp);
            }
            if (big.testBit(bit)) {
                r_len = try preinv.mulModSlice(alloc, tmp, res[0..r_len], base[0..b_len], prod_buf);
                std.mem.swap([]u64, &res, &tmp);
            }
        }
        return fromSliceCanonical(alloc, self.mod, res[0..r_len]);
    }

    // -------------------------------------------------------------------------
    // Brent–Kung Baby-Step Giant-Step Modular Composition `h(g) mod f`
    // -------------------------------------------------------------------------

    const BabyStepTable = struct {
        d: usize,
        m: usize,
        /// `m + 1` rows of length `d`: row `j` is `g^j mod f` (zero-padded to `d`).
        rows: []u64,
        lens: []usize,

        fn init(alloc: Allocator, g: *const Modular, preinv: *const MonicPreinv) Allocator.Error!BabyStepTable {
            const d = preinv.f.len - 1;
            const m: usize = @max(1, std.math.sqrt(d) + 1);
            const rows = try alloc.alloc(u64, (m + 1) * d);
            errdefer alloc.free(rows);
            @memset(rows, 0);
            const lens = try alloc.alloc(usize, m + 1);
            errdefer alloc.free(lens);

            // row 0 = 1
            rows[0] = 1;
            lens[0] = 1;

            // row 1 = g mod f
            lens[1] = try preinv.remSlice(alloc, rows[d .. 2 * d], g.coeffs);

            const prod_buf = try alloc.alloc(u64, 2 * d);
            defer alloc.free(prod_buf);
            const g1 = rows[d .. d + lens[1]];
            for (2..m + 1) |j| {
                const prev = rows[(j - 1) * d .. (j - 1) * d + lens[j - 1]];
                lens[j] = try preinv.mulModSlice(alloc, rows[j * d .. (j + 1) * d], prev, g1, prod_buf);
            }
            return .{ .d = d, .m = m, .rows = rows, .lens = lens };
        }

        fn deinit(self: *BabyStepTable, alloc: Allocator) void {
            alloc.free(self.rows);
            alloc.free(self.lens);
        }

        /// Compute `h(g) mod f` where `h.len <= d` using precomputed baby steps.
        fn compose(self: *const BabyStepTable, alloc: Allocator, h: []const u64, preinv: *const MonicPreinv) Allocator.Error!Modular {
            const d = self.d;
            const m = self.m;
            const mod = preinv.mod;
            var hlen = h.len;
            while (hlen > 0 and h[hlen - 1] == 0) hlen -= 1;
            if (hlen == 0) return initZero(mod);
            if (hlen == 1) return fromU64(alloc, mod, h[0]);

            const num_blocks = (hlen + m - 1) / m;
            const work = try alloc.alloc(u64, 5 * d);
            defer alloc.free(work);
            var acc = work[0..d];
            var block = work[d .. 2 * d];
            var tmp = work[2 * d .. 3 * d];
            const prod_buf = work[3 * d .. 5 * d];

            const gm = self.rows[m * d .. m * d + self.lens[m]];
            const fits_u128 = (mod.m <= (@as(u64, 1) << 60) and m <= 255) or
                (mod.m <= (@as(u64, 1) << 32) and m <= 65535);

            var acc_len: usize = 0;
            var k: usize = num_blocks;
            while (k > 0) {
                k -= 1;
                const start = k * m;
                const end = @min(start + m, hlen);
                const cnt = end - start;

                // block = sum_{j=0}^{cnt-1} h[start + j] * rows[j]
                if (fits_u128) {
                    for (0..d) |col| {
                        var sum: u128 = 0;
                        for (0..cnt) |j| {
                            const hj = h[start + j];
                            if (hj != 0) {
                                sum += @as(u128, hj) * @as(u128, self.rows[j * d + col]);
                            }
                        }
                        block[col] = mod.reduceU128(sum);
                    }
                } else {
                    for (0..d) |col| {
                        var sum_lo: u128 = 0;
                        var sum_hi: u64 = 0;
                        for (0..cnt) |j| {
                            const hj = h[start + j];
                            if (hj != 0) {
                                const prod: u128 = @as(u128, hj) * @as(u128, self.rows[j * d + col]);
                                const ov = @addWithOverflow(sum_lo, prod);
                                sum_lo = ov[0];
                                sum_hi += ov[1];
                            }
                        }
                        block[col] = reduceU192(mod, sum_hi, sum_lo);
                    }
                }
                var blk_len = d;
                while (blk_len > 0 and block[blk_len - 1] == 0) blk_len -= 1;

                if (k == num_blocks - 1) {
                    if (blk_len > 0) @memcpy(acc[0..blk_len], block[0..blk_len]);
                    acc_len = blk_len;
                } else {
                    if (acc_len > 0) {
                        acc_len = try preinv.mulModSlice(alloc, tmp, acc[0..acc_len], gm, prod_buf);
                        std.mem.swap([]u64, &acc, &tmp);
                    }
                    const max_l = @max(acc_len, blk_len);
                    for (acc_len..max_l) |i| acc[i] = 0;
                    for (0..blk_len) |i| acc[i] = mod.add(acc[i], block[i]);
                    acc_len = max_l;
                    while (acc_len > 0 and acc[acc_len - 1] == 0) acc_len -= 1;
                }
            }
            return fromSliceCanonical(alloc, mod, acc[0..acc_len]);
        }
    };

    fn composeModPreinv(alloc: Allocator, h: *const Modular, g: *const Modular, preinv: *const MonicPreinv) Allocator.Error!Modular {
        var tbl = try BabyStepTable.init(alloc, g, preinv);
        defer tbl.deinit(alloc);
        return tbl.compose(alloc, h.coeffs, preinv);
    }

    // -------------------------------------------------------------------------
    // Resultant, GCD & Extended GCD (Zero-Allocation In-Place Euclidean + Shoup)
    // -------------------------------------------------------------------------

    /// Exact resultant `Res(self, other) mod p` over a field `GF(p)[x]`.
    pub fn resultant(self: *const Modular, alloc: Allocator, other: *const Modular) Error!u64 {
        try self.checkMod(other.*);
        if (self.isZero() or other.isZero()) return 0;
        const da0 = self.degree().?;
        const db0 = other.degree().?;
        if (da0 == 0 and db0 == 0) return if (self.mod.m == 1) 0 else 1;
        if (da0 == 0) return self.mod.pow(self.coeffs[0], @intCast(db0));
        if (db0 == 0) return self.mod.pow(other.coeffs[0], @intCast(da0));

        const max_len = @max(self.coeffs.len, other.coeffs.len);
        const buf = try alloc.alloc(u64, 2 * max_len);
        defer alloc.free(buf);
        var a = buf[0..max_len];
        var b = buf[max_len .. 2 * max_len];
        @memcpy(a[0..self.coeffs.len], self.coeffs);
        @memcpy(b[0..other.coeffs.len], other.coeffs);
        var alen = self.coeffs.len;
        var blen = other.coeffs.len;

        var res: u64 = 1;
        while (blen > 1) {
            const da = alen - 1;
            const db = blen - 1;
            const lc_b = b[db];
            const lc_inv = try self.mod.inv(lc_b);
            const rlen = divRemBasecaseInPlace(self.mod, a, alen, b[0..blen], lc_inv, null);
            if (rlen == 0) return 0;

            const dr = rlen - 1;
            if ((da & 1) == 1 and (db & 1) == 1) {
                res = self.mod.neg(res);
            }
            const diff = da - dr;
            if (diff == 1) {
                res = self.mod.mul(res, lc_b);
            } else {
                res = self.mod.mul(res, self.mod.pow(lc_b, @intCast(diff)));
            }

            std.mem.swap([]u64, &a, &b);
            alen = blen;
            blen = rlen;
        }
        return self.mod.mul(res, self.mod.pow(b[0], @intCast(alen - 1)));
    }

    /// Canonical monic greatest common divisor (`gcd(0, 0) = 0`).
    pub fn gcd(self: *const Modular, alloc: Allocator, other: *const Modular) Error!Modular {
        try self.checkMod(other.*);
        if (self.isZero()) return other.makeMonic(alloc);
        if (other.isZero()) return self.makeMonic(alloc);

        const big_p = if (self.coeffs.len >= other.coeffs.len) self else other;
        const small_p = if (self.coeffs.len >= other.coeffs.len) other else self;
        const max_len = big_p.coeffs.len;
        const buf = try alloc.alloc(u64, 2 * max_len);
        defer alloc.free(buf);
        var a = buf[0..max_len];
        var b = buf[max_len .. 2 * max_len];
        var alen: usize = 0;
        var blen: usize = 0;

        // First step may have large degree gap -> use fast Newton rem if large.
        if (big_p.coeffs.len - small_p.coeffs.len >= newton_div_threshold and small_p.coeffs.len >= newton_div_threshold) {
            var r_init = try big_p.rem(alloc, small_p);
            defer r_init.deinit(alloc);
            @memcpy(a[0..small_p.coeffs.len], small_p.coeffs);
            alen = small_p.coeffs.len;
            if (r_init.coeffs.len > 0) @memcpy(b[0..r_init.coeffs.len], r_init.coeffs);
            blen = r_init.coeffs.len;
        } else {
            @memcpy(a[0..big_p.coeffs.len], big_p.coeffs);
            alen = big_p.coeffs.len;
            @memcpy(b[0..small_p.coeffs.len], small_p.coeffs);
            blen = small_p.coeffs.len;
        }

        while (blen > 0) {
            const lc_inv = try self.mod.inv(b[blen - 1]);
            if (blen == 1) {
                return fromU64(alloc, self.mod, 1);
            }
            const rlen = divRemBasecaseInPlace(self.mod, a, alen, b[0..blen], lc_inv, null);
            std.mem.swap([]u64, &a, &b);
            alen = blen;
            blen = rlen;
        }

        const lc = a[alen - 1];
        const out = try alloc.alloc(u64, alen);
        if (lc == 1) {
            @memcpy(out, a[0..alen]);
        } else {
            const lc_inv = try self.mod.inv(lc);
            const lp = self.mod.initPrecon(lc_inv);
            for (0..alen) |i| out[i] = self.mod.mulPrecon(a[i], lp);
        }
        return .{ .mod = self.mod, .coeffs = out };
    }

    /// Extended Euclidean algorithm: returns `{ g, s, t }` with `g` monic and `self*s + other*t == g`.
    pub fn gcdExt(self: *const Modular, alloc: Allocator, other: *const Modular) Error!GcdExt {
        try self.checkMod(other.*);
        if (self.isZero() and other.isZero()) {
            return .{ .g = initZero(self.mod), .s = initZero(self.mod), .t = initZero(self.mod) };
        }
        if (other.isZero()) {
            const lc_inv = try self.mod.inv(self.leadingCoeff());
            var g = try self.scale(alloc, lc_inv);
            errdefer g.deinit(alloc);
            const s = try fromU64(alloc, self.mod, lc_inv);
            return .{ .g = g, .s = s, .t = initZero(self.mod) };
        }
        if (self.isZero()) {
            const lc_inv = try self.mod.inv(other.leadingCoeff());
            var g = try other.scale(alloc, lc_inv);
            errdefer g.deinit(alloc);
            const t = try fromU64(alloc, self.mod, lc_inv);
            return .{ .g = g, .s = initZero(self.mod), .t = t };
        }

        const max_len = @max(self.coeffs.len, other.coeffs.len) + 2;
        // Flat workspace: r0, r1, s0, s1, t0, t1, q_buf, prod_buf
        const work = try alloc.alloc(u64, 8 * max_len);
        defer alloc.free(work);
        var r0 = work[0 * max_len .. 1 * max_len];
        var r1 = work[1 * max_len .. 2 * max_len];
        var s0 = work[2 * max_len .. 3 * max_len];
        var s1 = work[3 * max_len .. 4 * max_len];
        var t0 = work[4 * max_len .. 5 * max_len];
        var t1 = work[5 * max_len .. 6 * max_len];
        const q_buf = work[6 * max_len .. 7 * max_len];
        const prod_buf = work[7 * max_len .. 8 * max_len];

        @memcpy(r0[0..self.coeffs.len], self.coeffs);
        var r0_len = self.coeffs.len;
        @memcpy(r1[0..other.coeffs.len], other.coeffs);
        var r1_len = other.coeffs.len;

        s0[0] = 1;
        var s0_len: usize = 1;
        var s1_len: usize = 0;

        var t0_len: usize = 0;
        t1[0] = 1;
        var t1_len: usize = 1;

        while (r1_len > 0) {
            if (r0_len < r1_len) {
                std.mem.swap([]u64, &r0, &r1);
                std.mem.swap(usize, &r0_len, &r1_len);
                std.mem.swap([]u64, &s0, &s1);
                std.mem.swap(usize, &s0_len, &s1_len);
                std.mem.swap([]u64, &t0, &t1);
                std.mem.swap(usize, &t0_len, &t1_len);
                continue;
            }
            const lc_inv = try self.mod.inv(r1[r1_len - 1]);
            const q_len_raw = r0_len - (r1_len - 1);
            const r_rem_len = divRemBasecaseInPlace(self.mod, r0, r0_len, r1[0..r1_len], lc_inv, q_buf[0..q_len_raw]);
            var q_len = q_len_raw;
            while (q_len > 0 and q_buf[q_len - 1] == 0) q_len -= 1;

            // Update r: (r0, r1) = (r1, r0_rem)
            std.mem.swap([]u64, &r0, &r1);
            r0_len = r1_len;
            r1_len = r_rem_len;

            // Update s: s0 = s0 - q * s1, then swap(s0, s1)
            s0_len = try subMulSliceInPlace(alloc, self.mod, s0, s0_len, q_buf[0..q_len], s1[0..s1_len], prod_buf);
            std.mem.swap([]u64, &s0, &s1);
            std.mem.swap(usize, &s0_len, &s1_len);

            // Update t: t0 = t0 - q * t1, then swap(t0, t1)
            t0_len = try subMulSliceInPlace(alloc, self.mod, t0, t0_len, q_buf[0..q_len], t1[0..t1_len], prod_buf);
            std.mem.swap([]u64, &t0, &t1);
            std.mem.swap(usize, &t0_len, &t1_len);
        }

        const lc = r0[r0_len - 1];
        const lc_inv = try self.mod.inv(lc);
        if (lc_inv != 1) {
            const lp = self.mod.initPrecon(lc_inv);
            for (0..r0_len) |i| r0[i] = self.mod.mulPrecon(r0[i], lp);
            for (0..s0_len) |i| s0[i] = self.mod.mulPrecon(s0[i], lp);
            for (0..t0_len) |i| t0[i] = self.mod.mulPrecon(t0[i], lp);
        }

        var g = try fromSliceCanonical(alloc, self.mod, r0[0..r0_len]);
        errdefer g.deinit(alloc);
        var s = try fromSliceCanonical(alloc, self.mod, s0[0..s0_len]);
        errdefer s.deinit(alloc);
        const t = try fromSliceCanonical(alloc, self.mod, t0[0..t0_len]);
        return .{ .g = g, .s = s, .t = t };
    }

    /// Compute `dst[0..dst_len] -= q * u` in-place, returning normalized new length of `dst`.
    fn subMulSliceInPlace(
        alloc: Allocator,
        mod: Modulus,
        dst: []u64,
        dst_len: usize,
        q: []const u64,
        u: []const u64,
        prod_buf: []u64,
    ) Allocator.Error!usize {
        if (q.len == 0 or u.len == 0) return dst_len;
        const p_len = q.len + u.len - 1;
        if (p_len > dst_len) @memset(dst[dst_len..p_len], 0);
        const new_cap = @max(dst_len, p_len);

        if (q.len == 1) {
            const qp = mod.initPrecon(q[0]);
            for (0..u.len) |i| dst[i] = mod.sub(dst[i], mod.mulPrecon(u[i], qp));
        } else if (q.len == 2) {
            // Most common case (~99% of Euclidean steps): linear quotient q0 + q1*x!
            const q0 = q[0];
            const q1 = q[1];
            const q0p = mod.initPrecon(q0);
            const q1p = mod.initPrecon(q1);
            if (q0 != 0) {
                for (0..u.len) |i| dst[i] = mod.sub(dst[i], mod.mulPrecon(u[i], q0p));
            }
            for (0..u.len) |i| dst[i + 1] = mod.sub(dst[i + 1], mod.mulPrecon(u[i], q1p));
        } else {
            try mulSlice(alloc, mod, prod_buf[0..p_len], q, u);
            for (0..p_len) |i| dst[i] = mod.sub(dst[i], prod_buf[i]);
        }
        var nlen = new_cap;
        while (nlen > 0 and dst[nlen - 1] == 0) nlen -= 1;
        return nlen;
    }

    // -------------------------------------------------------------------------
    // Factorization over GF(p)[x] (Yun Square-Free + Frobenius BSGS DDF + Norm EDF)
    // -------------------------------------------------------------------------

    /// Extract exact `p`-th root of a polynomial whose non-zero terms all have degree divisible by `p`.
    fn pthRoot(self: *const Modular, alloc: Allocator) Allocator.Error!Modular {
        const p_usize: usize = @intCast(self.mod.m);
        if (self.coeffs.len == 0) return initZero(self.mod);
        const deg = self.coeffs.len - 1;
        const new_len = deg / p_usize + 1;
        const buf = try alloc.alloc(u64, new_len);
        for (0..new_len) |i| {
            buf[i] = self.coeffs[i * p_usize];
        }
        return fromOwnedNormalized(alloc, self.mod, buf);
    }

    fn appendOrMergeSquareFree(
        alloc: Allocator,
        list: *std.ArrayList(Factor),
        poly: *Modular,
        exp: u32,
    ) Allocator.Error!void {
        if (poly.coeffs.len <= 1) {
            poly.deinit(alloc);
            return;
        }
        for (list.items) |*item| {
            if (item.exp == exp) {
                const prod = item.poly.mul(alloc, poly) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ModulusMismatch => unreachable,
                };
                item.poly.deinit(alloc);
                item.poly = prod;
                poly.deinit(alloc);
                return;
            }
        }
        try list.append(alloc, .{ .poly = poly.*, .exp = exp });
        poly.* = initZero(poly.mod);
    }

    fn squareFreeRec(
        alloc: Allocator,
        f: *const Modular,
        mult: u32,
        out: *std.ArrayList(Factor),
    ) Error!void {
        if (f.coeffs.len <= 1) return;
        var df = try f.derivative(alloc);
        defer df.deinit(alloc);

        if (df.isZero()) {
            var root = try f.pthRoot(alloc);
            defer root.deinit(alloc);
            const p_mult: u32 = std.math.mul(u32, mult, @intCast(f.mod.m)) catch return error.OutOfMemory;
            try squareFreeRec(alloc, &root, p_mult, out);
            return;
        }

        var c = try f.gcd(alloc, &df);
        defer c.deinit(alloc);
        var w = try f.divExact(alloc, &c);
        defer w.deinit(alloc);

        var i: u32 = 1;
        while (w.coeffs.len > 1) : (i += 1) {
            var y = try w.gcd(alloc, &c);
            errdefer y.deinit(alloc);
            var z = try w.divExact(alloc, &y);
            errdefer z.deinit(alloc);
            if (z.coeffs.len > 1) {
                try appendOrMergeSquareFree(alloc, out, &z, i * mult);
            } else {
                z.deinit(alloc);
            }
            const next_c = try c.divExact(alloc, &y);
            c.deinit(alloc);
            c = next_c;
            w.deinit(alloc);
            w = y;
        }

        if (c.coeffs.len > 1) {
            var root = try c.pthRoot(alloc);
            defer root.deinit(alloc);
            const p_mult: u32 = std.math.mul(u32, mult, @intCast(f.mod.m)) catch return error.OutOfMemory;
            try squareFreeRec(alloc, &root, p_mult, out);
        }
    }

    /// Square-free factorization over prime field `GF(p)[x]`.
    pub fn squareFree(self: *const Modular, alloc: Allocator) Error!Factorization {
        if (!primes.isPrimeU64(self.mod.m)) return error.NonPrimeModulus;
        return self.squareFreeUnchecked(alloc);
    }

    fn squareFreeUnchecked(self: *const Modular, alloc: Allocator) Error!Factorization {
        if (self.isZero()) return .{ .leading = 0, .factors = &.{} };
        const lc = self.leadingCoeff();
        if (self.coeffs.len == 1) return .{ .leading = lc, .factors = &.{} };

        var monic = try self.makeMonic(alloc);
        defer monic.deinit(alloc);

        var list: std.ArrayList(Factor) = .empty;
        errdefer {
            for (list.items) |*item| item.poly.deinit(alloc);
            list.deinit(alloc);
        }
        try squareFreeRec(alloc, &monic, 1, &list);

        std.mem.sort(Factor, list.items, {}, struct {
            fn lessThan(_: void, a: Factor, b: Factor) bool {
                return a.exp < b.exp;
            }
        }.lessThan);

        return .{
            .leading = lc,
            .factors = try list.toOwnedSlice(alloc),
        };
    }

    /// Compute Frobenius norm `prod_{j=0}^{d-1} b^{p^j} mod g` given `xp_g = x^p mod g`
    /// in `O(log d)` Brent–Kung modular compositions!
    fn frobeniusNormPreinv(
        alloc: Allocator,
        b: *const Modular,
        xp_g: *const Modular,
        d: usize,
        preinv: *const MonicPreinv,
    ) Allocator.Error!Modular {
        if (d == 1) return b.clone(alloc);

        const deg_g = preinv.f.len - 1;
        const prod_buf = try alloc.alloc(u64, 2 * deg_g);
        defer alloc.free(prod_buf);
        const rem_buf = try alloc.alloc(u64, deg_g);
        defer alloc.free(rem_buf);

        var acc = initZero(preinv.mod);
        errdefer acc.deinit(alloc);
        var has_acc = false;

        var cur_prod = try b.clone(alloc);
        defer cur_prod.deinit(alloc);
        var cur_xp = try xp_g.clone(alloc);
        defer cur_xp.deinit(alloc);

        var rem_d = d;
        while (rem_d > 0) {
            if ((rem_d & 1) != 0) {
                if (!has_acc) {
                    acc = try cur_prod.clone(alloc);
                    has_acc = true;
                } else {
                    var acc_shifted = try composeModPreinv(alloc, &acc, &cur_xp, preinv);
                    defer acc_shifted.deinit(alloc);
                    const rlen = try preinv.mulModSlice(alloc, rem_buf, acc_shifted.coeffs, cur_prod.coeffs, prod_buf);
                    acc.deinit(alloc);
                    acc = try fromSliceCanonical(alloc, preinv.mod, rem_buf[0..rlen]);
                }
            }
            rem_d >>= 1;
            if (rem_d > 0) {
                var tbl = try BabyStepTable.init(alloc, &cur_xp, preinv);
                defer tbl.deinit(alloc);

                var prod_shifted = try tbl.compose(alloc, cur_prod.coeffs, preinv);
                defer prod_shifted.deinit(alloc);
                const rlen = try preinv.mulModSlice(alloc, rem_buf, cur_prod.coeffs, prod_shifted.coeffs, prod_buf);
                cur_prod.deinit(alloc);
                cur_prod = try fromSliceCanonical(alloc, preinv.mod, rem_buf[0..rlen]);

                if (rem_d > 1 or has_acc) {
                    const next_xp = try tbl.compose(alloc, cur_xp.coeffs, preinv);
                    cur_xp.deinit(alloc);
                    cur_xp = next_xp;
                }
            }
        }
        return acc;
    }

    /// Equal-degree factorization (Cantor–Zassenhaus with Frobenius norm) for a monic
    /// square-free polynomial `g` that is a product of distinct monic irreducibles of exact degree `d`.
    fn edfSplit(
        alloc: Allocator,
        g: *const Modular,
        xp_in: *const Modular,
        d: usize,
        exp: u32,
        rng: std.Random,
        out: *std.ArrayList(Factor),
    ) Error!void {
        const g_deg = g.degree().?;
        if (g_deg == d) {
            var copy = try g.clone(alloc);
            errdefer copy.deinit(alloc);
            try out.append(alloc, .{ .poly = copy, .exp = exp });
            return;
        }

        const p = g.mod.m;
        var preinv = try MonicPreinv.init(alloc, g);
        defer preinv.deinit(alloc);

        var xp_g = try xp_in.rem(alloc, g);
        defer xp_g.deinit(alloc);

        var one_poly = try fromU64(alloc, g.mod, 1);
        defer one_poly.deinit(alloc);

        var a_buf = try alloc.alloc(u64, g_deg);
        defer alloc.free(a_buf);

        while (true) {
            for (0..g_deg) |i| {
                a_buf[i] = g.mod.reduceU64(rng.int(u64));
            }
            var a = try fromSliceCanonical(alloc, g.mod, a_buf);
            defer a.deinit(alloc);
            if (a.coeffs.len <= 1) continue;

            if (p <= 1000) {
                var g1 = try a.gcd(alloc, g);
                if (g1.coeffs.len > 1 and g1.coeffs.len < g.coeffs.len) {
                    defer g1.deinit(alloc);
                    var g2 = try g.divExact(alloc, &g1);
                    defer g2.deinit(alloc);
                    try edfSplit(alloc, &g1, &xp_g, d, exp, rng, out);
                    try edfSplit(alloc, &g2, &xp_g, d, exp, rng, out);
                    return;
                }
                g1.deinit(alloc);
            }

            var split_cand = initZero(g.mod);
            defer split_cand.deinit(alloc);

            if (p > 2) {
                // a^((p^d - 1)/2) = Norm_d(a^((p - 1)/2)) mod g!
                var b = try powModPreinv(alloc, &a, (p - 1) >> 1, &preinv);
                defer b.deinit(alloc);
                var pw = try frobeniusNormPreinv(alloc, &b, &xp_g, d, &preinv);
                defer pw.deinit(alloc);
                split_cand = try pw.sub(alloc, &one_poly);
            } else {
                // Characteristic 2: trace(a) = sum_{j=0}^{d-1} a^(2^j) mod g.
                var acc = try a.clone(alloc);
                errdefer acc.deinit(alloc);
                var cur = try a.clone(alloc);
                defer cur.deinit(alloc);
                const prod_buf = try alloc.alloc(u64, 2 * g_deg);
                defer alloc.free(prod_buf);
                const rem_buf = try alloc.alloc(u64, g_deg);
                defer alloc.free(rem_buf);
                for (1..d) |_| {
                    const rlen = try preinv.mulModSlice(alloc, rem_buf, cur.coeffs, cur.coeffs, prod_buf);
                    cur.deinit(alloc);
                    cur = try fromSliceCanonical(alloc, g.mod, rem_buf[0..rlen]);

                    const next_acc = try acc.add(alloc, &cur);
                    acc.deinit(alloc);
                    acc = next_acc;
                }
                split_cand = acc;
            }

            var factor1 = try split_cand.gcd(alloc, g);
            if (factor1.coeffs.len > 1 and factor1.coeffs.len < g.coeffs.len) {
                defer factor1.deinit(alloc);
                var factor2 = try g.divExact(alloc, &factor1);
                defer factor2.deinit(alloc);
                try edfSplit(alloc, &factor1, &xp_g, d, exp, rng, out);
                try edfSplit(alloc, &factor2, &xp_g, d, exp, rng, out);
                return;
            }
            factor1.deinit(alloc);
        }
    }

    /// Complete monic irreducible factorization over prime field `GF(p)[x]`.
    pub fn factor(self: *const Modular, alloc: Allocator) Error!Factorization {
        if (!primes.isPrimeU64(self.mod.m)) return error.NonPrimeModulus;
        if (self.isZero()) return .{ .leading = 0, .factors = &.{} };
        const lc = self.leadingCoeff();
        if (self.coeffs.len == 1) return .{ .leading = lc, .factors = &.{} };

        var sqf = try self.squareFreeUnchecked(alloc);
        defer sqf.deinit(alloc);

        var irreds: std.ArrayList(Factor) = .empty;
        errdefer {
            for (irreds.items) |*item| item.poly.deinit(alloc);
            irreds.deinit(alloc);
        }

        var x_poly = try fromMonomial(alloc, self.mod, 1, 1);
        defer x_poly.deinit(alloc);

        var prng = std.Random.DefaultPrng.init(0xC4E27_C2_ED);
        const rng = prng.random();

        for (sqf.factors) |sq_item| {
            var f_star = try sq_item.poly.clone(alloc);
            defer f_star.deinit(alloc);

            if (f_star.coeffs.len <= 2) {
                if (f_star.coeffs.len == 2) {
                    var copy = try f_star.clone(alloc);
                    errdefer copy.deinit(alloc);
                    try irreds.append(alloc, .{ .poly = copy, .exp = sq_item.exp });
                }
                continue;
            }

            var preinv = try MonicPreinv.init(alloc, &f_star);
            defer preinv.deinit(alloc);

            // Compute X_p = x^p mod f_star ONCE via fast shift-and-square!
            var xp = try xPowModPreinv(alloc, self.mod.m, &preinv);
            defer xp.deinit(alloc);

            var bsgs: ?BabyStepTable = null;
            defer if (bsgs) |*t| t.deinit(alloc);

            var h = try xp.clone(alloc);
            defer h.deinit(alloc);

            var d: usize = 1;
            while (f_star.degree()) |fdeg| {
                if (fdeg < 2 * d) break;
                if (d > 1) {
                    // h = h^p mod f_star = h(xp) mod f_star via cached Brent–Kung BSGS!
                    if (bsgs == null) {
                        bsgs = try BabyStepTable.init(alloc, &xp, &preinv);
                    }
                    const next_h = try bsgs.?.compose(alloc, h.coeffs, &preinv);
                    h.deinit(alloc);
                    h = next_h;
                }

                var h_minus_x = try h.sub(alloc, &x_poly);
                defer h_minus_x.deinit(alloc);

                var g = try h_minus_x.gcd(alloc, &f_star);
                defer g.deinit(alloc);

                if (g.coeffs.len > 1) {
                    try edfSplit(alloc, &g, &xp, d, sq_item.exp, rng, &irreds);
                    const next_f = try f_star.divExact(alloc, &g);
                    f_star.deinit(alloc);
                    f_star = next_f;

                    if (bsgs) |*t| {
                        t.deinit(alloc);
                        bsgs = null;
                    }
                    preinv.deinit(alloc);

                    if (f_star.coeffs.len > 1) {
                        preinv = try MonicPreinv.init(alloc, &f_star);
                        const h_red = try h.rem(alloc, &f_star);
                        h.deinit(alloc);
                        h = h_red;
                        const xp_red = try xp.rem(alloc, &f_star);
                        xp.deinit(alloc);
                        xp = xp_red;
                    } else {
                        preinv = .{ .mod = self.mod, .f = &.{}, .inv_rev_f = &.{} };
                    }
                }
                d += 1;
            }

            if (f_star.coeffs.len > 1) {
                var copy = try f_star.clone(alloc);
                errdefer copy.deinit(alloc);
                try irreds.append(alloc, .{ .poly = copy, .exp = sq_item.exp });
            }
        }

        std.mem.sort(Factor, irreds.items, {}, struct {
            fn lessThan(_: void, a: Factor, b: Factor) bool {
                return a.poly.compareCanonical(b.poly) == .lt;
            }
        }.lessThan);

        return .{
            .leading = lc,
            .factors = try irreds.toOwnedSlice(alloc),
        };
    }
};
