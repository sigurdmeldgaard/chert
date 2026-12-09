// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense univariate polynomials over `Z` (`chert.polynomial.Integer`).
//!
//! ## Algorithms
//! - Multiplication: schoolbook + Karatsuba above threshold.
//! - GCD: Brown's modular GCD (`polynomial.Modular` + CRT + exact trial division verification).
//! - Resultant & discriminant: Collins–Brown subresultant PRS.
//! - Factorization: Yun's square-free decomposition + `GF(p)[x]` Cantor–Zassenhaus +
//!   binary-tree monic quadratic Hensel lifting + Zassenhaus subset recombination.

const std = @import("std");
const lump = @import("lump");
const Allocator = std.mem.Allocator;
const IntegerCoeff = @import("../Integer.zig").Integer;
const Modulus = @import("../Modulus.zig").Modulus;
const primes = @import("../primes.zig");
const PolyMod = @import("Modular.zig").Modular;
const ntt = @import("ntt.zig");

const karatsuba_threshold: usize = 20;
const kronecker_threshold: usize = 32;

/// Dense univariate polynomial over `Z` (`chert.polynomial.Integer`).
pub const Integer = struct {
    coeffs: []IntegerCoeff = &.{},

    pub const Error = Allocator.Error || error{
        DivisionByZero,
        NonExactDivision,
    };

    pub const PrimitiveResult = struct {
        /// Signed integer content (sign matches input leading coefficient; `0` for zero poly).
        content: IntegerCoeff,
        /// Primitive polynomial with `leadingCoeff() > 0` (`0` for zero poly).
        prim: Integer,

        pub fn deinit(self: *PrimitiveResult, alloc: Allocator) void {
            self.content.deinit(alloc);
            self.prim.deinit(alloc);
        }
    };

    pub const PseudoDivRem = struct {
        q: Integer,
        r: Integer,

        pub fn deinit(self: *PseudoDivRem, alloc: Allocator) void {
            self.q.deinit(alloc);
            self.r.deinit(alloc);
        }
    };

    pub const Factor = struct {
        poly: Integer,
        exp: u32,
    };

    pub const Factorization = struct {
        /// Signed integer content (`self == content * prod(f.poly ^ f.exp)`).
        content: IntegerCoeff,
        /// Primitive factors with `lc > 0`, sorted canonically.
        factors: []Factor,

        pub fn deinit(self: *Factorization, alloc: Allocator) void {
            self.content.deinit(alloc);
            for (self.factors) |*f| f.poly.deinit(alloc);
            if (self.factors.len > 0) alloc.free(self.factors);
            self.factors = &.{};
        }
    };

    // -------------------------------------------------------------------------
    // Lifecycle & constructors
    // -------------------------------------------------------------------------

    pub fn initZero() Integer {
        return .{ .coeffs = &.{} };
    }

    pub fn deinit(self: *Integer, alloc: Allocator) void {
        for (self.coeffs) |*c| c.deinit(alloc);
        if (self.coeffs.len > 0) alloc.free(self.coeffs);
        self.coeffs = &.{};
    }

    pub fn clone(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (self.coeffs, 0..) |*c, i| {
            buf[i] = try c.clone(alloc);
        }
        return .{ .coeffs = buf };
    }

    pub fn fromConstant(alloc: Allocator, c: *const IntegerCoeff) Allocator.Error!Integer {
        if (c.isZero()) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, 1);
        errdefer alloc.free(buf);
        buf[0] = try c.clone(alloc);
        return .{ .coeffs = buf };
    }

    pub fn fromI64(alloc: Allocator, c: i64) Allocator.Error!Integer {
        if (c == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, 1);
        errdefer alloc.free(buf);
        buf[0] = try IntegerCoeff.initI64(alloc, c);
        return .{ .coeffs = buf };
    }

    pub fn fromI64Slice(alloc: Allocator, raw: []const i64) Allocator.Error!Integer {
        var len = raw.len;
        while (len > 0 and raw[len - 1] == 0) len -= 1;
        if (len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (0..len) |i| {
            buf[i] = try IntegerCoeff.initI64(alloc, raw[i]);
        }
        return .{ .coeffs = buf };
    }

    pub fn fromSlice(alloc: Allocator, raw: []const IntegerCoeff) Allocator.Error!Integer {
        var len = raw.len;
        while (len > 0 and raw[len - 1].isZero()) len -= 1;
        if (len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (0..len) |i| {
            buf[i] = try raw[i].clone(alloc);
        }
        return .{ .coeffs = buf };
    }

    pub fn fromMonomial(alloc: Allocator, c: *const IntegerCoeff, deg: usize) Allocator.Error!Integer {
        if (c.isZero()) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, deg + 1);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*x| x.deinit(alloc);
            alloc.free(buf);
        }
        buf[deg] = try c.clone(alloc);
        return .{ .coeffs = buf };
    }

    fn fromOwnedNormalized(alloc: Allocator, buf: []IntegerCoeff) Allocator.Error!Integer {
        var len = buf.len;
        while (len > 0 and buf[len - 1].isZero()) {
            len -= 1;
            buf[len].deinit(alloc);
        }
        if (len == 0) {
            if (buf.len > 0) alloc.free(buf);
            return initZero();
        }
        if (len == buf.len) return .{ .coeffs = buf };
        const shrunk = alloc.realloc(buf, len) catch |err| {
            return err;
        };
        return .{ .coeffs = shrunk };
    }

    // -------------------------------------------------------------------------
    // Queries & comparison
    // -------------------------------------------------------------------------

    pub inline fn isZero(self: Integer) bool {
        return self.coeffs.len == 0;
    }

    pub inline fn isOne(self: Integer) bool {
        return self.coeffs.len == 1 and self.coeffs[0].isOne();
    }

    pub inline fn isMonic(self: Integer) bool {
        return self.coeffs.len > 0 and self.coeffs[self.coeffs.len - 1].isOne();
    }

    /// Deterministic canonical 64-bit hash over polynomial coefficients.
    pub fn hash(self: *const Integer) u64 {
        var h: u64 = 0xcbf29ce484222325 ^ @as(u64, self.coeffs.len);
        var scratch: [1]lump.Limb = undefined;
        for (self.coeffs) |*c| {
            const big = c.asBig(&scratch);
            const s: u64 = if (big.isNegative()) 2 else if (big.isZero()) 0 else 1;
            h = (h ^ s) *% 0x100000001b3;
            const ls = big.limbs();
            h = (h ^ @as(u64, ls.len)) *% 0x100000001b3;
            for (ls) |w| {
                h = (h ^ w) *% 0x100000001b3;
            }
        }
        return h;
    }

    pub inline fn degree(self: Integer) ?usize {
        return if (self.coeffs.len == 0) null else self.coeffs.len - 1;
    }

    pub inline fn coeff(self: Integer, i: usize) IntegerCoeff {
        return if (i < self.coeffs.len) self.coeffs[i] else .zero;
    }

    pub inline fn leadingCoeff(self: *const Integer) *const IntegerCoeff {
        return if (self.coeffs.len == 0) &IntegerCoeff.zero else &self.coeffs[self.coeffs.len - 1];
    }

    pub fn eql(self: Integer, other: Integer) bool {
        if (self.coeffs.len != other.coeffs.len) return false;
        for (self.coeffs, other.coeffs) |a, b| {
            if (!a.eql(&b)) return false;
        }
        return true;
    }

    /// Canonical total ordering: by degree, then lexicographically from degree 0 to `deg`.
    pub fn compareCanonical(a: Integer, b: Integer) std.math.Order {
        if (a.coeffs.len != b.coeffs.len) {
            return std.math.order(a.coeffs.len, b.coeffs.len);
        }
        for (0..a.coeffs.len) |i| {
            const ord = a.coeffs[i].order(&b.coeffs[i]);
            if (ord != .eq) return ord;
        }
        return .eq;
    }

    // -------------------------------------------------------------------------
    // Basic arithmetic
    // -------------------------------------------------------------------------

    pub fn neg(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (self.coeffs, 0..) |*c, i| {
            try buf[i].neg(alloc, c);
        }
        return .{ .coeffs = buf };
    }

    pub fn scale(self: *const Integer, alloc: Allocator, scalar: *const IntegerCoeff) Allocator.Error!Integer {
        if (self.coeffs.len == 0 or scalar.isZero()) return initZero();
        if (scalar.isOne()) return self.clone(alloc);
        if (scalar.isNegOne()) return self.neg(alloc);
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (self.coeffs, 0..) |*c, i| {
            try buf[i].mul(alloc, c, scalar);
        }
        return .{ .coeffs = buf };
    }

    /// Exact division of all coefficients by a non-zero integer `d`.
    pub fn divExactScalar(self: *const Integer, alloc: Allocator, d: *const IntegerCoeff) Error!Integer {
        if (d.isZero()) return error.DivisionByZero;
        if (self.coeffs.len == 0) return initZero();
        if (d.isOne()) return self.clone(alloc);
        if (d.isNegOne()) return self.neg(alloc);
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (self.coeffs, 0..) |*c, i| {
            try buf[i].divExactChecked(alloc, c, d);
        }
        return .{ .coeffs = buf };
    }

    pub fn add(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!Integer {
        const max_len = @max(self.coeffs.len, other.coeffs.len);
        if (max_len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, max_len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        const min_len = @min(self.coeffs.len, other.coeffs.len);
        for (0..min_len) |i| {
            try buf[i].add(alloc, &self.coeffs[i], &other.coeffs[i]);
        }
        if (self.coeffs.len > min_len) {
            for (min_len..self.coeffs.len) |i| buf[i] = try self.coeffs[i].clone(alloc);
        } else if (other.coeffs.len > min_len) {
            for (min_len..other.coeffs.len) |i| buf[i] = try other.coeffs[i].clone(alloc);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    pub fn sub(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!Integer {
        const max_len = @max(self.coeffs.len, other.coeffs.len);
        if (max_len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, max_len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        const min_len = @min(self.coeffs.len, other.coeffs.len);
        for (0..min_len) |i| {
            try buf[i].sub(alloc, &self.coeffs[i], &other.coeffs[i]);
        }
        if (self.coeffs.len > min_len) {
            for (min_len..self.coeffs.len) |i| buf[i] = try self.coeffs[i].clone(alloc);
        } else if (other.coeffs.len > min_len) {
            for (min_len..other.coeffs.len) |i| try buf[i].neg(alloc, &other.coeffs[i]);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    pub fn shiftLeft(self: *const Integer, alloc: Allocator, k: usize) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero();
        if (k == 0) return self.clone(alloc);
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len + k);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        }
        for (self.coeffs, 0..) |*c, i| {
            buf[k + i] = try c.clone(alloc);
        }
        return .{ .coeffs = buf };
    }

    pub fn shiftRight(self: *const Integer, alloc: Allocator, k: usize) Allocator.Error!Integer {
        if (k >= self.coeffs.len) return initZero();
        if (k == 0) return self.clone(alloc);
        return fromSlice(alloc, self.coeffs[k..]);
    }

    pub fn truncate(self: *const Integer, alloc: Allocator, n: usize) Allocator.Error!Integer {
        if (n == 0 or self.coeffs.len == 0) return initZero();
        return fromSlice(alloc, self.coeffs[0..@min(self.coeffs.len, n)]);
    }

    /// Reciprocal polynomial `x^n * self(1/x)` (coefficients of degree `> n` ignored).
    pub fn reverse(self: *const Integer, alloc: Allocator, n: usize) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero();
        const out_len = n + 1;
        const buf = try alloc.alloc(IntegerCoeff, out_len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        const take = @min(self.coeffs.len, out_len);
        for (0..take) |i| {
            buf[n - i] = try self.coeffs[i].clone(alloc);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    // -------------------------------------------------------------------------
    // Multiplication (Schoolbook + Karatsuba)
    // -------------------------------------------------------------------------

    fn freeSlice(alloc: Allocator, slice: []IntegerCoeff) void {
        for (slice) |*c| c.deinit(alloc);
        alloc.free(slice);
    }

    fn mulSchoolbook(alloc: Allocator, dst: []IntegerCoeff, a: []const IntegerCoeff, b: []const IntegerCoeff) Allocator.Error!void {
        // Fast path: when all coefficients are inline small i63 and product sum fits in i128,
        // accumulate directly in i128 without Integer tag checks or heap traffic!
        var max_a: usize = 0;
        var all_small = true;
        for (a) |*c| {
            if (!c.isSmall()) {
                all_small = false;
                break;
            }
            const bl = c.bitLen();
            if (bl > max_a) max_a = bl;
        }
        var max_b: usize = 0;
        if (all_small) {
            for (b) |*c| {
                if (!c.isSmall()) {
                    all_small = false;
                    break;
                }
                const bl = c.bitLen();
                if (bl > max_b) max_b = bl;
            }
        }
        const min_len = @min(a.len, b.len);
        const len_bits: usize = if (min_len <= 1) 0 else (64 - @as(usize, @clz(@as(u64, min_len - 1))));
        if (all_small and max_a + max_b + len_bits <= 62) {
            const out_len = a.len + b.len - 1;
            var sa_stack: [128]i64 = undefined;
            var sbr_stack: [128]i64 = undefined;
            const sa: []i64 = if (a.len <= 128) sa_stack[0..a.len] else try alloc.alloc(i64, a.len);
            defer if (a.len > 128) alloc.free(sa);
            const sbr: []i64 = if (b.len <= 128) sbr_stack[0..b.len] else try alloc.alloc(i64, b.len);
            defer if (b.len > 128) alloc.free(sbr);
            for (a, 0..) |c, i| sa[i] = c.smallVal();
            for (0..b.len) |j| sbr[j] = b[b.len - 1 - j].smallVal();
            const bm1 = b.len - 1;
            for (0..out_len) |k| {
                const i_lo: usize = if (k >= b.len) k - b.len + 1 else 0;
                const i_hi: usize = @min(k + 1, a.len);
                const cnt = i_hi - i_lo;
                const pa = sa[i_lo..i_hi];
                // b[k - (i_lo + t)] == sbr[(bm1 - k + i_lo) + t]
                const pb = sbr[bm1 + i_lo - k .. bm1 + i_lo - k + cnt];
                var acc0: i64 = 0;
                var acc1: i64 = 0;
                var acc2: i64 = 0;
                var acc3: i64 = 0;
                var t: usize = 0;
                while (t + 4 <= cnt) : (t += 4) {
                    acc0 += pa[t] * pb[t];
                    acc1 += pa[t + 1] * pb[t + 1];
                    acc2 += pa[t + 2] * pb[t + 2];
                    acc3 += pa[t + 3] * pb[t + 3];
                }
                var acc: i64 = acc0 + acc1 + acc2 + acc3;
                while (t < cnt) : (t += 1) acc += pa[t] * pb[t];
                if (acc != 0) dst[k] = try IntegerCoeff.initI64(alloc, acc);
            }
            return;
        }
        if (all_small and max_a + max_b + len_bits <= 125) {
            const out_len = a.len + b.len - 1;
            for (0..out_len) |k| {
                const i_lo: usize = if (k >= b.len) k - b.len + 1 else 0;
                const i_hi: usize = @min(k + 1, a.len);
                var acc: i128 = 0;
                var i = i_lo;
                while (i < i_hi) : (i += 1) {
                    acc += @as(i128, a[i].smallVal()) * @as(i128, b[k - i].smallVal());
                }
                if (acc != 0) try dst[k].setInt(alloc, acc);
            }
            return;
        }

        for (a, 0..) |*ai, i| {
            if (ai.isZero()) continue;
            for (b, 0..) |*bj, j| {
                if (bj.isZero()) continue;
                try dst[i + j].addMul(alloc, ai, bj);
            }
        }
    }

    fn mulSlice(alloc: Allocator, dst: []IntegerCoeff, a: []const IntegerCoeff, b: []const IntegerCoeff) Allocator.Error!void {
        if (a.len == 0 or b.len == 0) return;
        if (a.len < karatsuba_threshold or b.len < karatsuba_threshold) {
            return mulSchoolbook(alloc, dst, a, b);
        }
        if (a.len < b.len) return mulSlice(alloc, dst, b, a);
        const half = (a.len + 1) / 2;
        if (b.len <= half) {
            const lo_len = half + b.len - 1;
            const lo = try alloc.alloc(IntegerCoeff, lo_len);
            @memset(lo, .zero);
            defer freeSlice(alloc, lo);
            try mulSlice(alloc, lo, a[0..half], b);

            const hi_a = a[half..];
            const hi_len = hi_a.len + b.len - 1;
            const hi = try alloc.alloc(IntegerCoeff, hi_len);
            @memset(hi, .zero);
            defer freeSlice(alloc, hi);
            try mulSlice(alloc, hi, hi_a, b);

            for (lo, 0..) |*v, i| try dst[i].add(alloc, &dst[i], v);
            for (hi, 0..) |*v, i| try dst[half + i].add(alloc, &dst[half + i], v);
            return;
        }

        const a0 = a[0..half];
        const a1 = a[half..];
        const b0 = b[0..half];
        const b1 = b[half..];

        const z0 = try alloc.alloc(IntegerCoeff, a0.len + b0.len - 1);
        @memset(z0, .zero);
        defer freeSlice(alloc, z0);

        const z2 = try alloc.alloc(IntegerCoeff, a1.len + b1.len - 1);
        @memset(z2, .zero);
        defer freeSlice(alloc, z2);

        const sa_len = @max(a0.len, a1.len);
        const sb_len = @max(b0.len, b1.len);
        const sa = try alloc.alloc(IntegerCoeff, sa_len);
        @memset(sa, .zero);
        defer freeSlice(alloc, sa);

        const sb = try alloc.alloc(IntegerCoeff, sb_len);
        @memset(sb, .zero);
        defer freeSlice(alloc, sb);

        const z1 = try alloc.alloc(IntegerCoeff, sa_len + sb_len - 1);
        @memset(z1, .zero);
        defer freeSlice(alloc, z1);

        try mulSlice(alloc, z0, a0, b0);
        try mulSlice(alloc, z2, a1, b1);

        for (0..sa_len) |i| {
            const x: *const IntegerCoeff = if (i < a0.len) &a0[i] else &IntegerCoeff.zero;
            const y: *const IntegerCoeff = if (i < a1.len) &a1[i] else &IntegerCoeff.zero;
            try sa[i].add(alloc, x, y);
        }
        for (0..sb_len) |i| {
            const x: *const IntegerCoeff = if (i < b0.len) &b0[i] else &IntegerCoeff.zero;
            const y: *const IntegerCoeff = if (i < b1.len) &b1[i] else &IntegerCoeff.zero;
            try sb[i].add(alloc, x, y);
        }
        try mulSlice(alloc, z1, sa, sb);

        for (z0, 0..) |*v, i| try z1[i].sub(alloc, &z1[i], v);
        for (z2, 0..) |*v, i| try z1[i].sub(alloc, &z1[i], v);

        for (z0, 0..) |*v, i| try dst[i].add(alloc, &dst[i], v);
        for (z1, 0..) |*v, i| try dst[half + i].add(alloc, &dst[half + i], v);
        for (z2, 0..) |*v, i| try dst[2 * half + i].add(alloc, &dst[2 * half + i], v);
    }

    inline fn writeWordAtBit(limbs: []u64, bit_pos: usize, w: u64) void {
        if (w == 0) return;
        const wi = bit_pos >> 6;
        const sh: u6 = @intCast(bit_pos & 63);
        limbs[wi] |= w << sh;
        if (sh != 0) {
            limbs[wi + 1] |= w >> @intCast(64 - @as(u7, sh));
        }
    }

    inline fn readChunkBits(limbs: []const u64, bit_pos: usize, n_words: usize, top_mask: u64, out: []u64) void {
        for (0..n_words) |k| {
            const pos = bit_pos + k * 64;
            const wi = pos >> 6;
            const sh: u6 = @intCast(pos & 63);
            var w: u64 = if (wi < limbs.len) limbs[wi] >> sh else 0;
            if (sh != 0 and wi + 1 < limbs.len) {
                w |= limbs[wi + 1] << @intCast(64 - @as(u7, sh));
            }
            out[k] = w;
        }
        out[n_words - 1] &= top_mask;
    }

    fn packSignedKronecker(
        alloc: Allocator,
        coeffs: []const IntegerCoeff,
        stride_bits: usize,
        flip_sign: bool,
    ) Allocator.Error!lump.Int {
        const total_bits = coeffs.len * stride_bits;
        const total_words = (total_bits + 63) / 64 + 1;
        const limbs = try alloc.alloc(u64, total_words);
        defer alloc.free(limbs);
        @memset(limbs, 0);

        const n_words = (stride_bits + 63) / 64;
        const top_rem: usize = stride_bits & 63;
        const top_mask: u64 = if (top_rem == 0) ~@as(u64, 0) else (@as(u64, 1) << @intCast(top_rem)) - 1;

        const chunk = try alloc.alloc(u64, n_words);
        defer alloc.free(chunk);

        var borrow: u64 = 0;
        var scratch: [1]lump.Limb = undefined;

        for (coeffs, 0..) |*c, i| {
            const s_raw = c.sign();
            const s: i2 = if (flip_sign) -s_raw else s_raw;

            if (s == 0) {
                if (borrow == 0) continue;
                // 2^W - 1, borrow remains 1
                @memset(chunk, ~@as(u64, 0));
                chunk[n_words - 1] &= top_mask;
                const base_bit = i * stride_bits;
                for (0..n_words) |k| writeWordAtBit(limbs, base_bit + k * 64, chunk[k]);
                continue;
            }

            const big = c.asBig(&scratch);
            const mag = big.limbs();
            @memset(chunk, 0);

            if (s > 0) {
                // val = mag - borrow >= 0 (mag >= 1, borrow <= 1)
                var sub_b: u64 = borrow;
                for (0..mag.len) |k| {
                    const sub_res = @subWithOverflow(mag[k], sub_b);
                    chunk[k] = sub_res[0];
                    sub_b = sub_res[1];
                }
                borrow = 0;
            } else {
                // val = 2^W - (mag + borrow) = (~(mag + borrow) + 1) & (2^W - 1)
                var add_c: u64 = borrow;
                for (0..n_words) |k| {
                    const mk: u64 = if (k < mag.len) mag[k] else 0;
                    const sum = @addWithOverflow(mk, add_c);
                    chunk[k] = sum[0];
                    add_c = sum[1];
                }
                var tc_c: u64 = 1;
                for (0..n_words) |k| {
                    const sum = @addWithOverflow(~chunk[k], tc_c);
                    chunk[k] = sum[0];
                    tc_c = sum[1];
                }
                chunk[n_words - 1] &= top_mask;
                borrow = 1;
            }

            const base_bit = i * stride_bits;
            for (0..n_words) |k| writeWordAtBit(limbs, base_bit + k * 64, chunk[k]);
        }
        std.debug.assert(borrow == 0);

        var used = limbs.len;
        while (used > 0 and limbs[used - 1] == 0) used -= 1;
        var out = lump.Int.zero;
        errdefer out.deinit(alloc);
        try out.setLimbs(alloc, limbs[0..used], false);
        return out;
    }

    fn mulKronecker(
        alloc: Allocator,
        dst: []IntegerCoeff,
        a: []const IntegerCoeff,
        b: []const IntegerCoeff,
    ) Allocator.Error!void {
        var max_ba: usize = 0;
        for (a) |*c| {
            const bl = c.bitLen();
            if (bl > max_ba) max_ba = bl;
        }
        var max_bb: usize = 0;
        for (b) |*c| {
            const bl = c.bitLen();
            if (bl > max_bb) max_bb = bl;
        }
        if (max_ba == 0 or max_bb == 0) return;

        // Trim any trailing zeros locally (in case called from slice).
        var alen = a.len;
        while (alen > 0 and a[alen - 1].isZero()) alen -= 1;
        var blen = b.len;
        while (blen > 0 and b[blen - 1].isZero()) blen -= 1;
        if (alen == 0 or blen == 0) return;

        const min_len = @min(alen, blen);
        const sum_bits: usize = if (min_len <= 1) 1 else (64 - @as(usize, @clz(@as(u64, min_len - 1))) + 1);
        // +2 ensures |c[k]| < 2^(stride_bits - 1) - 1 strictly for unambiguous two's complement sign bit.
        const stride_bits: usize = max_ba + max_bb + sum_bits + 2;

        const flip_a = a[alen - 1].isNegative();
        const flip_b = b[blen - 1].isNegative();
        const neg_out = flip_a != flip_b;

        var a_big = try packSignedKronecker(alloc, a[0..alen], stride_bits, flip_a);
        defer a_big.deinit(alloc);
        var b_big = try packSignedKronecker(alloc, b[0..blen], stride_bits, flip_b);
        defer b_big.deinit(alloc);

        var prod_big = lump.Int.zero;
        defer prod_big.deinit(alloc);
        try prod_big.mul(alloc, &a_big, &b_big);

        const prod_limbs = prod_big.limbs();
        const out_len = alen + blen - 1;
        const n_words = (stride_bits + 63) / 64;
        const top_rem: usize = stride_bits & 63;
        const top_mask: u64 = if (top_rem == 0) ~@as(u64, 0) else (@as(u64, 1) << @intCast(top_rem)) - 1;
        const sign_wi: usize = (stride_bits - 1) >> 6;
        const sign_bit: u64 = @as(u64, 1) << @intCast((stride_bits - 1) & 63);

        const chunk = try alloc.alloc(u64, n_words);
        defer alloc.free(chunk);

        var tmp_big = lump.Int.zero;
        defer tmp_big.deinit(alloc);
        var carry: u64 = 0;

        for (0..out_len) |k| {
            readChunkBits(prod_limbs, k * stride_bits, n_words, top_mask, chunk);

            // Add carry into chunk mod 2^stride_bits and detect wrap == 2^stride_bits.
            var wrapped = false;
            if (carry != 0) {
                var c_in: u64 = carry;
                for (0..n_words) |wi| {
                    const sum = @addWithOverflow(chunk[wi], c_in);
                    chunk[wi] = sum[0];
                    c_in = sum[1];
                }
                if (top_rem == 0) {
                    if (c_in != 0) wrapped = true;
                } else {
                    if ((chunk[n_words - 1] & ~top_mask) != 0) {
                        chunk[n_words - 1] &= top_mask;
                        wrapped = true;
                    }
                }
            }

            if (wrapped) {
                dst[k].deinit(alloc);
                dst[k] = .zero;
                carry = 1;
                continue;
            }

            const is_neg_chunk = (chunk[sign_wi] & sign_bit) != 0;
            if (is_neg_chunk) {
                // Magnitude = 2^W - chunk = (~chunk + 1) & (2^W - 1)
                var tc_c: u64 = 1;
                for (0..n_words) |wi| {
                    const sum = @addWithOverflow(~chunk[wi], tc_c);
                    chunk[wi] = sum[0];
                    tc_c = sum[1];
                }
                chunk[n_words - 1] &= top_mask;
                carry = 1;
            } else {
                carry = 0;
            }

            var used = n_words;
            while (used > 0 and chunk[used - 1] == 0) used -= 1;
            if (used == 0) {
                dst[k].deinit(alloc);
                dst[k] = .zero;
                continue;
            }

            const final_neg = is_neg_chunk != neg_out;
            if (used == 1 and chunk[0] <= @as(u64, @intCast(IntegerCoeff.max_small))) {
                const sv: i64 = if (final_neg) -@as(i64, @intCast(chunk[0])) else @as(i64, @intCast(chunk[0]));
                try dst[k].setI64(alloc, sv);
            } else {
                try tmp_big.setLimbs(alloc, chunk[0..used], final_neg);
                try dst[k].setBig(alloc, &tmp_big);
            }
        }
    }

    /// Try fast 1- or 2-prime 49-bit FMA SIMD NTT for small-coefficient integer polynomials.
    fn tryMulNtt(alloc: Allocator, dst: []IntegerCoeff, a: []const IntegerCoeff, b: []const IntegerCoeff) Allocator.Error!bool {
        const min_len = @min(a.len, b.len);
        if (min_len < 48 or a.len + b.len - 1 > (@as(usize, 1) << 24)) return false;
        var max_a: usize = 0;
        for (a) |*c| {
            if (!c.isSmall()) return false;
            const bl = c.bitLen();
            if (bl > max_a) max_a = bl;
        }
        if (max_a > 46) return false;
        var max_b: usize = 0;
        for (b) |*c| {
            if (!c.isSmall()) return false;
            const bl = c.bitLen();
            if (bl > max_b) max_b = bl;
        }
        if (max_b > 46) return false;
        const len_bits: usize = if (min_len <= 1) 0 else (64 - @as(usize, @clz(@as(u64, min_len - 1))));
        const max_abs_bits = max_a + max_b + len_bits;
        if (max_abs_bits > 94) return false;
        // When product fits in inline i64 and length <= 96, direct i64 schoolbook beats 2-prime NTT!
        if (max_abs_bits <= 62 and min_len <= 96) {
            try mulSchoolbook(alloc, dst, a, b);
            return true;
        }

        const is_sq = (a.ptr == b.ptr and a.len == b.len);
        const raw = try alloc.alloc(i64, if (is_sq) a.len else a.len + b.len);
        defer alloc.free(raw);
        const ia = raw[0..a.len];
        for (a, 0..) |*c, i| ia[i] = c.smallVal();
        const ib = if (is_sq) ia else blk: {
            const s = raw[a.len..];
            for (b, 0..) |*c, i| s[i] = c.smallVal();
            break :blk s;
        };
        return ntt.mulSignedI64Ntt(alloc, dst, ia, ib, max_abs_bits);
    }

    pub fn mul(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!Integer {
        if (self.coeffs.len == 0 or other.coeffs.len == 0) return initZero();
        const out_len = self.coeffs.len + other.coeffs.len - 1;
        const buf = try alloc.alloc(IntegerCoeff, out_len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        if (try tryMulNtt(alloc, buf, self.coeffs, other.coeffs)) {
            return fromOwnedNormalized(alloc, buf);
        }
        if (self.coeffs.len >= kronecker_threshold and other.coeffs.len >= kronecker_threshold) {
            try mulKronecker(alloc, buf, self.coeffs, other.coeffs);
        } else {
            try mulSlice(alloc, buf, self.coeffs, other.coeffs);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    /// Truncated product `(self * other) mod x^n`.
    pub fn mulLow(self: *const Integer, alloc: Allocator, other: *const Integer, n: usize) Allocator.Error!Integer {
        if (n == 0 or self.coeffs.len == 0 or other.coeffs.len == 0) return initZero();
        const a = self.coeffs[0..@min(self.coeffs.len, n)];
        const b = other.coeffs[0..@min(other.coeffs.len, n)];
        if (a.len == 0 or b.len == 0) return initZero();
        const full_len = a.len + b.len - 1;
        const out_len = @min(full_len, n);

        // Direct low-n schoolbook for small n (avoids computing high terms and cloning operands!)
        if (out_len < 48 or @min(a.len, b.len) < 20) {
            const buf = try alloc.alloc(IntegerCoeff, out_len);
            @memset(buf, .zero);
            errdefer freeSlice(alloc, buf);

            var max_a: usize = 0;
            var all_small = true;
            for (a) |*c| {
                if (!c.isSmall()) {
                    all_small = false;
                    break;
                }
                const bl = c.bitLen();
                if (bl > max_a) max_a = bl;
            }
            var max_b: usize = 0;
            if (all_small) {
                for (b) |*c| {
                    if (!c.isSmall()) {
                        all_small = false;
                        break;
                    }
                    const bl = c.bitLen();
                    if (bl > max_b) max_b = bl;
                }
            }
            const min_len = @min(a.len, b.len);
            const len_bits: usize = if (min_len <= 1) 0 else (64 - @as(usize, @clz(@as(u64, min_len - 1))));
            if (all_small and max_a + max_b + len_bits <= 125) {
                for (0..out_len) |k| {
                    const i_lo: usize = if (k >= b.len) k - b.len + 1 else 0;
                    const i_hi: usize = @min(k + 1, a.len);
                    var acc: i128 = 0;
                    var i = i_lo;
                    while (i < i_hi) : (i += 1) {
                        acc += @as(i128, a[i].smallVal()) * @as(i128, b[k - i].smallVal());
                    }
                    if (acc != 0) try buf[k].setInt(alloc, acc);
                }
            } else {
                for (0..out_len) |k| {
                    const i_lo: usize = if (k >= b.len) k - b.len + 1 else 0;
                    const i_hi: usize = @min(k + 1, a.len);
                    var i = i_lo;
                    while (i < i_hi) : (i += 1) {
                        if (!a[i].isZero() and !b[k - i].isZero()) {
                            try buf[k].addMul(alloc, &a[i], &b[k - i]);
                        }
                    }
                }
            }
            return fromOwnedNormalized(alloc, buf);
        }

        const full = try alloc.alloc(IntegerCoeff, full_len);
        @memset(full, .zero);
        errdefer freeSlice(alloc, full);
        if (!(try tryMulNtt(alloc, full, a, b))) {
            if (a.len >= kronecker_threshold and b.len >= kronecker_threshold) {
                try mulKronecker(alloc, full, a, b);
            } else {
                try mulSlice(alloc, full, a, b);
            }
        }
        // Free high terms >= out_len
        for (out_len..full_len) |i| {
            full[i].deinit(alloc);
            full[i] = .zero;
        }
        return fromOwnedNormalized(alloc, full);
    }

    pub fn pow(self: *const Integer, alloc: Allocator, exp: u64) Allocator.Error!Integer {
        if (exp == 0) return fromI64(alloc, 1);
        if (self.isZero()) return initZero();
        var result = try fromI64(alloc, 1);
        errdefer result.deinit(alloc);
        var base = try self.clone(alloc);
        defer base.deinit(alloc);
        var e = exp;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) != 0) {
                const next = try result.mul(alloc, &base);
                result.deinit(alloc);
                result = next;
            }
            if (e > 1) {
                const sq = try base.mul(alloc, &base);
                base.deinit(alloc);
                base = sq;
            }
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // Content, primitive part, division, derivative, evaluation, composition
    // -------------------------------------------------------------------------

    /// Non-negative GCD of all coefficients (`0` for the zero polynomial).
    pub fn content(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        if (self.coeffs.len == 0) return .zero;
        var g = IntegerCoeff.zero;
        errdefer g.deinit(alloc);
        for (self.coeffs) |*c| {
            if (c.isZero()) continue;
            try g.gcd(alloc, &g, c);
            if (g.isOne()) break;
        }
        return g;
    }

    /// Decompose `self = content * prim` with `prim` primitive and `lc(prim) > 0`.
    pub fn primitivePart(self: *const Integer, alloc: Allocator) Allocator.Error!PrimitiveResult {
        if (self.coeffs.len == 0) return .{ .content = .zero, .prim = initZero() };
        var c = try self.content(alloc);
        errdefer c.deinit(alloc);
        if (self.leadingCoeff().isNegative()) {
            try c.negate(alloc);
        }
        const prim = self.divExactScalar(alloc, &c) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero, error.NonExactDivision => unreachable,
        };
        return .{ .content = c, .prim = prim };
    }

    /// Fast modular CRT exact division over `Z[x]` with exact product verification.
    fn divExactModular(self: *const Integer, alloc: Allocator, divisor: *const Integer) Error!Integer {
        const d_deg = divisor.coeffs.len - 1;
        const q_len = self.coeffs.len - d_deg;
        const lc_d = divisor.leadingCoeff();

        // Fast O(1) necessary divisibility checks on leading & trailing coefficients.
        {
            var tmp_q = IntegerCoeff.zero;
            defer tmp_q.deinit(alloc);
            try tmp_q.divExactChecked(alloc, self.leadingCoeff(), lc_d);
            if (!divisor.coeffs[0].isZero()) {
                try tmp_q.divExactChecked(alloc, &self.coeffs[0], &divisor.coeffs[0]);
            }
        }

        // Upper bound on |q_i| via Mignotte bound: <= 2^(q_len) * ||self||_2.
        var max_a_bits: usize = 0;
        for (self.coeffs) |*c| {
            const bl = c.bitLen();
            if (bl > max_a_bits) max_a_bits = bl;
        }
        const bound_bits: usize = q_len + max_a_bits + 32;

        var m_acc = IntegerCoeff.zero;
        defer m_acc.deinit(alloc);
        var q_acc = try alloc.alloc(IntegerCoeff, q_len);
        @memset(q_acc, .zero);
        defer freeSlice(alloc, q_acc);

        var p_iter = primes.CrtPrimeIter{};
        var primes_used: usize = 0;

        while (true) {
            const p = p_iter.next();
            const p_mod = Modulus.init(p) catch unreachable;
            if (p_mod.fromInteger(lc_d) == 0) continue;

            var am = try self.toModular(alloc, p_mod);
            defer am.deinit(alloc);
            var bm = try divisor.toModular(alloc, p_mod);
            defer bm.deinit(alloc);

            var qm = am.divExact(alloc, &bm) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NonExactDivision => return error.NonExactDivision,
                else => unreachable,
            };
            defer qm.deinit(alloc);

            primes_used += 1;
            var changed = false;
            if (primes_used == 1) {
                for (0..q_len) |i| {
                    try q_acc[i].setU64(alloc, qm.coeff(i));
                }
                try m_acc.setU64(alloc, p);
                changed = true;
            } else {
                const m_mod_p = p_mod.fromInteger(&m_acc);
                const m_inv = p_mod.inv(m_mod_p) catch unreachable;
                const m_inv_p = p_mod.initPrecon(m_inv);
                var u_int = IntegerCoeff.zero;
                defer u_int.deinit(alloc);
                for (0..q_len) |i| {
                    const qi_mod_p = p_mod.fromInteger(&q_acc[i]);
                    const diff = p_mod.sub(qm.coeff(i), qi_mod_p);
                    const u = p_mod.mulPrecon(diff, m_inv_p);
                    if (u != 0) {
                        changed = true;
                        try u_int.setU64(alloc, u);
                        try q_acc[i].addMul(alloc, &u_int, &m_acc);
                    }
                }
                var p_int = IntegerCoeff.zero;
                defer p_int.deinit(alloc);
                try p_int.setU64(alloc, p);
                try m_acc.mul(alloc, &m_acc, &p_int);
            }

            // Decide whether to build symmetric candidate and verify q * divisor == self.
            const reached_bound = m_acc.bitLen() > bound_bits;
            var try_verify = reached_bound or !changed;
            if (!try_verify and primes_used == 1) {
                // Fast check: if all symmetric coeffs mod p have |c| < p/8, likely already complete!
                const p_lim = p >> 3;
                var all_tiny = true;
                for (0..q_len) |i| {
                    const v = qm.coeff(i);
                    const mag = if (v > (p >> 1)) p - v else v;
                    if (mag > p_lim) {
                        all_tiny = false;
                        break;
                    }
                }
                if (all_tiny) try_verify = true;
            }

            if (try_verify) {
                var cand_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, q_len);
                @memset(cand_buf.?, .zero);
                errdefer if (cand_buf) |cb| freeSlice(alloc, cb);
                if (primes_used == 1) {
                    const half_p = p >> 1;
                    for (0..q_len) |i| {
                        const v = qm.coeff(i);
                        const signed: i64 = if (v > half_p) -@as(i64, @intCast(p - v)) else @intCast(v);
                        try cand_buf.?[i].setI64(alloc, signed);
                    }
                } else {
                    var half_m = IntegerCoeff.zero;
                    defer half_m.deinit(alloc);
                    try half_m.shiftRightTrunc(alloc, &m_acc, 1);
                    for (0..q_len) |i| {
                        cand_buf.?[i] = try symModCoeff(alloc, &q_acc[i], &m_acc, &half_m);
                    }
                }
                var cand = try fromOwnedNormalized(alloc, cand_buf.?);
                cand_buf = null;
                errdefer cand.deinit(alloc);

                var prod = try cand.mul(alloc, divisor);
                defer prod.deinit(alloc);
                if (prod.eql(self.*)) return cand;
                cand.deinit(alloc);
                if (reached_bound) return error.NonExactDivision;
            }
        }
    }

    /// Checked exact polynomial division over `Z[x]`.
    pub fn divExact(self: *const Integer, alloc: Allocator, divisor: *const Integer) Error!Integer {
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.isZero()) return initZero();
        if (self.coeffs.len < divisor.coeffs.len) return error.NonExactDivision;

        const d_deg = divisor.coeffs.len - 1;
        if (d_deg == 0) return self.divExactScalar(alloc, divisor.leadingCoeff());
        const q_len = self.coeffs.len - d_deg;
        if (q_len >= 24 and d_deg >= 24) {
            return self.divExactModular(alloc, divisor);
        }
        const lc_d = divisor.leadingCoeff();

        const r_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(r_buf, .zero);
        defer freeSlice(alloc, r_buf);
        for (self.coeffs, 0..) |*c, i| r_buf[i] = try c.clone(alloc);

        const q_buf = try alloc.alloc(IntegerCoeff, q_len);
        @memset(q_buf, .zero);
        errdefer freeSlice(alloc, q_buf);

        var i: usize = q_len;
        while (i > 0) {
            i -= 1;
            const lead = &r_buf[i + d_deg];
            if (lead.isZero()) continue;
            try q_buf[i].divExactChecked(alloc, lead, lc_d);
            r_buf[i + d_deg].deinit(alloc);
            r_buf[i + d_deg] = .zero;
            for (0..d_deg) |j| {
                if (divisor.coeffs[j].isZero()) continue;
                try r_buf[i + j].subMul(alloc, &q_buf[i], &divisor.coeffs[j]);
            }
        }
        for (0..d_deg) |j| {
            if (!r_buf[j].isZero()) return error.NonExactDivision;
        }
        return fromOwnedNormalized(alloc, q_buf);
    }

    /// Pseudo-division satisfying `lc(divisor)^(deg(self) - deg(divisor) + 1) * self = q * divisor + r`
    /// with `deg(r) < deg(divisor)` (when `deg(self) >= deg(divisor)`).
    pub fn pseudoDivRem(self: *const Integer, alloc: Allocator, divisor: *const Integer) Error!PseudoDivRem {
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.coeffs.len < divisor.coeffs.len) {
            return .{ .q = initZero(), .r = try self.clone(alloc) };
        }
        const d_deg = divisor.coeffs.len - 1;
        const steps = self.coeffs.len - d_deg; // deg(self) - deg(divisor) + 1
        const lc_d = divisor.leadingCoeff();

        var r_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(r_buf.?, .zero);
        errdefer if (r_buf) |rb| freeSlice(alloc, rb);
        for (self.coeffs, 0..) |*c, i| r_buf.?[i] = try c.clone(alloc);

        var q_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, steps);
        @memset(q_buf.?, .zero);
        errdefer if (q_buf) |qb| freeSlice(alloc, qb);

        var i: usize = steps;
        while (i > 0) {
            i -= 1;
            // Scale existing q and remaining r by lc_d
            for (i + 1..steps) |k| {
                if (!q_buf.?[k].isZero()) try q_buf.?[k].mul(alloc, &q_buf.?[k], lc_d);
            }
            var lead = r_buf.?[i + d_deg];
            r_buf.?[i + d_deg] = .zero;
            defer lead.deinit(alloc);

            for (0..i + d_deg) |k| {
                if (!r_buf.?[k].isZero()) try r_buf.?[k].mul(alloc, &r_buf.?[k], lc_d);
            }
            if (!lead.isZero()) {
                try q_buf.?[i].set(alloc, &lead);
                for (0..d_deg) |j| {
                    if (divisor.coeffs[j].isZero()) continue;
                    try r_buf.?[i + j].subMul(alloc, &lead, &divisor.coeffs[j]);
                }
            }
        }

        var q = try fromOwnedNormalized(alloc, q_buf.?);
        q_buf = null;
        errdefer q.deinit(alloc);
        const r = try fromOwnedNormalized(alloc, r_buf.?);
        r_buf = null;
        return .{ .q = q, .r = r };
    }

    pub fn derivative(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        if (self.coeffs.len <= 1) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, self.coeffs.len - 1);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        for (1..self.coeffs.len) |i| {
            var idx = try IntegerCoeff.initU64(alloc, @intCast(i));
            defer idx.deinit(alloc);
            try buf[i - 1].mul(alloc, &self.coeffs[i], &idx);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    /// `order`-th formal derivative `d^order / dx^order (self)`.
    pub fn derivativeOrder(self: *const Integer, alloc: Allocator, order: usize) Allocator.Error!Integer {
        if (order == 0) return self.clone(alloc);
        if (order == 1) return self.derivative(alloc);
        if (order >= self.coeffs.len) return initZero();
        const out_len = self.coeffs.len - order;
        const buf = try alloc.alloc(IntegerCoeff, out_len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);

        var ff = IntegerCoeff.one;
        defer ff.deinit(alloc);
        var k_int = IntegerCoeff.zero;
        defer k_int.deinit(alloc);

        for (order..self.coeffs.len) |i| {
            if (self.coeffs[i].isZero()) continue;
            try ff.setI64(alloc, 1);
            for (0..order) |j| {
                try k_int.setU64(alloc, @intCast(i - j));
                try ff.mul(alloc, &ff, &k_int);
            }
            try buf[i - order].mul(alloc, &self.coeffs[i], &ff);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    /// Basecase Horner Taylor shift on slice `slice[0..len]` -> `P(x + c)`.
    fn taylorShiftHornerSlice(alloc: Allocator, slice: []const IntegerCoeff, c: *const IntegerCoeff) Allocator.Error!Integer {
        if (slice.len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, slice.len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        for (slice, 0..) |*v, i| buf[i] = try v.clone(alloc);
        const d = slice.len - 1;
        for (0..d) |i| {
            var j: usize = d;
            while (j > i) {
                j -= 1;
                try buf[j].addMul(alloc, c, &buf[j + 1]);
            }
        }
        return fromOwnedNormalized(alloc, buf);
    }

    /// Divide-and-conquer Taylor shift `P(x + c)` using precomputed powers `(x + c)^(2^k)`.
    fn taylorShiftRec(
        alloc: Allocator,
        slice: []const IntegerCoeff,
        c: *const IntegerCoeff,
        shift_pows: []const Integer,
    ) Allocator.Error!Integer {
        if (slice.len <= 16) {
            return taylorShiftHornerSlice(alloc, slice, c);
        }
        // Balanced power-of-2 split <= slice.len / 2 (avoids computing (x+c)^64 for deg=64!).
        const k: std.math.Log2Int(usize) = @intCast((@bitSizeOf(usize) - 1) - @clz(slice.len >> 1));
        const split: usize = @as(usize, 1) << k;

        var lo = try taylorShiftRec(alloc, slice[0..split], c, shift_pows);
        errdefer lo.deinit(alloc);
        var hi = try taylorShiftRec(alloc, slice[split..], c, shift_pows);
        defer hi.deinit(alloc);

        var hi_shifted = try hi.mul(alloc, &shift_pows[k]);
        defer hi_shifted.deinit(alloc);
        const res = try lo.add(alloc, &hi_shifted);
        lo.deinit(alloc);
        return res;
    }

    /// Exact Taylor shift `self(x + c)`.
    pub fn taylorShift(self: *const Integer, alloc: Allocator, c: *const IntegerCoeff) Allocator.Error!Integer {
        if (self.coeffs.len <= 1 or c.isZero()) return self.clone(alloc);
        if (self.coeffs.len <= 16) {
            return taylorShiftHornerSlice(alloc, self.coeffs, c);
        }
        const max_k: usize = (@bitSizeOf(usize) - 1) - @clz(self.coeffs.len >> 1);
        const shift_pows = try alloc.alloc(Integer, max_k + 1);
        for (shift_pows) |*sp| sp.* = initZero();
        defer {
            for (shift_pows) |*sp| sp.deinit(alloc);
            alloc.free(shift_pows);
        }
        // shift_pows[0] = x + c
        shift_pows[0] = try fromSlice(alloc, &.{ c.*, IntegerCoeff.one });
        for (1..max_k + 1) |k| {
            shift_pows[k] = try shift_pows[k - 1].mul(alloc, &shift_pows[k - 1]);
        }
        return taylorShiftRec(alloc, self.coeffs, c, shift_pows);
    }

    /// Evaluate `self(x)` in IEEE-754 `f64` via Horner's method.
    pub fn evalDouble(self: *const Integer, x: f64) f64 {
        if (self.coeffs.len == 0) return 0.0;
        var acc: f64 = self.coeffs[self.coeffs.len - 1].toFloat64();
        var i: usize = self.coeffs.len - 1;
        while (i > 0) {
            i -= 1;
            acc = acc * x + self.coeffs[i].toFloat64();
        }
        return acc;
    }

    /// Format as a human-readable polynomial string in `x` (caller frees slice).
    pub fn toStringAlloc(self: *const Integer, alloc: Allocator, base: i8) (Allocator.Error || IntegerCoeff.BaseError)![]u8 {
        if (self.coeffs.len == 0) return alloc.dupe(u8, "0");
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var first = true;
        var i: usize = self.coeffs.len;
        while (i > 0) {
            i -= 1;
            const c = &self.coeffs[i];
            if (c.isZero()) continue;
            const is_neg = c.isNegative();
            var abs_c = IntegerCoeff.zero;
            defer abs_c.deinit(alloc);
            try abs_c.abs(alloc, c);

            if (first) {
                if (is_neg) try out.append(alloc, '-');
                first = false;
            } else {
                try out.appendSlice(alloc, if (is_neg) " - " else " + ");
            }
            if (i == 0 or !abs_c.isOne()) {
                const cs = try abs_c.toStringAlloc(alloc, base);
                defer alloc.free(cs);
                try out.appendSlice(alloc, cs);
                if (i > 0) try out.append(alloc, '*');
            }
            if (i == 1) {
                try out.append(alloc, 'x');
            } else if (i > 1) {
                const es = try std.fmt.allocPrint(alloc, "x^{d}", .{i});
                defer alloc.free(es);
                try out.appendSlice(alloc, es);
            }
        }
        return out.toOwnedSlice(alloc);
    }

    pub fn eval(self: *const Integer, alloc: Allocator, x: *const IntegerCoeff) Allocator.Error!IntegerCoeff {
        if (self.coeffs.len == 0) return .zero;
        var acc = try self.coeffs[self.coeffs.len - 1].clone(alloc);
        errdefer acc.deinit(alloc);
        var i: usize = self.coeffs.len - 1;
        while (i > 0) {
            i -= 1;
            try acc.mul(alloc, &acc, x);
            try acc.add(alloc, &acc, &self.coeffs[i]);
        }
        return acc;
    }

    fn composeRec(alloc: Allocator, slice: []const IntegerCoeff, g_pows: []const Integer) Allocator.Error!Integer {
        var len = slice.len;
        while (len > 0 and slice[len - 1].isZero()) len -= 1;
        if (len == 0) return initZero();
        if (len == 1) return fromConstant(alloc, &slice[0]);
        if (len == 2) {
            var res = try g_pows[0].scale(alloc, &slice[1]);
            errdefer res.deinit(alloc);
            if (!slice[0].isZero()) {
                var c0 = try fromConstant(alloc, &slice[0]);
                defer c0.deinit(alloc);
                const next = try res.add(alloc, &c0);
                res.deinit(alloc);
                res = next;
            }
            return res;
        }
        const k: std.math.Log2Int(usize) = @intCast((@bitSizeOf(usize) - 1) - @clz(len >> 1));
        const split: usize = @as(usize, 1) << k;

        var lo = try composeRec(alloc, slice[0..split], g_pows);
        errdefer lo.deinit(alloc);
        var hi = try composeRec(alloc, slice[split..len], g_pows);
        defer hi.deinit(alloc);
        if (hi.isZero()) return lo;
        var hi_g = try hi.mul(alloc, &g_pows[k]);
        defer hi_g.deinit(alloc);
        const res = try lo.add(alloc, &hi_g);
        lo.deinit(alloc);
        return res;
    }

    pub fn compose(self: *const Integer, alloc: Allocator, g: *const Integer) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero();
        if (self.coeffs.len == 1) return fromConstant(alloc, &self.coeffs[0]);
        if (g.isZero()) return fromConstant(alloc, &self.coeffs[0]);
        if (g.coeffs.len == 1) {
            var val = try self.eval(alloc, &g.coeffs[0]);
            defer val.deinit(alloc);
            return fromConstant(alloc, &val);
        }
        if (self.coeffs.len <= 4) {
            var acc = try fromConstant(alloc, &self.coeffs[self.coeffs.len - 1]);
            errdefer acc.deinit(alloc);
            var i: usize = self.coeffs.len - 1;
            while (i > 0) {
                i -= 1;
                const prod = try acc.mul(alloc, g);
                acc.deinit(alloc);
                acc = prod;
                if (!self.coeffs[i].isZero()) {
                    var c = try fromConstant(alloc, &self.coeffs[i]);
                    defer c.deinit(alloc);
                    const next = try acc.add(alloc, &c);
                    acc.deinit(alloc);
                    acc = next;
                }
            }
            return acc;
        }

        const max_k: usize = (@bitSizeOf(usize) - 1) - @clz(self.coeffs.len >> 1);
        const g_pows = try alloc.alloc(Integer, max_k + 1);
        for (g_pows) |*gp| gp.* = initZero();
        defer {
            for (g_pows) |*gp| gp.deinit(alloc);
            alloc.free(g_pows);
        }
        g_pows[0] = try g.clone(alloc);
        for (1..max_k + 1) |k| {
            g_pows[k] = try g_pows[k - 1].mul(alloc, &g_pows[k - 1]);
        }
        return composeRec(alloc, self.coeffs, g_pows);
    }

    /// Reduce `self` modulo `mod` into a `chert.polynomial.Modular`.
    pub fn toModular(self: *const Integer, alloc: Allocator, mod: Modulus) Allocator.Error!PolyMod {
        if (self.coeffs.len == 0) return PolyMod.initZero(mod);
        const buf = try alloc.alloc(u64, self.coeffs.len);
        defer alloc.free(buf);
        for (self.coeffs, 0..) |*c, i| {
            buf[i] = mod.fromInteger(c);
        }
        return PolyMod.fromSlice(alloc, mod, buf);
    }

    // -------------------------------------------------------------------------
    // Modular GCD (Brown's algorithm with exact verification)
    // -------------------------------------------------------------------------

    fn symModCoeff(alloc: Allocator, x: *const IntegerCoeff, m: *const IntegerCoeff, half_m: *const IntegerCoeff) Allocator.Error!IntegerCoeff {
        var r = IntegerCoeff.zero;
        errdefer r.deinit(alloc);
        r.remFloor(alloc, x, m) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
        if (r.order(half_m) == .gt) {
            try r.sub(alloc, &r, m);
        }
        return r;
    }

    /// Greatest common divisor over `Z[x]` with `leadingCoeff() > 0` (`gcd(0, 0) = 0`).
    pub fn gcd(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!Integer {
        if (self.isZero()) {
            if (other.isZero()) return initZero();
            return if (other.leadingCoeff().isNegative()) other.neg(alloc) else other.clone(alloc);
        }
        if (other.isZero()) {
            return if (self.leadingCoeff().isNegative()) self.neg(alloc) else self.clone(alloc);
        }

        var pa = try self.primitivePart(alloc);
        defer pa.deinit(alloc);
        var pb = try other.primitivePart(alloc);
        defer pb.deinit(alloc);

        var cg = IntegerCoeff.zero;
        defer cg.deinit(alloc);
        try cg.gcd(alloc, &pa.content, &pb.content);

        if (pa.prim.coeffs.len == 1 or pb.prim.coeffs.len == 1) {
            return fromConstant(alloc, &cg);
        }

        var c_lc = IntegerCoeff.zero;
        defer c_lc.deinit(alloc);
        try c_lc.gcd(alloc, pa.prim.leadingCoeff(), pb.prim.leadingCoeff());

        var m_acc = IntegerCoeff.zero;
        defer m_acc.deinit(alloc);
        var h_coeffs: []IntegerCoeff = &.{};
        defer if (h_coeffs.len > 0) freeSlice(alloc, h_coeffs);
        var prev_sym: Integer = initZero();
        defer prev_sym.deinit(alloc);

        var best_deg: usize = std.math.maxInt(usize);
        var p_iter = primes.CrtPrimeIter{};

        while (true) {
            // Get next 60-bit prime not dividing lc(pa), lc(pb), or c_lc.
            const p = p_iter.next();
            const p_mod = Modulus.init(p) catch unreachable;
            if (p_mod.fromInteger(pa.prim.leadingCoeff()) == 0 or
                p_mod.fromInteger(pb.prim.leadingCoeff()) == 0 or
                p_mod.fromInteger(&c_lc) == 0)
            {
                continue;
            }

            var am = try pa.prim.toModular(alloc, p_mod);
            defer am.deinit(alloc);
            var bm = try pb.prim.toModular(alloc, p_mod);
            defer bm.deinit(alloc);

            var gm = am.gcd(alloc, &bm) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer gm.deinit(alloc);

            const gdeg = gm.degree().?;
            if (gdeg == 0) {
                return fromConstant(alloc, &cg);
            }
            if (gdeg > best_deg) {
                continue;
            }

            const c_mod_p = p_mod.fromInteger(&c_lc);
            var hm = try gm.scale(alloc, c_mod_p);
            defer hm.deinit(alloc);

            const is_single_prime = (gdeg < best_deg);
            if (is_single_prime) {
                // Previous primes were unlucky; reset CRT accumulator.
                if (h_coeffs.len > 0) {
                    freeSlice(alloc, h_coeffs);
                    h_coeffs = &.{};
                }
                prev_sym.deinit(alloc);
                h_coeffs = try alloc.alloc(IntegerCoeff, gdeg + 1);
                @memset(h_coeffs, .zero);
                for (0..gdeg + 1) |i| {
                    h_coeffs[i] = try IntegerCoeff.initU64(alloc, hm.coeff(i));
                }
                try m_acc.setU64(alloc, p);
                best_deg = gdeg;
            } else {
                // CRT update: combine h_coeffs (mod m_acc) with hm (mod p).
                const m_mod_p = p_mod.fromInteger(&m_acc);
                const m_inv = p_mod.inv(m_mod_p) catch unreachable;
                const m_inv_p = p_mod.initPrecon(m_inv);
                var u_int = IntegerCoeff.zero;
                defer u_int.deinit(alloc);
                for (0..best_deg + 1) |i| {
                    const hi_mod_p = p_mod.fromInteger(&h_coeffs[i]);
                    const diff = p_mod.sub(hm.coeff(i), hi_mod_p);
                    const u = p_mod.mulPrecon(diff, m_inv_p);
                    if (u != 0) {
                        try u_int.setU64(alloc, u);
                        try h_coeffs[i].addMul(alloc, &u_int, &m_acc);
                    }
                }
                var p_int = IntegerCoeff.zero;
                defer p_int.deinit(alloc);
                try p_int.setU64(alloc, p);
                try m_acc.mul(alloc, &m_acc, &p_int);
            }

            var cur_sym = blk: {
                var sym_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, best_deg + 1);
                @memset(sym_buf.?, .zero);
                errdefer if (sym_buf) |sb| freeSlice(alloc, sb);
                if (is_single_prime) {
                    const half_p = p >> 1;
                    for (0..best_deg + 1) |i| {
                        const v = hm.coeff(i);
                        const signed: i64 = if (v > half_p) -@as(i64, @intCast(p - v)) else @intCast(v);
                        try sym_buf.?[i].setI64(alloc, signed);
                    }
                } else {
                    var half_m = IntegerCoeff.zero;
                    defer half_m.deinit(alloc);
                    try half_m.shiftRightTrunc(alloc, &m_acc, 1);
                    for (0..best_deg + 1) |i| {
                        sym_buf.?[i] = try symModCoeff(alloc, &h_coeffs[i], &m_acc, &half_m);
                    }
                }
                const norm = try fromOwnedNormalized(alloc, sym_buf.?);
                sym_buf = null;
                break :blk norm;
            };
            defer cur_sym.deinit(alloc);

            const stabilized = cur_sym.eql(prev_sym);
            prev_sym.deinit(alloc);
            prev_sym = try cur_sym.clone(alloc);

            // Trial divide on stabilization (or immediately on first prime if small).
            if (stabilized or is_single_prime) {
                var cand_pp = try cur_sym.primitivePart(alloc);
                defer cand_pp.deinit(alloc);
                if (!cand_pp.prim.isZero()) {
                    const qa_res = pa.prim.divExact(alloc, &cand_pp.prim);
                    if (qa_res) |qa_val| {
                        var qa = qa_val;
                        qa.deinit(alloc);
                        const qb_res = pb.prim.divExact(alloc, &cand_pp.prim);
                        if (qb_res) |qb_val| {
                            var qb = qb_val;
                            qb.deinit(alloc);
                            return cand_pp.prim.scale(alloc, &cg);
                        } else |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.NonExactDivision, error.DivisionByZero => {},
                        }
                    } else |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.NonExactDivision, error.DivisionByZero => {},
                    }
                }
            }
        }
    }

    /// Least common multiple of `self` and `other` in `Z[x]` with positive leading coefficient
    /// (`0` if either operand is `0`).
    pub fn lcm(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!Integer {
        if (self.isZero() or other.isZero()) return initZero();
        var g = try self.gcd(alloc, other);
        defer g.deinit(alloc);
        var q = self.divExact(alloc, &g) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer q.deinit(alloc);
        var prod = try q.mul(alloc, other);
        errdefer prod.deinit(alloc);
        if (prod.leadingCoeff().isNegative()) {
            const pos = try prod.neg(alloc);
            prod.deinit(alloc);
            return pos;
        }
        return prod;
    }

    // -------------------------------------------------------------------------
    // Resultant & Discriminant (Collins–Brown Subresultant PRS)
    // -------------------------------------------------------------------------

    /// Modular CRT resultant for medium/large polynomials (`min(deg(a), deg(b)) >= 8`):
    /// computes `Res(a, b) mod p_k` over 62-bit primes until `prod(p_k) > 2 * HadamardBound`.
    fn resultantModularCrt(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!IntegerCoeff {
        const m = self.degree().?;
        const n = other.degree().?;

        // Hadamard bound: |Res(A, B)| <= ||A||_2^n * ||B||_2^m.
        var sq = IntegerCoeff.zero;
        defer sq.deinit(alloc);
        var a_sq = IntegerCoeff.zero;
        defer a_sq.deinit(alloc);
        for (self.coeffs) |*c| {
            if (c.isZero()) continue;
            try sq.mul(alloc, c, c);
            try a_sq.add(alloc, &a_sq, &sq);
        }
        var b_sq = IntegerCoeff.zero;
        defer b_sq.deinit(alloc);
        for (other.coeffs) |*c| {
            if (c.isZero()) continue;
            try sq.mul(alloc, c, c);
            try b_sq.add(alloc, &b_sq, &sq);
        }
        const needed_bits: usize = (n * a_sq.bitLen() + m * b_sq.bitLen() + 1) / 2 + 3;

        var m_acc = IntegerCoeff.one;
        defer m_acc.deinit(alloc);
        var res_acc = IntegerCoeff.zero;
        errdefer res_acc.deinit(alloc);
        var t_int = IntegerCoeff.zero;
        defer t_int.deinit(alloc);

        const lc_a = self.leadingCoeff();
        const lc_b = other.leadingCoeff();
        var p_iter = primes.CrtPrimeIter{};

        while (m_acc.bitLen() <= needed_bits) {
            const p_val = p_iter.next();
            const mod = Modulus.init(p_val) catch unreachable;
            if (mod.fromInteger(lc_a) == 0 or mod.fromInteger(lc_b) == 0) {
                continue;
            }
            var ap = try self.toModular(alloc, mod);
            defer ap.deinit(alloc);
            var bp = try other.toModular(alloc, mod);
            defer bp.deinit(alloc);

            const r_p = ap.resultant(alloc, &bp) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };

            if (m_acc.isOne()) {
                try res_acc.setU64(alloc, r_p);
                try m_acc.setU64(alloc, p_val);
            } else {
                const res_mod_p = mod.fromInteger(&res_acc);
                const m_mod_p = mod.fromInteger(&m_acc);
                const inv_m = mod.inv(m_mod_p) catch unreachable;
                const k_p = mod.mul(mod.sub(r_p, res_mod_p), inv_m);
                if (k_p != 0) {
                    try t_int.setU64(alloc, k_p);
                    try res_acc.addMul(alloc, &m_acc, &t_int);
                }
                try t_int.setU64(alloc, p_val);
                try m_acc.mul(alloc, &m_acc, &t_int);
            }
        }

        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        try half_m.shiftRightFloor(alloc, &m_acc, 1);
        if (res_acc.order(&half_m) == .gt) {
            try res_acc.sub(alloc, &res_acc, &m_acc);
        }
        return res_acc;
    }

    /// Resultant `Res(self, other)` via Collins–Brown subresultant PRS (small degrees)
    /// or modular CRT over 62-bit primes (`min(deg(a), deg(b)) >= 8`).
    pub fn resultant(self: *const Integer, alloc: Allocator, other: *const Integer) Allocator.Error!IntegerCoeff {
        if (self.isZero() or other.isZero()) return .zero;
        const da0 = self.degree().?;
        const db0 = other.degree().?;
        if (da0 == 0 and db0 == 0) return .one;
        if (da0 == 0) {
            var res = IntegerCoeff.zero;
            errdefer res.deinit(alloc);
            try res.pow(alloc, &self.coeffs[0], @intCast(db0));
            return res;
        }
        if (db0 == 0) {
            var res = IntegerCoeff.zero;
            errdefer res.deinit(alloc);
            try res.pow(alloc, &other.coeffs[0], @intCast(da0));
            return res;
        }
        if (@min(da0, db0) >= 8) {
            return self.resultantModularCrt(alloc, other);
        }

        var neg_sign = false;
        var a_ref = self;
        var b_ref = other;
        if (da0 < db0) {
            a_ref = other;
            b_ref = self;
            if ((da0 & 1) == 1 and (db0 & 1) == 1) neg_sign = !neg_sign;
        }

        const ca = try a_ref.content(alloc);
        defer {
            var tmp = ca;
            tmp.deinit(alloc);
        }
        const cb = try b_ref.content(alloc);
        defer {
            var tmp = cb;
            tmp.deinit(alloc);
        }

        var a_cur = a_ref.divExactScalar(alloc, &ca) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer a_cur.deinit(alloc);

        var b_cur = b_ref.divExactScalar(alloc, &cb) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer b_cur.deinit(alloc);

        // mult = ca^deg(b) * cb^deg(a)
        var mult = IntegerCoeff.zero;
        defer mult.deinit(alloc);
        var t1 = IntegerCoeff.zero;
        defer t1.deinit(alloc);
        try mult.pow(alloc, &ca, @intCast(b_ref.degree().?));
        try t1.pow(alloc, &cb, @intCast(a_ref.degree().?));
        try mult.mul(alloc, &mult, &t1);

        var g = IntegerCoeff.one;
        defer g.deinit(alloc);
        var h = IntegerCoeff.one;
        defer h.deinit(alloc);

        while (b_cur.degree().? > 0) {
            const da = a_cur.degree().?;
            const db = b_cur.degree().?;
            const delta = da - db;
            if ((da & 1) == 1 and (db & 1) == 1) neg_sign = !neg_sign;

            var pdr = a_cur.pseudoDivRem(alloc, &b_cur) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer pdr.deinit(alloc);
            if (pdr.r.isZero()) return .zero;

            // next_b = r / (g * h^delta)
            var h_pow = IntegerCoeff.zero;
            defer h_pow.deinit(alloc);
            try h_pow.pow(alloc, &h, @intCast(delta));
            var denom = IntegerCoeff.zero;
            defer denom.deinit(alloc);
            try denom.mul(alloc, &g, &h_pow);

            const next_b = pdr.r.divExactScalar(alloc, &denom) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };

            // Update g, h
            var next_g = try b_cur.leadingCoeff().clone(alloc);
            defer next_g.deinit(alloc);

            var next_h = IntegerCoeff.zero;
            defer next_h.deinit(alloc);
            if (delta == 0) {
                try next_h.set(alloc, &h);
            } else if (delta == 1) {
                try next_h.set(alloc, &next_g);
            } else {
                var g_pow = IntegerCoeff.zero;
                defer g_pow.deinit(alloc);
                try g_pow.pow(alloc, &next_g, @intCast(delta));
                var h_den = IntegerCoeff.zero;
                defer h_den.deinit(alloc);
                try h_den.pow(alloc, &h, @intCast(delta - 1));
                next_h.divExact(alloc, &g_pow, &h_den) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
            }

            a_cur.deinit(alloc);
            a_cur = b_cur;
            b_cur = next_b;
            try g.set(alloc, &next_g);
            try h.set(alloc, &next_h);
        }

        const da_final = a_cur.degree().?;
        var res_num = IntegerCoeff.zero;
        defer res_num.deinit(alloc);
        try res_num.pow(alloc, &b_cur.coeffs[0], @intCast(da_final));

        var res_prim = IntegerCoeff.zero;
        errdefer res_prim.deinit(alloc);
        if (da_final == 1) {
            try res_prim.set(alloc, &res_num);
        } else {
            var h_den = IntegerCoeff.zero;
            defer h_den.deinit(alloc);
            try h_den.pow(alloc, &h, @intCast(da_final - 1));
            res_prim.divExact(alloc, &res_num, &h_den) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
        }

        try res_prim.mul(alloc, &res_prim, &mult);
        if (neg_sign) try res_prim.negate(alloc);
        return res_prim;
    }

    /// Return `true` iff `self` is non-zero and has no repeated irreducible factors (`gcd(self, self') == 1`).
    pub fn isSquareFree(self: *const Integer, alloc: Allocator) Allocator.Error!bool {
        if (self.isZero()) return false;
        if (self.coeffs.len <= 1) return true;
        var df = try self.derivative(alloc);
        defer df.deinit(alloc);
        var g = try self.gcd(alloc, &df);
        defer g.deinit(alloc);
        return g.coeffs.len <= 1;
    }

    /// Discriminant `(-1)^(n(n-1)/2) * Res(f, f') / lc(f)` (`0` for degree `< 1`).
    pub fn discriminant(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        const deg = self.degree() orelse return .zero;
        if (deg == 0) return .zero;
        if (deg == 1) return .one;
        var df = try self.derivative(alloc);
        defer df.deinit(alloc);
        var res = try self.resultant(alloc, &df);
        errdefer res.deinit(alloc);
        res.divExact(alloc, &res, self.leadingCoeff()) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
        if (((deg * (deg - 1)) / 2) % 2 == 1) {
            try res.negate(alloc);
        }
        return res;
    }

    // -------------------------------------------------------------------------
    // Yun's Square-Free Decomposition over Z[x]
    // -------------------------------------------------------------------------

    pub fn squareFree(self: *const Integer, alloc: Allocator) Allocator.Error!Factorization {
        if (self.isZero()) return .{ .content = .zero, .factors = &.{} };
        var pp = try self.primitivePart(alloc);
        errdefer pp.deinit(alloc);
        if (pp.prim.coeffs.len <= 1) {
            const c = pp.content;
            pp.content = .zero;
            pp.prim.deinit(alloc);
            return .{ .content = c, .factors = &.{} };
        }

        var list: std.ArrayList(Factor) = .empty;
        errdefer {
            for (list.items) |*item| item.poly.deinit(alloc);
            list.deinit(alloc);
        }

        var df = try pp.prim.derivative(alloc);
        defer df.deinit(alloc);
        var g = try pp.prim.gcd(alloc, &df);
        defer g.deinit(alloc);

        var w = pp.prim.divExact(alloc, &g) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer w.deinit(alloc);
        var y = df.divExact(alloc, &g) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer y.deinit(alloc);
        var dw = try w.derivative(alloc);
        defer dw.deinit(alloc);
        var z = try y.sub(alloc, &dw);
        defer z.deinit(alloc);

        var i: u32 = 1;
        while (true) : (i += 1) {
            if (z.isZero()) {
                if (w.coeffs.len > 1) {
                    var copy = try w.clone(alloc);
                    errdefer copy.deinit(alloc);
                    try list.append(alloc, .{ .poly = copy, .exp = i });
                }
                break;
            }
            var a = try w.gcd(alloc, &z);
            errdefer a.deinit(alloc);
            var next_w = w.divExact(alloc, &a) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            errdefer next_w.deinit(alloc);
            var next_y = z.divExact(alloc, &a) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            errdefer next_y.deinit(alloc);
            if (a.coeffs.len > 1) {
                try list.append(alloc, .{ .poly = a, .exp = i });
                a = initZero();
            } else {
                a.deinit(alloc);
            }
            w.deinit(alloc);
            w = next_w;
            next_w = initZero();
            y.deinit(alloc);
            y = next_y;
            next_y = initZero();
            dw.deinit(alloc);
            dw = try w.derivative(alloc);
            z.deinit(alloc);
            z = try y.sub(alloc, &dw);
        }

        const c = pp.content;
        pp.content = .zero;
        pp.prim.deinit(alloc);
        return .{
            .content = c,
            .factors = try list.toOwnedSlice(alloc),
        };
    }

    // -------------------------------------------------------------------------
    // Polynomial Arithmetic Modulo Arbitrary Integer M (for Hensel Lifting)
    // -------------------------------------------------------------------------

    fn reduceModBig(alloc: Allocator, p: *const Integer, m: *const IntegerCoeff) Allocator.Error!Integer {
        if (p.coeffs.len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, p.coeffs.len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        for (p.coeffs, 0..) |*c, i| {
            buf[i].remFloor(alloc, c, m) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
        }
        return fromOwnedNormalized(alloc, buf);
    }

    fn fromPolyMod(alloc: Allocator, pm: *const PolyMod) Allocator.Error!Integer {
        if (pm.coeffs.len == 0) return initZero();
        const buf = try alloc.alloc(IntegerCoeff, pm.coeffs.len);
        @memset(buf, .zero);
        errdefer freeSlice(alloc, buf);
        for (pm.coeffs, 0..) |c, i| {
            buf[i] = try IntegerCoeff.initU64(alloc, c);
        }
        return fromOwnedNormalized(alloc, buf);
    }

    fn addModBig(alloc: Allocator, a: *const Integer, b: *const Integer, m: *const IntegerCoeff) Allocator.Error!Integer {
        var s = try a.add(alloc, b);
        defer s.deinit(alloc);
        return reduceModBig(alloc, &s, m);
    }

    fn subModBig(alloc: Allocator, a: *const Integer, b: *const Integer, m: *const IntegerCoeff) Allocator.Error!Integer {
        var d = try a.sub(alloc, b);
        defer d.deinit(alloc);
        return reduceModBig(alloc, &d, m);
    }

    fn mulModBig(alloc: Allocator, a: *const Integer, b: *const Integer, m: *const IntegerCoeff) Allocator.Error!Integer {
        var prod = try a.mul(alloc, b);
        defer prod.deinit(alloc);
        return reduceModBig(alloc, &prod, m);
    }

    /// Division with remainder by a MONIC polynomial `divisor` modulo `m` (zero inversions needed!).
    fn divRemMonicModBig(
        alloc: Allocator,
        a: *const Integer,
        divisor: *const Integer,
        m: *const IntegerCoeff,
    ) Allocator.Error!PseudoDivRem {
        std.debug.assert(divisor.coeffs.len > 0 and divisor.leadingCoeff().isOne());
        if (a.coeffs.len < divisor.coeffs.len) {
            return .{ .q = initZero(), .r = try reduceModBig(alloc, a, m) };
        }
        const d_deg = divisor.coeffs.len - 1;
        const q_len = a.coeffs.len - d_deg;

        var r_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, a.coeffs.len);
        @memset(r_buf.?, .zero);
        errdefer if (r_buf) |rb| freeSlice(alloc, rb);
        for (a.coeffs, 0..) |*c, i| {
            r_buf.?[i].remFloor(alloc, c, m) catch unreachable;
        }

        var q_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, q_len);
        @memset(q_buf.?, .zero);
        errdefer if (q_buf) |qb| freeSlice(alloc, qb);

        var i: usize = q_len;
        while (i > 0) {
            i -= 1;
            const lead = &r_buf.?[i + d_deg];
            if (lead.isZero()) continue;
            try q_buf.?[i].set(alloc, lead);
            r_buf.?[i + d_deg].deinit(alloc);
            r_buf.?[i + d_deg] = .zero;
            for (0..d_deg) |j| {
                if (divisor.coeffs[j].isZero()) continue;
                try r_buf.?[i + j].subMul(alloc, &q_buf.?[i], &divisor.coeffs[j]);
                r_buf.?[i + j].remFloor(alloc, &r_buf.?[i + j], m) catch unreachable;
            }
        }

        var q = try fromOwnedNormalized(alloc, q_buf.?);
        q_buf = null;
        errdefer q.deinit(alloc);
        const r = try fromOwnedNormalized(alloc, r_buf.?);
        r_buf = null;
        return .{ .q = q, .r = r };
    }

    /// Monic quadratic Hensel lifting of a two-factor coprime split:
    /// Input: monic `F` mod `target_m` (where `target_m = p^k`), monic `a0, b0` mod `p` with `a0*b0 ≡ F (mod p)`
    /// and `s0*a0 + t0*b0 ≡ 1 (mod p)`.
    /// Output: monic `(A, B)` mod `target_m` with `A*B ≡ F (mod target_m)`.
    fn henselLiftPair(
        alloc: Allocator,
        f_monic: *const Integer,
        a0_mod: *const PolyMod,
        b0_mod: *const PolyMod,
        p: u64,
        target_m: *const IntegerCoeff,
    ) Allocator.Error!struct { a: Integer, b: Integer } {
        var ext = a0_mod.gcdExt(alloc, b0_mod) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer ext.deinit(alloc);
        std.debug.assert(ext.g.isOne());

        var a = try fromPolyMod(alloc, a0_mod);
        errdefer a.deinit(alloc);
        var b = try fromPolyMod(alloc, b0_mod);
        errdefer b.deinit(alloc);
        var s = try fromPolyMod(alloc, &ext.s);
        defer s.deinit(alloc);
        var t = try fromPolyMod(alloc, &ext.t);
        defer t.deinit(alloc);

        var cur_m = try IntegerCoeff.initU64(alloc, p);
        defer cur_m.deinit(alloc);
        var one_poly = try fromI64(alloc, 1);
        defer one_poly.deinit(alloc);

        while (cur_m.order(target_m) == .lt) {
            var next_m = IntegerCoeff.zero;
            defer next_m.deinit(alloc);
            try next_m.mul(alloc, &cur_m, &cur_m);
            if (next_m.order(target_m) == .gt) {
                try next_m.set(alloc, target_m);
            }

            // 1. E = (F - A * B) mod next_m
            var ab = try mulModBig(alloc, &a, &b, &next_m);
            defer ab.deinit(alloc);
            var e = try subModBig(alloc, f_monic, &ab, &next_m);
            defer e.deinit(alloc);

            // 2. T * E = Q * A + R (mod next_m, A is monic)
            var te = try mulModBig(alloc, &t, &e, &next_m);
            defer te.deinit(alloc);
            var qr = try divRemMonicModBig(alloc, &te, &a, &next_m);
            defer qr.deinit(alloc);

            // 3. A* = (A + R) mod next_m, B* = (B + S * E + Q * B) mod next_m
            var new_a = try addModBig(alloc, &a, &qr.r, &next_m);
            errdefer new_a.deinit(alloc);
            var se = try mulModBig(alloc, &s, &e, &next_m);
            defer se.deinit(alloc);
            var qb = try mulModBig(alloc, &qr.q, &b, &next_m);
            defer qb.deinit(alloc);
            var se_qb = try addModBig(alloc, &se, &qb, &next_m);
            defer se_qb.deinit(alloc);
            var new_b = try addModBig(alloc, &b, &se_qb, &next_m);
            errdefer new_b.deinit(alloc);

            a.deinit(alloc);
            a = new_a;
            new_a = initZero();
            b.deinit(alloc);
            b = new_b;
            new_b = initZero();

            if (next_m.order(target_m) == .lt) {
                // 4. Lift Bézout cofactors S, T to mod next_m:
                // E2 = (S * A* + T * B* - 1) mod next_m
                var sa = try mulModBig(alloc, &s, &a, &next_m);
                defer sa.deinit(alloc);
                var tb = try mulModBig(alloc, &t, &b, &next_m);
                defer tb.deinit(alloc);
                var sa_tb = try addModBig(alloc, &sa, &tb, &next_m);
                defer sa_tb.deinit(alloc);
                var e2 = try subModBig(alloc, &sa_tb, &one_poly, &next_m);
                defer e2.deinit(alloc);

                var te2 = try mulModBig(alloc, &t, &e2, &next_m);
                defer te2.deinit(alloc);
                var qr2 = try divRemMonicModBig(alloc, &te2, &a, &next_m);
                defer qr2.deinit(alloc);

                var new_t = try subModBig(alloc, &t, &qr2.r, &next_m);
                errdefer new_t.deinit(alloc);
                var se2 = try mulModBig(alloc, &s, &e2, &next_m);
                defer se2.deinit(alloc);
                var q2b = try mulModBig(alloc, &qr2.q, &b, &next_m);
                defer q2b.deinit(alloc);
                var s_delta = try addModBig(alloc, &se2, &q2b, &next_m);
                defer s_delta.deinit(alloc);
                const new_s = try subModBig(alloc, &s, &s_delta, &next_m);

                s.deinit(alloc);
                s = new_s;
                t.deinit(alloc);
                t = new_t;
                new_t = initZero();
            }

            try cur_m.set(alloc, &next_m);
        }

        return .{ .a = a, .b = b };
    }

    fn henselLiftTree(
        alloc: Allocator,
        f_monic: *const Integer,
        mod_factors: []const PolyMod,
        p: u64,
        target_m: *const IntegerCoeff,
        out: *std.ArrayList(Integer),
    ) Allocator.Error!void {
        if (mod_factors.len == 1) {
            var copy = try reduceModBig(alloc, f_monic, target_m);
            errdefer copy.deinit(alloc);
            try out.append(alloc, copy);
            return;
        }
        const mid = mod_factors.len / 2;
        const left = mod_factors[0..mid];
        const right = mod_factors[mid..];
        const p_mod = mod_factors[0].mod;

        var a0 = try PolyMod.fromU64(alloc, p_mod, 1);
        defer a0.deinit(alloc);
        for (left) |*u| {
            const next = a0.mul(alloc, u) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ModulusMismatch => unreachable,
            };
            a0.deinit(alloc);
            a0 = next;
        }
        var b0 = try PolyMod.fromU64(alloc, p_mod, 1);
        defer b0.deinit(alloc);
        for (right) |*u| {
            const next = b0.mul(alloc, u) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ModulusMismatch => unreachable,
            };
            b0.deinit(alloc);
            b0 = next;
        }

        var lifted = try henselLiftPair(alloc, f_monic, &a0, &b0, p, target_m);
        defer lifted.a.deinit(alloc);
        defer lifted.b.deinit(alloc);

        try henselLiftTree(alloc, &lifted.a, left, p, target_m, out);
        try henselLiftTree(alloc, &lifted.b, right, p, target_m, out);
    }

    /// Factor a single primitive square-free polynomial `f` (`deg(f) >= 1, lc(f) > 0, f(0) != 0`).
    fn factorSquareFreePrimitive(
        alloc: Allocator,
        f: *const Integer,
        exp: u32,
        out: *std.ArrayList(Factor),
    ) Allocator.Error!void {
        const deg = f.degree().?;
        if (deg == 1) {
            var copy = try f.clone(alloc);
            errdefer copy.deinit(alloc);
            try out.append(alloc, .{ .poly = copy, .exp = exp });
            return;
        }

        // Try up to 3 good odd primes and choose the one with the fewest modular factors.
        var best_p: u64 = 0;
        var best_fac: ?PolyMod.Factorization = null;
        defer if (best_fac) |*bf| bf.deinit(alloc);

        var p: u64 = 3;
        var good_tried: usize = 0;
        while (good_tried < 3) : (p = primes.nextPrimeU64(p).?) {
            const p_mod = Modulus.init(p) catch unreachable;
            if (p_mod.fromInteger(f.leadingCoeff()) == 0) continue;

            var fm = try f.toModular(alloc, p_mod);
            defer fm.deinit(alloc);
            if (fm.degree().? != deg) continue;

            var dfm = try fm.derivative(alloc);
            defer dfm.deinit(alloc);
            var g = fm.gcd(alloc, &dfm) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer g.deinit(alloc);
            if (g.degree().? != 0) continue;

            var fac_p = fm.factor(alloc) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            good_tried += 1;

            if (fac_p.factors.len == 1) {
                fac_p.deinit(alloc);
                var copy = try f.clone(alloc);
                errdefer copy.deinit(alloc);
                try out.append(alloc, .{ .poly = copy, .exp = exp });
                return;
            }

            if (best_fac == null or fac_p.factors.len < best_fac.?.factors.len) {
                if (best_fac) |*old| old.deinit(alloc);
                best_fac = fac_p;
                best_p = p;
            } else {
                fac_p.deinit(alloc);
            }
        }

        const chosen_fac = best_fac.?;
        const r = chosen_fac.factors.len;

        // Landau–Mignotte bound for factors of lc(f) * f:
        // B = |lc(f)| * 2^deg * ceil(sqrt(sum c_i^2))
        var norm_sq = IntegerCoeff.zero;
        defer norm_sq.deinit(alloc);
        for (f.coeffs) |*c| {
            try norm_sq.addMul(alloc, c, c);
        }
        var norm_ceil = IntegerCoeff.zero;
        defer norm_ceil.deinit(alloc);
        norm_ceil.sqrt(alloc, &norm_sq) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NegativeOperand => unreachable,
        };
        try norm_ceil.add(alloc, &norm_ceil, &IntegerCoeff.one);

        var bound = IntegerCoeff.zero;
        defer bound.deinit(alloc);
        try bound.mul(alloc, f.leadingCoeff(), &norm_ceil);
        try bound.shiftLeft(alloc, &bound, deg + 1); // 2 * |lc| * 2^deg * ||f||_2

        // Choose target_m = best_p^k > bound.
        var target_m = try IntegerCoeff.initU64(alloc, best_p);
        defer target_m.deinit(alloc);
        var p_int = try IntegerCoeff.initU64(alloc, best_p);
        defer p_int.deinit(alloc);
        while (target_m.order(&bound) != .gt) {
            try target_m.mul(alloc, &target_m, &p_int);
        }

        // Compute monic F = (lc(f)^-1 * f) mod target_m.
        var lc_inv = IntegerCoeff.zero;
        defer lc_inv.deinit(alloc);
        lc_inv.invertMod(alloc, f.leadingCoeff(), &target_m) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        var f_scaled = try f.scale(alloc, &lc_inv);
        defer f_scaled.deinit(alloc);
        var f_monic = try reduceModBig(alloc, &f_scaled, &target_m);
        defer f_monic.deinit(alloc);

        // Extract plain slice of modular factors for binary-tree Hensel lifting.
        const mod_polys = try alloc.alloc(PolyMod, r);
        defer alloc.free(mod_polys);
        for (chosen_fac.factors, 0..) |item, i| mod_polys[i] = item.poly;

        var lifted: std.ArrayList(Integer) = .empty;
        defer {
            for (lifted.items) |*lp| lp.deinit(alloc);
            lifted.deinit(alloc);
        }
        try henselLiftTree(alloc, &f_monic, mod_polys, best_p, &target_m, &lifted);

        // Zassenhaus recombination
        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        try half_m.shiftRightTrunc(alloc, &target_m, 1);

        var f_rem = try f.clone(alloc);
        defer f_rem.deinit(alloc);

        var active: std.ArrayList(usize) = .empty;
        defer active.deinit(alloc);
        for (0..r) |i| try active.append(alloc, i);

        var comb_idx: std.ArrayList(usize) = .empty;
        defer comb_idx.deinit(alloc);

        var s: usize = 1;
        while (2 * s <= active.items.len) {
            comb_idx.clearRetainingCapacity();
            for (0..s) |i| try comb_idx.append(alloc, i);

            var found_factor = false;
            while (true) {
                // Quick constant-term divisibility check: lc(f_rem) * prod u_i(0) mod M
                var c0 = try f_rem.leadingCoeff().clone(alloc);
                defer c0.deinit(alloc);
                for (comb_idx.items) |pos| {
                    const ui = &lifted.items[active.items[pos]];
                    const ui0: *const IntegerCoeff = if (ui.coeffs.len > 0) &ui.coeffs[0] else &IntegerCoeff.zero;
                    try c0.mul(alloc, &c0, ui0);
                    c0.remFloor(alloc, &c0, &target_m) catch unreachable;
                }
                if (c0.order(&half_m) == .gt) try c0.sub(alloc, &c0, &target_m);

                var target_c0 = IntegerCoeff.zero;
                defer target_c0.deinit(alloc);
                try target_c0.mul(alloc, f_rem.leadingCoeff(), &f_rem.coeffs[0]);

                const passes_const_filter = !c0.isZero() and try target_c0.isDivisibleBy(alloc, &c0);
                if (passes_const_filter) {
                    // Build product of subset mod target_m, scale by lc(f_rem), symmetric mod.
                    var prod = try fromConstant(alloc, f_rem.leadingCoeff());
                    defer prod.deinit(alloc);
                    for (comb_idx.items) |pos| {
                        const next = try mulModBig(alloc, &prod, &lifted.items[active.items[pos]], &target_m);
                        prod.deinit(alloc);
                        prod = next;
                    }
                    var cand_sym = blk: {
                        var sym_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, prod.coeffs.len);
                        @memset(sym_buf.?, .zero);
                        errdefer if (sym_buf) |sb| freeSlice(alloc, sb);
                        for (prod.coeffs, 0..) |*coeff_i, ci| {
                            sym_buf.?[ci] = try symModCoeff(alloc, coeff_i, &target_m, &half_m);
                        }
                        const norm = try fromOwnedNormalized(alloc, sym_buf.?);
                        sym_buf = null;
                        break :blk norm;
                    };
                    defer cand_sym.deinit(alloc);

                    var cand_pp = try cand_sym.primitivePart(alloc);
                    defer cand_pp.deinit(alloc);

                    if (cand_pp.prim.coeffs.len > 1) {
                        const q_res = f_rem.divExact(alloc, &cand_pp.prim);
                        if (q_res) |q_val_in| {
                            var q_val = q_val_in;
                            errdefer q_val.deinit(alloc);
                            var irred = cand_pp.prim;
                            cand_pp.prim = initZero();
                            errdefer irred.deinit(alloc);
                            try out.append(alloc, .{ .poly = irred, .exp = exp });
                            irred = initZero();
                            f_rem.deinit(alloc);
                            f_rem = q_val;
                            q_val = initZero();

                            // Remove matched indices from `active` in reverse order.
                            var k: usize = comb_idx.items.len;
                            while (k > 0) {
                                k -= 1;
                                _ = active.orderedRemove(comb_idx.items[k]);
                            }
                            found_factor = true;
                            break;
                        } else |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.NonExactDivision, error.DivisionByZero => {},
                        }
                    }
                }

                // Advance to next combination of size s from active.items.len.
                var pivot: usize = s;
                while (pivot > 0) {
                    pivot -= 1;
                    if (comb_idx.items[pivot] < active.items.len - s + pivot) {
                        comb_idx.items[pivot] += 1;
                        for (pivot + 1..s) |j| {
                            comb_idx.items[j] = comb_idx.items[j - 1] + 1;
                        }
                        break;
                    }
                    if (pivot == 0) {
                        pivot = s; // sentinel: exhausted
                        break;
                    }
                }
                if (pivot == s) break;
            }

            if (!found_factor) {
                s += 1;
            }
        }

        if (f_rem.coeffs.len > 1) {
            var final_copy = try f_rem.clone(alloc);
            errdefer final_copy.deinit(alloc);
            try out.append(alloc, .{ .poly = final_copy, .exp = exp });
        }
    }

    /// Complete irreducible factorization over `Z[x]`.
    pub fn factor(self: *const Integer, alloc: Allocator) Allocator.Error!Factorization {
        if (self.isZero()) return .{ .content = .zero, .factors = &.{} };
        if (self.coeffs.len == 1) {
            return .{ .content = try self.coeffs[0].clone(alloc), .factors = &.{} };
        }

        var sqf = try self.squareFree(alloc);
        defer sqf.deinit(alloc);

        var irreds: std.ArrayList(Factor) = .empty;
        errdefer {
            for (irreds.items) |*item| item.poly.deinit(alloc);
            irreds.deinit(alloc);
        }

        for (sqf.factors) |sq_item| {
            // Peel off factor `x` if constant term is zero.
            var zero_ord: usize = 0;
            while (zero_ord < sq_item.poly.coeffs.len and sq_item.poly.coeffs[zero_ord].isZero()) {
                zero_ord += 1;
            }
            if (zero_ord > 0) {
                var x_poly = try fromMonomial(alloc, &IntegerCoeff.one, 1);
                errdefer x_poly.deinit(alloc);
                try irreds.append(alloc, .{ .poly = x_poly, .exp = sq_item.exp * @as(u32, @intCast(zero_ord)) });
                var rest = try sq_item.poly.shiftRight(alloc, zero_ord);
                defer rest.deinit(alloc);
                if (rest.coeffs.len > 1) {
                    try factorSquareFreePrimitive(alloc, &rest, sq_item.exp, &irreds);
                }
            } else {
                try factorSquareFreePrimitive(alloc, &sq_item.poly, sq_item.exp, &irreds);
            }
        }

        std.mem.sort(Factor, irreds.items, {}, struct {
            fn lessThan(_: void, a: Factor, b: Factor) bool {
                return a.poly.compareCanonical(b.poly) == .lt;
            }
        }.lessThan);

        const c = sqf.content;
        sqf.content = .zero;
        return .{
            .content = c,
            .factors = try irreds.toOwnedSlice(alloc),
        };
    }

    /// Count the number of distinct real roots via exact Sturm sequence.
    pub fn countRealRoots(self: *const Integer, alloc: Allocator) @import("roots.zig").Error!usize {
        return @import("roots.zig").countRealRootsInt(alloc, self);
    }

    /// Isolate all real roots into strictly disjoint, ascending exact rational intervals.
    pub fn isolateRealRoots(self: *const Integer, alloc: Allocator) @import("roots.zig").Error!@import("roots.zig").RealRoots {
        return @import("roots.zig").isolateRealRootsInt(alloc, self);
    }

    /// Refine an isolating interval of `self` until `upper - lower <= max_width`.
    pub fn refineRealRoot(
        self: *const Integer,
        alloc: Allocator,
        interval: *const @import("roots.zig").RealRootInterval,
        max_width: *const @import("../Rational.zig").Rational,
    ) @import("roots.zig").Error!@import("roots.zig").RealRootInterval {
        return @import("roots.zig").refineRealRootInt(alloc, self, interval, max_width);
    }

    /// Return all distinct exact rational roots of a non-zero `self`, sorted strictly ascending.
    pub fn rationalRoots(self: *const Integer, alloc: Allocator) @import("roots.zig").Error![]@import("../Rational.zig").Rational {
        const RationalCoeff = @import("../Rational.zig").Rational;
        if (self.isZero()) return error.ZeroPolynomial;
        if (self.coeffs.len <= 1) return &.{};

        var fac = self.factor(alloc) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer fac.deinit(alloc);

        var list: std.ArrayList(RationalCoeff) = .empty;
        errdefer {
            for (list.items) |*r| r.deinit(alloc);
            list.deinit(alloc);
        }

        for (fac.factors) |*f| {
            if (f.poly.coeffs.len != 2) continue;
            var neg_c0 = try f.poly.coeffs[0].clone(alloc);
            defer neg_c0.deinit(alloc);
            try neg_c0.negate(alloc);
            var r = RationalCoeff.initFromIntegers(alloc, &neg_c0, &f.poly.coeffs[1]) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
            errdefer r.deinit(alloc);
            try list.append(alloc, r);
            r = .zero;
        }

        const n = list.items.len;
        if (n > 1) {
            for (1..n) |i| {
                var j = i;
                while (j > 0) : (j -= 1) {
                    if ((try list.items[j - 1].order(alloc, &list.items[j])) != .gt) break;
                    const tmp = list.items[j - 1];
                    list.items[j - 1] = list.items[j];
                    list.items[j] = tmp;
                }
            }
        }
        return list.toOwnedSlice(alloc);
    }
};
