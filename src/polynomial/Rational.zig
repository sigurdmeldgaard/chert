// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense univariate polynomials over `Q` (`chert.polynomial.Rational`), truncated power series,
//! and classical orthogonal polynomials.
//!
//! ## Representation & Invariants
//! - Stored with a single shared denominator: `{ num: polynomial.Integer, den: Integer }`.
//! - `den > 0`, `gcd(content(num), den) == 1`, and `num.isZero() => den.isOne()`.

const std = @import("std");
const lump = @import("lump");
const Allocator = std.mem.Allocator;
const IntegerCoeff = @import("../Integer.zig").Integer;
const RationalCoeff = @import("../Rational.zig").Rational;
const Modulus = @import("../Modulus.zig").Modulus;
const primes = @import("../primes.zig");
const PolyMod = @import("Modular.zig").Modular;
const PolyInt = @import("Integer.zig").Integer;

/// Dense univariate polynomial over `Q` (`chert.polynomial.Rational`).
pub const Rational = struct {
    num: PolyInt = .initZero(),
    den: IntegerCoeff = .one,

    pub const Error = Allocator.Error || error{
        DivisionByZero,
        NotInvertible,
        NonExactDivision,
        InvalidSeriesConstant,
    };

    pub const DivRem = struct {
        q: Rational,
        r: Rational,

        pub fn deinit(self: *DivRem, alloc: Allocator) void {
            self.q.deinit(alloc);
            self.r.deinit(alloc);
        }
    };

    pub const GcdExt = struct {
        g: Rational,
        s: Rational,
        t: Rational,

        pub fn deinit(self: *GcdExt, alloc: Allocator) void {
            self.g.deinit(alloc);
            self.s.deinit(alloc);
            self.t.deinit(alloc);
        }
    };

    pub const Factorization = struct {
        /// Signed rational content (`self == content * prod(f.poly ^ f.exp)`).
        content: RationalCoeff,
        /// Primitive `polynomial.Integer` factors with `lc > 0`, sorted canonically.
        factors: []PolyInt.Factor,

        pub fn deinit(self: *Factorization, alloc: Allocator) void {
            self.content.deinit(alloc);
            for (self.factors) |*f| f.poly.deinit(alloc);
            if (self.factors.len > 0) alloc.free(self.factors);
            self.factors = &.{};
        }
    };

    pub const SinCos = struct {
        sin: Rational,
        cos: Rational,

        pub fn deinit(self: *SinCos, alloc: Allocator) void {
            self.sin.deinit(alloc);
            self.cos.deinit(alloc);
        }
    };

    // -------------------------------------------------------------------------
    // Lifecycle, normalization & constructors
    // -------------------------------------------------------------------------

    pub fn initZero() Rational {
        return .{ .num = .initZero(), .den = .one };
    }

    pub fn deinit(self: *Rational, alloc: Allocator) void {
        self.num.deinit(alloc);
        self.den.deinit(alloc);
        self.den = .one;
    }

    pub fn clone(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        var n = try self.num.clone(alloc);
        errdefer n.deinit(alloc);
        const d = try self.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    fn canonicalize(self: *Rational, alloc: Allocator) Allocator.Error!void {
        if (self.num.isZero()) {
            self.den.deinit(alloc);
            self.den = .one;
            return;
        }
        if (self.den.isNegative()) {
            var neg_num = try self.num.neg(alloc);
            errdefer neg_num.deinit(alloc);
            var neg_den = try self.den.clone(alloc);
            errdefer neg_den.deinit(alloc);
            try neg_den.negate(alloc);
            self.num.deinit(alloc);
            self.den.deinit(alloc);
            self.num = neg_num;
            self.den = neg_den;
        }
        if (self.den.isOne()) return;

        // Start from `den` and scan `num` high-to-low so `g` collapses to 1 in 1-2 GCDs!
        var g = try self.den.clone(alloc);
        defer g.deinit(alloc);
        var idx: usize = self.num.coeffs.len;
        while (idx > 0) {
            idx -= 1;
            if (self.num.coeffs[idx].isZero()) continue;
            try g.gcd(alloc, &g, &self.num.coeffs[idx]);
            if (g.isOne()) return;
        }
        if (!g.isOne()) {
            for (self.num.coeffs) |*c| {
                if (!c.isZero()) {
                    c.divExact(alloc, c, &g) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => unreachable,
                    };
                }
            }
            self.den.divExact(alloc, &self.den, &g) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
        }
    }

    fn fromNumDenCanonical(alloc: Allocator, num: *PolyInt, den: *IntegerCoeff) Allocator.Error!Rational {
        var res = Rational{ .num = num.*, .den = den.* };
        num.* = .initZero();
        den.* = .one;
        errdefer res.deinit(alloc);
        try res.canonicalize(alloc);
        return res;
    }

    pub fn fromIntegerPoly(alloc: Allocator, p: *const PolyInt) Allocator.Error!Rational {
        return .{ .num = try p.clone(alloc), .den = .one };
    }

    pub fn fromI64(alloc: Allocator, c: i64) Allocator.Error!Rational {
        return .{ .num = try PolyInt.fromI64(alloc, c), .den = .one };
    }

    pub fn fromConstant(alloc: Allocator, c: *const RationalCoeff) Allocator.Error!Rational {
        if (c.isZero()) return initZero();
        var n = try PolyInt.fromConstant(alloc, &c.num);
        errdefer n.deinit(alloc);
        const d = try c.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    pub fn fromI64Slice(alloc: Allocator, raw: []const i64) Allocator.Error!Rational {
        return .{ .num = try PolyInt.fromI64Slice(alloc, raw), .den = .one };
    }

    pub fn fromRationalSlice(alloc: Allocator, raw: []const RationalCoeff) Allocator.Error!Rational {
        var len = raw.len;
        while (len > 0 and raw[len - 1].isZero()) len -= 1;
        if (len == 0) return initZero();

        // Compute LCM of all denominators.
        var lcm_den = IntegerCoeff.one;
        errdefer lcm_den.deinit(alloc);
        for (raw[0..len]) |*r| {
            if (r.isZero() or r.den.isOne()) continue;
            try lcm_den.lcm(alloc, &lcm_den, &r.den);
        }

        const buf = try alloc.alloc(IntegerCoeff, len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*x| x.deinit(alloc);
            alloc.free(buf);
        }
        var scale_i = IntegerCoeff.zero;
        defer scale_i.deinit(alloc);
        for (0..len) |i| {
            if (raw[i].isZero()) continue;
            scale_i.divExact(alloc, &lcm_den, &raw[i].den) catch unreachable;
            try buf[i].mul(alloc, &raw[i].num, &scale_i);
        }
        var num_p = PolyInt{ .coeffs = buf };
        return fromNumDenCanonical(alloc, &num_p, &lcm_den);
    }

    // -------------------------------------------------------------------------
    // Queries & conversions
    // -------------------------------------------------------------------------

    pub inline fn isZero(self: Rational) bool {
        return self.num.isZero();
    }

    pub inline fn isOne(self: Rational) bool {
        return self.num.isOne() and self.den.isOne();
    }

    pub inline fn isMonic(self: Rational) bool {
        if (self.num.isZero()) return false;
        return self.num.leadingCoeff().eql(&self.den);
    }

    pub inline fn degree(self: Rational) ?usize {
        return self.num.degree();
    }

    pub fn coeff(self: *const Rational, alloc: Allocator, i: usize) Allocator.Error!RationalCoeff {
        if (i >= self.num.coeffs.len or self.num.coeffs[i].isZero()) return .zero;
        return RationalCoeff.initFromIntegers(alloc, &self.num.coeffs[i], &self.den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
    }

    pub inline fn isConstant(self: Rational) bool {
        return self.num.coeffs.len <= 1;
    }

    /// Deterministic canonical 64-bit hash over `self`.
    pub fn hash(self: *const Rational) u64 {
        var h = self.num.hash();
        var scratch: [1]@import("lump").Limb = undefined;
        const big = self.den.asBig(&scratch);
        for (big.limbs()) |w| h = (h ^ w) *% 0x100000001b3;
        return h;
    }

    pub fn leadingCoeff(self: *const Rational, alloc: Allocator) Allocator.Error!RationalCoeff {
        if (self.num.isZero()) return .zero;
        return self.coeff(alloc, self.num.coeffs.len - 1);
    }

    pub fn eql(self: Rational, other: Rational) bool {
        return self.den.eql(&other.den) and self.num.eql(other.num);
    }

    fn toRationalSlice(self: *const Rational, alloc: Allocator) Allocator.Error![]RationalCoeff {
        const buf = try alloc.alloc(RationalCoeff, self.num.coeffs.len);
        @memset(buf, .zero);
        errdefer {
            for (buf) |*r| r.deinit(alloc);
            alloc.free(buf);
        }
        for (0..self.num.coeffs.len) |i| {
            buf[i] = try self.coeff(alloc, i);
        }
        return buf;
    }

    fn freeRationalSlice(alloc: Allocator, slice: []RationalCoeff) void {
        for (slice) |*r| r.deinit(alloc);
        alloc.free(slice);
    }

    // -------------------------------------------------------------------------
    // Arithmetic
    // -------------------------------------------------------------------------

    pub fn neg(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        if (self.isZero()) return initZero();
        var n = try self.num.neg(alloc);
        errdefer n.deinit(alloc);
        const d = try self.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    pub fn scale(self: *const Rational, alloc: Allocator, scalar: *const RationalCoeff) Allocator.Error!Rational {
        if (self.isZero() or scalar.isZero()) return initZero();
        var n = try self.num.scale(alloc, &scalar.num);
        errdefer n.deinit(alloc);
        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.mul(alloc, &self.den, &scalar.den);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    fn addSubImpl(self: *const Rational, alloc: Allocator, other: *const Rational, comptime is_sub: bool) Allocator.Error!Rational {
        if (other.isZero()) return self.clone(alloc);
        if (self.isZero()) return if (is_sub) other.neg(alloc) else other.clone(alloc);

        var g = IntegerCoeff.zero;
        defer g.deinit(alloc);
        try g.gcd(alloc, &self.den, &other.den);

        var d1 = IntegerCoeff.zero;
        defer d1.deinit(alloc);
        var d2 = IntegerCoeff.zero;
        defer d2.deinit(alloc);
        d1.divExact(alloc, &self.den, &g) catch unreachable;
        d2.divExact(alloc, &other.den, &g) catch unreachable;

        var a_scaled = try self.num.scale(alloc, &d2);
        defer a_scaled.deinit(alloc);
        var b_scaled = try other.num.scale(alloc, &d1);
        defer b_scaled.deinit(alloc);

        var num_sum = if (is_sub)
            try a_scaled.sub(alloc, &b_scaled)
        else
            try a_scaled.add(alloc, &b_scaled);
        errdefer num_sum.deinit(alloc);

        if (num_sum.isZero()) {
            num_sum.deinit(alloc);
            return initZero();
        }

        var den_prod = IntegerCoeff.zero;
        errdefer den_prod.deinit(alloc);
        try den_prod.mul(alloc, &d1, &other.den);

        return fromNumDenCanonical(alloc, &num_sum, &den_prod);
    }

    pub fn add(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!Rational {
        return self.addSubImpl(alloc, other, false);
    }

    pub fn sub(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!Rational {
        return self.addSubImpl(alloc, other, true);
    }

    pub fn mul(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!Rational {
        if (self.isZero() or other.isZero()) return initZero();
        var n = try self.num.mul(alloc, &other.num);
        errdefer n.deinit(alloc);
        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.mul(alloc, &self.den, &other.den);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    pub fn shiftLeft(self: *const Rational, alloc: Allocator, k: usize) Allocator.Error!Rational {
        if (self.isZero()) return initZero();
        var n = try self.num.shiftLeft(alloc, k);
        errdefer n.deinit(alloc);
        const d = try self.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    pub fn shiftRight(self: *const Rational, alloc: Allocator, k: usize) Allocator.Error!Rational {
        var n = try self.num.shiftRight(alloc, k);
        errdefer n.deinit(alloc);
        if (n.isZero()) return initZero();
        var d = try self.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    pub fn truncate(self: *const Rational, alloc: Allocator, n_terms: usize) Allocator.Error!Rational {
        var n = try self.num.truncate(alloc, n_terms);
        errdefer n.deinit(alloc);
        if (n.isZero()) return initZero();
        var d = try self.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    /// Reciprocal polynomial `x^n * self(1/x)`.
    pub fn reverse(self: *const Rational, alloc: Allocator, n: usize) Allocator.Error!Rational {
        var num_rev = try self.num.reverse(alloc, n);
        errdefer num_rev.deinit(alloc);
        if (num_rev.isZero()) return initZero();
        var d = try self.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &num_rev, &d);
    }

    pub fn pow(self: *const Rational, alloc: Allocator, exp: u64) Allocator.Error!Rational {
        if (exp == 0) return fromI64(alloc, 1);
        if (self.isZero()) return initZero();
        var n = try self.num.pow(alloc, exp);
        errdefer n.deinit(alloc);
        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.pow(alloc, &self.den, exp);
        // Since gcd(content(num), den) == 1, num^exp / den^exp is already canonical!
        return .{ .num = n, .den = d };
    }

    pub fn makeMonic(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        if (self.isZero()) return initZero();
        var n = try self.num.clone(alloc);
        errdefer n.deinit(alloc);
        var d = try self.num.leadingCoeff().clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    // -------------------------------------------------------------------------
    // Division, GCD, XGCD, Resultant, Calculus, Composition, Factorization
    // -------------------------------------------------------------------------

    /// Wang's rational reconstruction: recover `n/d` with `d > 0`, `gcd(|n|, d) == 1`,
    /// `n ≡ u * d (mod m)`, `|n| <= bound`, `d <= bound` (`2 * bound^2 < m`).
    fn wangReconstruct(
        alloc: Allocator,
        u: *const IntegerCoeff,
        m: *const IntegerCoeff,
        bound: *const IntegerCoeff,
    ) Allocator.Error!?struct { num: IntegerCoeff, den: IntegerCoeff } {
        if (u.isZero()) return .{ .num = .zero, .den = .one };
        var r0 = try m.clone(alloc);
        defer r0.deinit(alloc);
        var r1 = try u.clone(alloc);
        defer r1.deinit(alloc);
        var t0 = IntegerCoeff.zero;
        defer t0.deinit(alloc);
        var t1 = IntegerCoeff.one;
        defer t1.deinit(alloc);
        var q = IntegerCoeff.zero;
        defer q.deinit(alloc);
        var r_next = IntegerCoeff.zero;
        defer r_next.deinit(alloc);
        var t_next = IntegerCoeff.zero;
        defer t_next.deinit(alloc);

        while (r1.order(bound) == .gt) {
            q.divRemTrunc(alloc, &r_next, &r0, &r1) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => return null,
            };
            try t_next.set(alloc, &t0);
            try t_next.subMul(alloc, &q, &t1);
            IntegerCoeff.swap(&r0, &r1);
            IntegerCoeff.swap(&r1, &r_next);
            IntegerCoeff.swap(&t0, &t1);
            IntegerCoeff.swap(&t1, &t_next);
        }
        if (t1.isZero()) return null;
        var num_out = try r1.clone(alloc);
        errdefer num_out.deinit(alloc);
        var den_out = try t1.clone(alloc);
        errdefer den_out.deinit(alloc);
        if (den_out.isNegative()) {
            try num_out.negate(alloc);
            try den_out.negate(alloc);
        }
        if (den_out.order(bound) == .gt) {
            num_out.deinit(alloc);
            den_out.deinit(alloc);
            return null;
        }
        var g = IntegerCoeff.zero;
        defer g.deinit(alloc);
        try g.gcd(alloc, &num_out, &den_out);
        if (!g.isOne()) {
            num_out.deinit(alloc);
            den_out.deinit(alloc);
            return null;
        }
        return .{ .num = num_out, .den = den_out };
    }

    /// Reconstruct a slice of residues `vals[0..len]` modulo `m` with a shared common denominator `den_out`
    /// using common-denominator Wang rational reconstruction (typically 1 Wang call for the whole slice!).
    fn reconstructSliceCommonDen(
        alloc: Allocator,
        vals: []const IntegerCoeff,
        m: *const IntegerCoeff,
        out_nums: []IntegerCoeff,
        den_out: *IntegerCoeff,
    ) Allocator.Error!bool {
        var bound = IntegerCoeff.one;
        defer bound.deinit(alloc);
        const half_bits = if (m.bitLen() > 2) (m.bitLen() - 2) / 2 else 0;
        if (half_bits == 0) return false;
        try bound.shiftLeft(alloc, &bound, half_bits);

        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        try half_m.shiftRightTrunc(alloc, m, 1);

        var d_acc = IntegerCoeff.one;
        defer d_acc.deinit(alloc);
        var scaled = IntegerCoeff.zero;
        defer scaled.deinit(alloc);
        var sym = IntegerCoeff.zero;
        defer sym.deinit(alloc);

        for (vals, 0..) |*v, i| {
            if (v.isZero()) {
                try out_nums[i].setI64(alloc, 0);
                continue;
            }
            // scaled = (v * d_acc) mod m
            if (d_acc.isOne()) {
                try scaled.set(alloc, v);
            } else {
                try scaled.mul(alloc, v, &d_acc);
                scaled.remFloor(alloc, &scaled, m) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
            }
            // Fast check: is symmetric residue already small (<= bound)?
            try sym.set(alloc, &scaled);
            if (sym.order(&half_m) == .gt) {
                try sym.sub(alloc, &sym, m);
            }
            var sym_abs = IntegerCoeff.zero;
            defer sym_abs.deinit(alloc);
            try sym_abs.abs(alloc, &sym);
            if (sym_abs.order(&bound) != .gt) {
                try out_nums[i].set(alloc, &sym);
                continue;
            }
            const rec_opt = try wangReconstruct(alloc, &scaled, m, &bound);
            var rec = rec_opt orelse return false;
            defer {
                rec.num.deinit(alloc);
                rec.den.deinit(alloc);
            }
            if (!rec.den.isOne()) {
                try d_acc.mul(alloc, &d_acc, &rec.den);
                if (d_acc.order(&bound) == .gt) return false;
                for (0..i) |prev| {
                    if (!out_nums[prev].isZero()) {
                        try out_nums[prev].mul(alloc, &out_nums[prev], &rec.den);
                    }
                }
            }
            try out_nums[i].set(alloc, &rec.num);
        }
        try den_out.set(alloc, &d_acc);
        return true;
    }

    fn freeIntSlice(alloc: Allocator, s: []IntegerCoeff) void {
        for (s) |*c| c.deinit(alloc);
        alloc.free(s);
    }

    fn polyIntFromOwned(alloc: Allocator, buf: []IntegerCoeff) Allocator.Error!PolyInt {
        var len = buf.len;
        while (len > 0 and buf[len - 1].isZero()) {
            len -= 1;
            buf[len].deinit(alloc);
        }
        if (len == 0) {
            alloc.free(buf);
            return PolyInt.initZero();
        }
        if (len == buf.len) return .{ .coeffs = buf };
        const shrunk = alloc.realloc(buf, len) catch {
            const copy = try alloc.alloc(IntegerCoeff, len);
            for (0..len) |i| {
                copy[i] = buf[i];
                buf[i] = .zero;
            }
            alloc.free(buf);
            return .{ .coeffs = copy };
        };
        return .{ .coeffs = shrunk };
    }

    /// Pure-integer polynomial division over `Q[x]`: computes `q, r` for `A / B`
    /// where `A = self.num`, `B = divisor.num`, maintaining a minimal shared integer scale factor.
    fn divRemIntegerScaled(
        alloc: Allocator,
        a_num: *const PolyInt,
        a_den: *const IntegerCoeff,
        b_num: *const PolyInt,
        b_den: *const IntegerCoeff,
    ) Allocator.Error!DivRem {
        const d_deg = b_num.coeffs.len - 1;
        const q_len = a_num.coeffs.len - d_deg;
        const lc_b = b_num.leadingCoeff();

        var r_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, a_num.coeffs.len);
        @memset(r_buf.?, .zero);
        errdefer if (r_buf) |rb| freeIntSlice(alloc, rb);
        for (a_num.coeffs, 0..) |*c, i| r_buf.?[i] = try c.clone(alloc);

        var q_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, q_len);
        @memset(q_buf.?, .zero);
        errdefer if (q_buf) |qb| freeIntSlice(alloc, qb);

        var scale_acc = IntegerCoeff.one;
        defer scale_acc.deinit(alloc);
        var g_tmp = IntegerCoeff.zero;
        defer g_tmp.deinit(alloc);
        var mult = IntegerCoeff.zero;
        defer mult.deinit(alloc);
        var lead_red = IntegerCoeff.zero;
        defer lead_red.deinit(alloc);

        const lc_is_unit = lc_b.isOne() or (lc_b.isSmall() and lc_b.smallVal() == -1);
        const lc_neg_one = !lc_b.isOne() and lc_is_unit;

        var i: usize = q_len;
        while (i > 0) {
            i -= 1;
            const lead = &r_buf.?[i + d_deg];
            if (lead.isZero()) continue;

            if (lc_is_unit) {
                try q_buf.?[i].set(alloc, lead);
                if (lc_neg_one) try q_buf.?[i].negate(alloc);
            } else {
                // Divide out g = gcd(lead, lc_b); scale everything by mult = lc_b / g only if needed!
                try g_tmp.gcd(alloc, lead, lc_b);
                mult.divExact(alloc, lc_b, &g_tmp) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
                lead_red.divExact(alloc, lead, &g_tmp) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
                if (mult.isNegative()) {
                    try mult.negate(alloc);
                    try lead_red.negate(alloc);
                }
                if (!mult.isOne()) {
                    try scale_acc.mul(alloc, &scale_acc, &mult);
                    for (i + 1..q_len) |k| {
                        if (!q_buf.?[k].isZero()) try q_buf.?[k].mul(alloc, &q_buf.?[k], &mult);
                    }
                    for (0..i + d_deg) |k| {
                        if (!r_buf.?[k].isZero()) try r_buf.?[k].mul(alloc, &r_buf.?[k], &mult);
                    }
                }
                try q_buf.?[i].set(alloc, &lead_red);
            }

            r_buf.?[i + d_deg].deinit(alloc);
            r_buf.?[i + d_deg] = .zero;
            for (0..d_deg) |j| {
                if (b_num.coeffs[j].isZero()) continue;
                try r_buf.?[i + j].subMul(alloc, &q_buf.?[i], &b_num.coeffs[j]);
            }
        }

        // Now scale_acc * A = q_int * B + r_int.
        // Thus (A / a_den) = ((q_int * b_den) / (a_den * scale_acc)) * (B / b_den) + (r_int / (a_den * scale_acc)).
        var q_poly = try polyIntFromOwned(alloc, q_buf.?);
        q_buf = null;
        errdefer q_poly.deinit(alloc);
        var r_poly = try polyIntFromOwned(alloc, r_buf.?);
        r_buf = null;
        errdefer r_poly.deinit(alloc);

        var q_den = IntegerCoeff.zero;
        errdefer q_den.deinit(alloc);
        try q_den.mul(alloc, a_den, &scale_acc);
        var r_den = try q_den.clone(alloc);
        errdefer r_den.deinit(alloc);

        if (!b_den.isOne() and !q_poly.isZero()) {
            const q_scaled = try q_poly.scale(alloc, b_den);
            q_poly.deinit(alloc);
            q_poly = q_scaled;
        }

        var q_rat = try fromNumDenCanonical(alloc, &q_poly, &q_den);
        errdefer q_rat.deinit(alloc);
        const r_rat = try fromNumDenCanonical(alloc, &r_poly, &r_den);
        return .{ .q = q_rat, .r = r_rat };
    }

    pub fn divRem(self: *const Rational, alloc: Allocator, divisor: *const Rational) Error!DivRem {
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.num.coeffs.len < divisor.num.coeffs.len) {
            return .{ .q = initZero(), .r = try self.clone(alloc) };
        }
        const d_deg = divisor.num.coeffs.len - 1;
        if (d_deg == 0) {
            // Dividing by constant rational b_num[0] / b_den
            var q_poly = try self.num.scale(alloc, &divisor.den);
            errdefer q_poly.deinit(alloc);
            var q_den = IntegerCoeff.zero;
            errdefer q_den.deinit(alloc);
            try q_den.mul(alloc, &self.den, &divisor.num.coeffs[0]);
            const q_rat = try fromNumDenCanonical(alloc, &q_poly, &q_den);
            return .{ .q = q_rat, .r = initZero() };
        }

        // Fast exact-division check when deg >= 16: try PolyInt.divExact (uses 1-prime modular CRT!)
        const q_len = self.num.coeffs.len - d_deg;
        if (d_deg >= 16 and q_len >= 16) {
            const lc_d = divisor.num.leadingCoeff();
            var tmp_q = IntegerCoeff.zero;
            defer tmp_q.deinit(alloc);
            if (tmp_q.divExactChecked(alloc, self.num.leadingCoeff(), lc_d)) |_| {
                if (self.num.divExact(alloc, &divisor.num)) |q_exact| {
                    var q_poly = q_exact;
                    errdefer q_poly.deinit(alloc);
                    if (!divisor.den.isOne()) {
                        const qs = try q_poly.scale(alloc, &divisor.den);
                        q_poly.deinit(alloc);
                        q_poly = qs;
                    }
                    var q_den = try self.den.clone(alloc);
                    errdefer q_den.deinit(alloc);
                    const q_rat = try fromNumDenCanonical(alloc, &q_poly, &q_den);
                    return .{ .q = q_rat, .r = initZero() };
                } else |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NonExactDivision, error.DivisionByZero => {},
                }
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NonExactDivision, error.DivisionByZero => {},
            }
        }

        return divRemIntegerScaled(alloc, &self.num, &self.den, &divisor.num, &divisor.den);
    }

    pub fn divExact(self: *const Rational, alloc: Allocator, divisor: *const Rational) Error!Rational {
        var qr = try self.divRem(alloc, divisor);
        defer qr.r.deinit(alloc);
        errdefer qr.q.deinit(alloc);
        if (!qr.r.isZero()) return error.NonExactDivision;
        const q = qr.q;
        qr.q = initZero();
        return q;
    }

    /// Monic greatest common divisor over `Q[x]` (`gcd(0, 0) = 0`).
    pub fn gcd(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!Rational {
        if (self.isZero()) return other.makeMonic(alloc);
        if (other.isZero()) return self.makeMonic(alloc);
        var g_int = try self.num.gcd(alloc, &other.num);
        defer g_int.deinit(alloc);
        var g_rat = try fromIntegerPoly(alloc, &g_int);
        defer g_rat.deinit(alloc);
        return g_rat.makeMonic(alloc);
    }

    /// Monic least common multiple of `self` and `other` in `Q[x]` (`0` if either is `0`).
    pub fn lcm(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!Rational {
        if (self.isZero() or other.isZero()) return initZero();
        var l_int = try self.num.lcm(alloc, &other.num);
        defer l_int.deinit(alloc);
        var l_rat = try fromIntegerPoly(alloc, &l_int);
        defer l_rat.deinit(alloc);
        return l_rat.makeMonic(alloc);
    }

    /// Modular CRT + common-denominator Wang reconstruction for coprime integer polynomials `a0, b0`:
    /// finds `u_num, v_num in Z[x]` and `den > 0` such that `u_num * a0 + v_num * b0 == den` (exact verified!).
    fn gcdExtCoprimeModular(
        alloc: Allocator,
        a0: *const PolyInt,
        b0: *const PolyInt,
    ) Allocator.Error!?struct { u: PolyInt, v: PolyInt, den: IntegerCoeff } {
        const da = a0.coeffs.len - 1;
        const db = b0.coeffs.len - 1;
        if (da == 0 or db == 0) return null;
        const u_len = db;
        const v_len = da;
        const total = u_len + v_len;

        const acc = try alloc.alloc(IntegerCoeff, total);
        @memset(acc, .zero);
        defer freeIntSlice(alloc, acc);
        const cand = try alloc.alloc(IntegerCoeff, total);
        @memset(cand, .zero);
        defer freeIntSlice(alloc, cand);

        var m_acc = IntegerCoeff.zero;
        defer m_acc.deinit(alloc);
        var den_cand = IntegerCoeff.one;
        defer den_cand.deinit(alloc);

        const lc_a = a0.leadingCoeff();
        const lc_b = b0.leadingCoeff();
        var p_iter = primes.CrtPrimeIter{};
        var primes_used: usize = 0;

        while (primes_used < 256) {
            const p = p_iter.next();
            const p_mod = Modulus.init(p) catch unreachable;
            if (p_mod.fromInteger(lc_a) == 0 or p_mod.fromInteger(lc_b) == 0) continue;

            var am = try a0.toModular(alloc, p_mod);
            defer am.deinit(alloc);
            var bm = try b0.toModular(alloc, p_mod);
            defer bm.deinit(alloc);

            var ge = am.gcdExt(alloc, &bm) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer ge.deinit(alloc);
            if (!ge.g.isOne()) continue; // unlucky prime where gcd mod p != 1

            primes_used += 1;
            if (primes_used == 1) {
                for (0..u_len) |i| try acc[i].setU64(alloc, ge.s.coeff(i));
                for (0..v_len) |i| try acc[u_len + i].setU64(alloc, ge.t.coeff(i));
                try m_acc.setU64(alloc, p);
            } else {
                const m_mod_p = p_mod.fromInteger(&m_acc);
                const m_inv = p_mod.inv(m_mod_p) catch unreachable;
                const m_inv_p = p_mod.initPrecon(m_inv);
                var k_int = IntegerCoeff.zero;
                defer k_int.deinit(alloc);

                for (0..u_len) |i| {
                    const ai_p = p_mod.fromInteger(&acc[i]);
                    const u_p = p_mod.mulPrecon(p_mod.sub(ge.s.coeff(i), ai_p), m_inv_p);
                    if (u_p != 0) {
                        try k_int.setU64(alloc, u_p);
                        try acc[i].addMul(alloc, &k_int, &m_acc);
                    }
                }
                for (0..v_len) |i| {
                    const ai_p = p_mod.fromInteger(&acc[u_len + i]);
                    const u_p = p_mod.mulPrecon(p_mod.sub(ge.t.coeff(i), ai_p), m_inv_p);
                    if (u_p != 0) {
                        try k_int.setU64(alloc, u_p);
                        try acc[u_len + i].addMul(alloc, &k_int, &m_acc);
                    }
                }
                var p_int = IntegerCoeff.zero;
                defer p_int.deinit(alloc);
                try p_int.setU64(alloc, p);
                try m_acc.mul(alloc, &m_acc, &p_int);
            }

            // Attempt reconstruction on powers of 2 and every 2 primes after 4
            const try_now = (primes_used == 1) or (primes_used == 2) or (primes_used == 4) or
                (primes_used >= 6 and (primes_used & 1) == 0);
            if (!try_now) continue;

            if (try reconstructSliceCommonDen(alloc, acc, &m_acc, cand, &den_cand)) {
                var u_poly = try PolyInt.fromSlice(alloc, cand[0..u_len]);
                errdefer u_poly.deinit(alloc);
                var v_poly = try PolyInt.fromSlice(alloc, cand[u_len..total]);
                errdefer v_poly.deinit(alloc);

                // Exact verification: u_poly * a0 + v_poly * b0 == den_cand!
                var ua = try u_poly.mul(alloc, a0);
                defer ua.deinit(alloc);
                var vb = try v_poly.mul(alloc, b0);
                defer vb.deinit(alloc);
                var sum = try ua.add(alloc, &vb);
                defer sum.deinit(alloc);

                if (sum.coeffs.len == 1 and sum.coeffs[0].eql(&den_cand)) {
                    const d_out = try den_cand.clone(alloc);
                    return .{ .u = u_poly, .v = v_poly, .den = d_out };
                }
                u_poly.deinit(alloc);
                v_poly.deinit(alloc);
            }
        }
        return null;
    }

    /// Extended Euclidean algorithm over `Q[x]`: `g` is monic and `self*s + other*t == g`.
    pub fn gcdExt(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!GcdExt {
        if (self.isZero() and other.isZero()) {
            return .{ .g = initZero(), .s = initZero(), .t = initZero() };
        }
        if (other.isZero()) {
            var lc = try self.leadingCoeff(alloc);
            defer lc.deinit(alloc);
            var lc_inv = RationalCoeff.zero;
            defer lc_inv.deinit(alloc);
            lc_inv.inv(alloc, &lc) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
            var g = try self.scale(alloc, &lc_inv);
            errdefer g.deinit(alloc);
            const s = try fromConstant(alloc, &lc_inv);
            return .{ .g = g, .s = s, .t = initZero() };
        }
        if (self.isZero()) {
            var lc = try other.leadingCoeff(alloc);
            defer lc.deinit(alloc);
            var lc_inv = RationalCoeff.zero;
            defer lc_inv.deinit(alloc);
            lc_inv.inv(alloc, &lc) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
            var g = try other.scale(alloc, &lc_inv);
            errdefer g.deinit(alloc);
            const t = try fromConstant(alloc, &lc_inv);
            return .{ .g = g, .s = initZero(), .t = t };
        }

        // Modular CRT fast path when degrees >= 4: extract integer gcd, solve coprime Bezout mod p, verify!
        if (self.num.coeffs.len >= 5 and other.num.coeffs.len >= 5) {
            var g_int = try self.num.gcd(alloc, &other.num);
            defer g_int.deinit(alloc);
            var a0 = self.num.divExact(alloc, &g_int) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero, error.NonExactDivision => unreachable,
            };
            defer a0.deinit(alloc);
            var b0 = other.num.divExact(alloc, &g_int) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero, error.NonExactDivision => unreachable,
            };
            defer b0.deinit(alloc);

            if (a0.coeffs.len > 1 and b0.coeffs.len > 1) {
                if (try gcdExtCoprimeModular(alloc, &a0, &b0)) |bez| {
                    var u = bez.u;
                    errdefer u.deinit(alloc);
                    var v = bez.v;
                    errdefer v.deinit(alloc);
                    var bez_den = bez.den;
                    defer bez_den.deinit(alloc);

                    // u * a0 + v * b0 = bez_den => (u * a_den / (bez_den * lc(g_int))) * (A / a_den)
                    //                            + (v * b_den / (bez_den * lc(g_int))) * (B / b_den) = g_int / lc(g_int)
                    const lc_g = g_int.leadingCoeff();
                    var g_num = try g_int.clone(alloc);
                    errdefer g_num.deinit(alloc);
                    var g_den = try lc_g.clone(alloc);
                    errdefer g_den.deinit(alloc);
                    var g_rat = try fromNumDenCanonical(alloc, &g_num, &g_den);
                    errdefer g_rat.deinit(alloc);

                    var base_den = IntegerCoeff.zero;
                    defer base_den.deinit(alloc);
                    try base_den.mul(alloc, &bez_den, lc_g);

                    var s_num = if (self.den.isOne()) blk: {
                        const tmp = u;
                        u = PolyInt.initZero();
                        break :blk tmp;
                    } else blk: {
                        const sc = try u.scale(alloc, &self.den);
                        u.deinit(alloc);
                        u = PolyInt.initZero();
                        break :blk sc;
                    };
                    errdefer s_num.deinit(alloc);
                    var s_den = try base_den.clone(alloc);
                    errdefer s_den.deinit(alloc);
                    var s_rat = try fromNumDenCanonical(alloc, &s_num, &s_den);
                    errdefer s_rat.deinit(alloc);

                    var t_num = if (other.den.isOne()) blk: {
                        const tmp = v;
                        v = PolyInt.initZero();
                        break :blk tmp;
                    } else blk: {
                        const sc = try v.scale(alloc, &other.den);
                        v.deinit(alloc);
                        v = PolyInt.initZero();
                        break :blk sc;
                    };
                    errdefer t_num.deinit(alloc);
                    var t_den = try base_den.clone(alloc);
                    errdefer t_den.deinit(alloc);
                    const t_rat = try fromNumDenCanonical(alloc, &t_num, &t_den);
                    return .{ .g = g_rat, .s = s_rat, .t = t_rat };
                }
            }
        }

        var old_r = try self.clone(alloc);
        errdefer old_r.deinit(alloc);
        var r = try other.clone(alloc);
        defer r.deinit(alloc);

        var old_s = try fromI64(alloc, 1);
        errdefer old_s.deinit(alloc);
        var s = initZero();
        defer s.deinit(alloc);

        var old_t = initZero();
        errdefer old_t.deinit(alloc);
        var t = try fromI64(alloc, 1);
        defer t.deinit(alloc);

        while (!r.isZero()) {
            var qr = old_r.divRem(alloc, &r) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer qr.deinit(alloc);

            old_r.deinit(alloc);
            old_r = r;
            r = qr.r;
            qr.r = initZero();

            var qs = try qr.q.mul(alloc, &s);
            defer qs.deinit(alloc);
            const next_s = try old_s.sub(alloc, &qs);
            old_s.deinit(alloc);
            old_s = s;
            s = next_s;

            var qt = try qr.q.mul(alloc, &t);
            defer qt.deinit(alloc);
            const next_t = try old_t.sub(alloc, &qt);
            old_t.deinit(alloc);
            old_t = t;
            t = next_t;
        }

        if (old_r.isZero()) {
            return .{ .g = old_r, .s = old_s, .t = old_t };
        }
        var lc = try old_r.leadingCoeff(alloc);
        defer lc.deinit(alloc);
        if (lc.isOne()) {
            return .{ .g = old_r, .s = old_s, .t = old_t };
        }
        var lc_inv = RationalCoeff.zero;
        defer lc_inv.deinit(alloc);
        lc_inv.inv(alloc, &lc) catch unreachable;

        var g_m = try old_r.scale(alloc, &lc_inv);
        errdefer g_m.deinit(alloc);
        var s_m = try old_s.scale(alloc, &lc_inv);
        errdefer s_m.deinit(alloc);
        const t_m = try old_t.scale(alloc, &lc_inv);

        old_r.deinit(alloc);
        old_s.deinit(alloc);
        old_t.deinit(alloc);
        return .{ .g = g_m, .s = s_m, .t = t_m };
    }

    pub fn resultant(self: *const Rational, alloc: Allocator, other: *const Rational) Allocator.Error!RationalCoeff {
        if (self.isZero() or other.isZero()) return .zero;
        const m = self.degree().?;
        const n = other.degree().?;
        if (m == 0 and n == 0) return .one;

        var res_num = try self.num.resultant(alloc, &other.num);
        defer res_num.deinit(alloc);
        if (res_num.isZero()) return .zero;

        var da_n = IntegerCoeff.zero;
        defer da_n.deinit(alloc);
        var db_m = IntegerCoeff.zero;
        defer db_m.deinit(alloc);
        try da_n.pow(alloc, &self.den, @intCast(n));
        try db_m.pow(alloc, &other.den, @intCast(m));
        var res_den = IntegerCoeff.zero;
        defer res_den.deinit(alloc);
        try res_den.mul(alloc, &da_n, &db_m);

        return RationalCoeff.initFromIntegers(alloc, &res_num, &res_den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
    }

    pub fn derivative(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        var dn = try self.num.derivative(alloc);
        errdefer dn.deinit(alloc);
        if (dn.isZero()) return initZero();
        var d = try self.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &dn, &d);
    }

    /// `order`-th formal derivative `d^order / dx^order (self)`.
    pub fn derivativeOrder(self: *const Rational, alloc: Allocator, order: usize) Allocator.Error!Rational {
        var dn = try self.num.derivativeOrder(alloc, order);
        errdefer dn.deinit(alloc);
        if (dn.isZero()) return initZero();
        var d = try self.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &dn, &d);
    }

    /// Exact Taylor shift `self(x + c)` for rational `c`.
    pub fn taylorShift(self: *const Rational, alloc: Allocator, c: *const RationalCoeff) Allocator.Error!Rational {
        if (self.num.coeffs.len <= 1 or c.isZero()) return self.clone(alloc);
        if (c.den.isOne()) {
            var n_sh = try self.num.taylorShift(alloc, &c.num);
            errdefer n_sh.deinit(alloc);
            var d = try self.den.clone(alloc);
            errdefer d.deinit(alloc);
            return fromNumDenCanonical(alloc, &n_sh, &d);
        }
        var lin = try fromRationalSlice(alloc, &.{ c.*, RationalCoeff.one });
        defer lin.deinit(alloc);
        return self.compose(alloc, &lin);
    }

    /// Evaluate `self(x)` in IEEE-754 `f64` via Horner's method.
    pub fn evalDouble(self: *const Rational, alloc: Allocator, x: f64) Allocator.Error!f64 {
        if (self.isZero()) return 0.0;
        const n_val = self.num.evalDouble(x);
        const d_val = self.den.toFloat64();
        if (std.math.isFinite(n_val) and std.math.isFinite(d_val) and d_val != 0.0) {
            return n_val / d_val;
        }
        var acc: f64 = 0.0;
        var i: usize = self.num.coeffs.len;
        while (i > 0) {
            i -= 1;
            var ci = try self.coeff(alloc, i);
            defer ci.deinit(alloc);
            const cf = try ci.toFloat64(alloc);
            acc = acc * x + cf;
        }
        return acc;
    }

    /// Format as a human-readable polynomial string in `x` (caller frees slice).
    pub fn toStringAlloc(self: *const Rational, alloc: Allocator, base: i8) (Allocator.Error || IntegerCoeff.BaseError)![]u8 {
        if (self.isZero()) return alloc.dupe(u8, "0");
        if (self.den.isOne()) return self.num.toStringAlloc(alloc, base);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var first = true;
        var i: usize = self.num.coeffs.len;
        while (i > 0) {
            i -= 1;
            if (self.num.coeffs[i].isZero()) continue;
            var ci = try self.coeff(alloc, i);
            defer ci.deinit(alloc);
            const is_neg = ci.isNegative();
            if (is_neg) try ci.negate(alloc);

            if (first) {
                if (is_neg) try out.append(alloc, '-');
                first = false;
            } else {
                try out.appendSlice(alloc, if (is_neg) " - " else " + ");
            }
            if (i == 0 or !ci.isOne()) {
                const cs = try ci.toStringAlloc(alloc, base);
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

    /// Formal antiderivative with constant term `0`.
    pub fn integral(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        if (self.isZero()) return initZero();
        const n = self.num.coeffs.len;
        const out_len = n + 1;

        // Compute L = lcm(1, 2, ..., n) in pure Integer arithmetic (zero per-term Rational GCDs!).
        var lcm_val = IntegerCoeff.one;
        defer lcm_val.deinit(alloc);
        var idx_int = IntegerCoeff.zero;
        defer idx_int.deinit(alloc);
        for (0..n) |i| {
            if (self.num.coeffs[i].isZero()) continue;
            try idx_int.setU64(alloc, @intCast(i + 1));
            try lcm_val.lcm(alloc, &lcm_val, &idx_int);
        }

        var buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, out_len);
        @memset(buf.?, .zero);
        errdefer if (buf) |b| freeIntSlice(alloc, b);

        var mult = IntegerCoeff.zero;
        defer mult.deinit(alloc);
        for (0..n) |i| {
            if (self.num.coeffs[i].isZero()) continue;
            try idx_int.setU64(alloc, @intCast(i + 1));
            mult.divExact(alloc, &lcm_val, &idx_int) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
            try buf.?[i + 1].mul(alloc, &self.num.coeffs[i], &mult);
        }

        var num_poly = try polyIntFromOwned(alloc, buf.?);
        buf = null;
        errdefer num_poly.deinit(alloc);
        var den_out = IntegerCoeff.zero;
        errdefer den_out.deinit(alloc);
        try den_out.mul(alloc, &self.den, &lcm_val);
        return fromNumDenCanonical(alloc, &num_poly, &den_out);
    }

    pub fn eval(self: *const Rational, alloc: Allocator, x: *const RationalCoeff) Allocator.Error!RationalCoeff {
        if (self.isZero()) return .zero;
        const n = self.num.coeffs.len;
        // Horner over Q
        var acc = try self.coeff(alloc, n - 1);
        errdefer acc.deinit(alloc);
        var i: usize = n - 1;
        while (i > 0) {
            i -= 1;
            try acc.mul(alloc, &acc, x);
            if (!self.num.coeffs[i].isZero()) {
                var ci = try self.coeff(alloc, i);
                defer ci.deinit(alloc);
                try acc.add(alloc, &acc, &ci);
            }
        }
        return acc;
    }

    pub fn compose(self: *const Rational, alloc: Allocator, g: *const Rational) Allocator.Error!Rational {
        if (self.isZero()) return initZero();
        const n = self.num.coeffs.len;
        var c_last = try self.coeff(alloc, n - 1);
        defer c_last.deinit(alloc);
        var acc = try fromConstant(alloc, &c_last);
        errdefer acc.deinit(alloc);
        var i: usize = n - 1;
        while (i > 0) {
            i -= 1;
            const prod = try acc.mul(alloc, g);
            acc.deinit(alloc);
            acc = prod;
            if (!self.num.coeffs[i].isZero()) {
                var ci = try self.coeff(alloc, i);
                defer ci.deinit(alloc);
                var cp = try fromConstant(alloc, &ci);
                defer cp.deinit(alloc);
                const next = try acc.add(alloc, &cp);
                acc.deinit(alloc);
                acc = next;
            }
        }
        return acc;
    }

    pub fn isSquareFree(self: *const Rational, alloc: Allocator) Allocator.Error!bool {
        if (self.isZero()) return false;
        if (self.num.coeffs.len <= 2) return true;
        var df = try self.num.derivative(alloc);
        defer df.deinit(alloc);
        var g = try self.num.gcd(alloc, &df);
        defer g.deinit(alloc);
        return g.degree().? == 0;
    }

    pub fn squareFree(self: *const Rational, alloc: Allocator) Allocator.Error!Factorization {
        if (self.isZero()) return .{ .content = .zero, .factors = &.{} };
        var sqf_int = try self.num.squareFree(alloc);
        errdefer sqf_int.deinit(alloc);
        const content = RationalCoeff.initFromIntegers(alloc, &sqf_int.content, &self.den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
        const factors = sqf_int.factors;
        sqf_int.factors = &.{};
        sqf_int.content.deinit(alloc);
        return .{ .content = content, .factors = factors };
    }

    /// Canonical factorization: `self == content * prod(f.poly ^ f.exp)` where `content` is
    /// a `Rational` and each `f.poly` is a primitive `polynomial.Integer` with `lc > 0`.
    pub fn factor(self: *const Rational, alloc: Allocator) Allocator.Error!Factorization {
        if (self.isZero()) return .{ .content = .zero, .factors = &.{} };
        var fac_int = try self.num.factor(alloc);
        errdefer fac_int.deinit(alloc);
        const content = RationalCoeff.initFromIntegers(alloc, &fac_int.content, &self.den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
        const factors = fac_int.factors;
        fac_int.factors = &.{};
        fac_int.content.deinit(alloc);
        return .{ .content = content, .factors = factors };
    }

    // -------------------------------------------------------------------------
    // Truncated Power Series (modulo x^n)
    // -------------------------------------------------------------------------

    pub fn mulLow(self: *const Rational, alloc: Allocator, other: *const Rational, n: usize) Allocator.Error!Rational {
        if (n == 0 or self.isZero() or other.isZero()) return initZero();
        var prod_tr = try self.num.mulLow(alloc, &other.num, n);
        errdefer prod_tr.deinit(alloc);
        if (prod_tr.isZero()) return initZero();

        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.mul(alloc, &self.den, &other.den);
        return fromNumDenCanonical(alloc, &prod_tr, &d);
    }

    /// Pure-integer series inversion `1 / A mod x^n` when `A[0] == ±1` (result is in `Z[x]`).
    fn invSeriesUnitInt(alloc: Allocator, a: *const PolyInt, n: usize) Allocator.Error!PolyInt {
        const neg_unit = a.coeffs[0].isNegative();
        if (n == 1) return PolyInt.fromI64(alloc, if (neg_unit) -1 else 1);

        // Small n <= 24 or sparse divisor (a.coeffs.len <= 16): direct exact recurrence!
        // For sparse divisor of degree m, recurrence takes O(n * m) vs O(M(n)) huge-coeff Newton!
        if (n <= 24 or a.coeffs.len <= 16) {
            const g_buf = try alloc.alloc(IntegerCoeff, n);
            @memset(g_buf, .zero);
            errdefer freeIntSlice(alloc, g_buf);
            try g_buf[0].setI64(alloc, if (neg_unit) -1 else 1);
            const m = @min(a.coeffs.len - 1, n - 1);
            for (1..n) |k| {
                const lim = @min(k, m);
                for (1..lim + 1) |j| {
                    if (a.coeffs[j].isZero() or g_buf[k - j].isZero()) continue;
                    if (neg_unit) {
                        try g_buf[k].addMul(alloc, &a.coeffs[j], &g_buf[k - j]);
                    } else {
                        try g_buf[k].subMul(alloc, &a.coeffs[j], &g_buf[k - j]);
                    }
                }
            }
            return polyIntFromOwned(alloc, g_buf);
        }

        // Half-size pure-integer Newton iteration:
        // Given G with A * G ≡ 1 (mod x^k), let H = (A * G)[k..2k] (length <= k),
        // then G_next = G - x^k * ((H * G) mod x^k)!
        var g = try invSeriesUnitInt(alloc, a, 16);
        errdefer g.deinit(alloc);
        var k: usize = 16;
        while (k < n) {
            const k2 = @min(k +| k, n);
            const hi_len = k2 - k;
            var ag = try a.mulLow(alloc, &g, k2);
            defer ag.deinit(alloc);
            var h = try ag.shiftRight(alloc, k);
            defer h.deinit(alloc);
            if (!h.isZero()) {
                var corr = try h.mulLow(alloc, &g, hi_len);
                defer corr.deinit(alloc);
                var corr_sh = try corr.shiftLeft(alloc, k);
                defer corr_sh.deinit(alloc);
                const next_g = try g.sub(alloc, &corr_sh);
                g.deinit(alloc);
                g = next_g;
            }
            k = k2;
        }
        return g;
    }

    /// Multiplicative series inverse `1 / self mod x^n` via pure-integer Newton iteration.
    pub fn invSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len == 0 or self.num.coeffs[0].isZero()) return error.NotInvertible;

        const a0 = &self.num.coeffs[0];
        if (a0.isOne() or (a0.isSmall() and a0.smallVal() == -1)) {
            var inv_num = try invSeriesUnitInt(alloc, &self.num, n);
            errdefer inv_num.deinit(alloc);
            if (!self.den.isOne()) {
                const sc = try inv_num.scale(alloc, &self.den);
                inv_num.deinit(alloc);
                inv_num = sc;
            }
            return .{ .num = inv_num, .den = .one };
        }

        // General A[0] != ±1: pure-integer scaled Newton (A * G ≡ D mod x^k, D = A[0]^e).
        var g_num = try PolyInt.fromI64(alloc, 1);
        errdefer g_num.deinit(alloc);
        var g_den = try a0.clone(alloc);
        errdefer g_den.deinit(alloc);
        if (g_den.isNegative()) {
            try g_den.negate(alloc);
            const ng = try g_num.neg(alloc);
            g_num.deinit(alloc);
            g_num = ng;
        }

        var k: usize = 1;
        while (k < n) {
            const k2 = @min(k +| k, n);
            const hi_len = k2 - k;
            // A * G_num ≡ G_den (mod x^k) => high part H = (A * G_num)[k..k2]
            // G_next_num = G_num * G_den - x^k * ((H * G_num) mod x^{hi_len}), G_next_den = G_den^2.
            var ag = try self.num.mulLow(alloc, &g_num, k2);
            defer ag.deinit(alloc);
            var h = try ag.shiftRight(alloc, k);
            defer h.deinit(alloc);

            var g_scaled = try g_num.scale(alloc, &g_den);
            errdefer g_scaled.deinit(alloc);
            if (!h.isZero()) {
                var hg = try h.mulLow(alloc, &g_num, hi_len);
                defer hg.deinit(alloc);
                var hg_sh = try hg.shiftLeft(alloc, k);
                defer hg_sh.deinit(alloc);
                const diff = try g_scaled.sub(alloc, &hg_sh);
                g_scaled.deinit(alloc);
                g_scaled = diff;
            }
            g_num.deinit(alloc);
            g_num = g_scaled;
            g_scaled = PolyInt.initZero();
            try g_den.mul(alloc, &g_den, &g_den);

            // Keep denominator minimal by dividing out common content with g_den.
            var g_cand = Rational{ .num = g_num, .den = g_den };
            errdefer g_cand.deinit(alloc);
            g_num = PolyInt.initZero();
            g_den = .one;
            try g_cand.canonicalize(alloc);
            g_num = g_cand.num;
            g_den = g_cand.den;
            k = k2;
        }

        if (!self.den.isOne()) {
            const sc = try g_num.scale(alloc, &self.den);
            g_num.deinit(alloc);
            g_num = sc;
        }
        return fromNumDenCanonical(alloc, &g_num, &g_den);
    }

    /// Series division `self / divisor mod x^n`.
    pub fn divSeries(self: *const Rational, alloc: Allocator, divisor: *const Rational, n: usize) Error!Rational {
        if (n == 0) return initZero();
        var inv_d = try divisor.invSeries(alloc, n);
        defer inv_d.deinit(alloc);
        return self.mulLow(alloc, &inv_d, n);
    }

    /// Fast pure-integer recurrence for `log(A/d) mod x^n` when `A[0] == d` and `n <= 96`:
    /// writes `log(A/d) = sum_{k=1}^{n-1} b_k / (k * d^k) * x^k` with zero divisions/GCDs in the loop.
    fn logSeriesRecurrence(self: *const Rational, alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n <= 1) return initZero();
        const m = @min(self.num.coeffs.len -| 1, n - 1);
        if (m == 0) return initZero();

        // w[j] = a_j * d^(j - 1) for j = 1..m.
        const w = try alloc.alloc(IntegerCoeff, m + 1);
        @memset(w, .zero);
        defer freeIntSlice(alloc, w);

        var d_pow = IntegerCoeff.one;
        defer d_pow.deinit(alloc);
        for (1..m + 1) |j| {
            if (!self.num.coeffs[j].isZero()) {
                if (d_pow.isOne()) {
                    try w[j].set(alloc, &self.num.coeffs[j]);
                } else {
                    try w[j].mul(alloc, &self.num.coeffs[j], &d_pow);
                }
            }
            if (j < m and !self.den.isOne()) {
                try d_pow.mul(alloc, &d_pow, &self.den);
            }
        }

        const b = try alloc.alloc(IntegerCoeff, n);
        @memset(b, .zero);
        defer freeIntSlice(alloc, b);

        var k_int = IntegerCoeff.zero;
        defer k_int.deinit(alloc);
        for (1..n) |k| {
            if (k <= m and !w[k].isZero()) {
                try k_int.setU64(alloc, @intCast(k));
                try b[k].mul(alloc, &w[k], &k_int);
            }
            const lim = @min(k - 1, m);
            for (1..lim + 1) |j| {
                if (w[j].isZero() or b[k - j].isZero()) continue;
                try b[k].subMul(alloc, &w[j], &b[k - j]);
            }
        }

        // Convert b_k / (k * d^k) to shared denominator D = L * d^(n-1) where L = lcm(1..n-1).
        var lcm_val = IntegerCoeff.one;
        defer lcm_val.deinit(alloc);
        for (1..n) |k| {
            if (b[k].isZero()) continue;
            try k_int.setU64(alloc, @intCast(k));
            try lcm_val.lcm(alloc, &lcm_val, &k_int);
        }

        var num_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, n);
        @memset(num_buf.?, .zero);
        errdefer if (num_buf) |nb| freeIntSlice(alloc, nb);

        var d_scale = IntegerCoeff.one;
        defer d_scale.deinit(alloc);
        var mult = IntegerCoeff.zero;
        defer mult.deinit(alloc);
        var idx: usize = n;
        while (idx > 1) {
            idx -= 1;
            if (!b[idx].isZero()) {
                try k_int.setU64(alloc, @intCast(idx));
                mult.divExact(alloc, &lcm_val, &k_int) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
                if (!d_scale.isOne()) try mult.mul(alloc, &mult, &d_scale);
                try num_buf.?[idx].mul(alloc, &b[idx], &mult);
            }
            if (!self.den.isOne()) try d_scale.mul(alloc, &d_scale, &self.den);
        }
        // After idx = 1, d_scale == d^(n - 1).
        var den_out = IntegerCoeff.zero;
        errdefer den_out.deinit(alloc);
        try den_out.mul(alloc, &lcm_val, &d_scale);
        var num_poly = try polyIntFromOwned(alloc, num_buf.?);
        num_buf = null;
        errdefer num_poly.deinit(alloc);
        return fromNumDenCanonical(alloc, &num_poly, &den_out);
    }

    /// Formal logarithm `log(self) mod x^n` (requires `self(0) == 1`).
    pub fn logSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len == 0 or !self.num.coeffs[0].eql(&self.den)) return error.InvalidSeriesConstant;
        if (n == 1) return initZero();
        if (n <= 96) return self.logSeriesRecurrence(alloc, n);

        var f_tr = try self.truncate(alloc, n);
        defer f_tr.deinit(alloc);
        var df = try f_tr.derivative(alloc);
        defer df.deinit(alloc);
        var q = try df.divSeries(alloc, &f_tr, n - 1);
        defer q.deinit(alloc);
        return q.integral(alloc);
    }

    /// Fast exact integer differential-equation recurrence for `exp(self) mod x^n` when `n <= 128`:
    /// writes `exp(F/d) = sum_{k=0}^{n-1} b_k / (d^k * k!) * x^k` with zero divisions/GCDs in the loop.
    fn expSeriesRecurrence(self: *const Rational, alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 1) return fromI64(alloc, 1);
        const m = @min(self.num.coeffs.len -| 1, n - 1);
        if (m == 0) return fromI64(alloc, 1);

        // Precompute w[j] = j * c_j * d^(j - 1) for j = 1..m.
        const w = try alloc.alloc(IntegerCoeff, m + 1);
        @memset(w, .zero);
        defer {
            for (w) |*c| c.deinit(alloc);
            alloc.free(w);
        }
        var d_pow = IntegerCoeff.one;
        defer d_pow.deinit(alloc);
        var j_int = IntegerCoeff.zero;
        defer j_int.deinit(alloc);
        for (1..m + 1) |j| {
            if (!self.num.coeffs[j].isZero()) {
                try j_int.setU64(alloc, @intCast(j));
                try w[j].mul(alloc, &self.num.coeffs[j], &j_int);
                if (!d_pow.isOne()) try w[j].mul(alloc, &w[j], &d_pow);
            }
            if (j < m and !self.den.isOne()) {
                try d_pow.mul(alloc, &d_pow, &self.den);
            }
        }

        const b = try alloc.alloc(IntegerCoeff, n);
        @memset(b, .zero);
        defer {
            for (b) |*c| c.deinit(alloc);
            alloc.free(b);
        }
        b[0] = .one;

        var ff = IntegerCoeff.one;
        defer ff.deinit(alloc);
        var term = IntegerCoeff.zero;
        defer term.deinit(alloc);
        var kmj = IntegerCoeff.zero;
        defer kmj.deinit(alloc);

        for (1..n) |k| {
            const lim = @min(k, m);
            try ff.setI64(alloc, 1);
            for (1..lim + 1) |j| {
                if (j > 1) {
                    try kmj.setU64(alloc, @intCast(k - j + 1));
                    try ff.mul(alloc, &ff, &kmj);
                }
                if (w[j].isZero() or b[k - j].isZero()) continue;
                try term.mul(alloc, &w[j], &ff);
                try b[k].addMul(alloc, &term, &b[k - j]);
            }
        }

        // Convert b_k / (d^k * k!) to shared denominator D = d^(n-1) * (n-1)!:
        // num[k] = b_k * d^(n - 1 - k) * ((n - 1)! / k!).
        const num_buf = try alloc.alloc(IntegerCoeff, n);
        @memset(num_buf, .zero);
        var num_owned: ?[]IntegerCoeff = num_buf;
        errdefer if (num_owned) |buf| {
            for (buf) |*c| c.deinit(alloc);
            alloc.free(buf);
        };

        var scale_k = IntegerCoeff.one;
        defer scale_k.deinit(alloc);
        var k_int = IntegerCoeff.zero;
        defer k_int.deinit(alloc);

        var idx: usize = n;
        while (idx > 0) {
            idx -= 1;
            if (!b[idx].isZero()) {
                try num_buf[idx].mul(alloc, &b[idx], &scale_k);
            }
            if (idx > 0) {
                try k_int.setU64(alloc, @intCast(idx));
                try scale_k.mul(alloc, &scale_k, &k_int);
                if (!self.den.isOne()) try scale_k.mul(alloc, &scale_k, &self.den);
            }
        }
        // Now scale_k == d^(n - 1) * (n - 1)!
        var den_out = try scale_k.clone(alloc);
        errdefer den_out.deinit(alloc);

        // Normalize trailing zeros of num_buf and wrap into PolyInt.
        var out_len = n;
        while (out_len > 0 and num_buf[out_len - 1].isZero()) {
            out_len -= 1;
            num_buf[out_len].deinit(alloc);
        }
        var poly_num = PolyInt.initZero();
        if (out_len == 0) {
            alloc.free(num_buf);
            num_owned = null;
        } else if (out_len < n) {
            const shrunk = alloc.realloc(num_buf, out_len) catch {
                const copy = try alloc.alloc(IntegerCoeff, out_len);
                for (0..out_len) |i| {
                    copy[i] = num_buf[i];
                    num_buf[i] = .zero;
                }
                alloc.free(num_buf);
                num_owned = null;
                poly_num = .{ .coeffs = copy };
                return fromNumDenCanonical(alloc, &poly_num, &den_out);
            };
            num_owned = null;
            poly_num = .{ .coeffs = shrunk };
        } else {
            num_owned = null;
            poly_num = .{ .coeffs = num_buf };
        }
        errdefer poly_num.deinit(alloc);
        return fromNumDenCanonical(alloc, &poly_num, &den_out);
    }

    /// Formal exponential `exp(self) mod x^n` (requires `self(0) == 0`).
    pub fn expSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        var c0 = try self.coeff(alloc, 0);
        defer c0.deinit(alloc);
        if (!c0.isZero()) return error.InvalidSeriesConstant;
        if (n <= 128) return self.expSeriesRecurrence(alloc, n);

        var g = try fromI64(alloc, 1);
        errdefer g.deinit(alloc);
        var one = try fromI64(alloc, 1);
        defer one.deinit(alloc);

        var k: usize = 1;
        while (k < n) {
            const k2 = @min(2 * k, n);
            var lg = try g.logSeries(alloc, k2);
            defer lg.deinit(alloc);
            var f_tr = try self.truncate(alloc, k2);
            defer f_tr.deinit(alloc);
            var one_minus_lg = try one.sub(alloc, &lg);
            defer one_minus_lg.deinit(alloc);
            var factor_poly = try one_minus_lg.add(alloc, &f_tr);
            defer factor_poly.deinit(alloc);
            const next_g = try g.mulLow(alloc, &factor_poly, k2);
            g.deinit(alloc);
            g = next_g;
            k = k2;
        }
        return g;
    }

    /// Unified pure-integer differential-equation recurrence for `sqrt(A/d)` (`j_mult = 3`)
    /// and `1 / sqrt(A/d)` (`j_mult = 1`) when `A[0] == d` and `n <= 64`:
    /// writes `Y(x) = sum_{k=0}^{n-1} b_k / ((2d)^k * k!) * x^k` with zero divisions/GCDs in the loop.
    fn sqrtInvSqrtRecurrence(self: *const Rational, alloc: Allocator, n: usize, comptime j_mult: i64) Allocator.Error!Rational {
        if (n == 1) return fromI64(alloc, 1);
        const m = @min(self.num.coeffs.len -| 1, n - 1);
        if (m == 0) return fromI64(alloc, 1);

        var two_d = IntegerCoeff.zero;
        defer two_d.deinit(alloc);
        try two_d.shiftLeft(alloc, &self.den, 1);

        // w[j] = a_j * (2d)^(j - 1) for j = 1..m.
        const w = try alloc.alloc(IntegerCoeff, m + 1);
        @memset(w, .zero);
        defer freeIntSlice(alloc, w);
        var td_pow = IntegerCoeff.one;
        defer td_pow.deinit(alloc);
        for (1..m + 1) |j| {
            if (!self.num.coeffs[j].isZero()) {
                if (td_pow.isOne()) {
                    try w[j].set(alloc, &self.num.coeffs[j]);
                } else {
                    try w[j].mul(alloc, &self.num.coeffs[j], &td_pow);
                }
            }
            if (j < m) try td_pow.mul(alloc, &td_pow, &two_d);
        }

        const b = try alloc.alloc(IntegerCoeff, n);
        @memset(b, .zero);
        defer freeIntSlice(alloc, b);
        b[0] = .one;

        var ff = IntegerCoeff.one;
        defer ff.deinit(alloc);
        var coeff_int = IntegerCoeff.zero;
        defer coeff_int.deinit(alloc);
        var term = IntegerCoeff.zero;
        defer term.deinit(alloc);
        var kmj = IntegerCoeff.zero;
        defer kmj.deinit(alloc);

        for (1..n) |k| {
            const lim = @min(k, m);
            try ff.setI64(alloc, 1);
            for (1..lim + 1) |j| {
                if (j > 1) {
                    try kmj.setU64(alloc, @intCast(k - j + 1));
                    try ff.mul(alloc, &ff, &kmj);
                }
                const c_jk: i64 = j_mult * @as(i64, @intCast(j)) - 2 * @as(i64, @intCast(k));
                if (c_jk == 0 or w[j].isZero() or b[k - j].isZero()) continue;
                try coeff_int.setI64(alloc, c_jk);
                try term.mul(alloc, &w[j], &coeff_int);
                if (!ff.isOne()) try term.mul(alloc, &term, &ff);
                try b[k].addMul(alloc, &term, &b[k - j]);
            }
        }

        // Convert b_k / ((2d)^k * k!) to shared denominator D = (2d)^(n-1) * (n-1)!.
        var num_buf: ?[]IntegerCoeff = try alloc.alloc(IntegerCoeff, n);
        @memset(num_buf.?, .zero);
        errdefer if (num_buf) |nb| freeIntSlice(alloc, nb);

        var scale_k = IntegerCoeff.one;
        defer scale_k.deinit(alloc);
        var k_int = IntegerCoeff.zero;
        defer k_int.deinit(alloc);
        var idx: usize = n;
        while (idx > 0) {
            idx -= 1;
            if (!b[idx].isZero()) try num_buf.?[idx].mul(alloc, &b[idx], &scale_k);
            if (idx > 0) {
                try k_int.setU64(alloc, @intCast(idx));
                try scale_k.mul(alloc, &scale_k, &k_int);
                try scale_k.mul(alloc, &scale_k, &two_d);
            }
        }

        var den_out = try scale_k.clone(alloc);
        errdefer den_out.deinit(alloc);
        var poly_num = try polyIntFromOwned(alloc, num_buf.?);
        num_buf = null;
        errdefer poly_num.deinit(alloc);
        return fromNumDenCanonical(alloc, &poly_num, &den_out);
    }

    /// Formal inverse square root `1 / sqrt(self) mod x^n` (requires `self(0) == 1`).
    pub fn invSqrtSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len == 0 or !self.num.coeffs[0].eql(&self.den)) return error.InvalidSeriesConstant;
        if (n == 1) return fromI64(alloc, 1);
        if (n <= 64) return self.sqrtInvSqrtRecurrence(alloc, n, 1);

        // Pure-integer half-size Newton: maintain H_num / H_den with F * H^2 ≡ 1 (mod x^k).
        // Let A = self.num, d = self.den. Then A * H_num^2 ≡ d * H_den^2 (mod x^k).
        // High part E = (A * H_num^2)[k..k2] => H_next_num = 2 * d * H_den^2 * H_num - x^k * ((E * H_num) mod x^{k2-k}),
        // H_next_den = 2 * d * H_den^3.
        var h_num = try PolyInt.fromI64(alloc, 1);
        errdefer h_num.deinit(alloc);
        var h_den = IntegerCoeff.one;
        errdefer h_den.deinit(alloc);
        var two_int = try IntegerCoeff.initI64(alloc, 2);
        defer two_int.deinit(alloc);

        var k: usize = 1;
        while (k < n) {
            const k2 = @min(k +| k, n);
            const hi_len = k2 - k;
            var h2 = try h_num.mulLow(alloc, &h_num, k2);
            defer h2.deinit(alloc);
            var ah2 = try self.num.mulLow(alloc, &h2, k2);
            defer ah2.deinit(alloc);
            var e_hi = try ah2.shiftRight(alloc, k);
            defer e_hi.deinit(alloc);

            var scale_f = IntegerCoeff.zero;
            defer scale_f.deinit(alloc);
            try scale_f.mul(alloc, &h_den, &h_den);
            try scale_f.mul(alloc, &scale_f, &self.den);
            try scale_f.mul(alloc, &scale_f, &two_int); // 2 * d * h_den^2

            var next_num = try h_num.scale(alloc, &scale_f);
            errdefer next_num.deinit(alloc);
            if (!e_hi.isZero()) {
                var eh = try e_hi.mulLow(alloc, &h_num, hi_len);
                defer eh.deinit(alloc);
                var eh_sh = try eh.shiftLeft(alloc, k);
                defer eh_sh.deinit(alloc);
                const diff = try next_num.sub(alloc, &eh_sh);
                next_num.deinit(alloc);
                next_num = diff;
            }
            var next_den = IntegerCoeff.zero;
            errdefer next_den.deinit(alloc);
            try next_den.mul(alloc, &scale_f, &h_den); // 2 * d * h_den^3

            h_num.deinit(alloc);
            h_den.deinit(alloc);
            var h_cand = Rational{ .num = next_num, .den = next_den };
            try h_cand.canonicalize(alloc);
            h_num = h_cand.num;
            h_den = h_cand.den;
            k = k2;
        }
        return .{ .num = h_num, .den = h_den };
    }

    /// Formal square root `sqrt(self) mod x^n` (requires `self(0) == 1`).
    pub fn sqrtSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len == 0 or !self.num.coeffs[0].eql(&self.den)) return error.InvalidSeriesConstant;
        if (n == 1) return fromI64(alloc, 1);
        if (n <= 64) return self.sqrtInvSqrtRecurrence(alloc, n, 3);

        var h = try self.invSqrtSeries(alloc, n);
        defer h.deinit(alloc);
        return self.mulLow(alloc, &h, n);
    }

    /// Unified pure-integer differential-equation recurrence for `sin/cos` (`cos_sign = -1`)
    /// and `sinh/cosh` (`cos_sign = +1`): zero divisions and zero Rational GCDs inside the loop!
    fn trigHypRecurrence(
        self: *const Rational,
        alloc: Allocator,
        n: usize,
        comptime cos_sign: i8,
        comptime want_sin: bool,
        comptime want_cos: bool,
    ) Allocator.Error!SinCos {
        if (n == 0) return .{ .sin = initZero(), .cos = initZero() };
        if (n == 1) {
            return .{
                .sin = initZero(),
                .cos = if (want_cos) try fromI64(alloc, 1) else initZero(),
            };
        }
        const m = @min(self.num.coeffs.len -| 1, n - 1);
        if (m == 0) {
            return .{
                .sin = initZero(),
                .cos = if (want_cos) try fromI64(alloc, 1) else initZero(),
            };
        }

        // Precompute w[j] = j * c_j * d^(j - 1) for j = 1..m.
        const w = try alloc.alloc(IntegerCoeff, m + 1);
        @memset(w, .zero);
        defer freeIntSlice(alloc, w);

        var d_pow = IntegerCoeff.one;
        defer d_pow.deinit(alloc);
        var j_int = IntegerCoeff.zero;
        defer j_int.deinit(alloc);
        for (1..m + 1) |j| {
            if (!self.num.coeffs[j].isZero()) {
                try j_int.setU64(alloc, @intCast(j));
                try w[j].mul(alloc, &self.num.coeffs[j], &j_int);
                if (!d_pow.isOne()) try w[j].mul(alloc, &w[j], &d_pow);
            }
            if (j < m and !self.den.isOne()) {
                try d_pow.mul(alloc, &d_pow, &self.den);
            }
        }

        const sb = try alloc.alloc(IntegerCoeff, n);
        @memset(sb, .zero);
        defer freeIntSlice(alloc, sb);
        const cb = try alloc.alloc(IntegerCoeff, n);
        @memset(cb, .zero);
        defer freeIntSlice(alloc, cb);
        cb[0] = .one;

        var ff = IntegerCoeff.one;
        defer ff.deinit(alloc);
        var term = IntegerCoeff.zero;
        defer term.deinit(alloc);
        var kmj = IntegerCoeff.zero;
        defer kmj.deinit(alloc);

        for (1..n) |k| {
            const lim = @min(k, m);
            try ff.setI64(alloc, 1);
            for (1..lim + 1) |j| {
                if (j > 1) {
                    try kmj.setU64(alloc, @intCast(k - j + 1));
                    try ff.mul(alloc, &ff, &kmj);
                }
                if (w[j].isZero()) continue;
                const need_s = want_sin or k + 1 < n;
                const need_c = want_cos or k + 1 < n;
                if (!need_s and !need_c) continue;
                try term.mul(alloc, &w[j], &ff);
                if (need_s and !cb[k - j].isZero()) {
                    try sb[k].addMul(alloc, &term, &cb[k - j]);
                }
                if (need_c and !sb[k - j].isZero()) {
                    if (cos_sign < 0) {
                        try cb[k].subMul(alloc, &term, &sb[k - j]);
                    } else {
                        try cb[k].addMul(alloc, &term, &sb[k - j]);
                    }
                }
            }
        }

        var s_num_buf: ?[]IntegerCoeff = if (want_sin) try alloc.alloc(IntegerCoeff, n) else null;
        if (s_num_buf) |sb_out| @memset(sb_out, .zero);
        errdefer if (s_num_buf) |sb_out| freeIntSlice(alloc, sb_out);
        var c_num_buf: ?[]IntegerCoeff = if (want_cos) try alloc.alloc(IntegerCoeff, n) else null;
        if (c_num_buf) |cb_out| @memset(cb_out, .zero);
        errdefer if (c_num_buf) |cb_out| freeIntSlice(alloc, cb_out);

        var scale_k = IntegerCoeff.one;
        defer scale_k.deinit(alloc);
        var k_int = IntegerCoeff.zero;
        defer k_int.deinit(alloc);

        var idx: usize = n;
        while (idx > 0) {
            idx -= 1;
            if (s_num_buf) |sb_out| {
                if (!sb[idx].isZero()) try sb_out[idx].mul(alloc, &sb[idx], &scale_k);
            }
            if (c_num_buf) |cb_out| {
                if (!cb[idx].isZero()) try cb_out[idx].mul(alloc, &cb[idx], &scale_k);
            }
            if (idx > 0) {
                try k_int.setU64(alloc, @intCast(idx));
                try scale_k.mul(alloc, &scale_k, &k_int);
                if (!self.den.isOne()) try scale_k.mul(alloc, &scale_k, &self.den);
            }
        }

        var sin_p = initZero();
        errdefer sin_p.deinit(alloc);
        if (s_num_buf) |sb_out| {
            var s_poly = try polyIntFromOwned(alloc, sb_out);
            s_num_buf = null;
            errdefer s_poly.deinit(alloc);
            var s_den = try scale_k.clone(alloc);
            errdefer s_den.deinit(alloc);
            sin_p = try fromNumDenCanonical(alloc, &s_poly, &s_den);
        }

        var cos_p = initZero();
        if (c_num_buf) |cb_out| {
            var c_poly = try polyIntFromOwned(alloc, cb_out);
            c_num_buf = null;
            errdefer c_poly.deinit(alloc);
            var c_den = try scale_k.clone(alloc);
            errdefer c_den.deinit(alloc);
            cos_p = try fromNumDenCanonical(alloc, &c_poly, &c_den);
        }
        return .{ .sin = sin_p, .cos = cos_p };
    }

    /// Simultaneous `sin(self) mod x^n` and `cos(self) mod x^n` (requires `self(0) == 0`).
    pub fn sinCosSeries(self: *const Rational, alloc: Allocator, n: usize) Error!SinCos {
        if (n == 0) return .{ .sin = initZero(), .cos = initZero() };
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        return self.trigHypRecurrence(alloc, n, -1, true, true);
    }

    pub fn sinSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        const sc = try self.trigHypRecurrence(alloc, n, -1, true, false);
        return sc.sin;
    }

    pub fn cosSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        const sc = try self.trigHypRecurrence(alloc, n, -1, false, true);
        return sc.cos;
    }

    pub fn tanSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        var sc = try self.sinCosSeries(alloc, n);
        defer sc.deinit(alloc);
        return sc.sin.divSeries(alloc, &sc.cos, n);
    }

    /// Formal arcsine `asin(self) mod x^n = integral(self' / sqrt(1 - self^2)) mod x^n`
    /// (requires `self(0) == 0`).
    pub fn asinSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        if (n == 1) return initZero();

        var f_tr = try self.truncate(alloc, n);
        defer f_tr.deinit(alloc);
        var df = try f_tr.derivative(alloc);
        defer df.deinit(alloc);
        var f2 = try f_tr.mulLow(alloc, &f_tr, n - 1);
        defer f2.deinit(alloc);
        var one = try fromI64(alloc, 1);
        defer one.deinit(alloc);
        var one_minus_f2 = try one.sub(alloc, &f2);
        defer one_minus_f2.deinit(alloc);
        var inv_sq = try one_minus_f2.invSqrtSeries(alloc, n - 1);
        defer inv_sq.deinit(alloc);
        var q = try df.mulLow(alloc, &inv_sq, n - 1);
        defer q.deinit(alloc);
        return q.integral(alloc);
    }

    /// Formal arctangent `atan(self) mod x^n = integral(self' / (1 + self^2)) mod x^n`
    /// (requires `self(0) == 0`).
    pub fn atanSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        if (n == 1) return initZero();

        var f_tr = try self.truncate(alloc, n);
        defer f_tr.deinit(alloc);
        var df = try f_tr.derivative(alloc);
        defer df.deinit(alloc);
        var f2 = try f_tr.mulLow(alloc, &f_tr, n - 1);
        defer f2.deinit(alloc);
        var one = try fromI64(alloc, 1);
        defer one.deinit(alloc);
        var one_plus_f2 = try one.add(alloc, &f2);
        defer one_plus_f2.deinit(alloc);
        var q = try df.divSeries(alloc, &one_plus_f2, n - 1);
        defer q.deinit(alloc);
        return q.integral(alloc);
    }

    /// Simultaneous `sinh(self) mod x^n` and `cosh(self) mod x^n` (requires `self(0) == 0`).
    pub fn sinhCoshSeries(self: *const Rational, alloc: Allocator, n: usize) Error!struct { sinh: Rational, cosh: Rational } {
        if (n == 0) return .{ .sinh = initZero(), .cosh = initZero() };
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        const sc = try self.trigHypRecurrence(alloc, n, 1, true, true);
        return .{ .sinh = sc.sin, .cosh = sc.cos };
    }

    pub fn sinhSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        const sc = try self.trigHypRecurrence(alloc, n, 1, true, false);
        return sc.sin;
    }

    pub fn coshSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        if (self.num.coeffs.len > 0 and !self.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;
        const sc = try self.trigHypRecurrence(alloc, n, 1, false, true);
        return sc.cos;
    }

    pub fn tanhSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        var sc = try self.sinhCoshSeries(alloc, n);
        defer {
            sc.sinh.deinit(alloc);
            sc.cosh.deinit(alloc);
        }
        return sc.sinh.divSeries(alloc, &sc.cosh, n);
    }

    /// Fractional power series `self^(num_exp / den_exp) mod x^n`
    /// (requires `self(0) == 1` and `den_exp != 0`).
    pub fn powSeriesQ(self: *const Rational, alloc: Allocator, num_exp: i64, den_exp: u64, n: usize) Error!Rational {
        if (den_exp == 0) return error.DivisionByZero;
        if (n == 0) return initZero();
        var c0 = try self.coeff(alloc, 0);
        defer c0.deinit(alloc);
        if (!c0.isOne()) return error.InvalidSeriesConstant;
        if (n == 1 or num_exp == 0) return fromI64(alloc, 1);

        var exp_rat = RationalCoeff.initRatio(alloc, num_exp, den_exp) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
        defer exp_rat.deinit(alloc);

        var lg = try self.logSeries(alloc, n);
        defer lg.deinit(alloc);
        var scaled = try lg.scale(alloc, &exp_rat);
        defer scaled.deinit(alloc);
        return scaled.expSeries(alloc, n);
    }

    /// Truncated series composition `self(g(x)) mod x^n` via pure-integer Brent–Kung BSGS
    /// (requires `g(0) == 0`).
    pub fn composeSeries(self: *const Rational, alloc: Allocator, g: *const Rational, n: usize) Error!Rational {
        if (n == 0 or self.isZero()) return initZero();
        if (g.num.coeffs.len > 0 and !g.num.coeffs[0].isZero()) return error.InvalidSeriesConstant;

        const max_len = @min(self.num.coeffs.len, n);
        if (max_len == 1 or g.isZero()) {
            var c0 = try self.coeff(alloc, 0);
            defer c0.deinit(alloc);
            return fromConstant(alloc, &c0);
        }

        // Write self = P(x) / d_p, g = G(x) / d_g.
        // Then self(g(x)) = (sum_{i=0}^{L-1} P_i * d_g^{L-1-i} * G(x)^i) / (d_p * d_g^{L-1}) mod x^n.
        // Use Brent–Kung BSGS with m = ceil(sqrt(L)) in pure PolyInt!
        const m: usize = @max(1, std.math.sqrt(max_len));
        const g_pows = try alloc.alloc(PolyInt, m + 1);
        for (g_pows) |*gp| gp.* = PolyInt.initZero();
        defer {
            for (g_pows) |*gp| gp.deinit(alloc);
            alloc.free(g_pows);
        }
        g_pows[0] = try PolyInt.fromI64(alloc, 1);
        g_pows[1] = try g.num.truncate(alloc, n);
        for (2..m + 1) |j| {
            g_pows[j] = try g_pows[j - 1].mulLow(alloc, &g_pows[1], n);
        }

        // Precompute powers of d_g up to max_len - 1 (only when d_g != 1).
        const dg_is_one = g.den.isOne();
        var dg_m = IntegerCoeff.one;
        defer dg_m.deinit(alloc);
        const dg_small = try alloc.alloc(IntegerCoeff, m);
        @memset(dg_small, .one);
        defer freeIntSlice(alloc, dg_small);
        if (!dg_is_one) {
            for (1..m) |j| {
                try dg_small[j].mul(alloc, &dg_small[j - 1], &g.den);
            }
            try dg_m.mul(alloc, &dg_small[m - 1], &g.den);
        }

        const num_blocks = (max_len + m - 1) / m;
        var acc = PolyInt.initZero();
        errdefer acc.deinit(alloc);
        var acc_den_exp: usize = 0;

        var blk_buf = try alloc.alloc(IntegerCoeff, n);
        @memset(blk_buf, .zero);
        defer freeIntSlice(alloc, blk_buf);
        var scaled_c = IntegerCoeff.zero;
        defer scaled_c.deinit(alloc);

        var k: usize = num_blocks;
        while (k > 0) {
            k -= 1;
            const start = k * m;
            const end = @min(start + m, max_len);
            const cnt = end - start;

            // Reset blk_buf to zero and accumulate sum_{j=0}^{cnt-1} (P[start+j] * d_g^{cnt-1-j}) * G^j
            for (blk_buf) |*v| {
                if (!v.isZero()) try v.setI64(alloc, 0);
            }
            for (0..cnt) |j| {
                const coeff_p = &self.num.coeffs[start + j];
                if (coeff_p.isZero()) continue;
                const gp = &g_pows[j];
                if (dg_is_one or cnt - 1 - j == 0) {
                    for (gp.coeffs, 0..) |*gc, t| {
                        if (!gc.isZero()) try blk_buf[t].addMul(alloc, coeff_p, gc);
                    }
                } else {
                    try scaled_c.mul(alloc, coeff_p, &dg_small[cnt - 1 - j]);
                    for (gp.coeffs, 0..) |*gc, t| {
                        if (!gc.isZero()) try blk_buf[t].addMul(alloc, &scaled_c, gc);
                    }
                }
            }
            var blk_poly = try PolyInt.fromSlice(alloc, blk_buf);
            defer blk_poly.deinit(alloc);

            if (k == num_blocks - 1) {
                acc = blk_poly;
                blk_poly = PolyInt.initZero();
                acc_den_exp = cnt - 1;
            } else {
                // acc = acc * G^m + blk_poly * d_g^{acc_den_exp + 1} (since blk_poly has denominator d_g^{m-1})
                var prod = try acc.mulLow(alloc, &g_pows[m], n);
                defer prod.deinit(alloc);
                if (!dg_is_one) {
                    var blk_scale = IntegerCoeff.one;
                    defer blk_scale.deinit(alloc);
                    try blk_scale.pow(alloc, &g.den, @intCast(acc_den_exp + 1));
                    const bs = try blk_poly.scale(alloc, &blk_scale);
                    blk_poly.deinit(alloc);
                    blk_poly = bs;
                }
                const next_acc = try prod.add(alloc, &blk_poly);
                acc.deinit(alloc);
                acc = next_acc;
                acc_den_exp += m;
            }
        }

        var den_out = try self.den.clone(alloc);
        errdefer den_out.deinit(alloc);
        if (!dg_is_one and acc_den_exp > 0) {
            var dg_tot = IntegerCoeff.one;
            defer dg_tot.deinit(alloc);
            try dg_tot.pow(alloc, &g.den, @intCast(acc_den_exp));
            try den_out.mul(alloc, &den_out, &dg_tot);
        }
        return fromNumDenCanonical(alloc, &acc, &den_out);
    }

    /// Compositional inverse `g(x)` satisfying `self(g(x)) ≡ x (mod x^n)`
    /// (requires `self(0) == 0` and `self'(0) != 0`).
    pub fn revertSeries(self: *const Rational, alloc: Allocator, n: usize) Error!Rational {
        if (n == 0) return initZero();
        var c0 = try self.coeff(alloc, 0);
        defer c0.deinit(alloc);
        if (!c0.isZero()) return error.InvalidSeriesConstant;
        var c1 = try self.coeff(alloc, 1);
        defer c1.deinit(alloc);
        if (c1.isZero()) return error.NotInvertible;
        if (n == 1) return initZero();

        var c1_inv = RationalCoeff.zero;
        defer c1_inv.deinit(alloc);
        c1_inv.inv(alloc, &c1) catch unreachable;

        var g_const = try fromConstant(alloc, &c1_inv);
        defer g_const.deinit(alloc);
        var g = try g_const.shiftLeft(alloc, 1); // c1^-1 * x
        errdefer g.deinit(alloc);

        var x_poly = try fromI64Slice(alloc, &.{ 0, 1 });
        defer x_poly.deinit(alloc);

        var f_tr = try self.truncate(alloc, n);
        defer f_tr.deinit(alloc);
        var df = try f_tr.derivative(alloc);
        defer df.deinit(alloc);

        var k: usize = 2;
        while (k < n) {
            const k2 = @min(2 * k, n);
            const hi = k2 - k;
            var fg = try f_tr.composeSeries(alloc, &g, k2);
            defer fg.deinit(alloc);
            var diff = try fg.sub(alloc, &x_poly);
            defer diff.deinit(alloc);
            var diff_hi = try diff.shiftRight(alloc, k);
            defer diff_hi.deinit(alloc);
            if (!diff_hi.isZero()) {
                var dfg = try df.composeSeries(alloc, &g, hi);
                defer dfg.deinit(alloc);
                var step_hi = try diff_hi.divSeries(alloc, &dfg, hi);
                defer step_hi.deinit(alloc);
                var step = try step_hi.shiftLeft(alloc, k);
                defer step.deinit(alloc);
                const next_g = try g.sub(alloc, &step);
                g.deinit(alloc);
                g = next_g;
            }
            k = k2;
        }
        return g;
    }

    // -------------------------------------------------------------------------
    // Classical Orthogonal Polynomials
    // -------------------------------------------------------------------------

    /// Legendre polynomial `P_n(x)` in O(n) via direct closed-form hypergeometric recurrence.
    pub fn legendreP(alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 0) return fromI64(alloc, 1);
        if (n == 1) return fromI64Slice(alloc, &.{ 0, 1 });

        const buf = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(buf, .zero);
        errdefer freeIntSlice(alloc, buf);

        // Exact 2-adic valuation of 2^n * P_n(x) is identically popcount(n), so shift binom(2n, n)
        // right by popcount(n) once up front (zero post-loop shifts, zero promote/demote thrashing!).
        const shift: usize = @popCount(n);
        var c = lump.Int.zero;
        defer c.deinit(alloc);
        try c.setInt(alloc, @as(u64, 1));
        for (1..n + 1) |j| {
            try c.mulU64(alloc, &c, @intCast(2 * (2 * j - 1)));
            c.divExactU64(alloc, &c, @intCast(j)) catch unreachable;
        }
        try c.shiftRightTruncating(alloc, &c, shift);
        try buf[n].setBig(alloc, &c);

        const half = n / 2;
        for (0..half) |k| {
            const deg = n - 2 * k;
            // c_{deg - 2} = -c_{deg} * deg * (deg - 1) / (2 * (k + 1) * (2*n - 2*k - 1))
            try c.mulU64(alloc, &c, @as(u64, @intCast(deg)) * @as(u64, @intCast(deg - 1)));
            c.divExactU64(alloc, &c, @as(u64, @intCast(2 * (k + 1))) * @as(u64, @intCast(2 * n - 2 * k - 1))) catch unreachable;
            c.negate();
            try buf[deg - 2].setBig(alloc, &c);
        }

        var den_out = IntegerCoeff.one;
        errdefer den_out.deinit(alloc);
        if (n > shift) try den_out.shiftLeft(alloc, &den_out, n - shift);
        return .{ .num = .{ .coeffs = buf }, .den = den_out };
    }

    /// Chebyshev polynomial of the first kind `T_n(x)` in O(n) via closed-form recurrence.
    pub fn chebyshevT(alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 0) return fromI64(alloc, 1);
        if (n == 1) return fromI64Slice(alloc, &.{ 0, 1 });

        const buf = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(buf, .zero);
        errdefer freeIntSlice(alloc, buf);

        // Leading coeff c_n = 2^(n - 1).
        var c = lump.Int.zero;
        defer c.deinit(alloc);
        try c.setInt(alloc, @as(u64, 1));
        try c.shiftLeft(alloc, &c, n - 1);
        try buf[n].setBig(alloc, &c);

        const half = n / 2;
        for (1..half + 1) |k| {
            // c_{n - 2k} = -c_{n - 2k + 2} * (n - 2k + 2) * (n - 2k + 1) / (4 * k * (n - k))
            const d_prev = n - 2 * k + 2;
            try c.mulU64(alloc, &c, @as(u64, @intCast(d_prev)) * @as(u64, @intCast(d_prev - 1)));
            c.divExactU64(alloc, &c, @as(u64, @intCast(4 * k)) * @as(u64, @intCast(n - k))) catch unreachable;
            c.negate();
            try buf[n - 2 * k].setBig(alloc, &c);
        }
        return .{ .num = .{ .coeffs = buf }, .den = .one };
    }

    /// Chebyshev polynomial of the second kind `U_n(x)` in O(n) via closed-form recurrence.
    pub fn chebyshevU(alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 0) return fromI64(alloc, 1);
        if (n == 1) return fromI64Slice(alloc, &.{ 0, 2 });

        const buf = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(buf, .zero);
        errdefer freeIntSlice(alloc, buf);

        var c = lump.Int.zero;
        defer c.deinit(alloc);
        try c.setInt(alloc, @as(u64, 1));
        try c.shiftLeft(alloc, &c, n);
        try buf[n].setBig(alloc, &c);

        const half = n / 2;
        for (1..half + 1) |k| {
            const d_prev = n - 2 * k + 2;
            try c.mulU64(alloc, &c, @as(u64, @intCast(d_prev)) * @as(u64, @intCast(d_prev - 1)));
            c.divExactU64(alloc, &c, @as(u64, @intCast(4 * k)) * @as(u64, @intCast(n - k + 1))) catch unreachable;
            c.negate();
            try buf[n - 2 * k].setBig(alloc, &c);
        }
        return .{ .num = .{ .coeffs = buf }, .den = .one };
    }

    /// Physicists' Hermite polynomial `H_n(x)` in O(n) via closed-form recurrence.
    pub fn hermiteH(alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 0) return fromI64(alloc, 1);
        if (n == 1) return fromI64Slice(alloc, &.{ 0, 2 });

        const buf = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(buf, .zero);
        errdefer freeIntSlice(alloc, buf);

        var c = lump.Int.zero;
        defer c.deinit(alloc);
        try c.setInt(alloc, @as(u64, 1));
        try c.shiftLeft(alloc, &c, n);
        try buf[n].setBig(alloc, &c);

        const half = n / 2;
        for (1..half + 1) |k| {
            const d_prev = n - 2 * k + 2;
            try c.mulU64(alloc, &c, @as(u64, @intCast(d_prev)) * @as(u64, @intCast(d_prev - 1)));
            c.divExactU64(alloc, &c, @intCast(4 * k)) catch unreachable;
            c.negate();
            try buf[n - 2 * k].setBig(alloc, &c);
        }
        return .{ .num = .{ .coeffs = buf }, .den = .one };
    }

    /// Laguerre polynomial `L_n(x)`.
    pub fn laguerreL(alloc: Allocator, n: usize) Allocator.Error!Rational {
        if (n == 0) return fromI64(alloc, 1);
        if (n == 1) return fromI64Slice(alloc, &.{ 1, -1 });

        var l_prev2 = try fromI64(alloc, 1);
        defer l_prev2.deinit(alloc);
        var l_prev1 = try fromI64Slice(alloc, &.{ 1, -1 });
        errdefer l_prev1.deinit(alloc);

        var c_lin = RationalCoeff.zero;
        defer c_lin.deinit(alloc);
        var c_prev2 = RationalCoeff.zero;
        defer c_prev2.deinit(alloc);

        for (2..n + 1) |k| {
            // L_k = ((2k - 1 - x) L_{k-1} - (k - 1) L_{k-2}) / k
            var lin = try fromI64Slice(alloc, &.{ @intCast(2 * k - 1), -1 });
            defer lin.deinit(alloc);
            c_lin.setRatio(alloc, 1, k) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };
            c_prev2.setRatio(alloc, k - 1, k) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => unreachable,
            };

            var p1 = try lin.mul(alloc, &l_prev1);
            defer p1.deinit(alloc);
            var t1 = try p1.scale(alloc, &c_lin);
            defer t1.deinit(alloc);
            var t2 = try l_prev2.scale(alloc, &c_prev2);
            defer t2.deinit(alloc);
            const cur = try t1.sub(alloc, &t2);
            l_prev2.deinit(alloc);
            l_prev2 = l_prev1;
            l_prev1 = cur;
        }
        return l_prev1;
    }

    /// Count the number of distinct real roots via exact Sturm sequence.
    pub fn countRealRoots(self: *const Rational, alloc: Allocator) @import("roots.zig").Error!usize {
        return @import("roots.zig").countRealRootsRat(alloc, self);
    }

    /// Isolate all real roots into strictly disjoint, ascending exact rational intervals.
    pub fn isolateRealRoots(self: *const Rational, alloc: Allocator) @import("roots.zig").Error!@import("roots.zig").RealRoots {
        return @import("roots.zig").isolateRealRootsRat(alloc, self);
    }

    /// Refine an isolating interval of `self` until `upper - lower <= max_width`.
    pub fn refineRealRoot(
        self: *const Rational,
        alloc: Allocator,
        interval: *const @import("roots.zig").RealRootInterval,
        max_width: *const RationalCoeff,
    ) @import("roots.zig").Error!@import("roots.zig").RealRootInterval {
        return @import("roots.zig").refineRealRootRat(alloc, self, interval, max_width);
    }

    /// Return all distinct exact rational roots of a non-zero `self`, sorted strictly ascending.
    pub fn rationalRoots(self: *const Rational, alloc: Allocator) @import("roots.zig").Error![]RationalCoeff {
        return self.num.rationalRoots(alloc);
    }
};
