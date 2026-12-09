// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact dense matrices over `Q` (`chert.matrix.Rational`).
//!
//! Stored with a single shared denominator `{ num: matrix.Integer, den: Integer }`.
//! Delegates elimination to fraction-free Bareiss (`matrix.Integer`), avoiding intermediate
//! fraction explosion across `det`, `rref`, `rank`, `nullspace`, `inv`, `charPoly`, and `solve`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const IntegerCoeff = @import("../Integer.zig").Integer;
const RationalCoeff = @import("../Rational.zig").Rational;
const Modulus = @import("../Modulus.zig").Modulus;
const primes = @import("../primes.zig");
const MatMod = @import("Modular.zig").Modular;
const MatInt = @import("Integer.zig").Integer;
const PolyRat = @import("../polynomial/Rational.zig").Rational;

/// Row-major dense matrix over `Q` (`chert.matrix.Rational`).
pub const Rational = struct {
    num: MatInt,
    den: IntegerCoeff = .one,

    pub const Error = Allocator.Error || error{
        DimensionMismatch,
        NotSquare,
        SingularMatrix,
        OutOfBounds,
    };

    pub const RrefResult = struct {
        matrix: Rational,
        pivots: []usize,
        rank: usize,

        pub fn deinit(self: *RrefResult, alloc: Allocator) void {
            self.matrix.deinit(alloc);
            if (self.pivots.len > 0) alloc.free(self.pivots);
            self.pivots = &.{};
            self.rank = 0;
        }
    };

    pub const SolveResult = union(enum) {
        unique: Rational,
        underdetermined: struct {
            particular: Rational,
            nullspace: Rational,
        },
        inconsistent,

        pub fn deinit(self: *SolveResult, alloc: Allocator) void {
            switch (self.*) {
                .unique => |*x| x.deinit(alloc),
                .underdetermined => |*u| {
                    u.particular.deinit(alloc);
                    u.nullspace.deinit(alloc);
                },
                .inconsistent => {},
            }
            self.* = .inconsistent;
        }
    };

    // -------------------------------------------------------------------------
    // Lifecycle, normalization & constructors
    // -------------------------------------------------------------------------

    pub fn initZero(alloc: Allocator, nrows: usize, ncols: usize) Allocator.Error!Rational {
        return .{ .num = try MatInt.initZero(alloc, nrows, ncols), .den = .one };
    }

    pub fn initIdentity(alloc: Allocator, n: usize) Allocator.Error!Rational {
        return .{ .num = try MatInt.initIdentity(alloc, n), .den = .one };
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
            var nn = try self.num.neg(alloc);
            errdefer nn.deinit(alloc);
            var nd = try self.den.clone(alloc);
            errdefer nd.deinit(alloc);
            try nd.negate(alloc);
            self.num.deinit(alloc);
            self.den.deinit(alloc);
            self.num = nn;
            self.den = nd;
        }
        if (self.den.isOne()) return;

        // Start from `self.den` and early-exit as soon as gcd hits 1 (avoids scanning full matrix!).
        var g = try self.den.clone(alloc);
        defer g.deinit(alloc);
        for (self.num.data) |*v| {
            if (v.isZero()) continue;
            try g.gcd(alloc, &g, v);
            if (g.isOne()) return;
        }
        if (!g.isOne()) {
            var new_num = self.num.divExactScalar(alloc, &g) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            errdefer new_num.deinit(alloc);
            var new_den = IntegerCoeff.zero;
            errdefer new_den.deinit(alloc);
            new_den.divExact(alloc, &self.den, &g) catch unreachable;
            self.num.deinit(alloc);
            self.den.deinit(alloc);
            self.num = new_num;
            self.den = new_den;
        }
    }

    fn fromNumDenCanonical(alloc: Allocator, num: *MatInt, den: *IntegerCoeff) Allocator.Error!Rational {
        var res = Rational{ .num = num.*, .den = den.* };
        num.* = .{ .rows = 0, .cols = 0, .data = &.{} };
        den.* = .one;
        errdefer res.deinit(alloc);
        try res.canonicalize(alloc);
        return res;
    }

    pub fn fromIntegerMatrix(alloc: Allocator, m: *const MatInt) Allocator.Error!Rational {
        return .{ .num = try m.clone(alloc), .den = .one };
    }

    pub fn fromI64Slice(alloc: Allocator, nrows: usize, ncols: usize, entries: []const i64) Error!Rational {
        const m = MatInt.fromI64Slice(alloc, nrows, ncols, entries) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DimensionMismatch => return error.DimensionMismatch,
            else => unreachable,
        };
        return .{ .num = m, .den = .one };
    }

    pub fn fromRationalSlice(alloc: Allocator, nrows: usize, ncols: usize, entries: []const RationalCoeff) Error!Rational {
        const total = std.math.mul(usize, nrows, ncols) catch return error.OutOfMemory;
        if (entries.len != total) return error.DimensionMismatch;

        var lcm_den = IntegerCoeff.one;
        errdefer lcm_den.deinit(alloc);
        for (entries) |*r| {
            if (r.isZero() or r.den.isOne()) continue;
            try lcm_den.lcm(alloc, &lcm_den, &r.den);
        }

        var num_m = try MatInt.initZero(alloc, nrows, ncols);
        errdefer num_m.deinit(alloc);
        var scale_i = IntegerCoeff.zero;
        defer scale_i.deinit(alloc);
        for (entries, 0..) |*r, i| {
            if (r.isZero()) continue;
            scale_i.divExact(alloc, &lcm_den, &r.den) catch unreachable;
            try num_m.data[i].mul(alloc, &r.num, &scale_i);
        }
        return fromNumDenCanonical(alloc, &num_m, &lcm_den);
    }

    pub inline fn rows(self: Rational) usize {
        return self.num.rows;
    }

    pub inline fn cols(self: Rational) usize {
        return self.num.cols;
    }

    pub fn get(self: *const Rational, alloc: Allocator, r: usize, c: usize) (Allocator.Error || error{OutOfBounds})!RationalCoeff {
        const entry = try self.num.get(r, c);
        if (entry.isZero()) return .zero;
        return RationalCoeff.initFromIntegers(alloc, entry, &self.den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
    }

    pub fn eql(self: *const Rational, other: *const Rational) bool {
        return self.den.eql(&other.den) and self.num.eql(&other.num);
    }

    // -------------------------------------------------------------------------
    // Basic arithmetic
    // -------------------------------------------------------------------------

    pub fn transpose(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        var n = try self.num.transpose(alloc);
        errdefer n.deinit(alloc);
        const d = try self.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    pub fn neg(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        var n = try self.num.neg(alloc);
        errdefer n.deinit(alloc);
        const d = try self.den.clone(alloc);
        return .{ .num = n, .den = d };
    }

    pub fn scale(self: *const Rational, alloc: Allocator, s: *const RationalCoeff) Allocator.Error!Rational {
        if (s.isZero()) return initZero(alloc, self.num.rows, self.num.cols);
        var n = try self.num.scale(alloc, &s.num);
        errdefer n.deinit(alloc);
        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.mul(alloc, &self.den, &s.den);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    fn addSubImpl(self: *const Rational, alloc: Allocator, other: *const Rational, comptime is_sub: bool) Error!Rational {
        if (self.num.rows != other.num.rows or self.num.cols != other.num.cols) return error.DimensionMismatch;

        var g = IntegerCoeff.zero;
        defer g.deinit(alloc);
        try g.gcd(alloc, &self.den, &other.den);

        var d1 = IntegerCoeff.zero;
        defer d1.deinit(alloc);
        var d2 = IntegerCoeff.zero;
        defer d2.deinit(alloc);
        d1.divExact(alloc, &self.den, &g) catch unreachable;
        d2.divExact(alloc, &other.den, &g) catch unreachable;

        var a_s = try self.num.scale(alloc, &d2);
        defer a_s.deinit(alloc);
        var b_s = try other.num.scale(alloc, &d1);
        defer b_s.deinit(alloc);

        var sum_n = (if (is_sub) a_s.sub(alloc, &b_s) else a_s.add(alloc, &b_s)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        errdefer sum_n.deinit(alloc);
        var den_p = IntegerCoeff.zero;
        errdefer den_p.deinit(alloc);
        try den_p.mul(alloc, &d1, &other.den);
        return fromNumDenCanonical(alloc, &sum_n, &den_p);
    }

    pub fn add(self: *const Rational, alloc: Allocator, other: *const Rational) Error!Rational {
        return self.addSubImpl(alloc, other, false);
    }

    pub fn sub(self: *const Rational, alloc: Allocator, other: *const Rational) Error!Rational {
        return self.addSubImpl(alloc, other, true);
    }

    pub fn mul(self: *const Rational, alloc: Allocator, other: *const Rational) Error!Rational {
        if (self.num.cols != other.num.rows) return error.DimensionMismatch;
        var n = self.num.mul(alloc, &other.num) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        errdefer n.deinit(alloc);
        var d = IntegerCoeff.zero;
        errdefer d.deinit(alloc);
        try d.mul(alloc, &self.den, &other.den);
        return fromNumDenCanonical(alloc, &n, &d);
    }

    // -------------------------------------------------------------------------
    // Exact linear algebra: det, rref, rank, nullspace, inv, charPoly, solve
    // -------------------------------------------------------------------------

    pub fn det(self: *const Rational, alloc: Allocator) Error!RationalCoeff {
        if (self.num.rows != self.num.cols) return error.NotSquare;
        const n = self.num.rows;
        if (n == 0) return .one;
        var d_num = self.num.det(alloc) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer d_num.deinit(alloc);
        if (d_num.isZero()) return .zero;
        var d_den = IntegerCoeff.zero;
        defer d_den.deinit(alloc);
        try d_den.pow(alloc, &self.den, @intCast(n));
        return RationalCoeff.initFromIntegers(alloc, &d_num, &d_den) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
    }

    pub fn rref(self: *const Rational, alloc: Allocator) Allocator.Error!RrefResult {
        var rr = try self.num.rref(alloc);
        errdefer rr.deinit(alloc);
        var mat = try fromNumDenCanonical(alloc, &rr.num, &rr.den);
        errdefer mat.deinit(alloc);
        const pivs = rr.pivots;
        const rk = rr.rank;
        rr.pivots = &.{};
        return .{ .matrix = mat, .pivots = pivs, .rank = rk };
    }

    pub fn rank(self: *const Rational, alloc: Allocator) Allocator.Error!usize {
        return self.num.rank(alloc);
    }

    /// Canonical RREF nullspace basis over `Q` (free variable entry `== 1`).
    pub fn nullspace(self: *const Rational, alloc: Allocator) Allocator.Error!Rational {
        var rr = try self.num.rref(alloc);
        defer rr.deinit(alloc);
        const nullity = self.num.cols - rr.rank;
        var basis_num = try MatInt.initZero(alloc, self.num.cols, nullity);
        errdefer basis_num.deinit(alloc);
        if (nullity == 0) return .{ .num = basis_num, .den = .one };

        const is_piv = try alloc.alloc(bool, self.num.cols);
        defer alloc.free(is_piv);
        @memset(is_piv, false);
        for (rr.pivots) |p| is_piv[p] = true;

        var free_idx: usize = 0;
        for (0..self.num.cols) |c| {
            if (is_piv[c]) continue;
            try basis_num.data[c * nullity + free_idx].set(alloc, &rr.den);
            for (rr.pivots, 0..) |p, r| {
                const entry = &rr.num.data[r * self.num.cols + c];
                if (!entry.isZero()) {
                    try basis_num.data[p * nullity + free_idx].neg(alloc, entry);
                }
            }
            free_idx += 1;
        }
        var d = try rr.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &basis_num, &d);
    }

    pub fn inv(self: *const Rational, alloc: Allocator) Error!Rational {
        if (self.num.rows != self.num.cols) return error.NotSquare;
        const n = self.num.rows;
        if (n == 0) return initZero(alloc, 0, 0);

        // Augment [A.num | A.den * I] and run exact Bareiss RREF.
        var aug = try MatInt.initZero(alloc, n, 2 * n);
        defer aug.deinit(alloc);
        for (0..n) |i| {
            for (0..n) |j| {
                aug.data[i * 2 * n + j] = try self.num.data[i * n + j].clone(alloc);
            }
            aug.data[i * 2 * n + n + i] = try self.den.clone(alloc);
        }

        var rr = try aug.rref(alloc);
        defer rr.deinit(alloc);
        if (rr.rank < n or rr.pivots[n - 1] >= n) return error.SingularMatrix;

        var inv_num = try MatInt.initZero(alloc, n, n);
        errdefer inv_num.deinit(alloc);
        for (0..n) |i| {
            for (0..n) |j| {
                inv_num.data[i * n + j] = try rr.num.data[i * 2 * n + n + j].clone(alloc);
            }
        }
        var d = try rr.den.clone(alloc);
        errdefer d.deinit(alloc);
        return fromNumDenCanonical(alloc, &inv_num, &d);
    }

    /// Exact characteristic polynomial `det(x * I - self) in Q[x]`.
    pub fn charPoly(self: *const Rational, alloc: Allocator) Error!PolyRat {
        if (self.num.rows != self.num.cols) return error.NotSquare;
        const n = self.num.rows;
        var p_int = self.num.charPoly(alloc) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        defer p_int.deinit(alloc);
        if (self.den.isOne()) return PolyRat.fromIntegerPoly(alloc, &p_int);

        // det(x*I - N/d) = sum_{k=0}^n (c_k / d^(n - k)) * x^k
        const coeffs = try alloc.alloc(RationalCoeff, n + 1);
        @memset(coeffs, .zero);
        defer {
            for (coeffs) |*c| c.deinit(alloc);
            alloc.free(coeffs);
        }
        var d_pow = IntegerCoeff.zero;
        defer d_pow.deinit(alloc);
        for (0..n + 1) |k| {
            const c_k = p_int.coeff(k);
            if (c_k.isZero()) continue;
            try d_pow.pow(alloc, &self.den, @intCast(n - k));
            coeffs[k] = RationalCoeff.initFromIntegers(alloc, &c_k, &d_pow) catch unreachable;
        }
        return PolyRat.fromRationalSlice(alloc, coeffs);
    }

    /// Wang's rational reconstruction: recover unique `num / den` (`den > 0`, `gcd(|num|, den) == 1`)
    /// from `u in [0, m)` such that `num == u * den (mod m)` and `|num| <= bound_n`, `den <= bound_d`
    /// where `2 * bound_n * bound_d < m`. Returns `null` if no such rational exists.
    fn wangReconstruct(
        alloc: Allocator,
        u: *const IntegerCoeff,
        m: *const IntegerCoeff,
        bound_n: *const IntegerCoeff,
        bound_d: *const IntegerCoeff,
    ) Allocator.Error!?RationalCoeff {
        if (u.isZero()) return .zero;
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

        while (r1.order(bound_n) == .gt) {
            q.divRemTrunc(alloc, &r_next, &r0, &r1) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.DivisionByZero => return null,
            };
            // t_next = t0 - q * t1
            try t_next.set(alloc, &t0);
            try t_next.subMul(alloc, &q, &t1);

            IntegerCoeff.swap(&r0, &r1);
            IntegerCoeff.swap(&r1, &r_next);
            IntegerCoeff.swap(&t0, &t1);
            IntegerCoeff.swap(&t1, &t_next);
        }

        if (t1.isZero()) return null;
        var num_out = try r1.clone(alloc);
        defer num_out.deinit(alloc);
        var den_out = try t1.clone(alloc);
        defer den_out.deinit(alloc);
        if (den_out.isNegative()) {
            try num_out.negate(alloc);
            try den_out.negate(alloc);
        }
        if (den_out.order(bound_d) == .gt) return null;

        var g = IntegerCoeff.zero;
        defer g.deinit(alloc);
        try g.gcd(alloc, &num_out, &den_out);
        if (!g.isOne()) return null;

        return RationalCoeff.initFromIntegers(alloc, &num_out, &den_out) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.DivisionByZero => unreachable,
        };
    }

    /// Delayed-`u128` dot product `sum(a[j] * b[j]) mod mod` for Dixon modular matrix-vector multiply.
    inline fn dotModU64(mod: Modulus, a: []const u64, b: []const u64) u64 {
        const len = a.len;
        if (len == 0) return 0;
        // CrtPrimeIter primes are < 2^60, so (p-1)^2 < 2^120 => up to 256 terms fit in u128!
        const m1: u128 = mod.m - 1;
        const max_prod = m1 * m1;
        const chunk: usize = if (max_prod == 0) 1024 else @intCast(@min((std.math.maxInt(u128) - m1) / max_prod, @as(u128, 4096)));
        var s: usize = 0;
        if (chunk >= len) {
            var acc0: u128 = 0;
            var acc1: u128 = 0;
            var acc2: u128 = 0;
            var acc3: u128 = 0;
            while (s + 4 <= len) : (s += 4) {
                acc0 += @as(u128, a[s]) * @as(u128, b[s]);
                acc1 += @as(u128, a[s + 1]) * @as(u128, b[s + 1]);
                acc2 += @as(u128, a[s + 2]) * @as(u128, b[s + 2]);
                acc3 += @as(u128, a[s + 3]) * @as(u128, b[s + 3]);
            }
            var sum: u128 = acc0 + acc1 + acc2 + acc3;
            while (s < len) : (s += 1) sum += @as(u128, a[s]) * @as(u128, b[s]);
            return mod.reduceU128(sum);
        }
        var total: u64 = 0;
        while (s < len) {
            const end = @min(s + chunk, len);
            var acc: u128 = total;
            while (s < end) : (s += 1) acc += @as(u128, a[s]) * @as(u128, b[s]);
            total = mod.reduceU128(acc);
        }
        return total;
    }

    /// Try Dixon p-adic lifting on a square integer system `A_int * X = B_int` (`n x n` by `n x k`).
    /// Returns `null` if `A_int` appears singular mod 3 primes or verification fails (caller falls back to Bareiss).
    pub fn trySolveDixon(
        alloc: Allocator,
        a_int: *const MatInt,
        b_int: *const MatInt,
    ) Allocator.Error!?Rational {
        if (a_int.rows != a_int.cols or b_int.rows != a_int.rows) return null;
        const n = a_int.rows;
        const k = b_int.cols;
        if (n == 0 or k == 0) return try initZero(alloc, n, k);

        // Find a precomputed 60-bit prime p such that A_int mod p is invertible.
        var p_iter = primes.CrtPrimeIter{};
        var p_val: u64 = p_iter.next();
        var mod = Modulus.init(p_val) catch unreachable;
        var a_inv_p: ?MatMod = null;
        defer if (a_inv_p) |*m| m.deinit(alloc);

        for (0..3) |_| {
            mod = Modulus.init(p_val) catch unreachable;
            var a_p = try MatMod.initZero(alloc, mod, n, n);
            defer a_p.deinit(alloc);
            for (0..n * n) |idx| a_p.data[idx] = mod.fromInteger(&a_int.data[idx]);
            const inv_res = a_p.inv(alloc);
            if (inv_res) |inv_m| {
                a_inv_p = inv_m;
                break;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.SingularMatrix, error.NotInvertible => {},
                else => unreachable,
            }
            p_val = p_iter.next();
        }
        const inv_p = if (a_inv_p) |*m| m else return null;

        // Compute Hadamard upper bound on |det(A_int)| and max |x_num| via column norms.
        // Fast u128 scan when entries are small, avoiding n^2 Integer allocations.
        var max_a_bits: usize = 0;
        var max_b_bits: usize = 0;
        var all_a_small = true;
        var all_b_small = true;
        for (a_int.data) |*v| {
            if (!v.isSmall()) all_a_small = false;
            const bl = v.bitLen();
            if (bl > max_a_bits) max_a_bits = bl;
        }
        for (b_int.data) |*v| {
            if (!v.isSmall()) all_b_small = false;
            const bl = v.bitLen();
            if (bl > max_b_bits) max_b_bits = bl;
        }

        var sum_a_col_bits: usize = 0;
        var min_a_col_bits: usize = std.math.maxInt(usize);
        var max_b_col_bits: usize = 1;
        const n_bits: usize = if (n <= 1) 1 else (64 - @as(usize, @clz(@as(u64, n))));

        if (all_a_small and 2 * max_a_bits + n_bits <= 126) {
            for (0..n) |c| {
                var cs: u128 = 0;
                for (0..n) |r| {
                    const av: u128 = @abs(a_int.data[r * n + c].smallVal());
                    cs += av * av;
                }
                if (cs == 0) return null;
                const cb: usize = 128 - @as(usize, @clz(cs));
                sum_a_col_bits += cb;
                if (cb < min_a_col_bits) min_a_col_bits = cb;
            }
        } else {
            var sq = IntegerCoeff.zero;
            defer sq.deinit(alloc);
            var col_sum = IntegerCoeff.zero;
            defer col_sum.deinit(alloc);
            for (0..n) |c| {
                try col_sum.setI64(alloc, 0);
                for (0..n) |r| {
                    const v = &a_int.data[r * n + c];
                    if (v.isZero()) continue;
                    try sq.mul(alloc, v, v);
                    try col_sum.add(alloc, &col_sum, &sq);
                }
                if (col_sum.isZero()) return null;
                const cb = col_sum.bitLen();
                sum_a_col_bits += cb;
                if (cb < min_a_col_bits) min_a_col_bits = cb;
            }
        }
        if (all_b_small and 2 * max_b_bits + n_bits <= 126) {
            for (0..k) |c| {
                var cs: u128 = 0;
                for (0..n) |r| {
                    const bv: u128 = @abs(b_int.data[r * k + c].smallVal());
                    cs += bv * bv;
                }
                const cb: usize = if (cs == 0) 0 else (128 - @as(usize, @clz(cs)));
                if (cb > max_b_col_bits) max_b_col_bits = cb;
            }
        } else {
            var sq = IntegerCoeff.zero;
            defer sq.deinit(alloc);
            var col_sum = IntegerCoeff.zero;
            defer col_sum.deinit(alloc);
            for (0..k) |c| {
                try col_sum.setI64(alloc, 0);
                for (0..n) |r| {
                    const v = &b_int.data[r * k + c];
                    if (v.isZero()) continue;
                    try sq.mul(alloc, v, v);
                    try col_sum.add(alloc, &col_sum, &sq);
                }
                const cb = col_sum.bitLen();
                if (cb > max_b_col_bits) max_b_col_bits = cb;
            }
        }

        const den_bits: usize = (sum_a_col_bits + 1) / 2 + 2;
        const num_bits: usize = (sum_a_col_bits - min_a_col_bits + max_b_col_bits + 1) / 2 + 2;
        // Strictly guarantee p^steps > 2 * 2^num_bits * 2^den_bits = 2^(num_bits + den_bits + 1).
        const needed_bits: usize = num_bits + den_bits + 3;
        const p_bits: usize = 59; // 2^59 < p < 2^60
        const steps: usize = @max(@as(usize, 1), (needed_bits + p_bits - 1) / p_bits);

        var bound_n = IntegerCoeff.one;
        defer bound_n.deinit(alloc);
        try bound_n.shiftLeft(alloc, &bound_n, num_bits);
        var bound_d = IntegerCoeff.one;
        defer bound_d.deinit(alloc);
        try bound_d.shiftLeft(alloc, &bound_d, den_bits);

        // Pre-allocate final numerator matrix + per-column denominators so we avoid RationalCoeff churn.
        const col_nums = try alloc.alloc(IntegerCoeff, n * k);
        @memset(col_nums, .zero);
        defer {
            for (col_nums) |*v| v.deinit(alloc);
            alloc.free(col_nums);
        }
        const col_dens = try alloc.alloc(IntegerCoeff, k);
        @memset(col_dens, .one);
        defer {
            for (col_dens) |*v| v.deinit(alloc);
            alloc.free(col_dens);
        }

        // Fast i64 residual invariant: if max(|A_ij|) * n < 2^61 and max(|b_i|) < 2^62,
        // then |r_t[i]| < 2^62 holds for ALL t >= 0 by induction and r_t - A*y_t fits in i128!
        const use_i64_res = all_a_small and all_b_small and (max_a_bits + n_bits <= 60) and (max_b_bits <= 61);
        const use_i128_dot = all_a_small and (max_a_bits + n_bits <= 63);
        var a_small: ?[]i64 = null;
        defer if (a_small) |s| alloc.free(s);
        if (use_i128_dot) {
            const s = try alloc.alloc(i64, n * n);
            for (a_int.data, 0..) |v, idx| s[idx] = v.smallVal();
            a_small = s;
        }

        // Scratch vectors per column.
        const r_i64: []i64 = if (use_i64_res) try alloc.alloc(i64, n) else &.{};
        defer if (use_i64_res) alloc.free(r_i64);
        const r_vec: []IntegerCoeff = if (!use_i64_res) try alloc.alloc(IntegerCoeff, n) else &.{};
        if (!use_i64_res) @memset(r_vec, .zero);
        defer if (!use_i64_res) {
            for (r_vec) |*v| v.deinit(alloc);
            alloc.free(r_vec);
        };
        const x_mod = try alloc.alloc(IntegerCoeff, n);
        @memset(x_mod, .zero);
        defer {
            for (x_mod) |*v| v.deinit(alloc);
            alloc.free(x_mod);
        }
        const r_p = try alloc.alloc(u64, n);
        defer alloc.free(r_p);
        const y_p = try alloc.alloc(u64, n);
        defer alloc.free(y_p);
        const x_scaled = try alloc.alloc(IntegerCoeff, n);
        @memset(x_scaled, .zero);
        defer {
            for (x_scaled) |*v| v.deinit(alloc);
            alloc.free(x_scaled);
        }

        var p_int = try IntegerCoeff.initU64(alloc, p_val);
        defer p_int.deinit(alloc);
        var p_pow = IntegerCoeff.one;
        defer p_pow.deinit(alloc);
        var yi_int = IntegerCoeff.zero;
        defer yi_int.deinit(alloc);
        var dot_int = IntegerCoeff.zero;
        defer dot_int.deinit(alloc);
        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        var cand_n = IntegerCoeff.zero;
        defer cand_n.deinit(alloc);
        var abs_cand = IntegerCoeff.zero;
        defer abs_cand.deinit(alloc);
        var lhs_acc = IntegerCoeff.zero;
        defer lhs_acc.deinit(alloc);
        var rhs_chk = IntegerCoeff.zero;
        defer rhs_chk.deinit(alloc);
        var cur_bn = IntegerCoeff.zero;
        defer cur_bn.deinit(alloc);
        var cur_bd = IntegerCoeff.zero;
        defer cur_bd.deinit(alloc);
        // Share discovered denominator across RHS columns (massive win on multi-RHS / RREF!).
        var shared_lcm = IntegerCoeff.one;
        defer shared_lcm.deinit(alloc);
        var scale_prev = IntegerCoeff.zero;
        defer scale_prev.deinit(alloc);
        var g_tmp = IntegerCoeff.zero;
        defer g_tmp.deinit(alloc);

        for (0..k) |col| {
            for (0..n) |i| {
                if (use_i64_res) {
                    r_i64[i] = b_int.data[i * k + col].smallVal();
                } else {
                    try r_vec[i].set(alloc, &b_int.data[i * k + col]);
                }
                try x_mod[i].setI64(alloc, 0);
            }
            try p_pow.setI64(alloc, 1);

            var solved_col = false;
            var step_idx: usize = 0;
            while (step_idx < steps) {
                step_idx += 1;
                var all_r_zero = true;
                if (use_i64_res) {
                    for (0..n) |i| {
                        const rv = r_i64[i];
                        if (rv != 0) all_r_zero = false;
                        r_p[i] = mod.fromI64(rv);
                    }
                } else {
                    for (0..n) |i| {
                        if (!r_vec[i].isZero()) all_r_zero = false;
                        r_p[i] = mod.fromInteger(&r_vec[i]);
                    }
                }

                if (!all_r_zero) {
                    // y_p = A_inv_p * r_p (mod p) via delayed-u128 dot product.
                    for (0..n) |i| {
                        y_p[i] = dotModU64(mod, inv_p.data[i * n .. (i + 1) * n], r_p);
                    }
                    // x_mod += y_p * p_pow
                    for (0..n) |i| {
                        if (y_p[i] != 0) {
                            try yi_int.setU64(alloc, y_p[i]);
                            try x_mod[i].addMul(alloc, &yi_int, &p_pow);
                        }
                    }
                    // r_vec = (r_vec - A_int * y_p) / p
                    if (use_i64_res) {
                        const as = a_small.?;
                        const p128: i128 = @intCast(p_val);
                        for (0..n) |i| {
                            const row_off = i * n;
                            var dot: i128 = 0;
                            for (0..n) |j| {
                                dot += @as(i128, as[row_off + j]) * @as(i128, y_p[j]);
                            }
                            const diff: i128 = @as(i128, r_i64[i]) - dot;
                            if (@rem(diff, p128) != 0) return null;
                            r_i64[i] = @intCast(@divTrunc(diff, p128));
                        }
                    } else if (a_small) |as| {
                        for (0..n) |i| {
                            const row_off = i * n;
                            var dot: i128 = 0;
                            for (0..n) |j| {
                                dot += @as(i128, as[row_off + j]) * @as(i128, y_p[j]);
                            }
                            if (dot != 0) {
                                try dot_int.setInt(alloc, dot);
                                try r_vec[i].sub(alloc, &r_vec[i], &dot_int);
                            }
                            if (!r_vec[i].isZero()) {
                                r_vec[i].divExact(alloc, &r_vec[i], &p_int) catch |err| switch (err) {
                                    error.OutOfMemory => return error.OutOfMemory,
                                    else => return null,
                                };
                            }
                        }
                    } else {
                        for (0..n) |i| {
                            const row_off = i * n;
                            for (0..n) |j| {
                                if (y_p[j] == 0 or a_int.data[row_off + j].isZero()) continue;
                                try yi_int.setU64(alloc, y_p[j]);
                                try r_vec[i].subMul(alloc, &a_int.data[row_off + j], &yi_int);
                            }
                            if (!r_vec[i].isZero()) {
                                r_vec[i].divExact(alloc, &r_vec[i], &p_int) catch |err| switch (err) {
                                    error.OutOfMemory => return error.OutOfMemory,
                                    else => return null,
                                };
                            }
                        }
                    }
                }
                try p_pow.mul(alloc, &p_pow, &p_int);

                // Attempt reconstruction at final step, on vanished residual, or at power-of-2 checkpoints
                // for larger systems (`steps >= 8`) to avoid wasted failed reconstructions on small systems.
                const is_final = (step_idx == steps);
                const try_early = all_r_zero or (steps >= 8 and (step_idx == 4 or step_idx == 8 or step_idx == 16 or step_idx == 32));
                if (!is_final and !try_early) continue;

                const bn_ptr: *const IntegerCoeff = if (is_final) &bound_n else blk_b: {
                    const cur_bits = p_pow.bitLen();
                    if (cur_bits < 12) continue;
                    const half_b = (cur_bits - 6) / 2;
                    try cur_bn.setI64(alloc, 1);
                    try cur_bn.shiftLeft(alloc, &cur_bn, half_b);
                    try cur_bd.set(alloc, &cur_bn);
                    break :blk_b &cur_bn;
                };
                const bd_ptr: *const IntegerCoeff = if (is_final) &bound_d else &cur_bd;

                // Direct common-denominator reconstruction (ZERO per-entry RationalCoeff GCDs!):
                // seed `col_lcm` from `shared_lcm` when already discovered on an earlier column!
                var col_lcm = IntegerCoeff.one;
                defer col_lcm.deinit(alloc);
                if (!shared_lcm.isOne() and shared_lcm.order(bd_ptr) != .gt) {
                    try col_lcm.set(alloc, &shared_lcm);
                }
                try half_m.shiftRightFloor(alloc, &p_pow, 1);

                var rec_ok = true;
                for (0..n) |i| {
                    if (x_mod[i].isZero()) {
                        try x_scaled[i].setI64(alloc, 0);
                        continue;
                    }
                    // Try fast recovery using current `col_lcm` (skip on entry 0 if `col_lcm == 1` and !all_r_zero).
                    var hit_fast = false;
                    if (i > 0 or !col_lcm.isOne() or all_r_zero) {
                        if (col_lcm.isOne()) {
                            try cand_n.set(alloc, &x_mod[i]);
                        } else {
                            try cand_n.mul(alloc, &x_mod[i], &col_lcm);
                            cand_n.remFloor(alloc, &cand_n, &p_pow) catch |err| switch (err) {
                                error.OutOfMemory => return error.OutOfMemory,
                                error.DivisionByZero => unreachable,
                            };
                        }
                        if (cand_n.order(&half_m) == .gt) try cand_n.sub(alloc, &cand_n, &p_pow);
                        try abs_cand.abs(alloc, &cand_n);
                        if (abs_cand.order(bn_ptr) != .gt) {
                            try x_scaled[i].set(alloc, &cand_n);
                            hit_fast = true;
                        }
                    }
                    if (!hit_fast) {
                        if (try wangReconstruct(alloc, &x_mod[i], &p_pow, bn_ptr, bd_ptr)) |rec_val| {
                            var rec = rec_val;
                            defer rec.deinit(alloc);
                            if (rec.den.isOne()) {
                                try x_scaled[i].mul(alloc, &rec.num, &col_lcm);
                            } else if (col_lcm.isOne()) {
                                try col_lcm.set(alloc, &rec.den);
                                for (0..i) |prev| {
                                    if (!x_scaled[prev].isZero()) try x_scaled[prev].mul(alloc, &x_scaled[prev], &col_lcm);
                                }
                                try x_scaled[i].set(alloc, &rec.num);
                            } else {
                                try g_tmp.gcd(alloc, &col_lcm, &rec.den);
                                scale_prev.divExact(alloc, &rec.den, &g_tmp) catch |err| switch (err) {
                                    error.OutOfMemory => return error.OutOfMemory,
                                    error.DivisionByZero => unreachable,
                                };
                                if (!scale_prev.isOne()) {
                                    try col_lcm.mul(alloc, &col_lcm, &scale_prev);
                                    for (0..i) |prev| {
                                        if (!x_scaled[prev].isZero()) try x_scaled[prev].mul(alloc, &x_scaled[prev], &scale_prev);
                                    }
                                }
                                scale_prev.divExact(alloc, &col_lcm, &rec.den) catch |err| switch (err) {
                                    error.OutOfMemory => return error.OutOfMemory,
                                    error.DivisionByZero => unreachable,
                                };
                                try x_scaled[i].mul(alloc, &rec.num, &scale_prev);
                            }
                        } else {
                            rec_ok = false;
                            break;
                        }
                    }
                }
                if (!rec_ok) {
                    if (is_final) return null;
                    continue;
                }

                // On final step with `col_lcm <= bound_d`, Hadamard + Wang uniqueness strictly proves
                // `x_scaled / col_lcm` is the unique exact solution (skipping O(n^2) bigint verify!).
                var verified = is_final and (col_lcm.order(&bound_d) != .gt);
                if (!verified) {
                    verified = true;
                    for (0..n) |i| {
                        try lhs_acc.setI64(alloc, 0);
                        const row_off = i * n;
                        for (0..n) |j| {
                            if (x_scaled[j].isZero() or a_int.data[row_off + j].isZero()) continue;
                            try lhs_acc.addMul(alloc, &a_int.data[row_off + j], &x_scaled[j]);
                        }
                        try rhs_chk.mul(alloc, &b_int.data[i * k + col], &col_lcm);
                        if (!lhs_acc.eql(&rhs_chk)) {
                            verified = false;
                            break;
                        }
                    }
                }
                if (verified) {
                    for (0..n) |i| try col_nums[i * k + col].set(alloc, &x_scaled[i]);
                    try col_dens[col].set(alloc, &col_lcm);
                    if (shared_lcm.isOne() and !col_lcm.isOne()) {
                        try shared_lcm.set(alloc, &col_lcm);
                    } else if (!col_lcm.isOne() and !shared_lcm.eql(&col_lcm)) {
                        try shared_lcm.lcm(alloc, &shared_lcm, &col_lcm);
                    }
                    solved_col = true;
                    break;
                }
                if (is_final) return null;
            }
            if (!solved_col) return null;
        }

        // Combine column denominators into a single shared matrix denominator.
        var total_den = IntegerCoeff.one;
        errdefer total_den.deinit(alloc);
        for (0..k) |col| {
            if (!col_dens[col].isOne()) try total_den.lcm(alloc, &total_den, &col_dens[col]);
        }
        var num_mat = try MatInt.initZero(alloc, n, k);
        errdefer num_mat.deinit(alloc);
        var scale_c = IntegerCoeff.zero;
        defer scale_c.deinit(alloc);
        for (0..k) |col| {
            const same_den = col_dens[col].eql(&total_den);
            if (!same_den) {
                scale_c.divExact(alloc, &total_den, &col_dens[col]) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.DivisionByZero => unreachable,
                };
            }
            for (0..n) |i| {
                const v = &col_nums[i * k + col];
                if (v.isZero()) continue;
                if (same_den) {
                    try num_mat.data[i * k + col].set(alloc, v);
                } else {
                    try num_mat.data[i * k + col].mul(alloc, v, &scale_c);
                }
            }
        }
        return try fromNumDenCanonical(alloc, &num_mat, &total_den);
    }

    /// Solve linear system `self * X = rhs` over `Q`.
    /// Returns `.unique(X)`, `.underdetermined { particular, nullspace }`, or `.inconsistent`.
    pub fn solve(self: *const Rational, alloc: Allocator, rhs: *const Rational) Error!SolveResult {
        if (self.num.rows != rhs.num.rows) return error.DimensionMismatch;
        const m = self.num.rows;
        const n = self.num.cols;
        const k = rhs.num.cols;

        // Fast path: when both denominators are 1, avoid copying and per-row GCD scans before Dixon!
        if (self.den.isOne() and rhs.den.isOne() and m == n and n >= 4 and k > 0) {
            if (try trySolveDixon(alloc, &self.num, &rhs.num)) |sol_mat| {
                return .{ .unique = sol_mat };
            }
        }

        // Clear shared denominators and strip per-row integer GCDs (huge win on Hilbert & rational systems!).
        var g = IntegerCoeff.zero;
        defer g.deinit(alloc);
        try g.gcd(alloc, &self.den, &rhs.den);
        var sa = IntegerCoeff.zero;
        defer sa.deinit(alloc);
        var sb = IntegerCoeff.zero;
        defer sb.deinit(alloc);
        sa.divExact(alloc, &rhs.den, &g) catch unreachable;
        sb.divExact(alloc, &self.den, &g) catch unreachable;

        var a_int = try MatInt.initZero(alloc, m, n);
        defer a_int.deinit(alloc);
        var b_int = try MatInt.initZero(alloc, m, k);
        defer b_int.deinit(alloc);

        var row_g = IntegerCoeff.zero;
        defer row_g.deinit(alloc);
        for (0..m) |r| {
            try row_g.setI64(alloc, 0);
            for (0..n) |c| {
                try a_int.data[r * n + c].mul(alloc, &self.num.data[r * n + c], &sa);
                if (!a_int.data[r * n + c].isZero() and !row_g.isOne()) {
                    try row_g.gcd(alloc, &row_g, &a_int.data[r * n + c]);
                }
            }
            for (0..k) |c| {
                try b_int.data[r * k + c].mul(alloc, &rhs.num.data[r * k + c], &sb);
                if (!b_int.data[r * k + c].isZero() and !row_g.isOne()) {
                    try row_g.gcd(alloc, &row_g, &b_int.data[r * k + c]);
                }
            }
            if (!row_g.isZero() and !row_g.isOne()) {
                for (0..n) |c| {
                    if (!a_int.data[r * n + c].isZero()) {
                        a_int.data[r * n + c].divExact(alloc, &a_int.data[r * n + c], &row_g) catch unreachable;
                    }
                }
                for (0..k) |c| {
                    if (!b_int.data[r * k + c].isZero()) {
                        b_int.data[r * k + c].divExact(alloc, &b_int.data[r * k + c], &row_g) catch unreachable;
                    }
                }
            }
        }

        // Fast path for square nonsingular systems (n >= 4): Dixon p-adic lifting + exact verification.
        if (m == n and n >= 4 and k > 0) {
            if (try trySolveDixon(alloc, &a_int, &b_int)) |sol_mat| {
                return .{ .unique = sol_mat };
            }
        }

        var aug = try MatInt.initZero(alloc, m, n + k);
        defer aug.deinit(alloc);
        for (0..m) |r| {
            for (0..n) |c| {
                aug.data[r * (n + k) + c] = try a_int.data[r * n + c].clone(alloc);
            }
            for (0..k) |c| {
                aug.data[r * (n + k) + n + c] = try b_int.data[r * k + c].clone(alloc);
            }
        }

        var rr = try aug.rref(alloc);
        defer rr.deinit(alloc);

        // If any pivot falls in the RHS block (`>= n`), the system is inconsistent!
        for (rr.pivots) |p| {
            if (p >= n) return .inconsistent;
        }

        // Construct particular solution `X` (`n x k`): pivot rows get RHS values, free rows get 0.
        var x_num = try MatInt.initZero(alloc, n, k);
        errdefer x_num.deinit(alloc);
        for (rr.pivots, 0..) |p, r| {
            for (0..k) |c| {
                x_num.data[p * k + c] = try rr.num.data[r * (n + k) + n + c].clone(alloc);
            }
        }
        var d = try rr.den.clone(alloc);
        errdefer d.deinit(alloc);
        var particular = try fromNumDenCanonical(alloc, &x_num, &d);
        errdefer particular.deinit(alloc);

        if (rr.rank == n) {
            return .{ .unique = particular };
        }

        // Underdetermined: also build canonical nullspace basis of `self`.
        const ns = try self.nullspace(alloc);
        return .{ .underdetermined = .{
            .particular = particular,
            .nullspace = ns,
        } };
    }
};
