// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact dense matrices over `Z` (`chert.matrix.Integer`).
//!
//! ## Algorithms
//! - Determinant & RREF: fraction-free Bareiss elimination (exact integer division at every step).
//! - Characteristic polynomial: division-free Berkowitz algorithm (`det(x*I - A)`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const IntegerCoeff = @import("../Integer.zig").Integer;
const Modulus = @import("../Modulus.zig").Modulus;
const primes = @import("../primes.zig");
const MatMod = @import("Modular.zig").Modular;
const PolyInt = @import("../polynomial/Integer.zig").Integer;

/// Row-major dense matrix over `Z` (`chert.matrix.Integer`).
pub const Integer = struct {
    rows: usize,
    cols: usize,
    data: []IntegerCoeff = &.{},

    pub const Error = Allocator.Error || error{
        DimensionMismatch,
        NotSquare,
        DivisionByZero,
        NonExactDivision,
        OutOfBounds,
    };

    /// Fraction-free RREF result: `num / den` is the exact reduced row echelon form over `Q`,
    /// with `den > 0` and `gcd(content(num), den) == 1`.
    pub const RrefResult = struct {
        num: Integer,
        den: IntegerCoeff,
        pivots: []usize,
        rank: usize,

        pub fn deinit(self: *RrefResult, alloc: Allocator) void {
            self.num.deinit(alloc);
            self.den.deinit(alloc);
            if (self.pivots.len > 0) alloc.free(self.pivots);
            self.pivots = &.{};
            self.rank = 0;
        }
    };

    // -------------------------------------------------------------------------
    // Lifecycle & constructors
    // -------------------------------------------------------------------------

    pub fn initZero(alloc: Allocator, rows: usize, cols: usize) Allocator.Error!Integer {
        const total = std.math.mul(usize, rows, cols) catch return error.OutOfMemory;
        if (total == 0) return .{ .rows = rows, .cols = cols, .data = &.{} };
        const buf = try alloc.alloc(IntegerCoeff, total);
        @memset(buf, .zero);
        return .{ .rows = rows, .cols = cols, .data = buf };
    }

    pub fn initIdentity(alloc: Allocator, n: usize) Allocator.Error!Integer {
        var m = try initZero(alloc, n, n);
        for (0..n) |i| m.data[i * n + i] = .one;
        return m;
    }

    pub fn fromI64Slice(alloc: Allocator, rows: usize, cols: usize, entries: []const i64) Error!Integer {
        const total = std.math.mul(usize, rows, cols) catch return error.OutOfMemory;
        if (entries.len != total) return error.DimensionMismatch;
        var m = try initZero(alloc, rows, cols);
        errdefer m.deinit(alloc);
        for (entries, 0..) |v, i| m.data[i] = try IntegerCoeff.initI64(alloc, v);
        return m;
    }

    pub fn fromSlice(alloc: Allocator, rows: usize, cols: usize, entries: []const IntegerCoeff) Error!Integer {
        const total = std.math.mul(usize, rows, cols) catch return error.OutOfMemory;
        if (entries.len != total) return error.DimensionMismatch;
        var m = try initZero(alloc, rows, cols);
        errdefer m.deinit(alloc);
        for (entries, 0..) |*v, i| m.data[i] = try v.clone(alloc);
        return m;
    }

    pub fn deinit(self: *Integer, alloc: Allocator) void {
        for (self.data) |*v| v.deinit(alloc);
        if (self.data.len > 0) alloc.free(self.data);
        self.data = &.{};
        self.rows = 0;
        self.cols = 0;
    }

    pub fn clone(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        var m = try initZero(alloc, self.rows, self.cols);
        errdefer m.deinit(alloc);
        for (self.data, 0..) |*v, i| m.data[i] = try v.clone(alloc);
        return m;
    }

    pub fn get(self: *const Integer, r: usize, c: usize) error{OutOfBounds}!*const IntegerCoeff {
        if (r >= self.rows or c >= self.cols) return error.OutOfBounds;
        return &self.data[r * self.cols + c];
    }

    pub fn set(self: *Integer, alloc: Allocator, r: usize, c: usize, val: *const IntegerCoeff) (Allocator.Error || error{OutOfBounds})!void {
        if (r >= self.rows or c >= self.cols) return error.OutOfBounds;
        try self.data[r * self.cols + c].set(alloc, val);
    }

    pub fn isZero(self: *const Integer) bool {
        for (self.data) |v| {
            if (!v.isZero()) return false;
        }
        return true;
    }

    pub fn eql(self: *const Integer, other: *const Integer) bool {
        if (self.rows != other.rows or self.cols != other.cols) return false;
        for (self.data, other.data) |a, b| {
            if (!a.eql(&b)) return false;
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Basic operations
    // -------------------------------------------------------------------------

    pub fn content(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        var g = IntegerCoeff.zero;
        errdefer g.deinit(alloc);
        for (self.data) |*v| {
            if (v.isZero()) continue;
            try g.gcd(alloc, &g, v);
            if (g.isOne()) break;
        }
        return g;
    }

    pub fn transpose(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        var out = try initZero(alloc, self.cols, self.rows);
        errdefer out.deinit(alloc);
        for (0..self.rows) |r| {
            for (0..self.cols) |c| {
                out.data[c * self.rows + r] = try self.data[r * self.cols + c].clone(alloc);
            }
        }
        return out;
    }

    pub fn neg(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        var out = try initZero(alloc, self.rows, self.cols);
        errdefer out.deinit(alloc);
        for (self.data, 0..) |*v, i| try out.data[i].neg(alloc, v);
        return out;
    }

    pub fn scale(self: *const Integer, alloc: Allocator, scalar: *const IntegerCoeff) Allocator.Error!Integer {
        var out = try initZero(alloc, self.rows, self.cols);
        if (scalar.isZero()) return out;
        errdefer out.deinit(alloc);
        for (self.data, 0..) |*v, i| try out.data[i].mul(alloc, v, scalar);
        return out;
    }

    pub fn divExactScalar(self: *const Integer, alloc: Allocator, d: *const IntegerCoeff) Error!Integer {
        if (d.isZero()) return error.DivisionByZero;
        var out = try initZero(alloc, self.rows, self.cols);
        errdefer out.deinit(alloc);
        for (self.data, 0..) |*v, i| try out.data[i].divExactChecked(alloc, v, d);
        return out;
    }

    pub fn add(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        if (self.rows != other.rows or self.cols != other.cols) return error.DimensionMismatch;
        var out = try initZero(alloc, self.rows, self.cols);
        errdefer out.deinit(alloc);
        for (0..self.data.len) |i| try out.data[i].add(alloc, &self.data[i], &other.data[i]);
        return out;
    }

    pub fn sub(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        if (self.rows != other.rows or self.cols != other.cols) return error.DimensionMismatch;
        var out = try initZero(alloc, self.rows, self.cols);
        errdefer out.deinit(alloc);
        for (0..self.data.len) |i| try out.data[i].sub(alloc, &self.data[i], &other.data[i]);
        return out;
    }

    pub fn mul(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        if (self.cols != other.rows) return error.DimensionMismatch;
        const m = self.rows;
        const k_len = self.cols;
        const n = other.cols;
        var out = try initZero(alloc, m, n);
        errdefer out.deinit(alloc);
        if (m == 0 or k_len == 0 or n == 0) return out;

        // Scan entry bit-lengths once to dispatch to i128 dot product or multi-mod CRT.
        var all_small = true;
        var max_a_bits: usize = 0;
        for (self.data) |*v| {
            if (!v.isSmall()) all_small = false;
            const bl = v.bitLen();
            if (bl > max_a_bits) max_a_bits = bl;
        }
        var max_b_bits: usize = 0;
        for (other.data) |*v| {
            if (!v.isSmall()) all_small = false;
            const bl = v.bitLen();
            if (bl > max_b_bits) max_b_bits = bl;
        }
        if (max_a_bits == 0 or max_b_bits == 0) return out;

        const k_bits: usize = if (k_len <= 1) 0 else (64 - @as(usize, @clz(@as(u64, k_len - 1))));

        // Fast Path 1A: 100%-exact 4-wide IEEE-754 f64 FMA GEMM when all partial sums < 2^52 < 2^53.
        if (all_small and max_a_bits + max_b_bits + k_bits <= 52 and @as(u128, m) * @as(u128, k_len) * @as(u128, n) >= 128) {
            const Vec4 = @Vector(4, f64);
            const n_pad = (n + 3) & ~@as(usize, 3);
            const a_f = try alloc.alloc(f64, m * k_len);
            defer alloc.free(a_f);
            for (self.data, 0..) |v, idx| a_f[idx] = @floatFromInt(v.smallVal());

            const b_f = try alloc.alloc(f64, k_len * n_pad);
            defer alloc.free(b_f);
            for (0..k_len) |k| {
                const src = other.data[k * n .. (k + 1) * n];
                const dst = b_f[k * n_pad .. (k + 1) * n_pad];
                for (0..n) |j| dst[j] = @floatFromInt(src[j].smallVal());
                for (n..n_pad) |j| dst[j] = 0.0;
            }

            const acc_rows = try alloc.alloc(f64, 4 * n_pad);
            defer alloc.free(acc_rows);

            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                @memset(acc_rows, 0.0);
                const r0 = acc_rows[0..n_pad];
                const r1 = acc_rows[n_pad .. 2 * n_pad];
                const r2 = acc_rows[2 * n_pad .. 3 * n_pad];
                const r3 = acc_rows[3 * n_pad .. 4 * n_pad];
                for (0..k_len) |k| {
                    const a0: Vec4 = @splat(a_f[(i + 0) * k_len + k]);
                    const a1: Vec4 = @splat(a_f[(i + 1) * k_len + k]);
                    const a2: Vec4 = @splat(a_f[(i + 2) * k_len + k]);
                    const a3: Vec4 = @splat(a_f[(i + 3) * k_len + k]);
                    const brow = b_f[k * n_pad .. (k + 1) * n_pad];
                    var j: usize = 0;
                    while (j < n_pad) : (j += 4) {
                        const bv: Vec4 = brow[j..][0..4].*;
                        r0[j..][0..4].* = @mulAdd(Vec4, a0, bv, r0[j..][0..4].*);
                        r1[j..][0..4].* = @mulAdd(Vec4, a1, bv, r1[j..][0..4].*);
                        r2[j..][0..4].* = @mulAdd(Vec4, a2, bv, r2[j..][0..4].*);
                        r3[j..][0..4].* = @mulAdd(Vec4, a3, bv, r3[j..][0..4].*);
                    }
                }
                for (0..4) |dr| {
                    const acc_r = acc_rows[dr * n_pad .. dr * n_pad + n];
                    const dst_r = out.data[(i + dr) * n .. (i + dr + 1) * n];
                    for (0..n) |j| {
                        const v_i64: i64 = @intFromFloat(acc_r[j]);
                        if (v_i64 != 0) dst_r[j] = try IntegerCoeff.initI64(alloc, v_i64);
                    }
                }
            }
            while (i < m) : (i += 1) {
                const r0 = acc_rows[0..n_pad];
                @memset(r0, 0.0);
                for (0..k_len) |k| {
                    const a0: Vec4 = @splat(a_f[i * k_len + k]);
                    const brow = b_f[k * n_pad .. (k + 1) * n_pad];
                    var j: usize = 0;
                    while (j < n_pad) : (j += 4) {
                        const bv: Vec4 = brow[j..][0..4].*;
                        r0[j..][0..4].* = @mulAdd(Vec4, a0, bv, r0[j..][0..4].*);
                    }
                }
                const dst_r = out.data[i * n .. (i + 1) * n];
                for (0..n) |j| {
                    const v_i64: i64 = @intFromFloat(r0[j]);
                    if (v_i64 != 0) dst_r[j] = try IntegerCoeff.initI64(alloc, v_i64);
                }
            }
            return out;
        }

        // Fast Path 1B: inline i64 / i128 transposed-B 4-way unrolled dot product.
        if (all_small and max_a_bits + max_b_bits + k_bits <= 125) {
            const a_s = try alloc.alloc(i64, m * k_len);
            defer alloc.free(a_s);
            for (self.data, 0..) |v, idx| a_s[idx] = v.smallVal();

            const bt_s = try alloc.alloc(i64, n * k_len);
            defer alloc.free(bt_s);
            for (0..k_len) |k| {
                const row_b = other.data[k * n .. (k + 1) * n];
                for (0..n) |j| bt_s[j * k_len + k] = row_b[j].smallVal();
            }

            if (max_a_bits + max_b_bits + k_bits <= 62) {
                for (0..m) |i| {
                    const row_a = a_s[i * k_len .. (i + 1) * k_len];
                    const row_out = out.data[i * n .. (i + 1) * n];
                    for (0..n) |j| {
                        const col_b = bt_s[j * k_len .. (j + 1) * k_len];
                        var s: usize = 0;
                        var acc0: i64 = 0;
                        var acc1: i64 = 0;
                        var acc2: i64 = 0;
                        var acc3: i64 = 0;
                        while (s + 4 <= k_len) : (s += 4) {
                            acc0 += row_a[s] * col_b[s];
                            acc1 += row_a[s + 1] * col_b[s + 1];
                            acc2 += row_a[s + 2] * col_b[s + 2];
                            acc3 += row_a[s + 3] * col_b[s + 3];
                        }
                        var sum: i64 = acc0 + acc1 + acc2 + acc3;
                        while (s < k_len) : (s += 1) sum += row_a[s] * col_b[s];
                        if (sum != 0) row_out[j] = try IntegerCoeff.initI64(alloc, sum);
                    }
                }
                return out;
            }

            for (0..m) |i| {
                const row_a = a_s[i * k_len .. (i + 1) * k_len];
                const row_out = out.data[i * n .. (i + 1) * n];
                for (0..n) |j| {
                    const col_b = bt_s[j * k_len .. (j + 1) * k_len];
                    var s: usize = 0;
                    var acc0: i128 = 0;
                    var acc1: i128 = 0;
                    var acc2: i128 = 0;
                    var acc3: i128 = 0;
                    while (s + 4 <= k_len) : (s += 4) {
                        acc0 += @as(i128, row_a[s]) * @as(i128, col_b[s]);
                        acc1 += @as(i128, row_a[s + 1]) * @as(i128, col_b[s + 1]);
                        acc2 += @as(i128, row_a[s + 2]) * @as(i128, col_b[s + 2]);
                        acc3 += @as(i128, row_a[s + 3]) * @as(i128, col_b[s + 3]);
                    }
                    var sum: i128 = acc0 + acc1 + acc2 + acc3;
                    while (s < k_len) : (s += 1) {
                        sum += @as(i128, row_a[s]) * @as(i128, col_b[s]);
                    }
                    if (sum != 0) try row_out[j].setInt(alloc, sum);
                }
            }
            return out;
        }

        // Fast Path 2: multi-mod CRT via fast delayed-u128 MatMod.mul for big-int matrices.
        if (m >= 12 and k_len >= 12 and n >= 12) {
            const needed_bits: usize = max_a_bits + max_b_bits + k_bits + 3;
            var a_p = try MatMod.initZero(alloc, Modulus.init(2) catch unreachable, m, k_len);
            defer a_p.deinit(alloc);
            var b_p = try MatMod.initZero(alloc, Modulus.init(2) catch unreachable, k_len, n);
            defer b_p.deinit(alloc);

            var m_acc = IntegerCoeff.one;
            defer m_acc.deinit(alloc);
            var p_iter = primes.CrtPrimeIter{};
            var t_int = IntegerCoeff.zero;
            defer t_int.deinit(alloc);

            while (m_acc.bitLen() <= needed_bits) {
                const p_val = p_iter.next();
                const mod = Modulus.init(p_val) catch unreachable;
                a_p.mod = mod;
                b_p.mod = mod;
                for (0..m * k_len) |idx| a_p.data[idx] = mod.fromInteger(&self.data[idx]);
                for (0..k_len * n) |idx| b_p.data[idx] = mod.fromInteger(&other.data[idx]);
                var c_p = a_p.mul(alloc, &b_p) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => unreachable,
                };
                defer c_p.deinit(alloc);

                if (m_acc.isOne()) {
                    for (0..m * n) |idx| try out.data[idx].setU64(alloc, c_p.data[idx]);
                    try m_acc.setU64(alloc, p_val);
                } else {
                    const inv_m = mod.inv(mod.fromInteger(&m_acc)) catch unreachable;
                    const inv_m_p = mod.initPrecon(inv_m);
                    for (0..m * n) |idx| {
                        const cur_p = mod.fromInteger(&out.data[idx]);
                        const k_p = mod.mulPrecon(mod.sub(c_p.data[idx], cur_p), inv_m_p);
                        if (k_p != 0) {
                            try t_int.setU64(alloc, k_p);
                            try out.data[idx].addMul(alloc, &m_acc, &t_int);
                        }
                    }
                    try t_int.setU64(alloc, p_val);
                    try m_acc.mul(alloc, &m_acc, &t_int);
                }
            }
            var half_m = IntegerCoeff.zero;
            defer half_m.deinit(alloc);
            try half_m.shiftRightFloor(alloc, &m_acc, 1);
            for (out.data) |*v| {
                if (v.order(&half_m) == .gt) try v.sub(alloc, v, &m_acc);
            }
            return out;
        }

        for (0..m) |i| {
            for (0..k_len) |k| {
                const aik = &self.data[i * k_len + k];
                if (aik.isZero()) continue;
                for (0..n) |j| {
                    const bkj = &other.data[k * n + j];
                    if (bkj.isZero()) continue;
                    try out.data[i * n + j].addMul(alloc, aik, bkj);
                }
            }
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Fraction-free Bareiss Elimination: det, rref, rank, nullspace
    // -------------------------------------------------------------------------

    /// Modular CRT determinant for `n >= 10`: computes `det(A mod p_k)` over precomputed 60-bit primes
    /// in pure `u64` arithmetic until `prod(p_k) > 2 * HadamardBound(A)`.
    fn detModularCrt(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        const n = self.rows;
        // Compute tight Hadamard bound: |det(A)| <= sqrt(prod_i sum_j A[i,j]^2).
        var all_small = true;
        var max_bits: usize = 0;
        for (self.data) |*v| {
            if (!v.isSmall()) all_small = false;
            const bl = v.bitLen();
            if (bl > max_bits) max_bits = bl;
        }
        const n_bits: usize = if (n <= 1) 1 else (64 - @as(usize, @clz(@as(u64, n))));
        var sum_row_sq_bits: usize = 0;

        if (all_small and 2 * max_bits + n_bits <= 126) {
            for (0..n) |i| {
                var rs: u128 = 0;
                const row_off = i * n;
                for (0..n) |j| {
                    const av: u128 = @abs(self.data[row_off + j].smallVal());
                    rs += av * av;
                }
                if (rs == 0) return .zero;
                sum_row_sq_bits += 128 - @as(usize, @clz(rs));
            }
        } else {
            var sq = IntegerCoeff.zero;
            defer sq.deinit(alloc);
            var row_sum = IntegerCoeff.zero;
            defer row_sum.deinit(alloc);
            for (0..n) |i| {
                try row_sum.setI64(alloc, 0);
                for (0..n) |j| {
                    const aij = &self.data[i * n + j];
                    if (aij.isZero()) continue;
                    try sq.mul(alloc, aij, aij);
                    try row_sum.add(alloc, &row_sum, &sq);
                }
                if (row_sum.isZero()) return .zero;
                sum_row_sq_bits += row_sum.bitLen();
            }
        }
        // prod(p_k) must strictly exceed 2 * |det(A)| < 2^((sum_row_sq_bits + 1) / 2 + 2).
        const needed_bits: usize = (sum_row_sq_bits + 1) / 2 + 3;

        var m_acc = IntegerCoeff.one;
        defer m_acc.deinit(alloc);
        var det_acc = IntegerCoeff.zero;
        errdefer det_acc.deinit(alloc);

        var mat_p = try MatMod.initZero(alloc, Modulus.init(2) catch unreachable, n, n);
        defer mat_p.deinit(alloc);

        var p_iter = primes.CrtPrimeIter{};
        var t_int = IntegerCoeff.zero;
        defer t_int.deinit(alloc);

        while (m_acc.bitLen() <= needed_bits) {
            const p_val = p_iter.next();
            const mod = Modulus.init(p_val) catch unreachable;
            mat_p.mod = mod;
            for (0..n * n) |idx| {
                mat_p.data[idx] = mod.fromInteger(&self.data[idx]);
            }
            const d_p = mat_p.det(alloc) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };

            if (m_acc.isOne()) {
                try det_acc.setU64(alloc, d_p);
                try m_acc.setU64(alloc, p_val);
            } else {
                const det_mod_p = mod.fromInteger(&det_acc);
                const m_mod_p = mod.fromInteger(&m_acc);
                const inv_m = mod.inv(m_mod_p) catch unreachable;
                const k_p = mod.mul(mod.sub(d_p, det_mod_p), inv_m);
                if (k_p != 0) {
                    try t_int.setU64(alloc, k_p);
                    try det_acc.addMul(alloc, &m_acc, &t_int);
                }
                try t_int.setU64(alloc, p_val);
                try m_acc.mul(alloc, &m_acc, &t_int);
            }
        }

        // Symmetric reduction into (-m_acc/2, m_acc/2].
        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        try half_m.shiftRightFloor(alloc, &m_acc, 1);
        if (det_acc.order(&half_m) == .gt) {
            try det_acc.sub(alloc, &det_acc, &m_acc);
        }
        return det_acc;
    }

    /// Exact determinant via Bareiss elimination (`n < 10`) or modular CRT (`n >= 10`).
    pub fn det(self: *const Integer, alloc: Allocator) Error!IntegerCoeff {
        if (self.rows != self.cols) return error.NotSquare;
        const n = self.rows;
        if (n == 0) return .one;
        if (n >= 10) return self.detModularCrt(alloc);

        var mat = try self.clone(alloc);
        defer mat.deinit(alloc);

        var prev_piv = IntegerCoeff.one;
        defer prev_piv.deinit(alloc);
        var neg_sign = false;
        var tmp = IntegerCoeff.zero;
        defer tmp.deinit(alloc);

        for (0..n) |k| {
            var found: ?usize = null;
            for (k..n) |r| {
                if (!mat.data[r * n + k].isZero()) {
                    found = r;
                    break;
                }
            }
            const p = found orelse return .zero;
            if (p != k) {
                for (k..n) |j| IntegerCoeff.swap(&mat.data[k * n + j], &mat.data[p * n + j]);
                neg_sign = !neg_sign;
            }
            const piv = &mat.data[k * n + k];
            for (k + 1..n) |i| {
                const mik = &mat.data[i * n + k];
                for (k + 1..n) |j| {
                    try tmp.mul(alloc, piv, &mat.data[i * n + j]);
                    try tmp.subMul(alloc, mik, &mat.data[k * n + j]);
                    mat.data[i * n + j].divExact(alloc, &tmp, &prev_piv) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.DivisionByZero => unreachable,
                    };
                }
                mat.data[i * n + k].deinit(alloc);
                mat.data[i * n + k] = .zero;
            }
            try prev_piv.set(alloc, piv);
        }

        var d = try mat.data[(n - 1) * n + (n - 1)].clone(alloc);
        errdefer d.deinit(alloc);
        if (neg_sign) try d.negate(alloc);
        return d;
    }

    /// Fast modular-pivot + Dixon p-adic RREF with exact integer verification.
    /// Returns `null` if the chosen prime drops rank or Dixon fails (caller falls back to Bareiss).
    fn tryRrefModularDixon(self: *const Integer, alloc: Allocator) Allocator.Error!?RrefResult {
        const m = self.rows;
        const ncols = self.cols;
        var p_iter = primes.CrtPrimeIter{};
        const p_val = p_iter.next();
        const mod = Modulus.init(p_val) catch unreachable;

        // Gaussian elimination mod p tracking BOTH pivot columns and original pivot row indices.
        const mat_p = try alloc.alloc(u64, m * ncols);
        defer alloc.free(mat_p);
        for (0..m * ncols) |idx| mat_p[idx] = mod.fromInteger(&self.data[idx]);

        const row_perm = try alloc.alloc(usize, m);
        defer alloc.free(row_perm);
        for (0..m) |r| row_perm[r] = r;

        var piv_cols: std.ArrayList(usize) = .empty;
        defer piv_cols.deinit(alloc);

        var piv_row: usize = 0;
        for (0..ncols) |col| {
            if (piv_row >= m) break;
            var found: ?usize = null;
            for (piv_row..m) |r| {
                if (mat_p[r * ncols + col] != 0) {
                    found = r;
                    break;
                }
            }
            const r_idx = found orelse continue;
            if (r_idx != piv_row) {
                for (col..ncols) |j| std.mem.swap(u64, &mat_p[piv_row * ncols + j], &mat_p[r_idx * ncols + j]);
                std.mem.swap(usize, &row_perm[piv_row], &row_perm[r_idx]);
            }
            const piv_val = mat_p[piv_row * ncols + col];
            const piv_inv = mod.inv(piv_val) catch return null;
            const row_p = mat_p[piv_row * ncols .. (piv_row + 1) * ncols];
            for (piv_row + 1..m) |i| {
                const row_i = mat_p[i * ncols .. (i + 1) * ncols];
                const factor_raw = row_i[col];
                if (factor_raw == 0) continue;
                const factor_p = mod.initPrecon(mod.mul(factor_raw, piv_inv));
                row_i[col] = 0;
                for (col + 1..ncols) |j| {
                    row_i[j] = mod.sub(row_i[j], mod.mulPrecon(row_p[j], factor_p));
                }
            }
            try piv_cols.append(alloc, col);
            piv_row += 1;
        }

        const rk = piv_row;
        if (rk == 0) {
            if (!self.isZero()) return null;
            return .{
                .num = try initZero(alloc, m, ncols),
                .den = .one,
                .pivots = &.{},
                .rank = 0,
            };
        }

        // If rank == cols (zero free columns), the RREF is provably [I_rk; 0] with den == 1!
        if (rk == ncols) {
            var out_mat = try initZero(alloc, m, ncols);
            errdefer out_mat.deinit(alloc);
            for (0..rk) |t| out_mat.data[t * ncols + piv_cols.items[t]] = .one;
            const piv_slice = try piv_cols.toOwnedSlice(alloc);
            return .{ .num = out_mat, .den = .one, .pivots = piv_slice, .rank = rk };
        }

        const is_piv_col = try alloc.alloc(bool, ncols);
        defer alloc.free(is_piv_col);
        @memset(is_piv_col, false);
        for (piv_cols.items) |c| is_piv_col[c] = true;

        const free_cols = try alloc.alloc(usize, ncols - rk);
        defer alloc.free(free_cols);
        var f_idx: usize = 0;
        for (0..ncols) |c| {
            if (!is_piv_col[c]) {
                free_cols[f_idx] = c;
                f_idx += 1;
            }
        }
        const n_free = free_cols.len;

        // Extract nonsingular `rk x rk` pivot submatrix A_sub and `rk x n_free` RHS B_sub.
        var a_sub = try initZero(alloc, rk, rk);
        defer a_sub.deinit(alloc);
        var b_sub = try initZero(alloc, rk, n_free);
        defer b_sub.deinit(alloc);
        for (0..rk) |r| {
            const orig_r = row_perm[r];
            for (0..rk) |c| {
                a_sub.data[r * rk + c] = try self.data[orig_r * ncols + piv_cols.items[c]].clone(alloc);
            }
            for (0..n_free) |j| {
                b_sub.data[r * n_free + j] = try self.data[orig_r * ncols + free_cols[j]].clone(alloc);
            }
        }

        // Solve A_sub * X = B_sub via Dixon p-adic lifting (returns exact verified N / d).
        const MatRat = @import("Rational.zig").Rational;
        var sol_rat = (try MatRat.trySolveDixon(alloc, &a_sub, &b_sub)) orelse return null;
        defer sol_rat.deinit(alloc);

        // Verify reduced echelon shape over Q: an unlucky prime can annihilate an earlier column
        // and shift pivots right, leaving nonzero entries strictly left of a pivot.
        for (0..rk) |r| {
            const pc = piv_cols.items[r];
            for (0..n_free) |j| {
                if (free_cols[j] >= pc) break;
                if (!sol_rat.num.data[r * n_free + j].isZero()) return null;
            }
        }

        // If rank < rows, verify every non-pivot row lies in the row space of the pivot rows:
        // sum_{s=0}^{rk-1} A[orig_i, piv_cols[s]] * N[s, j] == d * A[orig_i, free_cols[j]].
        if (rk < m) {
            var lhs = IntegerCoeff.zero;
            defer lhs.deinit(alloc);
            var rhs = IntegerCoeff.zero;
            defer rhs.deinit(alloc);
            for (rk..m) |r| {
                const orig_r = row_perm[r];
                for (0..n_free) |j| {
                    try lhs.setI64(alloc, 0);
                    for (0..rk) |s| {
                        const a_is = &self.data[orig_r * ncols + piv_cols.items[s]];
                        const n_sj = &sol_rat.num.data[s * n_free + j];
                        if (!a_is.isZero() and !n_sj.isZero()) {
                            try lhs.addMul(alloc, a_is, n_sj);
                        }
                    }
                    try rhs.mul(alloc, &sol_rat.den, &self.data[orig_r * ncols + free_cols[j]]);
                    if (!lhs.eql(&rhs)) return null;
                }
            }
        }

        // Assemble canonical RREF matrix (already canonical because gcd(content(N), d) == 1 and pivots == d).
        var out_mat = try initZero(alloc, m, ncols);
        errdefer out_mat.deinit(alloc);
        for (0..rk) |r| {
            out_mat.data[r * ncols + piv_cols.items[r]] = try sol_rat.den.clone(alloc);
            for (0..n_free) |j| {
                out_mat.data[r * ncols + free_cols[j]] = try sol_rat.num.data[r * n_free + j].clone(alloc);
            }
        }
        var den_out = try sol_rat.den.clone(alloc);
        errdefer den_out.deinit(alloc);
        const piv_slice = try piv_cols.toOwnedSlice(alloc);
        return .{
            .num = out_mat,
            .den = den_out,
            .pivots = piv_slice,
            .rank = rk,
        };
    }

    /// Fraction-free RREF (`num / den` is exact RREF over `Q`): uses modular-pivot + Dixon lifting
    /// for `min(rows, cols) >= 6` with exact verification and Bareiss fallback.
    pub fn rref(self: *const Integer, alloc: Allocator) Allocator.Error!RrefResult {
        if (@min(self.rows, self.cols) >= 6) {
            if (try self.tryRrefModularDixon(alloc)) |res| return res;
        }

        var mat = try self.clone(alloc);
        errdefer mat.deinit(alloc);
        var pivots: std.ArrayList(usize) = .empty;
        errdefer pivots.deinit(alloc);
        var free_cols: std.ArrayList(usize) = .empty;
        defer free_cols.deinit(alloc);

        var prev_piv = IntegerCoeff.one;
        defer prev_piv.deinit(alloc);
        var tmp = IntegerCoeff.zero;
        defer tmp.deinit(alloc);
        var piv = IntegerCoeff.zero;
        defer piv.deinit(alloc);
        var mik = IntegerCoeff.zero;
        defer mik.deinit(alloc);

        var piv_row: usize = 0;
        for (0..self.cols) |col| {
            if (piv_row >= self.rows) break;
            var found: ?usize = null;
            for (piv_row..self.rows) |r| {
                if (!mat.data[r * self.cols + col].isZero()) {
                    found = r;
                    break;
                }
            }
            const r_idx = found orelse {
                try free_cols.append(alloc, col);
                continue;
            };
            if (r_idx != piv_row) {
                for (col..self.cols) |j| {
                    IntegerCoeff.swap(&mat.data[piv_row * self.cols + j], &mat.data[r_idx * self.cols + j]);
                }
            }
            try piv.set(alloc, &mat.data[piv_row * self.cols + col]);

            // Update existing pivot diagonals `mat[r, pivots[r]] = piv` and rescale earlier free
            // columns `j < col` in rows above `piv_row` (where row `piv_row` is zero).
            for (pivots.items, 0..) |pc, r| {
                try mat.data[r * self.cols + pc].set(alloc, &piv);
            }
            if (free_cols.items.len > 0 and !piv.eql(&prev_piv)) {
                for (0..piv_row) |i| {
                    for (free_cols.items) |fc| {
                        const cell = &mat.data[i * self.cols + fc];
                        if (cell.isZero()) continue;
                        try tmp.mul(alloc, &piv, cell);
                        cell.divExact(alloc, &tmp, &prev_piv) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.DivisionByZero => unreachable,
                        };
                    }
                }
            }
            for (0..self.rows) |i| {
                if (i == piv_row) continue;
                try mik.set(alloc, &mat.data[i * self.cols + col]);
                const mik_zero = mik.isZero();
                for (col + 1..self.cols) |j| {
                    const cell = &mat.data[i * self.cols + j];
                    if (mik_zero and cell.isZero()) continue;
                    try tmp.mul(alloc, &piv, cell);
                    if (!mik_zero) {
                        const pj = &mat.data[piv_row * self.cols + j];
                        if (!pj.isZero()) try tmp.subMul(alloc, &mik, pj);
                    }
                    cell.divExact(alloc, &tmp, &prev_piv) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.DivisionByZero => unreachable,
                    };
                }
                mat.data[i * self.cols + col].deinit(alloc);
                mat.data[i * self.cols + col] = .zero;
            }
            try prev_piv.set(alloc, &piv);
            try pivots.append(alloc, col);
            piv_row += 1;
        }

        var den = try prev_piv.clone(alloc);
        errdefer den.deinit(alloc);
        if (den.isNegative()) {
            try den.negate(alloc);
            for (mat.data) |*v| try v.negate(alloc);
        }

        // Canonicalize shared denominator with matrix content.
        if (piv_row == 0) {
            den.deinit(alloc);
            den = .one;
        } else if (!den.isOne()) {
            var c = try mat.content(alloc);
            defer c.deinit(alloc);
            var g = IntegerCoeff.zero;
            defer g.deinit(alloc);
            try g.gcd(alloc, &c, &den);
            if (!g.isOne()) {
                for (mat.data) |*v| {
                    v.divExact(alloc, v, &g) catch unreachable;
                }
                den.divExact(alloc, &den, &g) catch unreachable;
            }
        }

        const piv_slice = try pivots.toOwnedSlice(alloc);
        return .{
            .num = mat,
            .den = den,
            .pivots = piv_slice,
            .rank = piv_row,
        };
    }

    pub fn rank(self: *const Integer, alloc: Allocator) Allocator.Error!usize {
        var rr = try self.rref(alloc);
        defer rr.deinit(alloc);
        return rr.rank;
    }

    /// Primitive integer nullspace basis (`cols x (cols - rank)` matrix whose columns span `ker(self)`).
    pub fn nullspace(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        var rr = try self.rref(alloc);
        defer rr.deinit(alloc);
        const nullity = self.cols - rr.rank;
        var basis = try initZero(alloc, self.cols, nullity);
        if (nullity == 0) return basis;
        errdefer basis.deinit(alloc);

        const is_piv = try alloc.alloc(bool, self.cols);
        defer alloc.free(is_piv);
        @memset(is_piv, false);
        for (rr.pivots) |p| is_piv[p] = true;

        var free_idx: usize = 0;
        var col_gcd = IntegerCoeff.zero;
        defer col_gcd.deinit(alloc);

        for (0..self.cols) |c| {
            if (is_piv[c]) continue;
            try basis.data[c * nullity + free_idx].set(alloc, &rr.den);
            try col_gcd.set(alloc, &rr.den);
            for (rr.pivots, 0..) |p, r| {
                const entry = &rr.num.data[r * self.cols + c];
                if (!entry.isZero()) {
                    try basis.data[p * nullity + free_idx].neg(alloc, entry);
                    try col_gcd.gcd(alloc, &col_gcd, entry);
                }
            }
            if (!col_gcd.isOne()) {
                for (0..self.cols) |row| {
                    const cell = &basis.data[row * nullity + free_idx];
                    if (!cell.isZero()) cell.divExact(alloc, cell, &col_gcd) catch unreachable;
                }
            }
            free_idx += 1;
        }
        return basis;
    }

    /// Modular CRT characteristic polynomial for `n >= 6`: runs `O(n^3)` Hessenberg `MatMod.charPoly`
    /// over precomputed 60-bit primes until `prod(p_k) > 2 * HadamardCharPolyBound(A)`.
    fn charPolyModularCrt(self: *const Integer, alloc: Allocator) Allocator.Error!PolyInt {
        const n = self.rows;
        // Provable Hadamard coefficient bound on det(x*I - A):
        // |c_{n-r}| <= binom(n, r) * prod_i max(1, ||row_i||_2) <= 2^n * sqrt(prod_i max(1, sum_j A[i,j]^2)).
        var all_small = true;
        var max_bits: usize = 0;
        for (self.data) |*v| {
            if (!v.isSmall()) all_small = false;
            const bl = v.bitLen();
            if (bl > max_bits) max_bits = bl;
        }
        const n_bits: usize = if (n <= 1) 1 else (64 - @as(usize, @clz(@as(u64, n))));
        var sum_row_sq_bits: usize = 0;

        if (all_small and 2 * max_bits + n_bits <= 126) {
            for (0..n) |i| {
                var rs: u128 = 0;
                const row_off = i * n;
                for (0..n) |j| {
                    const av: u128 = @abs(self.data[row_off + j].smallVal());
                    rs += av * av;
                }
                if (rs > 1) sum_row_sq_bits += 128 - @as(usize, @clz(rs));
            }
        } else {
            var sq = IntegerCoeff.zero;
            defer sq.deinit(alloc);
            var row_sum = IntegerCoeff.zero;
            defer row_sum.deinit(alloc);
            for (0..n) |i| {
                try row_sum.setI64(alloc, 0);
                for (0..n) |j| {
                    const aij = &self.data[i * n + j];
                    if (aij.isZero()) continue;
                    try sq.mul(alloc, aij, aij);
                    try row_sum.add(alloc, &row_sum, &sq);
                }
                if (!row_sum.isZero()) sum_row_sq_bits += row_sum.bitLen();
            }
        }
        const needed_bits: usize = n + (sum_row_sq_bits + 1) / 2 + 4;

        const acc = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(acc, .zero);
        defer {
            for (acc) |*v| v.deinit(alloc);
            alloc.free(acc);
        }
        acc[n] = .one;

        var mat_p = try MatMod.initZero(alloc, Modulus.init(2) catch unreachable, n, n);
        defer mat_p.deinit(alloc);

        var m_acc = IntegerCoeff.one;
        defer m_acc.deinit(alloc);
        var p_iter = primes.CrtPrimeIter{};
        var t_int = IntegerCoeff.zero;
        defer t_int.deinit(alloc);

        while (m_acc.bitLen() <= needed_bits) {
            const p_val = p_iter.next();
            const mod = Modulus.init(p_val) catch unreachable;
            mat_p.mod = mod;
            for (0..n * n) |idx| mat_p.data[idx] = mod.fromInteger(&self.data[idx]);
            var cp_p = mat_p.charPoly(alloc) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            defer cp_p.deinit(alloc);

            if (m_acc.isOne()) {
                for (0..n) |i| try acc[i].setU64(alloc, cp_p.coeff(i));
                try m_acc.setU64(alloc, p_val);
            } else {
                const inv_m = mod.inv(mod.fromInteger(&m_acc)) catch unreachable;
                const inv_m_p = mod.initPrecon(inv_m);
                for (0..n) |i| {
                    const cur_p = mod.fromInteger(&acc[i]);
                    const k_p = mod.mulPrecon(mod.sub(cp_p.coeff(i), cur_p), inv_m_p);
                    if (k_p != 0) {
                        try t_int.setU64(alloc, k_p);
                        try acc[i].addMul(alloc, &m_acc, &t_int);
                    }
                }
                try t_int.setU64(alloc, p_val);
                try m_acc.mul(alloc, &m_acc, &t_int);
            }
        }

        var half_m = IntegerCoeff.zero;
        defer half_m.deinit(alloc);
        try half_m.shiftRightFloor(alloc, &m_acc, 1);
        for (0..n) |i| {
            if (acc[i].order(&half_m) == .gt) try acc[i].sub(alloc, &acc[i], &m_acc);
        }
        return PolyInt.fromSlice(alloc, acc);
    }

    /// Exact characteristic polynomial `det(x * I - self)`: modular CRT Hessenberg (`n >= 6`)
    /// or division-free Berkowitz (`n < 6`).
    pub fn charPoly(self: *const Integer, alloc: Allocator) Error!PolyInt {
        if (self.rows != self.cols) return error.NotSquare;
        const n = self.rows;
        if (n == 0) return PolyInt.fromI64(alloc, 1);
        if (n >= 6) return self.charPolyModularCrt(alloc);

        const p = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(p, .zero);
        defer {
            for (p) |*v| v.deinit(alloc);
            alloc.free(p);
        }
        const next_p = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(next_p, .zero);
        defer {
            for (next_p) |*v| v.deinit(alloc);
            alloc.free(next_p);
        }
        const toeplitz = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(toeplitz, .zero);
        defer {
            for (toeplitz) |*v| v.deinit(alloc);
            alloc.free(toeplitz);
        }
        const v_cur = try alloc.alloc(IntegerCoeff, n);
        @memset(v_cur, .zero);
        defer {
            for (v_cur) |*v| v.deinit(alloc);
            alloc.free(v_cur);
        }
        const v_next = try alloc.alloc(IntegerCoeff, n);
        @memset(v_next, .zero);
        defer {
            for (v_next) |*v| v.deinit(alloc);
            alloc.free(v_next);
        }

        p[0] = .one;
        try p[1].neg(alloc, &self.data[(n - 1) * n + (n - 1)]);
        var cur_deg: usize = 1;

        var step: usize = n - 1;
        while (step > 0) {
            step -= 1;
            const m = cur_deg + 1;
            try toeplitz[0].set(alloc, &IntegerCoeff.one);
            try toeplitz[1].neg(alloc, &self.data[step * n + step]);

            for (0..cur_deg) |i| {
                try v_cur[i].set(alloc, &self.data[(step + 1 + i) * n + step]);
            }

            var dot = IntegerCoeff.zero;
            defer dot.deinit(alloc);

            for (2..m + 1) |k| {
                dot.deinit(alloc);
                dot = .zero;
                for (0..cur_deg) |j| {
                    try dot.addMul(alloc, &self.data[step * n + (step + 1 + j)], &v_cur[j]);
                }
                try toeplitz[k].neg(alloc, &dot);

                if (k < m) {
                    for (0..cur_deg) |i| {
                        v_next[i].deinit(alloc);
                        v_next[i] = .zero;
                        for (0..cur_deg) |j| {
                            try v_next[i].addMul(alloc, &self.data[(step + 1 + i) * n + (step + 1 + j)], &v_cur[j]);
                        }
                    }
                    for (0..cur_deg) |i| try v_cur[i].set(alloc, &v_next[i]);
                }
            }

            for (0..m + 1) |i| {
                next_p[i].deinit(alloc);
                next_p[i] = .zero;
                const j_max = @min(i, cur_deg);
                for (0..j_max + 1) |j| {
                    try next_p[i].addMul(alloc, &toeplitz[i - j], &p[j]);
                }
            }
            for (0..m + 1) |i| try p[i].set(alloc, &next_p[i]);
            cur_deg = m;
        }

        const out_coeffs = try alloc.alloc(IntegerCoeff, n + 1);
        @memset(out_coeffs, .zero);
        defer {
            for (out_coeffs) |*v| v.deinit(alloc);
            alloc.free(out_coeffs);
        }
        for (0..n + 1) |i| out_coeffs[i] = try p[n - i].clone(alloc);
        return PolyInt.fromSlice(alloc, out_coeffs);
    }
};
