// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sparse multivariate polynomials over `Z` (`chert.multivariate.Integer`).
//!
//! ## Algorithms & Representation
//! - Positional variables `0 .. nvars - 1` (no symbol strings in `chert`).
//! - Strictly descending sorted sparse terms under `order` (`lex`, `deglex`, `degrevlex`)
//!   with auto-widening packed exponent storage (`bits8`..`bits64`).
//! - Multiplication & exact division: Monagan–Pearce binary-heap sparse algorithms.
//! - GCD: monomial extraction + Char–Geddes–Gonnet heuristic GCD (`gcdheu`) with exact
//!   trial-division verification and guaranteed recursive subresultant PRS fallback.
//! - Square-free decomposition: Musser/Yun algorithm via `gcd(f, df/dx_0, ..., df/dx_{n-1})`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const IntegerCoeff = @import("../Integer.zig").Integer;
const PolyInt = @import("../polynomial/Integer.zig").Integer;
const ord = @import("order.zig");

pub const MonomialOrder = ord.MonomialOrder;
pub const ExpWidth = ord.ExpWidth;

/// Sparse multivariate polynomial over `Z` (`chert.multivariate.Integer`).
pub const Integer = struct {
    nvars: u32,
    order: MonomialOrder = .degrevlex,
    exp_width: ExpWidth = .bits8,
    coeffs: []IntegerCoeff = &.{},
    exps: []u8 = &.{},

    pub const Error = Allocator.Error || error{
        RingMismatch,
        InvalidVariable,
        DivisionByZero,
        NonExactDivision,
        ExponentOverflow,
        LengthMismatch,
    };

    pub const PrimitiveResult = struct {
        content: IntegerCoeff,
        prim: Integer,

        pub fn deinit(self: *PrimitiveResult, alloc: Allocator) void {
            self.content.deinit(alloc);
            self.prim.deinit(alloc);
        }
    };

    pub const Factor = struct {
        poly: Integer,
        exp: u32,
    };

    pub const Factorization = struct {
        content: IntegerCoeff,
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

    pub fn initZero(nvars: u32, order: MonomialOrder) Integer {
        return .{
            .nvars = nvars,
            .order = order,
            .exp_width = .bits8,
            .coeffs = &.{},
            .exps = &.{},
        };
    }

    pub fn deinit(self: *Integer, alloc: Allocator) void {
        for (self.coeffs) |*c| c.deinit(alloc);
        if (self.coeffs.len > 0) alloc.free(self.coeffs);
        if (self.exps.len > 0) alloc.free(self.exps);
        self.coeffs = &.{};
        self.exps = &.{};
        self.exp_width = .bits8;
    }

    fn freeCoeffSlice(alloc: Allocator, slice: []IntegerCoeff) void {
        for (slice) |*c| c.deinit(alloc);
        if (slice.len > 0) alloc.free(slice);
    }

    pub fn clone(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| c_buf[i] = try c.clone(alloc);

        const e_buf: []u8 = if (self.exps.len > 0) try alloc.dupe(u8, self.exps) else &.{};
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = self.exp_width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    pub fn fromConstant(alloc: Allocator, nvars: u32, order: MonomialOrder, c: *const IntegerCoeff) Allocator.Error!Integer {
        if (c.isZero()) return initZero(nvars, order);
        const c_buf = try alloc.alloc(IntegerCoeff, 1);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        c_buf[0] = try c.clone(alloc);

        const e_len = @as(usize, nvars);
        const e_buf: []u8 = if (e_len > 0) try alloc.alloc(u8, e_len) else &.{};
        if (e_len > 0) @memset(e_buf, 0);
        return .{
            .nvars = nvars,
            .order = order,
            .exp_width = .bits8,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    pub fn fromI64(alloc: Allocator, nvars: u32, order: MonomialOrder, c: i64) Allocator.Error!Integer {
        var ci = try IntegerCoeff.initI64(alloc, c);
        defer ci.deinit(alloc);
        return fromConstant(alloc, nvars, order, &ci);
    }

    pub fn fromVariable(alloc: Allocator, nvars: u32, order: MonomialOrder, var_idx: u32) Error!Integer {
        if (var_idx >= nvars) return error.InvalidVariable;
        const c_buf = try alloc.alloc(IntegerCoeff, 1);
        c_buf[0] = .one;
        errdefer alloc.free(c_buf);

        const e_buf = try alloc.alloc(u8, nvars);
        @memset(e_buf, 0);
        e_buf[var_idx] = 1;
        return .{
            .nvars = nvars,
            .order = order,
            .exp_width = .bits8,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    /// Construct canonical polynomial from unsorted/possibly-duplicate terms:
    /// `exps_flat` has length `coeffs_in.len * nvars` (row-major).
    pub fn fromTerms(
        alloc: Allocator,
        nvars: u32,
        order: MonomialOrder,
        coeffs_in: []const IntegerCoeff,
        exps_flat: []const u64,
    ) Error!Integer {
        const nv: usize = nvars;
        if (exps_flat.len != coeffs_in.len * nv) return error.LengthMismatch;
        if (coeffs_in.len == 0) return initZero(nvars, order);

        const n = coeffs_in.len;
        const idxs = try alloc.alloc(usize, n);
        defer alloc.free(idxs);
        for (0..n) |i| idxs[i] = i;

        const SortCtx = struct {
            exps: []const u64,
            nv: usize,
            order: MonomialOrder,

            fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                const ea = ctx.exps[a * ctx.nv .. (a + 1) * ctx.nv];
                const eb = ctx.exps[b * ctx.nv .. (b + 1) * ctx.nv];
                return ord.compareU64(ea, eb, ctx.order) == .gt; // descending
            }
        };
        std.mem.sort(usize, idxs, SortCtx{ .exps = exps_flat, .nv = nv, .order = order }, SortCtx.lessThan);

        var max_exp: u64 = 0;
        for (exps_flat) |e| {
            if (e > max_exp) max_exp = e;
        }
        const width = ExpWidth.forMaxExp(max_exp);

        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        var out_exps: std.ArrayList(u8) = .empty;
        errdefer out_exps.deinit(alloc);

        var i: usize = 0;
        while (i < n) {
            const first = idxs[i];
            const first_exp = exps_flat[first * nv .. (first + 1) * nv];
            var acc = try coeffs_in[first].clone(alloc);
            defer acc.deinit(alloc);
            i += 1;
            while (i < n) {
                const cur = idxs[i];
                const cur_exp = exps_flat[cur * nv .. (cur + 1) * nv];
                if (ord.compareU64(first_exp, cur_exp, order) != .eq) break;
                try acc.add(alloc, &acc, &coeffs_in[cur]);
                i += 1;
            }
            if (!acc.isZero()) {
                const term_idx = out_coeffs.items.len;
                try out_coeffs.append(alloc, acc);
                acc = .zero;
                if (nv > 0) {
                    const stride = nv * width.byteSize();
                    try out_exps.resize(alloc, (term_idx + 1) * stride);
                    for (0..nv) |v| {
                        ord.writeExp(out_exps.items, width, nv, term_idx, v, first_exp[v]);
                    }
                }
            }
        }

        if (out_coeffs.items.len == 0) {
            out_coeffs.deinit(alloc);
            out_exps.deinit(alloc);
            return initZero(nvars, order);
        }

        const c_slice = try out_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try out_exps.toOwnedSlice(alloc);
        return .{
            .nvars = nvars,
            .order = order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    pub fn fromTermsI64(
        alloc: Allocator,
        nvars: u32,
        order: MonomialOrder,
        coeffs_i64: []const i64,
        exps_u32: []const u32,
    ) Error!Integer {
        const nv: usize = nvars;
        if (exps_u32.len != coeffs_i64.len * nv) return error.LengthMismatch;
        const c_buf = try alloc.alloc(IntegerCoeff, coeffs_i64.len);
        @memset(c_buf, .zero);
        defer freeCoeffSlice(alloc, c_buf);
        for (coeffs_i64, 0..) |v, i| c_buf[i] = try IntegerCoeff.initI64(alloc, v);

        const e_buf = try alloc.alloc(u64, exps_u32.len);
        defer alloc.free(e_buf);
        for (exps_u32, 0..) |e, i| e_buf[i] = e;

        return fromTerms(alloc, nvars, order, c_buf, e_buf);
    }

    // -------------------------------------------------------------------------
    // Queries & inspection
    // -------------------------------------------------------------------------

    pub inline fn len(self: Integer) usize {
        return self.coeffs.len;
    }

    pub inline fn isZero(self: Integer) bool {
        return self.coeffs.len == 0;
    }

    pub fn isConstant(self: *const Integer) bool {
        if (self.coeffs.len == 0) return true;
        if (self.coeffs.len > 1) return false;
        for (0..self.nvars) |v| {
            if (self.expAt(0, v) != 0) return false;
        }
        return true;
    }

    pub inline fn expAt(self: *const Integer, term_idx: usize, var_idx: usize) u64 {
        return ord.readExp(self.exps, self.exp_width, self.nvars, term_idx, var_idx);
    }

    pub inline fn leadingCoeff(self: *const Integer) *const IntegerCoeff {
        return if (self.coeffs.len == 0) &IntegerCoeff.zero else &self.coeffs[0];
    }

    pub fn degree(self: *const Integer, var_idx: u32) Error!?u64 {
        if (var_idx >= self.nvars) return error.InvalidVariable;
        if (self.coeffs.len == 0) return null;
        var max_d: u64 = 0;
        for (0..self.coeffs.len) |t| {
            const d = self.expAt(t, var_idx);
            if (d > max_d) max_d = d;
        }
        return max_d;
    }

    pub fn totalDegree(self: *const Integer) ?u64 {
        if (self.coeffs.len == 0) return null;
        var max_d: u64 = 0;
        for (0..self.coeffs.len) |t| {
            var s: u64 = 0;
            for (0..self.nvars) |v| s +|= self.expAt(t, v);
            if (s > max_d) max_d = s;
        }
        return max_d;
    }

    pub fn maxExponent(self: *const Integer) u64 {
        var m: u64 = 0;
        for (0..self.coeffs.len) |t| {
            for (0..self.nvars) |v| {
                const e = self.expAt(t, v);
                if (e > m) m = e;
            }
        }
        return m;
    }

    pub fn compareCanonical(self: *const Integer, other: *const Integer) std.math.Order {
        const td_a = self.totalDegree() orelse 0;
        const td_b = other.totalDegree() orelse 0;
        if (td_a != td_b) return std.math.order(td_a, td_b);
        if (self.coeffs.len != other.coeffs.len) return std.math.order(self.coeffs.len, other.coeffs.len);
        for (0..self.coeffs.len) |t| {
            for (0..self.nvars) |v| {
                const ea = self.expAt(t, v);
                const eb = other.expAt(t, v);
                if (ea != eb) return std.math.order(ea, eb);
            }
            const c_ord = self.coeffs[t].order(&other.coeffs[t]);
            if (c_ord != .eq) return c_ord;
        }
        return .eq;
    }

    pub fn eql(self: *const Integer, other: *const Integer) bool {
        if (self.nvars != other.nvars or self.order != other.order or self.coeffs.len != other.coeffs.len) {
            return false;
        }
        for (0..self.coeffs.len) |t| {
            if (!self.coeffs[t].eql(&other.coeffs[t])) return false;
            for (0..self.nvars) |v| {
                if (self.expAt(t, v) != other.expAt(t, v)) return false;
            }
        }
        return true;
    }

    fn checkRing(self: *const Integer, other: *const Integer) error{RingMismatch}!void {
        if (self.nvars != other.nvars or self.order != other.order) return error.RingMismatch;
    }

    // -------------------------------------------------------------------------
    // Basic arithmetic: neg, scale, divExactScalar, add, sub
    // -------------------------------------------------------------------------

    pub fn neg(self: *const Integer, alloc: Allocator) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| try c_buf[i].neg(alloc, c);
        const e_buf: []u8 = if (self.exps.len > 0) try alloc.dupe(u8, self.exps) else &.{};
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = self.exp_width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    pub fn scale(self: *const Integer, alloc: Allocator, scalar: *const IntegerCoeff) Allocator.Error!Integer {
        if (self.coeffs.len == 0 or scalar.isZero()) return initZero(self.nvars, self.order);
        if (scalar.isOne()) return self.clone(alloc);
        if (scalar.isNegOne()) return self.neg(alloc);
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| try c_buf[i].mul(alloc, c, scalar);
        const e_buf: []u8 = if (self.exps.len > 0) try alloc.dupe(u8, self.exps) else &.{};
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = self.exp_width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    pub fn divExactScalar(self: *const Integer, alloc: Allocator, d: *const IntegerCoeff) Error!Integer {
        if (d.isZero()) return error.DivisionByZero;
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);
        if (d.isOne()) return self.clone(alloc);
        if (d.isNegOne()) return self.neg(alloc);
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| try c_buf[i].divExactChecked(alloc, c, d);
        const e_buf: []u8 = if (self.exps.len > 0) try alloc.dupe(u8, self.exps) else &.{};
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = self.exp_width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    fn appendTermPacked(
        alloc: Allocator,
        out_coeffs: *std.ArrayList(IntegerCoeff),
        out_exps: *std.ArrayList(u8),
        width: ExpWidth,
        nvars: usize,
        coeff_val: *IntegerCoeff,
        src_exps: []const u8,
        src_width: ExpWidth,
        src_idx: usize,
    ) Allocator.Error!void {
        const t = out_coeffs.items.len;
        if (nvars > 0) {
            const stride = nvars * width.byteSize();
            try out_exps.resize(alloc, (t + 1) * stride);
            for (0..nvars) |v| {
                const e = ord.readExp(src_exps, src_width, nvars, src_idx, v);
                ord.writeExp(out_exps.items, width, nvars, t, v, e);
            }
        }
        try out_coeffs.append(alloc, coeff_val.*);
        coeff_val.* = .zero;
    }

    fn addSubImpl(self: *const Integer, alloc: Allocator, other: *const Integer, comptime is_sub: bool) Error!Integer {
        try self.checkRing(other);
        if (other.isZero()) return self.clone(alloc);
        if (self.isZero()) return if (is_sub) other.neg(alloc) else other.clone(alloc);

        const nv: usize = self.nvars;
        const width = ExpWidth.max(self.exp_width, other.exp_width);

        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        var out_exps: std.ArrayList(u8) = .empty;
        errdefer out_exps.deinit(alloc);

        var i: usize = 0;
        var j: usize = 0;
        while (i < self.coeffs.len and j < other.coeffs.len) {
            const cmp = ord.comparePacked(
                self.exps,
                self.exp_width,
                i,
                other.exps,
                other.exp_width,
                j,
                nv,
                self.order,
            );
            switch (cmp) {
                .gt => {
                    var c = try self.coeffs[i].clone(alloc);
                    defer c.deinit(alloc);
                    try appendTermPacked(alloc, &out_coeffs, &out_exps, width, nv, &c, self.exps, self.exp_width, i);
                    i += 1;
                },
                .lt => {
                    var c = IntegerCoeff.zero;
                    defer c.deinit(alloc);
                    if (is_sub) {
                        try c.neg(alloc, &other.coeffs[j]);
                    } else {
                        try c.set(alloc, &other.coeffs[j]);
                    }
                    try appendTermPacked(alloc, &out_coeffs, &out_exps, width, nv, &c, other.exps, other.exp_width, j);
                    j += 1;
                },
                .eq => {
                    var c = IntegerCoeff.zero;
                    defer c.deinit(alloc);
                    if (is_sub) {
                        try c.sub(alloc, &self.coeffs[i], &other.coeffs[j]);
                    } else {
                        try c.add(alloc, &self.coeffs[i], &other.coeffs[j]);
                    }
                    if (!c.isZero()) {
                        try appendTermPacked(alloc, &out_coeffs, &out_exps, width, nv, &c, self.exps, self.exp_width, i);
                    }
                    i += 1;
                    j += 1;
                },
            }
        }
        while (i < self.coeffs.len) : (i += 1) {
            var c = try self.coeffs[i].clone(alloc);
            defer c.deinit(alloc);
            try appendTermPacked(alloc, &out_coeffs, &out_exps, width, nv, &c, self.exps, self.exp_width, i);
        }
        while (j < other.coeffs.len) : (j += 1) {
            var c = IntegerCoeff.zero;
            defer c.deinit(alloc);
            if (is_sub) {
                try c.neg(alloc, &other.coeffs[j]);
            } else {
                try c.set(alloc, &other.coeffs[j]);
            }
            try appendTermPacked(alloc, &out_coeffs, &out_exps, width, nv, &c, other.exps, other.exp_width, j);
        }

        if (out_coeffs.items.len == 0) {
            out_coeffs.deinit(alloc);
            out_exps.deinit(alloc);
            return initZero(self.nvars, self.order);
        }
        const c_slice = try out_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try out_exps.toOwnedSlice(alloc);
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    pub fn add(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        return self.addSubImpl(alloc, other, false);
    }

    pub fn sub(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        return self.addSubImpl(alloc, other, true);
    }

    // -------------------------------------------------------------------------
    // Packed 64-bit Monomial Key Helpers (Fast Path for mul & divExact)
    // -------------------------------------------------------------------------

    const PackedKeyInfo = struct {
        nv: usize,
        order: MonomialOrder,
        bits: u6,
        field_mask: u64,
        xor_mask: u64,
        guard_mask: u64,

        /// Return packed 64-bit key descriptor if all fields fit in `u64`, else `null`.
        fn init(nv: usize, order: MonomialOrder, max_val: u64, need_guard_bit: bool) ?PackedKeyInfo {
            if (nv == 0) return null;
            const n_fields: usize = if (order == .lex) nv else nv + 1;
            if (n_fields > 64) return null;
            const min_bits: usize = if (max_val == 0) 1 else (64 - @as(usize, @clz(max_val)));
            const req_bits: usize = min_bits + @intFromBool(need_guard_bit);
            const avail: usize = 64 / n_fields;
            if (avail < req_bits) return null;
            const bits_usize: usize = @min(avail, 63);
            if (bits_usize < req_bits) return null;
            const bits: u6 = @intCast(bits_usize);
            const field_mask: u64 = (@as(u64, 1) << bits) - 1;
            const xor_mask: u64 = if (order == .degrevlex)
                (@as(u64, 1) << @intCast(nv * bits_usize)) - 1
            else
                0;
            var guard_mask: u64 = 0;
            if (need_guard_bit) {
                for (0..n_fields) |f| {
                    guard_mask |= @as(u64, 1) << @intCast(f * bits_usize + (bits_usize - 1));
                }
            }
            return .{
                .nv = nv,
                .order = order,
                .bits = bits,
                .field_mask = field_mask,
                .xor_mask = xor_mask,
                .guard_mask = guard_mask,
            };
        }

        /// Pack term `t` of `poly` into additive raw `u64` form (`raw(a + b) == raw(a) + raw(b)`).
        inline fn packTerm(self: PackedKeyInfo, poly: *const Integer, t: usize) u64 {
            const b: usize = self.bits;
            switch (self.order) {
                .lex => {
                    var raw: u64 = 0;
                    for (0..self.nv) |v| {
                        raw = (raw << self.bits) | poly.expAt(t, v);
                    }
                    return raw;
                },
                .deglex => {
                    var tot: u64 = 0;
                    var raw: u64 = 0;
                    for (0..self.nv) |v| {
                        const e = poly.expAt(t, v);
                        tot += e;
                        raw = (raw << self.bits) | e;
                    }
                    return raw | (tot << @intCast(self.nv * b));
                },
                .degrevlex => {
                    var tot: u64 = 0;
                    var raw: u64 = 0;
                    var v: usize = self.nv;
                    while (v > 0) {
                        v -= 1;
                        const e = poly.expAt(t, v);
                        tot += e;
                        raw = (raw << self.bits) | e;
                    }
                    return raw | (tot << @intCast(self.nv * b));
                },
            }
        }

        /// Pack an explicit exponent slice `exps[0..nv]` and total degree `tot` into raw `u64` form.
        inline fn packSlice(self: PackedKeyInfo, exps: []const u64, tot: u64) u64 {
            const b: usize = self.bits;
            switch (self.order) {
                .lex => {
                    var raw: u64 = 0;
                    for (0..self.nv) |v| raw = (raw << self.bits) | exps[v];
                    return raw;
                },
                .deglex => {
                    var raw: u64 = 0;
                    for (0..self.nv) |v| raw = (raw << self.bits) | exps[v];
                    return raw | (tot << @intCast(self.nv * b));
                },
                .degrevlex => {
                    var raw: u64 = 0;
                    var v: usize = self.nv;
                    while (v > 0) {
                        v -= 1;
                        raw = (raw << self.bits) | exps[v];
                    }
                    return raw | (tot << @intCast(self.nv * b));
                },
            }
        }

        /// Convert raw additive key into comparable order key (`ordKey(x) > ordKey(y) <=> x > y`).
        inline fn toOrdKey(self: PackedKeyInfo, raw: u64) u64 {
            return raw ^ self.xor_mask;
        }

        /// Recover raw additive key from order key.
        inline fn fromOrdKey(self: PackedKeyInfo, ord_key: u64) u64 {
            return ord_key ^ self.xor_mask;
        }

        /// Unpack raw key directly into `out_buf` at term index `t` with width `width`.
        inline fn unpackToBuf(self: PackedKeyInfo, raw: u64, out_buf: []u8, width: ExpWidth, t: usize) void {
            const b: usize = self.bits;
            switch (self.order) {
                .lex, .deglex => {
                    for (0..self.nv) |v| {
                        const shift: u6 = @intCast((self.nv - 1 - v) * b);
                        const e = (raw >> shift) & self.field_mask;
                        ord.writeExp(out_buf, width, self.nv, t, v, e);
                    }
                },
                .degrevlex => {
                    for (0..self.nv) |v| {
                        const shift: u6 = @intCast(v * b);
                        const e = (raw >> shift) & self.field_mask;
                        ord.writeExp(out_buf, width, self.nv, t, v, e);
                    }
                },
            }
        }
    };

    const FastHeapNode = struct {
        key: u64,
        a_idx: u32,
        b_idx: u32,
    };

    inline fn fastHeapSiftDown(items: []FastHeapNode, start: usize, item: FastHeapNode) void {
        const len_h = items.len;
        var idx = start;
        while (true) {
            const l = 2 * idx + 1;
            if (l >= len_h) break;
            var best = l;
            const r = l + 1;
            if (r < len_h and items[r].key > items[l].key) best = r;
            if (items[best].key <= item.key) break;
            items[idx] = items[best];
            idx = best;
        }
        items[idx] = item;
    }

    inline fn fastHeapPush(heap: *std.ArrayList(FastHeapNode), alloc: Allocator, item: FastHeapNode) Allocator.Error!void {
        try heap.append(alloc, item);
        var idx = heap.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) >> 1;
            if (item.key > heap.items[parent].key) {
                heap.items[idx] = heap.items[parent];
                idx = parent;
            } else break;
        }
        heap.items[idx] = item;
    }

    /// Ultra-fast dense mixed-radix `i128` array accumulator multiplication when the monomial
    /// bounding box is compact (`grid_size <= 32768` and `grid_size <= 8 * m * n`).
    /// Emits terms in exact canonical `lex`, `deglex`, or `degrevlex` order with zero sorting.
    fn mulFastDenseI128(
        a: *const Integer,
        b: *const Integer,
        alloc: Allocator,
        width: ExpWidth,
        B: []const usize,
        grid_size: usize,
        max_tot: usize,
    ) Error!Integer {
        const m = a.coeffs.len;
        const n = b.coeffs.len;
        const nv: usize = a.nvars;
        const stride = nv * width.byteSize();

        var step: [16]usize = @splat(0);
        if (a.order == .degrevlex) {
            step[0] = 1;
            for (1..nv) |v| step[v] = step[v - 1] * B[v - 1];
        } else {
            step[nv - 1] = 1;
            var v: usize = nv - 1;
            while (v > 0) {
                v -= 1;
                step[v] = step[v + 1] * B[v + 1];
            }
        }

        const a_idx = try alloc.alloc(usize, m);
        defer alloc.free(a_idx);
        const a_c = try alloc.alloc(i64, m);
        defer alloc.free(a_c);
        for (0..m) |i| {
            var idx: usize = 0;
            for (0..nv) |v| idx += @as(usize, @intCast(a.expAt(i, v))) * step[v];
            a_idx[i] = idx;
            a_c[i] = a.coeffs[i].smallVal();
        }

        const b_idx = try alloc.alloc(usize, n);
        defer alloc.free(b_idx);
        const b_c = try alloc.alloc(i64, n);
        defer alloc.free(b_c);
        for (0..n) |j| {
            var idx: usize = 0;
            for (0..nv) |v| idx += @as(usize, @intCast(b.expAt(j, v))) * step[v];
            b_idx[j] = idx;
            b_c[j] = b.coeffs[j].smallVal();
        }

        const acc = try alloc.alloc(i128, grid_size);
        defer alloc.free(acc);
        @memset(acc, 0);

        for (0..m) |i| {
            const ai_c: i128 = a_c[i];
            const base = a_idx[i];
            for (0..n) |j| {
                acc[base + b_idx[j]] += ai_c * @as(i128, b_c[j]);
            }
        }

        if (a.order == .lex) {
            var nz_count: usize = 0;
            for (acc) |v| {
                if (v != 0) nz_count += 1;
            }
            if (nz_count == 0) return initZero(a.nvars, a.order);

            const c_buf = try alloc.alloc(IntegerCoeff, nz_count);
            @memset(c_buf, .zero);
            errdefer freeCoeffSlice(alloc, c_buf);
            const e_buf = try alloc.alloc(u8, nz_count * stride);
            errdefer alloc.free(e_buf);

            var pos: usize = 0;
            var idx: usize = grid_size;
            while (idx > 0) {
                idx -= 1;
                const val = acc[idx];
                if (val == 0) continue;
                c_buf[pos] = try IntegerCoeff.initInt(alloc, val);
                var rem = idx;
                var v: usize = nv;
                while (v > 0) {
                    v -= 1;
                    const bv = B[v];
                    ord.writeExp(e_buf, width, nv, pos, v, @intCast(rem % bv));
                    rem /= bv;
                }
                pos += 1;
            }
            return .{
                .nvars = a.nvars,
                .order = a.order,
                .exp_width = width,
                .coeffs = c_buf,
                .exps = e_buf,
            };
        }

        // deglex or degrevlex: 1-pass counting-sort by total degree (zero comparison sort!).
        const NzItem = struct { idx: u32, tot: u32 };
        var nz: std.ArrayList(NzItem) = .empty;
        defer nz.deinit(alloc);
        try nz.ensureTotalCapacity(alloc, @min(grid_size, m + n + 32));

        const counts = try alloc.alloc(usize, max_tot + 1);
        defer alloc.free(counts);
        @memset(counts, 0);

        if (a.order == .degrevlex) {
            for (0..grid_size) |idx| {
                if (acc[idx] == 0) continue;
                var rem = idx;
                var tot: usize = 0;
                for (0..nv) |v| {
                    const bv = B[v];
                    tot += rem % bv;
                    rem /= bv;
                }
                counts[tot] += 1;
                try nz.append(alloc, .{ .idx = @intCast(idx), .tot = @intCast(tot) });
            }
        } else {
            var idx: usize = grid_size;
            while (idx > 0) {
                idx -= 1;
                if (acc[idx] == 0) continue;
                var rem = idx;
                var tot: usize = 0;
                var v: usize = nv;
                while (v > 0) {
                    v -= 1;
                    const bv = B[v];
                    tot += rem % bv;
                    rem /= bv;
                }
                counts[tot] += 1;
                try nz.append(alloc, .{ .idx = @intCast(idx), .tot = @intCast(tot) });
            }
        }

        const nz_count = nz.items.len;
        if (nz_count == 0) return initZero(a.nvars, a.order);

        // Compute bucket start offsets in DESCENDING total-degree order.
        var running: usize = 0;
        var t_deg: usize = max_tot + 1;
        while (t_deg > 0) {
            t_deg -= 1;
            const c = counts[t_deg];
            counts[t_deg] = running;
            running += c;
        }

        const c_buf = try alloc.alloc(IntegerCoeff, nz_count);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        const e_buf = try alloc.alloc(u8, nz_count * stride);
        errdefer alloc.free(e_buf);

        if (a.order == .degrevlex) {
            for (nz.items) |it| {
                const pos = counts[it.tot];
                counts[it.tot] = pos + 1;
                c_buf[pos] = try IntegerCoeff.initInt(alloc, acc[it.idx]);
                var rem: usize = it.idx;
                for (0..nv) |v| {
                    const bv = B[v];
                    ord.writeExp(e_buf, width, nv, pos, v, @intCast(rem % bv));
                    rem /= bv;
                }
            }
        } else {
            for (nz.items) |it| {
                const pos = counts[it.tot];
                counts[it.tot] = pos + 1;
                c_buf[pos] = try IntegerCoeff.initInt(alloc, acc[it.idx]);
                var rem: usize = it.idx;
                var v: usize = nv;
                while (v > 0) {
                    v -= 1;
                    const bv = B[v];
                    ord.writeExp(e_buf, width, nv, pos, v, @intCast(rem % bv));
                    rem /= bv;
                }
            }
        }

        return .{
            .nvars = a.nvars,
            .order = a.order,
            .exp_width = width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    fn mulFastPacked(
        a: *const Integer,
        b: *const Integer,
        alloc: Allocator,
        pki: PackedKeyInfo,
        width: ExpWidth,
    ) Error!Integer {
        const m = a.coeffs.len;
        const n = b.coeffs.len;
        const nv = pki.nv;
        const stride = nv * width.byteSize();

        const a_raw = try alloc.alloc(u64, m);
        defer alloc.free(a_raw);
        const b_raw = try alloc.alloc(u64, n);
        defer alloc.free(b_raw);
        for (0..m) |i| a_raw[i] = pki.packTerm(a, i);
        for (0..n) |j| b_raw[j] = pki.packTerm(b, j);

        // Check if inline i128 accumulation is provably overflow-free.
        var all_small = true;
        var max_a_bits: usize = 0;
        for (a.coeffs) |*c| {
            if (!c.isSmall()) {
                all_small = false;
                break;
            }
            const bl = c.bitLen();
            if (bl > max_a_bits) max_a_bits = bl;
        }
        var max_b_bits: usize = 0;
        if (all_small) {
            for (b.coeffs) |*c| {
                if (!c.isSmall()) {
                    all_small = false;
                    break;
                }
                const bl = c.bitLen();
                if (bl > max_b_bits) max_b_bits = bl;
            }
        }
        const m_bits: usize = if (m <= 1) 0 else (64 - @as(usize, @clz(@as(u64, m - 1))));
        const use_i128 = all_small and (max_a_bits + max_b_bits + m_bits <= 125);

        var a_c_small: ?[]i64 = null;
        defer if (a_c_small) |s| alloc.free(s);
        var b_c_small: ?[]i64 = null;
        defer if (b_c_small) |s| alloc.free(s);
        if (use_i128) {
            const ac = try alloc.alloc(i64, m);
            errdefer alloc.free(ac);
            const bc = try alloc.alloc(i64, n);
            for (a.coeffs, 0..) |c, i| ac[i] = c.smallVal();
            for (b.coeffs, 0..) |c, j| bc[j] = c.smallVal();
            a_c_small = ac;
            b_c_small = bc;
        }

        // Lazy-insert Monagan–Pearce heap: start with (0, 0), insert (i + 1, 0) when (i, 0) is popped.
        var heap: std.ArrayList(FastHeapNode) = .empty;
        defer heap.deinit(alloc);
        try heap.ensureTotalCapacity(alloc, m);
        heap.appendAssumeCapacity(.{
            .key = pki.toOrdKey(a_raw[0] + b_raw[0]),
            .a_idx = 0,
            .b_idx = 0,
        });

        const init_cap = m + n;
        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        try out_coeffs.ensureTotalCapacity(alloc, init_cap);
        var out_exps: std.ArrayList(u8) = .empty;
        errdefer out_exps.deinit(alloc);
        try out_exps.ensureTotalCapacity(alloc, init_cap * stride);

        if (use_i128) {
            const ac = a_c_small.?;
            const bc = b_c_small.?;
            while (heap.items.len > 0) {
                const cur_key = heap.items[0].key;
                var acc: i128 = 0;

                while (heap.items.len > 0 and heap.items[0].key == cur_key) {
                    const top = heap.items[0];
                    const ai: usize = top.a_idx;
                    const bi: usize = top.b_idx;
                    acc += @as(i128, ac[ai]) * @as(i128, bc[bi]);

                    const nb = bi + 1;
                    if (nb < n) {
                        fastHeapSiftDown(heap.items, 0, .{
                            .key = pki.toOrdKey(a_raw[ai] + b_raw[nb]),
                            .a_idx = top.a_idx,
                            .b_idx = @intCast(nb),
                        });
                    } else {
                        const last = heap.pop().?;
                        if (heap.items.len > 0) {
                            fastHeapSiftDown(heap.items, 0, last);
                        }
                    }
                    if (bi == 0 and ai + 1 < m) {
                        const na = ai + 1;
                        try fastHeapPush(&heap, alloc, .{
                            .key = pki.toOrdKey(a_raw[na] + b_raw[0]),
                            .a_idx = @intCast(na),
                            .b_idx = 0,
                        });
                    }
                }

                if (acc != 0) {
                    const t = out_coeffs.items.len;
                    try out_exps.resize(alloc, (t + 1) * stride);
                    pki.unpackToBuf(pki.fromOrdKey(cur_key), out_exps.items, width, t);
                    const c_val = try IntegerCoeff.initInt(alloc, acc);
                    errdefer {
                        var cv = c_val;
                        cv.deinit(alloc);
                    }
                    try out_coeffs.append(alloc, c_val);
                }
            }
        } else {
            var acc = IntegerCoeff.zero;
            defer acc.deinit(alloc);
            while (heap.items.len > 0) {
                const cur_key = heap.items[0].key;
                try acc.setI64(alloc, 0);

                while (heap.items.len > 0 and heap.items[0].key == cur_key) {
                    const top = heap.items[0];
                    const ai: usize = top.a_idx;
                    const bi: usize = top.b_idx;
                    try acc.addMul(alloc, &a.coeffs[ai], &b.coeffs[bi]);

                    const nb = bi + 1;
                    if (nb < n) {
                        fastHeapSiftDown(heap.items, 0, .{
                            .key = pki.toOrdKey(a_raw[ai] + b_raw[nb]),
                            .a_idx = top.a_idx,
                            .b_idx = @intCast(nb),
                        });
                    } else {
                        const last = heap.pop().?;
                        if (heap.items.len > 0) {
                            fastHeapSiftDown(heap.items, 0, last);
                        }
                    }
                    if (bi == 0 and ai + 1 < m) {
                        const na = ai + 1;
                        try fastHeapPush(&heap, alloc, .{
                            .key = pki.toOrdKey(a_raw[na] + b_raw[0]),
                            .a_idx = @intCast(na),
                            .b_idx = 0,
                        });
                    }
                }

                if (!acc.isZero()) {
                    const t = out_coeffs.items.len;
                    try out_exps.resize(alloc, (t + 1) * stride);
                    pki.unpackToBuf(pki.fromOrdKey(cur_key), out_exps.items, width, t);
                    const c_clone = try acc.clone(alloc);
                    errdefer {
                        var cc = c_clone;
                        cc.deinit(alloc);
                    }
                    try out_coeffs.append(alloc, c_clone);
                }
            }
        }

        if (out_coeffs.items.len == 0) {
            out_coeffs.deinit(alloc);
            out_exps.deinit(alloc);
            return initZero(a.nvars, a.order);
        }
        const c_slice = try out_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try out_exps.toOwnedSlice(alloc);
        return .{
            .nvars = a.nvars,
            .order = a.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    // -------------------------------------------------------------------------
    // Monagan–Pearce Binary-Heap Sparse Multiplication
    // -------------------------------------------------------------------------

    const HeapNode = struct {
        a_idx: usize,
        b_idx: usize,
        /// Index into flat `heap_exps` scratch buffer (stores sum exponent of `a_idx + b_idx`).
        slot: usize,
    };

    fn heapCompare(
        heap_exps: []const u64,
        nv: usize,
        order: MonomialOrder,
        x: HeapNode,
        y: HeapNode,
    ) std.math.Order {
        const ex = heap_exps[x.slot * nv .. (x.slot + 1) * nv];
        const ey = heap_exps[y.slot * nv .. (y.slot + 1) * nv];
        return ord.compareU64(ex, ey, order);
    }

    fn heapPush(heap: *std.ArrayList(HeapNode), alloc: Allocator, node: HeapNode, heap_exps: []const u64, nv: usize, order: MonomialOrder) Allocator.Error!void {
        try heap.append(alloc, node);
        var idx = heap.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (heapCompare(heap_exps, nv, order, heap.items[idx], heap.items[parent]) == .gt) {
                std.mem.swap(HeapNode, &heap.items[idx], &heap.items[parent]);
                idx = parent;
            } else break;
        }
    }

    fn heapPop(heap: *std.ArrayList(HeapNode), heap_exps: []const u64, nv: usize, order: MonomialOrder) HeapNode {
        const top = heap.items[0];
        const last = heap.pop().?;
        if (heap.items.len > 0) {
            heap.items[0] = last;
            var idx: usize = 0;
            while (true) {
                const l = 2 * idx + 1;
                const r = 2 * idx + 2;
                var best = idx;
                if (l < heap.items.len and heapCompare(heap_exps, nv, order, heap.items[l], heap.items[best]) == .gt) {
                    best = l;
                }
                if (r < heap.items.len and heapCompare(heap_exps, nv, order, heap.items[r], heap.items[best]) == .gt) {
                    best = r;
                }
                if (best == idx) break;
                std.mem.swap(HeapNode, &heap.items[idx], &heap.items[best]);
                idx = best;
            }
        }
        return top;
    }

    /// Sparse multiplication via Monagan–Pearce binary heap (`O(m*n*log(min(m,n)))`).
    pub fn mul(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        try self.checkRing(other);
        if (self.isZero() or other.isZero()) return initZero(self.nvars, self.order);

        // Keep `a` as the shorter polynomial so heap size <= min(a.len, b.len).
        const a = if (self.coeffs.len <= other.coeffs.len) self else other;
        const b = if (self.coeffs.len <= other.coeffs.len) other else self;
        const nv: usize = self.nvars;

        // Determine maximum possible output exponent and check overflow.
        const max_a = a.maxExponent();
        const max_b = b.maxExponent();
        const max_sum = std.math.add(u64, max_a, max_b) catch return error.ExponentOverflow;
        const width = ExpWidth.forMaxExp(max_sum);

        if (nv == 0) {
            var prod = IntegerCoeff.zero;
            defer prod.deinit(alloc);
            try prod.mul(alloc, &a.coeffs[0], &b.coeffs[0]);
            return fromConstant(alloc, 0, self.order, &prod);
        }

        const m = a.coeffs.len;
        const n = b.coeffs.len;

        // Ultra-fast dense mixed-radix i128 accumulator when bounding box is compact.
        if (nv >= 1 and nv <= 16) blk_dense: {
            var all_small = true;
            var max_a_bits: usize = 0;
            for (a.coeffs) |*c| {
                if (!c.isSmall()) {
                    all_small = false;
                    break;
                }
                const bl = c.bitLen();
                if (bl > max_a_bits) max_a_bits = bl;
            }
            var max_b_bits: usize = 0;
            if (all_small) {
                for (b.coeffs) |*c| {
                    if (!c.isSmall()) {
                        all_small = false;
                        break;
                    }
                    const bl = c.bitLen();
                    if (bl > max_b_bits) max_b_bits = bl;
                }
            }
            const m_bits: usize = if (m <= 1) 0 else (64 - @as(usize, @clz(@as(u64, m - 1))));
            if (!all_small or max_a_bits + max_b_bits + m_bits > 125) break :blk_dense;

            var deg_a: [16]u64 = @splat(0);
            var deg_b: [16]u64 = @splat(0);
            for (0..m) |i| {
                for (0..nv) |v| {
                    const e = a.expAt(i, v);
                    if (e > deg_a[v]) deg_a[v] = e;
                }
            }
            for (0..n) |j| {
                for (0..nv) |v| {
                    const e = b.expAt(j, v);
                    if (e > deg_b[v]) deg_b[v] = e;
                }
            }
            var B: [16]usize = @splat(1);
            var grid_size: usize = 1;
            var max_tot: usize = 0;
            const max_grid: usize = @min(@as(usize, 32768), std.math.mul(usize, 8, std.math.mul(usize, m, n) catch 32768) catch 32768);
            var ok = true;
            for (0..nv) |v| {
                const sum_deg = deg_a[v] + deg_b[v];
                if (sum_deg >= max_grid) {
                    ok = false;
                    break;
                }
                const bv: usize = @intCast(sum_deg + 1);
                B[v] = bv;
                max_tot += bv - 1;
                grid_size = std.math.mul(usize, grid_size, bv) catch {
                    ok = false;
                    break;
                };
                if (grid_size > max_grid) {
                    ok = false;
                    break;
                }
            }
            if (ok and grid_size > 0) {
                return mulFastDenseI128(a, b, alloc, width, B[0..nv], grid_size, max_tot);
            }
        }

        // Fast packed-u64 monomial key + inline i128 path (when exponents fit in 1 u64 word and indices fit u32).
        if (m <= std.math.maxInt(u32) and n <= std.math.maxInt(u32)) {
            const max_field: ?u64 = if (self.order == .lex)
                max_sum
            else blk: {
                const ta = a.totalDegree() orelse 0;
                const tb = b.totalDegree() orelse 0;
                break :blk std.math.add(u64, ta, tb) catch null;
            };
            if (max_field) |mf| {
                if (PackedKeyInfo.init(nv, self.order, mf, false)) |pki| {
                    return mulFastPacked(a, b, alloc, pki, width);
                }
            }
        }

        // Each row `i in 0..m` owns fixed slot `i` in `heap_exps` (zero reallocation during loop!).
        const heap_exps = try alloc.alloc(u64, m * nv);
        defer alloc.free(heap_exps);
        const cur_exp = try alloc.alloc(u64, nv);
        defer alloc.free(cur_exp);

        var heap: std.ArrayList(HeapNode) = .empty;
        defer heap.deinit(alloc);
        try heap.ensureTotalCapacity(alloc, m);

        for (0..m) |i| {
            for (0..nv) |v| {
                heap_exps[i * nv + v] = a.expAt(i, v) + b.expAt(0, v);
            }
            try heapPush(&heap, alloc, .{ .a_idx = i, .b_idx = 0, .slot = i }, heap_exps, nv, self.order);
        }

        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        var out_exps: std.ArrayList(u8) = .empty;
        errdefer out_exps.deinit(alloc);

        while (heap.items.len > 0) {
            const top = heap.items[0];
            @memcpy(cur_exp, heap_exps[top.slot * nv .. (top.slot + 1) * nv]);

            var acc = IntegerCoeff.zero;
            defer acc.deinit(alloc);

            while (heap.items.len > 0) {
                const peek = heap.items[0];
                const pe = heap_exps[peek.slot * nv .. (peek.slot + 1) * nv];
                if (ord.compareU64(pe, cur_exp, self.order) != .eq) break;
                const node = heapPop(&heap, heap_exps, nv, self.order);
                try acc.addMul(alloc, &a.coeffs[node.a_idx], &b.coeffs[node.b_idx]);
                if (node.b_idx + 1 < n) {
                    const nb = node.b_idx + 1;
                    for (0..nv) |v| {
                        heap_exps[node.slot * nv + v] = a.expAt(node.a_idx, v) + b.expAt(nb, v);
                    }
                    try heapPush(&heap, alloc, .{ .a_idx = node.a_idx, .b_idx = nb, .slot = node.slot }, heap_exps, nv, self.order);
                }
            }

            if (!acc.isZero()) {
                const t = out_coeffs.items.len;
                const stride = nv * width.byteSize();
                try out_exps.resize(alloc, (t + 1) * stride);
                for (0..nv) |v| {
                    ord.writeExp(out_exps.items, width, nv, t, v, cur_exp[v]);
                }
                try out_coeffs.append(alloc, acc);
                acc = .zero;
            }
        }

        if (out_coeffs.items.len == 0) {
            out_coeffs.deinit(alloc);
            out_exps.deinit(alloc);
            return initZero(self.nvars, self.order);
        }
        const c_slice = try out_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try out_exps.toOwnedSlice(alloc);
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    pub fn pow(self: *const Integer, alloc: Allocator, exp: u64) Error!Integer {
        if (exp == 0) return fromI64(alloc, self.nvars, self.order, 1);
        if (self.isZero()) return initZero(self.nvars, self.order);
        var result = try fromI64(alloc, self.nvars, self.order, 1);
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

    fn divExactFastPacked(
        self: *const Integer,
        divisor: *const Integer,
        alloc: Allocator,
        pki: PackedKeyInfo,
        q_bound_raw: u64,
        width: ExpWidth,
    ) Error!Integer {
        const a_len = self.coeffs.len;
        const b_len = divisor.coeffs.len;
        const nv = pki.nv;
        const stride = nv * width.byteSize();
        const lc_d = &divisor.coeffs[0];

        const a_ord = try alloc.alloc(u64, a_len);
        defer alloc.free(a_ord);
        for (0..a_len) |i| a_ord[i] = pki.toOrdKey(pki.packTerm(self, i));

        const b_raw = try alloc.alloc(u64, b_len);
        defer alloc.free(b_raw);
        for (0..b_len) |j| b_raw[j] = pki.packTerm(divisor, j);
        const b0_raw = b_raw[0];

        // Check if inline i128 path can be used initially (auto-falls back to Integer if q coeffs grow).
        var can_i128 = lc_d.isSmall();
        var max_b_bits: usize = 0;
        if (can_i128) {
            for (self.coeffs) |*c| {
                if (!c.isSmall()) {
                    can_i128 = false;
                    break;
                }
            }
        }
        if (can_i128) {
            for (divisor.coeffs) |*c| {
                if (!c.isSmall()) {
                    can_i128 = false;
                    break;
                }
                const bl = c.bitLen();
                if (bl > max_b_bits) max_b_bits = bl;
            }
        }
        const b_bits: usize = if (b_len <= 1) 0 else (64 - @as(usize, @clz(@as(u64, b_len - 1))));
        if (max_b_bits + b_bits >= 123) can_i128 = false;
        const max_q_bits_allowed: usize = if (can_i128) @min(@as(usize, 62), 123 - max_b_bits - b_bits) else 0;

        var a_c_small: ?[]i64 = null;
        defer if (a_c_small) |s| alloc.free(s);
        var b_c_small: ?[]i64 = null;
        defer if (b_c_small) |s| alloc.free(s);
        if (can_i128) {
            const ac = try alloc.alloc(i64, a_len);
            errdefer alloc.free(ac);
            const bc = try alloc.alloc(i64, b_len);
            for (self.coeffs, 0..) |c, i| ac[i] = c.smallVal();
            for (divisor.coeffs, 0..) |c, j| bc[j] = c.smallVal();
            a_c_small = ac;
            b_c_small = bc;
        }
        const lc_i64: i128 = if (can_i128) lc_d.smallVal() else 1;

        const est_q = @max(@as(usize, 16), a_len / b_len + 16);
        var q_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (q_coeffs.items) |*c| c.deinit(alloc);
            q_coeffs.deinit(alloc);
        }
        try q_coeffs.ensureTotalCapacity(alloc, est_q);
        var q_exps: std.ArrayList(u8) = .empty;
        errdefer q_exps.deinit(alloc);
        try q_exps.ensureTotalCapacity(alloc, est_q * stride);
        var q_raws: std.ArrayList(u64) = .empty;
        defer q_raws.deinit(alloc);
        try q_raws.ensureTotalCapacity(alloc, est_q);
        var q_small: std.ArrayList(i64) = .empty;
        defer q_small.deinit(alloc);
        if (can_i128) try q_small.ensureTotalCapacity(alloc, est_q);
        var heap: std.ArrayList(FastHeapNode) = .empty;
        defer heap.deinit(alloc);
        try heap.ensureTotalCapacity(alloc, est_q);

        var use_i128 = can_i128;
        var val_big = IntegerCoeff.zero;
        defer val_big.deinit(alloc);
        var q_c_big = IntegerCoeff.zero;
        defer q_c_big.deinit(alloc);

        var a_idx: usize = 0;
        while (a_idx < a_len or heap.items.len > 0) {
            const cur_ord: u64 = if (a_idx < a_len) blk: {
                if (heap.items.len == 0 or a_ord[a_idx] >= heap.items[0].key) break :blk a_ord[a_idx];
                break :blk heap.items[0].key;
            } else heap.items[0].key;

            if (use_i128) {
                const ac = a_c_small.?;
                const bc = b_c_small.?;
                var val: i128 = 0;
                if (a_idx < a_len and a_ord[a_idx] == cur_ord) {
                    val = ac[a_idx];
                    a_idx += 1;
                }
                while (heap.items.len > 0 and heap.items[0].key == cur_ord) {
                    const top = heap.items[0];
                    const qi: usize = top.a_idx;
                    const bi: usize = top.b_idx;
                    val -= @as(i128, q_small.items[qi]) * @as(i128, bc[bi]);
                    const nb = bi + 1;
                    if (nb < b_len) {
                        fastHeapSiftDown(heap.items, 0, .{
                            .key = pki.toOrdKey(q_raws.items[qi] + b_raw[nb]),
                            .a_idx = top.a_idx,
                            .b_idx = @intCast(nb),
                        });
                    } else {
                        const last = heap.pop().?;
                        if (heap.items.len > 0) fastHeapSiftDown(heap.items, 0, last);
                    }
                }
                if (val == 0) continue;

                const cur_raw = pki.fromOrdKey(cur_ord);
                const diff = (cur_raw | pki.guard_mask) -% b0_raw;
                if ((diff & pki.guard_mask) != pki.guard_mask) return error.NonExactDivision;
                const q_raw = diff & ~pki.guard_mask;
                const bnd_chk = (q_bound_raw | pki.guard_mask) -% q_raw;
                if ((bnd_chk & pki.guard_mask) != pki.guard_mask) return error.NonExactDivision;

                if (@rem(val, lc_i64) != 0) return error.NonExactDivision;
                const qc_128 = @divTrunc(val, lc_i64);

                const new_q_idx = q_coeffs.items.len;
                try q_exps.resize(alloc, (new_q_idx + 1) * stride);
                pki.unpackToBuf(q_raw, q_exps.items, width, new_q_idx);
                try q_raws.append(alloc, q_raw);

                const qc_int = try IntegerCoeff.initInt(alloc, qc_128);
                errdefer {
                    var tmp = qc_int;
                    tmp.deinit(alloc);
                }
                try q_coeffs.append(alloc, qc_int);

                if (qc_int.isSmall() and qc_int.bitLen() <= max_q_bits_allowed) {
                    try q_small.append(alloc, qc_int.smallVal());
                } else {
                    use_i128 = false;
                }

                try fastHeapPush(&heap, alloc, .{
                    .key = pki.toOrdKey(q_raw + b_raw[1]),
                    .a_idx = @intCast(new_q_idx),
                    .b_idx = 1,
                });
            } else {
                try val_big.setI64(alloc, 0);
                if (a_idx < a_len and a_ord[a_idx] == cur_ord) {
                    try val_big.set(alloc, &self.coeffs[a_idx]);
                    a_idx += 1;
                }
                while (heap.items.len > 0 and heap.items[0].key == cur_ord) {
                    const top = heap.items[0];
                    const qi: usize = top.a_idx;
                    const bi: usize = top.b_idx;
                    try val_big.subMul(alloc, &q_coeffs.items[qi], &divisor.coeffs[bi]);
                    const nb = bi + 1;
                    if (nb < b_len) {
                        fastHeapSiftDown(heap.items, 0, .{
                            .key = pki.toOrdKey(q_raws.items[qi] + b_raw[nb]),
                            .a_idx = top.a_idx,
                            .b_idx = @intCast(nb),
                        });
                    } else {
                        const last = heap.pop().?;
                        if (heap.items.len > 0) fastHeapSiftDown(heap.items, 0, last);
                    }
                }
                if (val_big.isZero()) continue;

                const cur_raw = pki.fromOrdKey(cur_ord);
                const diff = (cur_raw | pki.guard_mask) -% b0_raw;
                if ((diff & pki.guard_mask) != pki.guard_mask) return error.NonExactDivision;
                const q_raw = diff & ~pki.guard_mask;
                const bnd_chk = (q_bound_raw | pki.guard_mask) -% q_raw;
                if ((bnd_chk & pki.guard_mask) != pki.guard_mask) return error.NonExactDivision;

                try q_c_big.divExactChecked(alloc, &val_big, lc_d);
                const new_q_idx = q_coeffs.items.len;
                try q_exps.resize(alloc, (new_q_idx + 1) * stride);
                pki.unpackToBuf(q_raw, q_exps.items, width, new_q_idx);
                try q_raws.append(alloc, q_raw);
                const q_clone = try q_c_big.clone(alloc);
                errdefer {
                    var tmp = q_clone;
                    tmp.deinit(alloc);
                }
                try q_coeffs.append(alloc, q_clone);

                try fastHeapPush(&heap, alloc, .{
                    .key = pki.toOrdKey(q_raw + b_raw[1]),
                    .a_idx = @intCast(new_q_idx),
                    .b_idx = 1,
                });
            }
        }

        if (q_coeffs.items.len == 0) {
            q_coeffs.deinit(alloc);
            q_exps.deinit(alloc);
            return initZero(self.nvars, self.order);
        }
        const c_slice = try q_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try q_exps.toOwnedSlice(alloc);
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    // -------------------------------------------------------------------------
    // Monagan–Pearce Heap Sparse Exact Division
    // -------------------------------------------------------------------------

    /// Checked exact division over `Z[x_0, ..., x_{n-1}]`.
    pub fn divExact(self: *const Integer, alloc: Allocator, divisor: *const Integer) Error!Integer {
        try self.checkRing(divisor);
        if (divisor.isZero()) return error.DivisionByZero;
        if (self.isZero()) return initZero(self.nvars, self.order);

        const nv: usize = self.nvars;
        const lc_d = &divisor.coeffs[0];

        // Fast path: single-term divisor.
        if (divisor.coeffs.len == 1) {
            const width = self.exp_width;
            const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
            @memset(c_buf, .zero);
            errdefer freeCoeffSlice(alloc, c_buf);
            const e_len = self.coeffs.len * nv * width.byteSize();
            const e_buf: []u8 = if (e_len > 0) try alloc.alloc(u8, e_len) else &.{};
            errdefer if (e_len > 0) alloc.free(e_buf);

            for (0..self.coeffs.len) |t| {
                for (0..nv) |v| {
                    const ea = self.expAt(t, v);
                    const eb = divisor.expAt(0, v);
                    if (ea < eb) return error.NonExactDivision;
                    ord.writeExp(e_buf, width, nv, t, v, ea - eb);
                }
                try c_buf[t].divExactChecked(alloc, &self.coeffs[t], lc_d);
            }
            return .{
                .nvars = self.nvars,
                .order = self.order,
                .exp_width = width,
                .coeffs = c_buf,
                .exps = e_buf,
            };
        }

        // Fast packed-u64 SWAR exact division (checks per-variable degree bounds up front).
        if (nv >= 1 and nv <= 63 and self.coeffs.len <= std.math.maxInt(u32) and divisor.coeffs.len <= std.math.maxInt(u32)) {
            var deg_a: [64]u64 = @splat(0);
            var deg_b: [64]u64 = @splat(0);
            var tot_a: u64 = 0;
            var tot_b: u64 = 0;
            var max_exp_a: u64 = 0;
            for (0..self.coeffs.len) |t| {
                var s: u64 = 0;
                for (0..nv) |v| {
                    const e = self.expAt(t, v);
                    if (e > deg_a[v]) deg_a[v] = e;
                    if (e > max_exp_a) max_exp_a = e;
                    s +|= e;
                }
                if (s > tot_a) tot_a = s;
            }
            for (0..divisor.coeffs.len) |t| {
                var s: u64 = 0;
                for (0..nv) |v| {
                    const e = divisor.expAt(t, v);
                    if (e > deg_b[v]) deg_b[v] = e;
                    s +|= e;
                }
                if (s > tot_b) tot_b = s;
            }
            if (tot_a < tot_b) return error.NonExactDivision;
            var q_bnd: [64]u64 = @splat(0);
            for (0..nv) |v| {
                if (deg_a[v] < deg_b[v]) return error.NonExactDivision;
                q_bnd[v] = deg_a[v] - deg_b[v];
            }
            const max_field: u64 = if (self.order == .lex) max_exp_a else tot_a;
            if (PackedKeyInfo.init(nv, self.order, max_field, true)) |pki| {
                const q_bound_raw = pki.packSlice(q_bnd[0..nv], tot_a - tot_b);
                return divExactFastPacked(self, divisor, alloc, pki, q_bound_raw, self.exp_width);
            }
        }

        // General Monagan–Pearce heap exact division.
        // Heap nodes `(q_idx, b_idx)` for `b_idx >= 1` represent `-q[q_idx] * b[b_idx]`.
        const width = self.exp_width;
        const b_len = divisor.coeffs.len;

        var q_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (q_coeffs.items) |*c| c.deinit(alloc);
            q_coeffs.deinit(alloc);
        }
        var q_exps: std.ArrayList(u8) = .empty;
        errdefer q_exps.deinit(alloc);

        // Dynamic heap exponent pool: slot == q_idx.
        var heap_exps: std.ArrayList(u64) = .empty;
        defer heap_exps.deinit(alloc);
        var heap: std.ArrayList(HeapNode) = .empty;
        defer heap.deinit(alloc);

        const cur_exp = try alloc.alloc(u64, nv);
        defer alloc.free(cur_exp);
        const a_exp_buf = try alloc.alloc(u64, nv);
        defer alloc.free(a_exp_buf);
        const q_exp_buf = try alloc.alloc(u64, nv);
        defer alloc.free(q_exp_buf);

        var a_idx: usize = 0;
        while (a_idx < self.coeffs.len or heap.items.len > 0) {
            // Determine maximal monomial `cur_exp` between `self[a_idx]` and heap top.
            var use_a = false;
            if (a_idx < self.coeffs.len) {
                for (0..nv) |v| a_exp_buf[v] = self.expAt(a_idx, v);
                if (heap.items.len == 0) {
                    use_a = true;
                } else {
                    const top = heap.items[0];
                    const te = heap_exps.items[top.slot * nv .. (top.slot + 1) * nv];
                    const cmp = ord.compareU64(a_exp_buf, te, self.order);
                    use_a = (cmp != .lt);
                }
            }

            if (use_a) {
                @memcpy(cur_exp, a_exp_buf);
            } else {
                const top = heap.items[0];
                @memcpy(cur_exp, heap_exps.items[top.slot * nv .. (top.slot + 1) * nv]);
            }

            var val = IntegerCoeff.zero;
            defer val.deinit(alloc);

            if (a_idx < self.coeffs.len) {
                for (0..nv) |v| a_exp_buf[v] = self.expAt(a_idx, v);
                if (ord.compareU64(a_exp_buf, cur_exp, self.order) == .eq) {
                    try val.set(alloc, &self.coeffs[a_idx]);
                    a_idx += 1;
                }
            }

            while (heap.items.len > 0) {
                const peek = heap.items[0];
                const pe = heap_exps.items[peek.slot * nv .. (peek.slot + 1) * nv];
                if (ord.compareU64(pe, cur_exp, self.order) != .eq) break;
                const node = heapPop(&heap, heap_exps.items, nv, self.order);
                try val.subMul(alloc, &q_coeffs.items[node.a_idx], &divisor.coeffs[node.b_idx]);
                if (node.b_idx + 1 < b_len) {
                    const nb = node.b_idx + 1;
                    for (0..nv) |v| {
                        const qe = ord.readExp(q_exps.items, width, nv, node.a_idx, v);
                        heap_exps.items[node.slot * nv + v] = qe + divisor.expAt(nb, v);
                    }
                    try heapPush(&heap, alloc, .{ .a_idx = node.a_idx, .b_idx = nb, .slot = node.slot }, heap_exps.items, nv, self.order);
                }
            }

            if (val.isZero()) continue;

            // `cur_exp` must be divisible by `lt(divisor)`.
            for (0..nv) |v| {
                const eb = divisor.expAt(0, v);
                if (cur_exp[v] < eb) return error.NonExactDivision;
                q_exp_buf[v] = cur_exp[v] - eb;
            }
            var q_c = IntegerCoeff.zero;
            defer q_c.deinit(alloc);
            try q_c.divExactChecked(alloc, &val, lc_d);

            const new_q_idx = q_coeffs.items.len;
            if (nv > 0) {
                const stride = nv * width.byteSize();
                try q_exps.resize(alloc, (new_q_idx + 1) * stride);
                for (0..nv) |v| {
                    ord.writeExp(q_exps.items, width, nv, new_q_idx, v, q_exp_buf[v]);
                }
            }
            try q_coeffs.append(alloc, q_c);
            q_c = .zero;

            // Push `(new_q_idx, 1)` into heap (slot = new_q_idx).
            try heap_exps.resize(alloc, (new_q_idx + 1) * nv);
            for (0..nv) |v| {
                heap_exps.items[new_q_idx * nv + v] = q_exp_buf[v] + divisor.expAt(1, v);
            }
            try heapPush(&heap, alloc, .{ .a_idx = new_q_idx, .b_idx = 1, .slot = new_q_idx }, heap_exps.items, nv, self.order);
        }

        if (q_coeffs.items.len == 0) {
            q_coeffs.deinit(alloc);
            q_exps.deinit(alloc);
            return initZero(self.nvars, self.order);
        }
        const c_slice = try q_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try q_exps.toOwnedSlice(alloc);
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    // -------------------------------------------------------------------------
    // Content, primitive part, derivative, evaluation, univariate conversion
    // -------------------------------------------------------------------------

    pub fn content(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        if (self.coeffs.len == 0) return .zero;
        var g = IntegerCoeff.zero;
        errdefer g.deinit(alloc);
        for (self.coeffs) |*c| {
            try g.gcd(alloc, &g, c);
            if (g.isOne()) break;
        }
        return g;
    }

    pub fn primitivePart(self: *const Integer, alloc: Allocator) Allocator.Error!PrimitiveResult {
        if (self.coeffs.len == 0) return .{ .content = .zero, .prim = initZero(self.nvars, self.order) };
        var c = try self.content(alloc);
        errdefer c.deinit(alloc);
        if (self.leadingCoeff().isNegative()) try c.negate(alloc);
        const prim = self.divExactScalar(alloc, &c) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => unreachable,
        };
        return .{ .content = c, .prim = prim };
    }

    pub fn derivative(self: *const Integer, alloc: Allocator, var_idx: u32) Error!Integer {
        if (var_idx >= self.nvars) return error.InvalidVariable;
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);

        const nv: usize = self.nvars;
        const width = self.exp_width;
        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        errdefer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        var out_exps: std.ArrayList(u8) = .empty;
        errdefer out_exps.deinit(alloc);

        for (0..self.coeffs.len) |t| {
            const e = self.expAt(t, var_idx);
            if (e == 0) continue;
            var e_int = try IntegerCoeff.initU64(alloc, e);
            defer e_int.deinit(alloc);
            var c = IntegerCoeff.zero;
            defer c.deinit(alloc);
            try c.mul(alloc, &self.coeffs[t], &e_int);

            const out_t = out_coeffs.items.len;
            const stride = nv * width.byteSize();
            try out_exps.resize(alloc, (out_t + 1) * stride);
            for (0..nv) |v| {
                const ev = self.expAt(t, v);
                ord.writeExp(out_exps.items, width, nv, out_t, v, if (v == var_idx) ev - 1 else ev);
            }
            try out_coeffs.append(alloc, c);
            c = .zero;
        }

        if (out_coeffs.items.len == 0) {
            out_coeffs.deinit(alloc);
            out_exps.deinit(alloc);
            return initZero(self.nvars, self.order);
        }
        const c_slice = try out_coeffs.toOwnedSlice(alloc);
        errdefer freeCoeffSlice(alloc, c_slice);
        const e_slice = try out_exps.toOwnedSlice(alloc);
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_slice,
            .exps = e_slice,
        };
    }

    pub fn eval(self: *const Integer, alloc: Allocator, point: []const IntegerCoeff) Error!IntegerCoeff {
        if (point.len != self.nvars) return error.LengthMismatch;
        if (self.coeffs.len == 0) return .zero;
        var total = IntegerCoeff.zero;
        errdefer total.deinit(alloc);
        var term = IntegerCoeff.zero;
        defer term.deinit(alloc);
        var pw = IntegerCoeff.zero;
        defer pw.deinit(alloc);

        for (0..self.coeffs.len) |t| {
            try term.set(alloc, &self.coeffs[t]);
            for (0..self.nvars) |v| {
                const e = self.expAt(t, v);
                if (e == 0) continue;
                try pw.pow(alloc, &point[v], e);
                try term.mul(alloc, &term, &pw);
                if (term.isZero()) break;
            }
            try total.add(alloc, &total, &term);
        }
        return total;
    }

    /// Evaluate a single variable `var_idx = val`, returning a polynomial in the remaining
    /// `nvars - 1` variables (dropping variable `var_idx`).
    fn evalOneVar(self: *const Integer, alloc: Allocator, var_idx: u32, val: *const IntegerCoeff) Error!Integer {
        const nv: usize = self.nvars;
        const new_nv: u32 = self.nvars - 1;
        if (self.coeffs.len == 0) return initZero(new_nv, self.order);

        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        defer freeCoeffSlice(alloc, c_buf);
        const e_buf = try alloc.alloc(u64, self.coeffs.len * new_nv);
        defer alloc.free(e_buf);

        var pw = IntegerCoeff.zero;
        defer pw.deinit(alloc);
        for (0..self.coeffs.len) |t| {
            const ev = self.expAt(t, var_idx);
            if (ev == 0) {
                c_buf[t] = try self.coeffs[t].clone(alloc);
            } else {
                try pw.pow(alloc, val, ev);
                try c_buf[t].mul(alloc, &self.coeffs[t], &pw);
            }
            var dst_v: usize = 0;
            for (0..nv) |v| {
                if (v == var_idx) continue;
                e_buf[t * new_nv + dst_v] = self.expAt(t, v);
                dst_v += 1;
            }
        }
        return fromTerms(alloc, new_nv, self.order, c_buf, e_buf);
    }

    /// Convert a polynomial that only depends on `var_idx` to a univariate `polynomial.Integer`.
    pub fn toUnivariate(self: *const Integer, alloc: Allocator, var_idx: u32) Error!PolyInt {
        if (var_idx >= self.nvars) return error.InvalidVariable;
        if (self.coeffs.len == 0) return PolyInt.initZero();
        const deg = (try self.degree(var_idx)).?;
        const buf = try alloc.alloc(IntegerCoeff, @as(usize, @intCast(deg)) + 1);
        @memset(buf, .zero);
        defer freeCoeffSlice(alloc, buf);
        for (0..self.coeffs.len) |t| {
            const d: usize = @intCast(self.expAt(t, var_idx));
            try buf[d].add(alloc, &buf[d], &self.coeffs[t]);
        }
        return PolyInt.fromSlice(alloc, buf);
    }

    pub fn fromUnivariate(
        alloc: Allocator,
        nvars: u32,
        order: MonomialOrder,
        var_idx: u32,
        poly: *const PolyInt,
    ) Error!Integer {
        if (var_idx >= nvars) return error.InvalidVariable;
        if (poly.isZero()) return initZero(nvars, order);
        var nz: usize = 0;
        for (poly.coeffs) |*c| {
            if (!c.isZero()) nz += 1;
        }
        const c_buf = try alloc.alloc(IntegerCoeff, nz);
        @memset(c_buf, .zero);
        defer freeCoeffSlice(alloc, c_buf);
        const e_buf = try alloc.alloc(u64, nz * nvars);
        defer alloc.free(e_buf);
        @memset(e_buf, 0);

        var idx: usize = 0;
        for (poly.coeffs, 0..) |*c, d| {
            if (c.isZero()) continue;
            c_buf[idx] = try c.clone(alloc);
            e_buf[idx * nvars + var_idx] = @intCast(d);
            idx += 1;
        }
        return fromTerms(alloc, nvars, order, c_buf, e_buf);
    }

    // -------------------------------------------------------------------------
    // Multivariate GCD (Monomial extraction + Heuristic GCD + Recursive PRS fallback)
    // -------------------------------------------------------------------------

    fn maxAbsCoeff(self: *const Integer, alloc: Allocator) Allocator.Error!IntegerCoeff {
        var m = IntegerCoeff.zero;
        errdefer m.deinit(alloc);
        var tmp = IntegerCoeff.zero;
        defer tmp.deinit(alloc);
        for (self.coeffs) |*c| {
            try tmp.abs(alloc, c);
            if (tmp.order(&m) == .gt) try m.set(alloc, &tmp);
        }
        return m;
    }

    /// Shift all exponents down by `mins[v]` (for monomial GCD factoring).
    pub fn shiftDownExps(self: *const Integer, alloc: Allocator, mins: []const u64) Allocator.Error!Integer {
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);
        const nv: usize = self.nvars;
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| c_buf[i] = try c.clone(alloc);

        const stride = nv * self.exp_width.byteSize();
        const e_buf: []u8 = if (stride > 0) try alloc.alloc(u8, self.coeffs.len * stride) else &.{};
        errdefer if (stride > 0) alloc.free(e_buf);
        for (0..self.coeffs.len) |t| {
            for (0..nv) |v| {
                ord.writeExp(e_buf, self.exp_width, nv, t, v, self.expAt(t, v) - mins[v]);
            }
        }
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = self.exp_width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    /// Multiply polynomial by monomial `prod x_v^(adds[v])`.
    fn shiftUpExps(self: *const Integer, alloc: Allocator, adds: []const u64) Error!Integer {
        if (self.coeffs.len == 0) return initZero(self.nvars, self.order);
        const nv: usize = self.nvars;
        var max_e: u64 = 0;
        for (0..self.coeffs.len) |t| {
            for (0..nv) |v| {
                const s = std.math.add(u64, self.expAt(t, v), adds[v]) catch return error.ExponentOverflow;
                if (s > max_e) max_e = s;
            }
        }
        const width = ExpWidth.forMaxExp(max_e);
        const c_buf = try alloc.alloc(IntegerCoeff, self.coeffs.len);
        @memset(c_buf, .zero);
        errdefer freeCoeffSlice(alloc, c_buf);
        for (self.coeffs, 0..) |*c, i| c_buf[i] = try c.clone(alloc);

        const stride = nv * width.byteSize();
        const e_buf: []u8 = if (stride > 0) try alloc.alloc(u8, self.coeffs.len * stride) else &.{};
        errdefer if (stride > 0) alloc.free(e_buf);
        for (0..self.coeffs.len) |t| {
            for (0..nv) |v| {
                ord.writeExp(e_buf, width, nv, t, v, self.expAt(t, v) + adds[v]);
            }
        }
        return .{
            .nvars = self.nvars,
            .order = self.order,
            .exp_width = width,
            .coeffs = c_buf,
            .exps = e_buf,
        };
    }

    /// Symmetric base-`xi` unpacking of `(nvars - 1)`-variable polynomial `g_eval` back into `nvars`
    /// variables by inserting variable `var_idx`.
    fn unpackSymBase(
        alloc: Allocator,
        g_eval: *const Integer,
        var_idx: u32,
        xi: *const IntegerCoeff,
    ) Error!Integer {
        const new_nv: u32 = g_eval.nvars + 1;
        if (g_eval.isZero()) return initZero(new_nv, g_eval.order);

        var half_xi = IntegerCoeff.zero;
        defer half_xi.deinit(alloc);
        try half_xi.shiftRightTrunc(alloc, xi, 1);

        var out_coeffs: std.ArrayList(IntegerCoeff) = .empty;
        defer {
            for (out_coeffs.items) |*c| c.deinit(alloc);
            out_coeffs.deinit(alloc);
        }
        var out_exps: std.ArrayList(u64) = .empty;
        defer out_exps.deinit(alloc);

        var rem = IntegerCoeff.zero;
        defer rem.deinit(alloc);
        var dig = IntegerCoeff.zero;
        defer dig.deinit(alloc);

        for (0..g_eval.coeffs.len) |t| {
            try rem.set(alloc, &g_eval.coeffs[t]);
            var deg_v: u64 = 0;
            while (!rem.isZero()) : (deg_v += 1) {
                dig.remFloor(alloc, &rem, xi) catch unreachable;
                if (dig.order(&half_xi) == .gt) try dig.sub(alloc, &dig, xi);
                try rem.sub(alloc, &rem, &dig);
                rem.divExact(alloc, &rem, xi) catch unreachable;

                if (!dig.isZero()) {
                    try out_coeffs.append(alloc, try dig.clone(alloc));
                    var src_v: usize = 0;
                    for (0..new_nv) |v| {
                        if (v == var_idx) {
                            try out_exps.append(alloc, deg_v);
                        } else {
                            try out_exps.append(alloc, g_eval.expAt(t, src_v));
                            src_v += 1;
                        }
                    }
                }
            }
        }
        return fromTerms(alloc, new_nv, g_eval.order, out_coeffs.items, out_exps.items);
    }

    /// Collect `self` as a univariate polynomial in `var_idx` whose coefficients are `(nvars - 1)`-variable polynomials.
    pub fn collectInVar(self: *const Integer, alloc: Allocator, var_idx: u32) Error![]Integer {
        const d_opt = try self.degree(var_idx);
        if (d_opt == null) return &.{};
        const deg: usize = @intCast(d_opt.?);
        const new_nv: u32 = self.nvars - 1;
        const nv: usize = self.nvars;

        const out = try alloc.alloc(Integer, deg + 1);
        for (out) |*p| p.* = initZero(new_nv, self.order);
        errdefer {
            for (out) |*p| p.deinit(alloc);
            alloc.free(out);
        }

        // Group terms by exponent in `var_idx`.
        for (0..deg + 1) |k| {
            var count: usize = 0;
            for (0..self.coeffs.len) |t| {
                if (self.expAt(t, var_idx) == k) count += 1;
            }
            if (count == 0) continue;
            const c_buf = try alloc.alloc(IntegerCoeff, count);
            @memset(c_buf, .zero);
            defer freeCoeffSlice(alloc, c_buf);
            const e_buf = try alloc.alloc(u64, count * new_nv);
            defer alloc.free(e_buf);
            var pos: usize = 0;
            for (0..self.coeffs.len) |t| {
                if (self.expAt(t, var_idx) != k) continue;
                c_buf[pos] = try self.coeffs[t].clone(alloc);
                var dv: usize = 0;
                for (0..nv) |v| {
                    if (v == var_idx) continue;
                    e_buf[pos * new_nv + dv] = self.expAt(t, v);
                    dv += 1;
                }
                pos += 1;
            }
            out[k] = try fromTerms(alloc, new_nv, self.order, c_buf, e_buf);
        }
        return out;
    }

    pub fn uncollectInVar(alloc: Allocator, coeffs_in: []const Integer, var_idx: u32, order: MonomialOrder) Error!Integer {
        if (coeffs_in.len == 0) return initZero(1, order);
        const old_nv = coeffs_in[0].nvars;
        const new_nv = old_nv + 1;
        var total_terms: usize = 0;
        for (coeffs_in) |*p| total_terms += p.coeffs.len;
        if (total_terms == 0) return initZero(new_nv, order);

        const c_buf = try alloc.alloc(IntegerCoeff, total_terms);
        @memset(c_buf, .zero);
        defer freeCoeffSlice(alloc, c_buf);
        const e_buf = try alloc.alloc(u64, total_terms * new_nv);
        defer alloc.free(e_buf);

        var pos: usize = 0;
        for (coeffs_in, 0..) |*p, k| {
            for (0..p.coeffs.len) |t| {
                c_buf[pos] = try p.coeffs[t].clone(alloc);
                var sv: usize = 0;
                for (0..new_nv) |v| {
                    if (v == var_idx) {
                        e_buf[pos * new_nv + v] = @intCast(k);
                    } else {
                        e_buf[pos * new_nv + v] = p.expAt(t, sv);
                        sv += 1;
                    }
                }
                pos += 1;
            }
        }
        return fromTerms(alloc, new_nv, order, c_buf, e_buf);
    }

    fn freePolySlice(alloc: Allocator, s: []Integer) void {
        for (s) |*p| p.deinit(alloc);
        if (s.len > 0) alloc.free(s);
    }

    fn trimPolySlice(alloc: Allocator, s: []Integer) Allocator.Error![]Integer {
        var n = s.len;
        while (n > 0 and s[n - 1].isZero()) {
            n -= 1;
            s[n].deinit(alloc);
        }
        if (n == 0) {
            if (s.len > 0) alloc.free(s);
            return &.{};
        }
        if (n == s.len) return s;
        return alloc.realloc(s, n);
    }

    /// Content of a univariate polynomial over `R = Z[y_1, ...]`.
    pub fn polyContentOverRing(alloc: Allocator, p: []const Integer) Error!Integer {
        if (p.len == 0) return initZero(0, .degrevlex);
        var g = initZero(p[0].nvars, p[0].order);
        errdefer g.deinit(alloc);
        for (p) |*c| {
            if (c.isZero()) continue;
            const next = try g.gcd(alloc, c);
            g.deinit(alloc);
            g = next;
            if (g.isConstant() and g.leadingCoeff().isOne()) break;
        }
        return g;
    }

    fn polyDivScalarOverRing(alloc: Allocator, p: []const Integer, d: *const Integer) Error![]Integer {
        const out = try alloc.alloc(Integer, p.len);
        for (out) |*x| x.* = initZero(d.nvars, d.order);
        errdefer freePolySlice(alloc, out);
        for (p, 0..) |*c, i| {
            if (!c.isZero()) out[i] = try c.divExact(alloc, d);
        }
        return out;
    }

    /// Pseudo-remainder of `a` by `b` in `R[x]` where `R = Z[y_1, ...]`.
    fn polyPseudoRemOverRing(alloc: Allocator, a: []const Integer, b: []const Integer) Error![]Integer {
        const nv = b[0].nvars;
        const order = b[0].order;
        if (a.len < b.len) {
            const out = try alloc.alloc(Integer, a.len);
            for (out) |*x| x.* = initZero(nv, order);
            errdefer freePolySlice(alloc, out);
            for (a, 0..) |*c, i| out[i] = try c.clone(alloc);
            return out;
        }
        const d_deg = b.len - 1;
        const steps = a.len - d_deg;
        const lc_b = &b[d_deg];

        var r: ?[]Integer = try alloc.alloc(Integer, a.len);
        for (r.?) |*x| x.* = initZero(nv, order);
        errdefer if (r) |rb| freePolySlice(alloc, rb);
        for (a, 0..) |*c, i| r.?[i] = try c.clone(alloc);

        var i: usize = steps;
        while (i > 0) {
            i -= 1;
            var lead = r.?[i + d_deg];
            r.?[i + d_deg] = initZero(nv, order);
            defer lead.deinit(alloc);

            for (0..i + d_deg) |k| {
                if (!r.?[k].isZero()) {
                    const scaled = try r.?[k].mul(alloc, lc_b);
                    r.?[k].deinit(alloc);
                    r.?[k] = scaled;
                }
            }
            if (!lead.isZero()) {
                for (0..d_deg) |j| {
                    if (b[j].isZero()) continue;
                    var prod = try lead.mul(alloc, &b[j]);
                    defer prod.deinit(alloc);
                    const next = try r.?[i + j].sub(alloc, &prod);
                    r.?[i + j].deinit(alloc);
                    r.?[i + j] = next;
                }
            }
        }
        const trimmed = try trimPolySlice(alloc, r.?);
        r = null;
        return trimmed;
    }

    /// Guaranteed exact recursive primitive PRS GCD over `Z[x_0, ..., x_{n-1}]`.
    fn gcdRecursivePrs(alloc: Allocator, pa: *const Integer, pb: *const Integer, var_idx: u32) Error!Integer {
        const ca_poly = try pa.collectInVar(alloc, var_idx);
        defer freePolySlice(alloc, ca_poly);
        const cb_poly = try pb.collectInVar(alloc, var_idx);
        defer freePolySlice(alloc, cb_poly);

        var cont_a = try polyContentOverRing(alloc, ca_poly);
        defer cont_a.deinit(alloc);
        var cont_b = try polyContentOverRing(alloc, cb_poly);
        defer cont_b.deinit(alloc);
        var cont_g = try cont_a.gcd(alloc, &cont_b);
        defer cont_g.deinit(alloc);

        var a_cur = try polyDivScalarOverRing(alloc, ca_poly, &cont_a);
        defer freePolySlice(alloc, a_cur);
        var b_cur = try polyDivScalarOverRing(alloc, cb_poly, &cont_b);
        defer freePolySlice(alloc, b_cur);

        if (a_cur.len < b_cur.len) std.mem.swap([]Integer, &a_cur, &b_cur);

        while (b_cur.len > 1) {
            const rem = try polyPseudoRemOverRing(alloc, a_cur, b_cur);
            if (rem.len == 0) {
                freePolySlice(alloc, rem);
                break;
            }
            errdefer freePolySlice(alloc, rem);
            var rc = try polyContentOverRing(alloc, rem);
            defer rc.deinit(alloc);
            const rem_pp = try polyDivScalarOverRing(alloc, rem, &rc);
            freePolySlice(alloc, rem);
            freePolySlice(alloc, a_cur);
            a_cur = b_cur;
            b_cur = rem_pp;
        }

        if (b_cur.len == 1) {
            // Coprime in `var_idx`: GCD is just `cont_g` lifted back!
            var one_slice = [_]Integer{cont_g};
            return uncollectInVar(alloc, &one_slice, var_idx, pa.order);
        }

        // Multiply primitive GCD `b_cur` by `cont_g`.
        const scaled = try alloc.alloc(Integer, b_cur.len);
        for (scaled) |*x| x.* = initZero(cont_g.nvars, cont_g.order);
        defer freePolySlice(alloc, scaled);
        for (b_cur, 0..) |*c, i| {
            if (!c.isZero()) scaled[i] = try c.mul(alloc, &cont_g);
        }
        var raw_g = try uncollectInVar(alloc, scaled, var_idx, pa.order);
        defer raw_g.deinit(alloc);
        var pp = try raw_g.primitivePart(alloc);
        defer pp.deinit(alloc);
        const res = pp.prim;
        pp.prim = initZero(pa.nvars, pa.order);
        return res;
    }

    /// Greatest common divisor over `Z[x_0, ..., x_{n-1}]` with `leadingCoeff() > 0` (`gcd(0, 0) = 0`).
    pub fn gcd(self: *const Integer, alloc: Allocator, other: *const Integer) Error!Integer {
        try self.checkRing(other);
        if (self.isZero()) {
            if (other.isZero()) return initZero(self.nvars, self.order);
            return if (other.leadingCoeff().isNegative()) other.neg(alloc) else other.clone(alloc);
        }
        if (other.isZero()) {
            return if (self.leadingCoeff().isNegative()) self.neg(alloc) else self.clone(alloc);
        }

        var ppa = try self.primitivePart(alloc);
        defer ppa.deinit(alloc);
        var ppb = try other.primitivePart(alloc);
        defer ppb.deinit(alloc);

        var cg = IntegerCoeff.zero;
        defer cg.deinit(alloc);
        try cg.gcd(alloc, &ppa.content, &ppb.content);

        if (ppa.prim.isConstant() or ppb.prim.isConstant()) {
            return fromConstant(alloc, self.nvars, self.order, &cg);
        }

        const nv: usize = self.nvars;

        // Extract common monomial factor (min exponent of each variable across all terms).
        const min_exps = try alloc.alloc(u64, nv);
        defer alloc.free(min_exps);
        var has_monomial_gcd = false;
        for (0..nv) |v| {
            var ma: u64 = std.math.maxInt(u64);
            for (0..ppa.prim.coeffs.len) |t| ma = @min(ma, ppa.prim.expAt(t, v));
            var mb: u64 = std.math.maxInt(u64);
            for (0..ppb.prim.coeffs.len) |t| mb = @min(mb, ppb.prim.expAt(t, v));
            min_exps[v] = @min(ma, mb);
            if (min_exps[v] > 0) has_monomial_gcd = true;
        }

        var pa = if (has_monomial_gcd) try ppa.prim.shiftDownExps(alloc, min_exps) else try ppa.prim.clone(alloc);
        defer pa.deinit(alloc);
        var pb = if (has_monomial_gcd) try ppb.prim.shiftDownExps(alloc, min_exps) else try ppb.prim.clone(alloc);
        defer pb.deinit(alloc);

        // Count active variables (those appearing with positive degree in BOTH `pa` and `pb`,
        // or appearing in either).
        var active_count: usize = 0;
        var last_active: u32 = 0;
        var best_var: u32 = 0;
        var best_deg: u64 = std.math.maxInt(u64);
        for (0..nv) |v| {
            const da = (try pa.degree(@intCast(v))).?;
            const db = (try pb.degree(@intCast(v))).?;
            if (da > 0 or db > 0) {
                active_count += 1;
                last_active = @intCast(v);
                if (da > 0 and db > 0) {
                    const md = @min(da, db);
                    if (md < best_deg) {
                        best_deg = md;
                        best_var = @intCast(v);
                    }
                }
            }
        }

        var g_prim = initZero(self.nvars, self.order);
        defer g_prim.deinit(alloc);

        if (active_count == 0) {
            g_prim = try fromI64(alloc, self.nvars, self.order, 1);
        } else if (active_count == 1) {
            // Single active variable: delegate directly to fast univariate modular GCD!
            var ua = try pa.toUnivariate(alloc, last_active);
            defer ua.deinit(alloc);
            var ub = try pb.toUnivariate(alloc, last_active);
            defer ub.deinit(alloc);
            var ug = try ua.gcd(alloc, &ub);
            defer ug.deinit(alloc);
            g_prim = try fromUnivariate(alloc, self.nvars, self.order, last_active, &ug);
        } else if (best_deg == std.math.maxInt(u64)) {
            // Disjoint variable sets! Since pa, pb are primitive, GCD is 1.
            g_prim = try fromI64(alloc, self.nvars, self.order, 1);
        } else {
            // Try Char–Geddes–Gonnet heuristic GCD (`gcdheu`) first!
            var found_heu = false;
            var max_a = try pa.maxAbsCoeff(alloc);
            defer max_a.deinit(alloc);
            var max_b = try pb.maxAbsCoeff(alloc);
            defer max_b.deinit(alloc);

            var xi = if (max_a.order(&max_b) == .lt) try max_a.clone(alloc) else try max_b.clone(alloc);
            defer xi.deinit(alloc);
            try xi.shiftLeft(alloc, &xi, 1);
            var two = try IntegerCoeff.initI64(alloc, 2);
            defer two.deinit(alloc);
            try xi.add(alloc, &xi, &two);

            // Only run heuristic GCD when xi isn't huge and degree isn't huge.
            const max_v_deg = @max((try pa.degree(best_var)).?, (try pb.degree(best_var)).?);
            if (xi.bitLen() <= 96 and max_v_deg <= 20) {
                var attempt: usize = 0;
                while (attempt < 4 and xi.bitLen() <= 160) : (attempt += 1) {
                    var a_ev = try pa.evalOneVar(alloc, best_var, &xi);
                    defer a_ev.deinit(alloc);
                    var b_ev = try pb.evalOneVar(alloc, best_var, &xi);
                    defer b_ev.deinit(alloc);

                    if (!a_ev.isZero() and !b_ev.isZero()) {
                        var g_ev = try a_ev.gcd(alloc, &b_ev);
                        defer g_ev.deinit(alloc);
                        var cand_raw = try unpackSymBase(alloc, &g_ev, best_var, &xi);
                        defer cand_raw.deinit(alloc);
                        var cand_pp = try cand_raw.primitivePart(alloc);
                        defer cand_pp.deinit(alloc);

                        if (!cand_pp.prim.isZero()) {
                            const qa_res = pa.divExact(alloc, &cand_pp.prim);
                            if (qa_res) |qa_val| {
                                var qa = qa_val;
                                qa.deinit(alloc);
                                const qb_res = pb.divExact(alloc, &cand_pp.prim);
                                if (qb_res) |qb_val| {
                                    var qb = qb_val;
                                    qb.deinit(alloc);
                                    g_prim = cand_pp.prim;
                                    cand_pp.prim = initZero(self.nvars, self.order);
                                    found_heu = true;
                                    break;
                                } else |err| switch (err) {
                                    error.NonExactDivision => {},
                                    else => return err,
                                }
                            } else |err| switch (err) {
                                error.NonExactDivision => {},
                                else => return err,
                            }
                        }
                    }

                    // Increase xi = xi * 2 + 1 for next attempt.
                    try xi.shiftLeft(alloc, &xi, 1);
                    try xi.add(alloc, &xi, &IntegerCoeff.one);
                }
            }

            if (!found_heu) {
                // Guaranteed exact fallback: recursive primitive PRS over `best_var`.
                g_prim = try gcdRecursivePrs(alloc, &pa, &pb, best_var);
            }
        }

        var shifted = if (has_monomial_gcd) try g_prim.shiftUpExps(alloc, min_exps) else try g_prim.clone(alloc);
        defer shifted.deinit(alloc);
        return shifted.scale(alloc, &cg);
    }

    // -------------------------------------------------------------------------
    // Multivariate Square-Free Decomposition (Musser/Yun)
    // -------------------------------------------------------------------------

    pub fn squareFree(self: *const Integer, alloc: Allocator) Error!Factorization {
        if (self.isZero()) return .{ .content = .zero, .factors = &.{} };
        var pp = try self.primitivePart(alloc);
        errdefer pp.deinit(alloc);
        if (pp.prim.isConstant()) {
            const c = pp.content;
            pp.content = .zero;
            pp.prim.deinit(alloc);
            return .{ .content = c, .factors = &.{} };
        }

        // g = gcd(f, df/dx_0, ..., df/dx_{n-1})
        var g = try pp.prim.clone(alloc);
        defer g.deinit(alloc);
        for (0..self.nvars) |v| {
            var dv = try pp.prim.derivative(alloc, @intCast(v));
            defer dv.deinit(alloc);
            if (dv.isZero()) continue;
            const next_g = try g.gcd(alloc, &dv);
            g.deinit(alloc);
            g = next_g;
            if (g.isConstant()) break;
        }

        var w = try pp.prim.divExact(alloc, &g);
        defer w.deinit(alloc);
        var c = try g.clone(alloc);
        defer c.deinit(alloc);

        var list: std.ArrayList(Factor) = .empty;
        errdefer {
            for (list.items) |*item| item.poly.deinit(alloc);
            list.deinit(alloc);
        }

        var i: u32 = 1;
        while (!w.isConstant()) : (i += 1) {
            var y = try w.gcd(alloc, &c);
            errdefer y.deinit(alloc);
            var z = try w.divExact(alloc, &y);
            errdefer z.deinit(alloc);
            const next_c = try c.divExact(alloc, &y);
            errdefer {
                var tmp = next_c;
                tmp.deinit(alloc);
            }

            if (!z.isConstant()) {
                try list.append(alloc, .{ .poly = z, .exp = i });
                z = initZero(self.nvars, self.order);
            } else {
                z.deinit(alloc);
            }
            w.deinit(alloc);
            w = y;
            y = initZero(self.nvars, self.order);
            c.deinit(alloc);
            c = next_c;
        }

        const content_out = pp.content;
        pp.content = .zero;
        pp.prim.deinit(alloc);
        return .{
            .content = content_out,
            .factors = try list.toOwnedSlice(alloc),
        };
    }

    /// Complete irreducible factorization of `self` over `Z[x_0, ..., x_{n-1}]`.
    pub fn factor(self: *const Integer, alloc: Allocator) Error!Factorization {
        return @import("factor.zig").factorInt(alloc, self);
    }
};
