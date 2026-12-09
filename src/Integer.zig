// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact 8-byte arbitrary-precision signed integer (`Integer`) with inline small-int storage.
//!
//! ## Representation
//! On 64-bit little-endian targets, `Integer` occupies a single 64-bit word (`raw: u64`):
//! - **Bit 0 == 0 (inline small integer):** signed 63-bit integer `v = @as(i64, @bitCast(raw)) >> 1`
//!   covering `[-2^62, 2^62 - 1]`. Zero is represented by `raw == 0`, so zero-initialized buffers
//!   require no allocation and no `deinit`.
//! - **Bit 0 == 1 (heap `lump.Int`):** 8-byte-aligned pointer `*lump.Int` stored as `ptr_addr | 1`.
//!
//! ## Canonical Invariant
//! Heap values are **always strictly outside** `[-2^62, 2^62 - 1]`. Whenever an operation produces
//! a result that fits in `i63`, it is demoted back to inline form and its heap box is freed.
//!
//! ## Allocator, Aliasing & OOM Safety
//! - Every allocating/mutating method accepts an explicit `std.mem.Allocator` (must match the
//!   allocator used on `deinit`).
//! - Destination-passing methods (`res.add(allocator, &a, &b)`) support arbitrary operand aliasing
//!   (`res == a`, `res == b`, `a == b`).
//! - On `error.OutOfMemory`, `self` remains in a valid, leak-free state.

const std = @import("std");
const builtin = @import("builtin");
const lump = @import("lump");

const Allocator = std.mem.Allocator;

comptime {
    if ((@sizeOf(usize) != 8 and builtin.cpu.arch != .wasm32) or builtin.cpu.arch.endian() != .little) {
        @compileError("chert.Integer requires a 64-bit little-endian target or wasm32 (matching lump)");
    }
    if (@alignOf(lump.Int) < 2) {
        @compileError("lump.Int alignment must be at least 2 bytes for bit-0 pointer tagging");
    }
}

/// Compact 8-byte arbitrary-precision signed integer (`i63` inline, spilling to `lump.Int`).
pub const Integer = struct {
    raw: u64 = 0,

    /// Minimum value stored inline (`-2^62 = -4611686018427387904`).
    pub const min_small: i64 = -(@as(i64, 1) << 62);
    /// Maximum value stored inline (`2^62 - 1 = 4611686018427387903`).
    pub const max_small: i64 = (@as(i64, 1) << 62) - 1;

    /// Canonical inline constants (zero heap allocation, no `deinit` needed).
    pub const zero: Integer = .{ .raw = 0 };
    pub const one: Integer = .{ .raw = 2 };
    pub const neg_one: Integer = .{ .raw = @bitCast(@as(i64, -2)) };

    pub const ParseError = lump.Int.ParseError;
    pub const ToIntError = lump.Int.ToIntError;
    pub const DivError = lump.Int.DivError;
    pub const ExactDivError = Allocator.Error || error{ DivisionByZero, NonExactDivision };
    pub const SqrtError = lump.Int.SqrtError;
    pub const InvertError = Allocator.Error || error{ DivisionByZero, NotInvertible };
    pub const BaseError = lump.Int.BaseError;

    // -------------------------------------------------------------------------
    // Internal representation helpers
    // -------------------------------------------------------------------------

    /// Return `true` iff `self` is stored inline without heap allocation.
    pub inline fn isSmall(self: Integer) bool {
        return (self.raw & 1) == 0;
    }

    /// Return the inline signed 63-bit value (caller must ensure `self.isSmall()`).
    pub inline fn smallVal(self: Integer) i64 {
        std.debug.assert(self.isSmall());
        return @as(i64, @bitCast(self.raw)) >> 1;
    }

    inline fn fromSmallUnchecked(v: i64) Integer {
        std.debug.assert(v >= min_small and v <= max_small);
        return .{ .raw = @bitCast(v << 1) };
    }

    inline fn heapPtr(self: Integer) *lump.Int {
        std.debug.assert(!self.isSmall());
        return @ptrFromInt(@as(usize, @intCast(self.raw & ~@as(u64, 1))));
    }

    inline fn fromHeapPtr(ptr: *lump.Int) Integer {
        const addr: u64 = @intFromPtr(ptr);
        std.debug.assert((addr & 1) == 0);
        return .{ .raw = addr | 1 };
    }

    inline fn fitsSmall(v: i64) bool {
        return v >= min_small and v <= max_small;
    }

    /// Zero-allocation borrowed `lump.Int.Const` view of `self`, using caller-provided
    /// 1-limb stack scratch when `self` is inline.
    pub inline fn asBig(self: *const Integer, scratch: *[1]lump.Limb) lump.Int.Const {
        if (!self.isSmall()) {
            return self.heapPtr().toConst();
        }
        if (self.raw == 0) {
            return lump.Int.Const.fromLimbs(&.{}, false);
        }
        const v = self.smallVal();
        scratch[0] = @abs(v);
        return lump.Int.Const.fromLimbs(scratch[0..1], v < 0);
    }

    /// Take ownership of `big_val.*`, demoting to inline if it fits in `i63`, or moving into
    /// `self`'s heap box (reusing it when already heap-backed).
    /// On success, resets `big_val.* = lump.Int.zero`. On OOM, both `self` and `big_val` are
    /// left completely unchanged so the caller's `defer big_val.deinit(allocator)` frees it cleanly.
    fn assignOwnedBig(self: *Integer, allocator: Allocator, big_val: *lump.Int) Allocator.Error!void {
        if (big_val.toInt(i63)) |small| {
            big_val.deinit(allocator);
            big_val.* = lump.Int.zero;
            self.setSmallInPlace(allocator, small);
            return;
        } else |_| {}

        if (!self.isSmall()) {
            const ptr = self.heapPtr();
            ptr.deinit(allocator);
            ptr.* = big_val.*;
            big_val.* = lump.Int.zero;
            return;
        }
        const ptr = try allocator.create(lump.Int);
        ptr.* = big_val.*;
        big_val.* = lump.Int.zero;
        self.* = fromHeapPtr(ptr);
    }

    inline fn demoteIfSmall(self: *Integer, allocator: Allocator) void {
        const ptr = self.heapPtr();
        if (ptr.limbLength() <= 1) {
            if (ptr.toInt(i63)) |small| {
                ptr.deinit(allocator);
                allocator.destroy(ptr);
                self.* = fromSmallUnchecked(small);
            } else |_| {}
        }
    }

    inline fn setSmallInPlace(self: *Integer, allocator: Allocator, v: i64) void {
        if (!self.isSmall()) {
            const ptr = self.heapPtr();
            ptr.deinit(allocator);
            allocator.destroy(ptr);
        }
        self.* = fromSmallUnchecked(v);
    }

    // -------------------------------------------------------------------------
    // Lifecycle & constructors
    // -------------------------------------------------------------------------

    /// Return canonical zero (no allocation).
    pub fn init() Integer {
        return .zero;
    }

    /// Release heap storage if promoted; safe to call on inline values and leaves `self == .zero`.
    pub fn deinit(self: *Integer, allocator: Allocator) void {
        if (!self.isSmall()) {
            const ptr = self.heapPtr();
            ptr.deinit(allocator);
            allocator.destroy(ptr);
            self.* = .zero;
        }
    }

    /// Exchange two `Integer` values in $O(1)$.
    pub fn swap(a: *Integer, b: *Integer) void {
        const tmp = a.raw;
        a.raw = b.raw;
        b.raw = tmp;
    }

    /// Deep copy `self`.
    pub fn clone(self: *const Integer, allocator: Allocator) Allocator.Error!Integer {
        if (self.isSmall()) return self.*;
        var big_copy = try self.heapPtr().clone(allocator);
        errdefer big_copy.deinit(allocator);
        const ptr = try allocator.create(lump.Int);
        ptr.* = big_copy;
        return fromHeapPtr(ptr);
    }

    /// Construct from `i64` (zero allocation when in `[-2^62, 2^62 - 1]`).
    pub fn initI64(allocator: Allocator, value: i64) Allocator.Error!Integer {
        if (fitsSmall(value)) return fromSmallUnchecked(value);
        var res = Integer.zero;
        try res.setI64(allocator, value);
        return res;
    }

    /// Construct from `u64` (zero allocation when `<= 2^62 - 1`).
    pub fn initU64(allocator: Allocator, value: u64) Allocator.Error!Integer {
        if (value <= @as(u64, @intCast(max_small))) {
            return fromSmallUnchecked(@intCast(value));
        }
        var res = Integer.zero;
        try res.setU64(allocator, value);
        return res;
    }

    /// Construct from any native Zig integer type or `comptime_int`.
    pub fn initInt(allocator: Allocator, value: anytype) Allocator.Error!Integer {
        var res = Integer.zero;
        errdefer res.deinit(allocator);
        try res.setInt(allocator, value);
        return res;
    }

    /// Construct by cloning a `lump.Int`.
    pub fn initFromBig(allocator: Allocator, src: *const lump.Int) Allocator.Error!Integer {
        var res = Integer.zero;
        errdefer res.deinit(allocator);
        try res.setBig(allocator, src);
        return res;
    }

    /// Parse ASCII string in `base` (`0` for `0x`/`0b`/`0` prefix auto-detect, or `2..=62`).
    pub fn initParse(allocator: Allocator, str: []const u8, base: u8) ParseError!Integer {
        var res = Integer.zero;
        errdefer res.deinit(allocator);
        try res.setParse(allocator, str, base);
        return res;
    }

    // -------------------------------------------------------------------------
    // Setters
    // -------------------------------------------------------------------------

    pub fn set(self: *Integer, allocator: Allocator, src: *const Integer) Allocator.Error!void {
        if (self == src) return;
        if (src.isSmall()) {
            self.setSmallInPlace(allocator, src.smallVal());
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().set(allocator, src.heapPtr());
            return;
        }
        var big_copy = try src.heapPtr().clone(allocator);
        defer big_copy.deinit(allocator);
        try self.assignOwnedBig(allocator, &big_copy);
    }

    pub fn setI64(self: *Integer, allocator: Allocator, value: i64) Allocator.Error!void {
        if (fitsSmall(value)) {
            self.setSmallInPlace(allocator, value);
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().setInt(allocator, value);
            return;
        }
        var big = try lump.Int.initInt(allocator, value);
        defer big.deinit(allocator);
        try self.assignOwnedBig(allocator, &big);
    }

    pub fn setU64(self: *Integer, allocator: Allocator, value: u64) Allocator.Error!void {
        if (value <= @as(u64, @intCast(max_small))) {
            self.setSmallInPlace(allocator, @intCast(value));
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().setInt(allocator, value);
            return;
        }
        var big = try lump.Int.initInt(allocator, value);
        defer big.deinit(allocator);
        try self.assignOwnedBig(allocator, &big);
    }

    pub fn setInt(self: *Integer, allocator: Allocator, value: anytype) Allocator.Error!void {
        const T = @TypeOf(value);
        switch (@typeInfo(T)) {
            .comptime_int => {
                if (value >= min_small and value <= max_small) {
                    self.setSmallInPlace(allocator, @as(i64, value));
                    return;
                }
                if (!self.isSmall()) {
                    try self.heapPtr().setInt(allocator, value);
                    return;
                }
                var big = try lump.Int.initInt(allocator, value);
                defer big.deinit(allocator);
                try self.assignOwnedBig(allocator, &big);
            },
            .int => |info| {
                if (info.bits == 0) {
                    self.setSmallInPlace(allocator, 0);
                    return;
                }
                if (comptime info.bits <= 64) {
                    if (info.signedness == .signed) {
                        try self.setI64(allocator, @as(i64, value));
                    } else {
                        try self.setU64(allocator, @as(u64, value));
                    }
                    return;
                }
                if (info.signedness == .signed) {
                    if (value >= min_small and value <= max_small) {
                        self.setSmallInPlace(allocator, @intCast(value));
                        return;
                    }
                } else {
                    if (value <= @as(u64, @intCast(max_small))) {
                        self.setSmallInPlace(allocator, @intCast(value));
                        return;
                    }
                }
                if (!self.isSmall()) {
                    try self.heapPtr().setInt(allocator, value);
                    return;
                }
                var big = try lump.Int.initInt(allocator, value);
                defer big.deinit(allocator);
                try self.assignOwnedBig(allocator, &big);
            },
            else => @compileError("chert.Integer.setInt requires an integer type, got " ++ @typeName(T)),
        }
    }

    pub fn setBig(self: *Integer, allocator: Allocator, src: *const lump.Int) Allocator.Error!void {
        if (src.toInt(i63)) |small| {
            self.setSmallInPlace(allocator, small);
            return;
        } else |_| {}
        if (!self.isSmall()) {
            try self.heapPtr().set(allocator, src);
            return;
        }
        var big_copy = try src.clone(allocator);
        defer big_copy.deinit(allocator);
        try self.assignOwnedBig(allocator, &big_copy);
    }

    pub fn setParse(self: *Integer, allocator: Allocator, str: []const u8, base: u8) ParseError!void {
        var big = try lump.Int.initParse(allocator, str, base);
        defer big.deinit(allocator);
        try self.assignOwnedBig(allocator, &big);
    }

    // -------------------------------------------------------------------------
    // Queries, comparisons & conversions
    // -------------------------------------------------------------------------

    pub inline fn isZero(self: Integer) bool {
        return self.raw == 0;
    }

    pub inline fn isOne(self: Integer) bool {
        return self.raw == one.raw;
    }

    pub inline fn isNegOne(self: Integer) bool {
        return self.raw == neg_one.raw;
    }

    pub inline fn isNegative(self: Integer) bool {
        if (self.isSmall()) return @as(i64, @bitCast(self.raw)) < 0;
        return self.heapPtr().isNegative();
    }

    pub inline fn isPositive(self: Integer) bool {
        if (self.isSmall()) return @as(i64, @bitCast(self.raw)) > 0;
        return self.heapPtr().isPositive();
    }

    pub inline fn isOdd(self: Integer) bool {
        if (self.isSmall()) return (self.raw & 2) != 0;
        return self.heapPtr().isOdd();
    }

    pub inline fn isEven(self: Integer) bool {
        return !self.isOdd();
    }

    pub inline fn sign(self: Integer) i2 {
        if (self.isSmall()) {
            const s: i64 = @bitCast(self.raw);
            if (s < 0) return -1;
            if (s > 0) return 1;
            return 0;
        }
        return self.heapPtr().sign();
    }

    /// Return `ceil(log2(|self| + 1))` (`0` iff `self == 0`).
    pub fn bitLen(self: Integer) usize {
        if (self.isSmall()) {
            if (self.raw == 0) return 0;
            const mag: u64 = @abs(self.smallVal());
            return 64 - @as(usize, @clz(mag));
        }
        return self.heapPtr().bitLength();
    }

    /// Return the 2-adic valuation `v_2(|self|)` (number of trailing zero bits; `0` iff `self == 0`).
    pub fn trailingZeros(self: Integer) usize {
        if (self.isSmall()) {
            if (self.raw == 0) return 0;
            const mag: u64 = @abs(self.smallVal());
            return @as(usize, @ctz(mag));
        }
        const limbs = self.heapPtr().toConst().limbs();
        for (limbs, 0..) |w, i| {
            if (w != 0) return i * 64 + @as(usize, @ctz(w));
        }
        return 0;
    }

    pub fn order(self: Integer, other: *const Integer) std.math.Order {
        if (self.isSmall()) {
            if (other.isSmall()) {
                return std.math.order(@as(i64, @bitCast(self.raw)), @as(i64, @bitCast(other.raw)));
            }
            // Canonical invariant: heap `other` is strictly outside [min_small, max_small].
            return if (other.heapPtr().isNegative()) .gt else .lt;
        }
        if (other.isSmall()) {
            return if (self.heapPtr().isNegative()) .lt else .gt;
        }
        return self.heapPtr().order(other.heapPtr());
    }

    pub fn orderAbs(self: Integer, other: *const Integer) std.math.Order {
        if (self.isSmall() and other.isSmall()) {
            return std.math.order(@abs(self.smallVal()), @abs(other.smallVal()));
        }
        var s1: [1]lump.Limb = undefined;
        var s2: [1]lump.Limb = undefined;
        const b1 = self.asBig(&s1);
        const b2 = other.asBig(&s2);
        return b1.orderAbs(b2.asInt());
    }

    pub inline fn eql(self: Integer, other: *const Integer) bool {
        if (self.raw == other.raw) return true;
        if (self.isSmall() or other.isSmall()) return false;
        return self.heapPtr().eql(other.heapPtr());
    }

    pub fn toInt(self: Integer, comptime T: type) ToIntError!T {
        var scratch: [1]lump.Limb = undefined;
        return self.asBig(&scratch).toInt(T);
    }

    pub fn toFloat64(self: Integer) f64 {
        if (self.isSmall()) return @floatFromInt(self.smallVal());
        return self.heapPtr().toFloat64();
    }

    /// Format `self` in `base` (`0`, `2..=62`, or `-36..=-2` for uppercase). Caller frees slice.
    pub fn toStringAlloc(self: Integer, allocator: Allocator, base: i8) (Allocator.Error || BaseError)![]u8 {
        var scratch: [1]lump.Limb = undefined;
        return self.asBig(&scratch).toStringAlloc(allocator, base);
    }

    pub fn format(self: Integer, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.isSmall()) {
            return w.print("{d}", .{self.smallVal()});
        }
        return self.heapPtr().format(w);
    }

    // -------------------------------------------------------------------------
    // Arithmetic
    // -------------------------------------------------------------------------

    /// In-place negation `self = -self` (may promote if `self == -2^62`).
    pub fn negate(self: *Integer, allocator: Allocator) Allocator.Error!void {
        if (self.isSmall()) {
            const s: i64 = @bitCast(self.raw);
            const res = @subWithOverflow(@as(i64, 0), s);
            if (res[1] == 0) {
                self.raw = @bitCast(res[0]);
                return;
            }
            // -(-2^62) = +2^62 (promotes to heap).
            try self.setU64(allocator, @as(u64, 1) << 62);
            return;
        }
        const ptr = self.heapPtr();
        ptr.negate();
        // If `ptr` was `+2^62`, `-ptr == -2^62 == min_small`, which MUST demote to inline!
        if (ptr.toInt(i63)) |small| {
            ptr.deinit(allocator);
            allocator.destroy(ptr);
            self.* = fromSmallUnchecked(small);
        } else |_| {}
    }

    /// `self = -a` (aliasing-safe).
    pub fn neg(self: *Integer, allocator: Allocator, a: *const Integer) Allocator.Error!void {
        if (self == a) return self.negate(allocator);
        if (a.isSmall()) {
            const s: i64 = @bitCast(a.raw);
            const res = @subWithOverflow(@as(i64, 0), s);
            if (res[1] == 0) {
                self.setSmallInPlace(allocator, res[0] >> 1);
                return;
            }
            try self.setU64(allocator, @as(u64, 1) << 62);
            return;
        }
        var tmp = try a.heapPtr().clone(allocator);
        defer tmp.deinit(allocator);
        tmp.negate();
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// In-place absolute value `self = |self|` (may promote if `self == -2^62`).
    pub fn absInPlace(self: *Integer, allocator: Allocator) Allocator.Error!void {
        if (self.isNegative()) try self.negate(allocator);
    }

    /// `self = |a|` (aliasing-safe).
    pub fn abs(self: *Integer, allocator: Allocator, a: *const Integer) Allocator.Error!void {
        if (a.isNegative()) return self.neg(allocator, a);
        return self.set(allocator, a);
    }

    /// `self = a + b` (aliasing-safe, reuses heap buffer in-place when `!self.isSmall()`).
    pub fn add(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isSmall() and b.isSmall()) {
            const sum = @addWithOverflow(@as(i64, @bitCast(a.raw)), @as(i64, @bitCast(b.raw)));
            if (sum[1] == 0) {
                self.setSmallInPlace(allocator, sum[0] >> 1);
                return;
            }
            const exact: i64 = a.smallVal() + b.smallVal();
            try self.setI64(allocator, exact);
            return;
        }
        var s1: [1]lump.Limb = undefined;
        var s2: [1]lump.Limb = undefined;
        const ba = a.asBig(&s1);
        const bb = b.asBig(&s2);
        if (!self.isSmall()) {
            try self.heapPtr().add(allocator, ba.asInt(), bb.asInt());
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.add(allocator, ba.asInt(), bb.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self = a - b` (aliasing-safe, reuses heap buffer in-place when `!self.isSmall()`).
    pub fn sub(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isSmall() and b.isSmall()) {
            const diff = @subWithOverflow(@as(i64, @bitCast(a.raw)), @as(i64, @bitCast(b.raw)));
            if (diff[1] == 0) {
                self.setSmallInPlace(allocator, diff[0] >> 1);
                return;
            }
            const exact: i64 = a.smallVal() - b.smallVal();
            try self.setI64(allocator, exact);
            return;
        }
        var s1: [1]lump.Limb = undefined;
        var s2: [1]lump.Limb = undefined;
        const ba = a.asBig(&s1);
        const bb = b.asBig(&s2);
        if (!self.isSmall()) {
            try self.heapPtr().sub(allocator, ba.asInt(), bb.asInt());
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.sub(allocator, ba.asInt(), bb.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self = a * b` (aliasing-safe, reuses heap buffer in-place when `!self.isSmall()`).
    pub fn mul(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isSmall() and b.isSmall()) {
            const prod: i128 = @as(i128, a.smallVal()) * @as(i128, b.smallVal());
            if (prod >= min_small and prod <= max_small) {
                self.setSmallInPlace(allocator, @intCast(prod));
                return;
            }
            try self.setInt(allocator, prod);
            return;
        }
        if (b.isSmall()) {
            const bv = b.smallVal();
            if (bv == 0) {
                self.setSmallInPlace(allocator, 0);
                return;
            }
            if (!self.isSmall()) {
                try self.heapPtr().mulI64(allocator, a.heapPtr(), bv);
                self.demoteIfSmall(allocator);
                return;
            }
            var tmp = lump.Int.zero;
            defer tmp.deinit(allocator);
            try tmp.mulI64(allocator, a.heapPtr(), bv);
            try self.assignOwnedBig(allocator, &tmp);
            return;
        }
        if (a.isSmall()) {
            const av = a.smallVal();
            if (av == 0) {
                self.setSmallInPlace(allocator, 0);
                return;
            }
            if (!self.isSmall()) {
                try self.heapPtr().mulI64(allocator, b.heapPtr(), av);
                self.demoteIfSmall(allocator);
                return;
            }
            var tmp = lump.Int.zero;
            defer tmp.deinit(allocator);
            try tmp.mulI64(allocator, b.heapPtr(), av);
            try self.assignOwnedBig(allocator, &tmp);
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().mul(allocator, a.heapPtr(), b.heapPtr());
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.mul(allocator, a.heapPtr(), b.heapPtr());
        try self.assignOwnedBig(allocator, &tmp);
    }

    inline fn cmpLimbs(a: []const u64, b: []const u64) std.math.Order {
        if (a.len != b.len) return std.math.order(a.len, b.len);
        var i = a.len;
        while (i > 0) {
            i -= 1;
            if (a[i] != b[i]) return std.math.order(a[i], b[i]);
        }
        return .eq;
    }

    /// Zero-allocation stack-buffered `self += (-1)^is_sub * (a * b)` for products & accumulators
    /// up to 64 limbs (4096 bits), avoiding `lump.Int.addMul`'s per-call temporary allocation.
    fn addSubMulFast(
        self: *Integer,
        allocator: Allocator,
        a: *const Integer,
        b: *const Integer,
        comptime is_sub: bool,
    ) Allocator.Error!bool {
        var sa: [1]lump.Limb = undefined;
        var sb: [1]lump.Limb = undefined;
        var ss: [1]lump.Limb = undefined;
        const ba = a.asBig(&sa);
        const bb = b.asBig(&sb);
        const bs = self.asBig(&ss);
        const al = ba.limbs();
        const bl = bb.limbs();
        const sl = bs.limbs();
        const max_limbs: usize = 64;
        if (al.len + bl.len > max_limbs or sl.len > max_limbs) return false;

        var prod_buf: [max_limbs]u64 = undefined;
        var pn: usize = undefined;
        if (bl.len == 1) {
            const carry = lump.limbs.mulLimb(prod_buf[0..al.len], al, bl[0]);
            if (carry != 0) {
                prod_buf[al.len] = carry;
                pn = al.len + 1;
            } else {
                pn = al.len;
            }
        } else if (al.len == 1) {
            const carry = lump.limbs.mulLimb(prod_buf[0..bl.len], bl, al[0]);
            if (carry != 0) {
                prod_buf[bl.len] = carry;
                pn = bl.len + 1;
            } else {
                pn = bl.len;
            }
        } else {
            pn = al.len + bl.len;
            if (al.len >= bl.len) {
                _ = try lump.limbs.mul(allocator, prod_buf[0..pn], al, bl);
            } else {
                _ = try lump.limbs.mul(allocator, prod_buf[0..pn], bl, al);
            }
        }
        while (pn > 0 and prod_buf[pn - 1] == 0) pn -= 1;
        if (pn == 0) return true;

        const pl = prod_buf[0..pn];
        const prod_neg = (ba.isNegative() != bb.isNegative()) != is_sub;

        var res_buf: [max_limbs + 1]u64 = undefined;
        var rn: usize = 0;
        var res_neg = false;

        if (sl.len == 0) {
            @memcpy(res_buf[0..pn], pl);
            rn = pn;
            res_neg = prod_neg;
        } else if (bs.isNegative() == prod_neg) {
            res_neg = prod_neg;
            if (sl.len >= pn) {
                const c = lump.limbs.add(res_buf[0..sl.len], sl, pl);
                rn = sl.len;
                if (c != 0) {
                    res_buf[rn] = c;
                    rn += 1;
                }
            } else {
                const c = lump.limbs.add(res_buf[0..pn], pl, sl);
                rn = pn;
                if (c != 0) {
                    res_buf[rn] = c;
                    rn += 1;
                }
            }
        } else {
            switch (cmpLimbs(sl, pl)) {
                .eq => {
                    self.setSmallInPlace(allocator, 0);
                    return true;
                },
                .gt => {
                    _ = lump.limbs.sub(res_buf[0..sl.len], sl, pl);
                    rn = sl.len;
                    while (rn > 0 and res_buf[rn - 1] == 0) rn -= 1;
                    res_neg = bs.isNegative();
                },
                .lt => {
                    _ = lump.limbs.sub(res_buf[0..pn], pl, sl);
                    rn = pn;
                    while (rn > 0 and res_buf[rn - 1] == 0) rn -= 1;
                    res_neg = prod_neg;
                },
            }
        }

        if (rn == 0) {
            self.setSmallInPlace(allocator, 0);
            return true;
        }
        if (rn == 1) {
            const w = res_buf[0];
            if (!res_neg and w <= @as(u64, @intCast(max_small))) {
                self.setSmallInPlace(allocator, @intCast(w));
                return true;
            }
            if (res_neg and w <= (@as(u64, 1) << 62)) {
                const sv: i64 = if (w == (@as(u64, 1) << 62)) min_small else -@as(i64, @intCast(w));
                self.setSmallInPlace(allocator, sv);
                return true;
            }
        }

        if (!self.isSmall()) {
            try self.heapPtr().setLimbs(allocator, res_buf[0..rn], res_neg);
            return true;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.setLimbs(allocator, res_buf[0..rn], res_neg);
        try self.assignOwnedBig(allocator, &tmp);
        return true;
    }

    /// `self += a * b` (aliasing-safe, zero-allocation stack-buffered up to 4096 bits when `!self.isSmall()`).
    pub fn addMul(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isZero() or b.isZero()) return;
        if (self.isZero()) return self.mul(allocator, a, b);
        if (self.isSmall() and a.isSmall() and b.isSmall()) {
            const acc: i128 = @as(i128, self.smallVal()) + @as(i128, a.smallVal()) * @as(i128, b.smallVal());
            if (acc >= min_small and acc <= max_small) {
                self.* = fromSmallUnchecked(@intCast(acc));
                return;
            }
            try self.setInt(allocator, acc);
            return;
        }
        if (try self.addSubMulFast(allocator, a, b, false)) return;
        if (!self.isSmall()) {
            if (b.isSmall()) {
                var s1: [1]lump.Limb = undefined;
                const ba = a.asBig(&s1);
                const bv = b.smallVal();
                if (bv > 0) {
                    try self.heapPtr().addMulU64(allocator, ba.asInt(), @intCast(bv));
                } else {
                    try self.heapPtr().subMulU64(allocator, ba.asInt(), @abs(bv));
                }
            } else if (a.isSmall()) {
                const av = a.smallVal();
                if (av > 0) {
                    try self.heapPtr().addMulU64(allocator, b.heapPtr(), @intCast(av));
                } else {
                    try self.heapPtr().subMulU64(allocator, b.heapPtr(), @abs(av));
                }
            } else {
                try self.heapPtr().addMul(allocator, a.heapPtr(), b.heapPtr());
            }
            self.demoteIfSmall(allocator);
            return;
        }
        // self is small non-zero, at least one of a, b is big
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.setInt(allocator, self.smallVal());
        if (b.isSmall()) {
            const bv = b.smallVal();
            if (bv > 0) {
                try tmp.addMulU64(allocator, a.heapPtr(), @intCast(bv));
            } else {
                try tmp.subMulU64(allocator, a.heapPtr(), @abs(bv));
            }
        } else if (a.isSmall()) {
            const av = a.smallVal();
            if (av > 0) {
                try tmp.addMulU64(allocator, b.heapPtr(), @intCast(av));
            } else {
                try tmp.subMulU64(allocator, b.heapPtr(), @abs(av));
            }
        } else {
            try tmp.addMul(allocator, a.heapPtr(), b.heapPtr());
        }
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self -= a * b` (aliasing-safe, zero-allocation stack-buffered up to 4096 bits when `!self.isSmall()`).
    pub fn subMul(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isZero() or b.isZero()) return;
        if (self.isSmall() and a.isSmall() and b.isSmall()) {
            const acc: i128 = @as(i128, self.smallVal()) - @as(i128, a.smallVal()) * @as(i128, b.smallVal());
            if (acc >= min_small and acc <= max_small) {
                self.* = fromSmallUnchecked(@intCast(acc));
                return;
            }
            try self.setInt(allocator, acc);
            return;
        }
        if (try self.addSubMulFast(allocator, a, b, true)) return;
        if (!self.isSmall()) {
            if (b.isSmall()) {
                var s1: [1]lump.Limb = undefined;
                const ba = a.asBig(&s1);
                const bv = b.smallVal();
                if (bv > 0) {
                    try self.heapPtr().subMulU64(allocator, ba.asInt(), @intCast(bv));
                } else {
                    try self.heapPtr().addMulU64(allocator, ba.asInt(), @abs(bv));
                }
            } else if (a.isSmall()) {
                const av = a.smallVal();
                if (av > 0) {
                    try self.heapPtr().subMulU64(allocator, b.heapPtr(), @intCast(av));
                } else {
                    try self.heapPtr().addMulU64(allocator, b.heapPtr(), @abs(av));
                }
            } else {
                try self.heapPtr().subMul(allocator, a.heapPtr(), b.heapPtr());
            }
            self.demoteIfSmall(allocator);
            return;
        }
        // self is small, at least one of a, b is big
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.setInt(allocator, self.smallVal());
        if (b.isSmall()) {
            const bv = b.smallVal();
            if (bv > 0) {
                try tmp.subMulU64(allocator, a.heapPtr(), @intCast(bv));
            } else {
                try tmp.addMulU64(allocator, a.heapPtr(), @abs(bv));
            }
        } else if (a.isSmall()) {
            const av = a.smallVal();
            if (av > 0) {
                try tmp.subMulU64(allocator, b.heapPtr(), @intCast(av));
            } else {
                try tmp.addMulU64(allocator, b.heapPtr(), @abs(av));
            }
        } else {
            try tmp.subMul(allocator, a.heapPtr(), b.heapPtr());
        }
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self = a << bits` (aliasing-safe, in-place when `!self.isSmall()`).
    pub fn shiftLeft(self: *Integer, allocator: Allocator, a: *const Integer, bits: usize) Allocator.Error!void {
        if (a.isZero() or bits == 0) return self.set(allocator, a);
        if (a.isSmall() and bits < 63) {
            const shifted: i128 = @as(i128, a.smallVal()) << @intCast(bits);
            if (shifted >= min_small and shifted <= max_small) {
                self.setSmallInPlace(allocator, @intCast(shifted));
                return;
            }
        }
        var s1: [1]lump.Limb = undefined;
        const ba = a.asBig(&s1);
        const a_ptr = if (a.isSmall()) ba.asInt() else a.heapPtr();
        if (!self.isSmall()) {
            try self.heapPtr().shiftLeft(allocator, a_ptr, bits);
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.shiftLeft(allocator, a_ptr, bits);
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self = trunc(a / 2^bits)` (aliasing-safe, in-place when `!self.isSmall()`).
    pub fn shiftRightTrunc(self: *Integer, allocator: Allocator, a: *const Integer, bits: usize) Allocator.Error!void {
        if (a.isZero() or bits == 0) return self.set(allocator, a);
        if (a.isSmall()) {
            if (bits >= 63) {
                self.setSmallInPlace(allocator, 0);
                return;
            }
            const v = a.smallVal();
            const mag: u64 = @abs(v) >> @intCast(bits);
            const res: i64 = if (v < 0) -@as(i64, @intCast(mag)) else @intCast(mag);
            self.setSmallInPlace(allocator, res);
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().shiftRightTruncating(allocator, a.heapPtr(), bits);
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.shiftRightTruncating(allocator, a.heapPtr(), bits);
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// `self = floor(a / 2^bits)` (aliasing-safe, in-place when `!self.isSmall()`).
    pub fn shiftRightFloor(self: *Integer, allocator: Allocator, a: *const Integer, bits: usize) Allocator.Error!void {
        if (a.isZero() or bits == 0) return self.set(allocator, a);
        if (a.isSmall()) {
            if (bits >= 63) {
                self.setSmallInPlace(allocator, if (a.isNegative()) -1 else 0);
                return;
            }
            const res: i64 = a.smallVal() >> @intCast(bits);
            self.setSmallInPlace(allocator, res);
            return;
        }
        if (!self.isSmall()) {
            try self.heapPtr().shiftRightFloor(allocator, a.heapPtr(), bits);
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.shiftRightFloor(allocator, a.heapPtr(), bits);
        try self.assignOwnedBig(allocator, &tmp);
    }

    // -------------------------------------------------------------------------
    // Division, modulo, powers, roots & number theory
    // -------------------------------------------------------------------------

    /// Truncated division with remainder: `n = q * d + r`, `r` has sign of `n` (or `0`).
    /// Supports aliasing among `q`, `n`, `d` and among `r`, `n`, `d` (`q` and `r` must be distinct).
    pub fn divRemTrunc(q: *Integer, allocator: Allocator, r: *Integer, n: *const Integer, d: *const Integer) DivError!void {
        std.debug.assert(q != r);
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const nv = n.smallVal();
            const dv = d.smallVal();
            const qv = @divTrunc(nv, dv);
            const rv = @rem(nv, dv);
            if (fitsSmall(qv)) {
                q.setSmallInPlace(allocator, qv);
            } else {
                // Only happens for (-2^62) / (-1) = +2^62.
                try q.setI64(allocator, qv);
            }
            r.setSmallInPlace(allocator, rv);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var bq = lump.Int.zero;
        defer bq.deinit(allocator);
        var br = lump.Int.zero;
        defer br.deinit(allocator);
        try bq.divRemTruncating(allocator, &br, bn.asInt(), bd.asInt());

        var new_q = Integer.zero;
        errdefer new_q.deinit(allocator);
        var new_r = Integer.zero;
        errdefer new_r.deinit(allocator);

        try new_q.assignOwnedBig(allocator, &bq);
        try new_r.assignOwnedBig(allocator, &br);

        q.deinit(allocator);
        q.* = new_q;
        r.deinit(allocator);
        r.* = new_r;
    }

    pub fn divTrunc(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const qv = @divTrunc(n.smallVal(), d.smallVal());
            try self.setI64(allocator, qv);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.divTrunc(allocator, bn.asInt(), bd.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    pub fn remTrunc(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            self.setSmallInPlace(allocator, @rem(n.smallVal(), d.smallVal()));
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.remTrunc(allocator, bn.asInt(), bd.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Floored division with remainder: `n = q * d + r`, `r` has sign of `d` (or `0`).
    pub fn divRemFloor(q: *Integer, allocator: Allocator, r: *Integer, n: *const Integer, d: *const Integer) DivError!void {
        std.debug.assert(q != r);
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const nv = n.smallVal();
            const dv = d.smallVal();
            const qv = @divFloor(nv, dv);
            const rv = nv - qv * dv;
            if (fitsSmall(qv)) {
                q.setSmallInPlace(allocator, qv);
            } else {
                try q.setI64(allocator, qv);
            }
            r.setSmallInPlace(allocator, rv);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var bq = lump.Int.zero;
        defer bq.deinit(allocator);
        var br = lump.Int.zero;
        defer br.deinit(allocator);
        try bq.divRemFloor(allocator, &br, bn.asInt(), bd.asInt());

        var new_q = Integer.zero;
        errdefer new_q.deinit(allocator);
        var new_r = Integer.zero;
        errdefer new_r.deinit(allocator);

        try new_q.assignOwnedBig(allocator, &bq);
        try new_r.assignOwnedBig(allocator, &br);

        q.deinit(allocator);
        q.* = new_q;
        r.deinit(allocator);
        r.* = new_r;
    }

    pub fn divFloor(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const qv = @divFloor(n.smallVal(), d.smallVal());
            try self.setI64(allocator, qv);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.divFloor(allocator, bn.asInt(), bd.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    pub fn remFloor(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const nv = n.smallVal();
            const dv = d.smallVal();
            const rv = nv - @divFloor(nv, dv) * dv;
            self.setSmallInPlace(allocator, rv);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.remFloor(allocator, bn.asInt(), bd.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Checked exact division: computes `n / d` and returns `error.NonExactDivision` if `d` does not divide `n`.
    pub fn divExactChecked(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) ExactDivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            const nv = n.smallVal();
            const dv = d.smallVal();
            if (@rem(nv, dv) != 0) return error.NonExactDivision;
            try self.setI64(allocator, @divTrunc(nv, dv));
            return;
        }
        var q = Integer.zero;
        defer q.deinit(allocator);
        var r = Integer.zero;
        defer r.deinit(allocator);
        try q.divRemTrunc(allocator, &r, n, d);
        if (!r.isZero()) return error.NonExactDivision;
        self.deinit(allocator);
        self.* = q;
        q = .zero;
    }

    /// Unchecked exact division (`d` MUST divide `n`; caller guarantees divisibility).
    pub fn divExact(self: *Integer, allocator: Allocator, n: *const Integer, d: *const Integer) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        if (n.isSmall() and d.isSmall()) {
            try self.setI64(allocator, @divTrunc(n.smallVal(), d.smallVal()));
            return;
        }
        if (d.isSmall() and !n.isSmall()) {
            const dv = d.smallVal();
            const d_mag: u64 = @abs(dv);
            if (!self.isSmall()) {
                try self.heapPtr().divExactU64(allocator, n.heapPtr(), d_mag);
                if (dv < 0) self.heapPtr().negate();
                self.demoteIfSmall(allocator);
                return;
            }
            var tmp = lump.Int.zero;
            defer tmp.deinit(allocator);
            try tmp.divExactU64(allocator, n.heapPtr(), d_mag);
            if (dv < 0) tmp.negate();
            try self.assignOwnedBig(allocator, &tmp);
            return;
        }
        var sn: [1]lump.Limb = undefined;
        var sd: [1]lump.Limb = undefined;
        const bn = n.asBig(&sn);
        const bd = d.asBig(&sd);
        const n_ptr = if (n.isSmall()) bn.asInt() else n.heapPtr();
        const d_ptr = if (d.isSmall()) bd.asInt() else d.heapPtr();
        if (!self.isSmall()) {
            try self.heapPtr().divExact(allocator, n_ptr, d_ptr);
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.divExact(allocator, bn.asInt(), bd.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Non-negative remainder `self mod d` in `[0, d - 1]` (zero allocation).
    pub fn modU64(self: Integer, d: u64) error{DivisionByZero}!u64 {
        if (d == 0) return error.DivisionByZero;
        if (d == 1) return 0;
        if (self.isSmall()) {
            const v = self.smallVal();
            if (v >= 0) return @as(u64, @intCast(v)) % d;
            const r = @abs(v) % d;
            return if (r == 0) 0 else d - r;
        }
        return self.heapPtr().modU64(d);
    }

    pub fn isDivisibleBy(self: *const Integer, allocator: Allocator, d: *const Integer) Allocator.Error!bool {
        if (d.isZero()) return self.isZero();
        if (self.isSmall() and d.isSmall()) {
            return @rem(self.smallVal(), d.smallVal()) == 0;
        }
        var s1: [1]lump.Limb = undefined;
        var s2: [1]lump.Limb = undefined;
        const b1 = self.asBig(&s1);
        const b2 = d.asBig(&s2);
        return b1.inner.isDivisibleBy(allocator, b2.asInt());
    }

    /// `self = base^exp` (`0^0 = 1`, aliasing-safe).
    pub fn pow(self: *Integer, allocator: Allocator, base: *const Integer, exp: u64) Allocator.Error!void {
        if (exp == 0) {
            self.setSmallInPlace(allocator, 1);
            return;
        }
        if (exp == 1) return self.set(allocator, base);
        if (base.isZero()) {
            self.setSmallInPlace(allocator, 0);
            return;
        }
        if (base.isOne()) {
            self.setSmallInPlace(allocator, 1);
            return;
        }
        if (base.isNegOne()) {
            self.setSmallInPlace(allocator, if ((exp & 1) == 0) 1 else -1);
            return;
        }
        var sb: [1]lump.Limb = undefined;
        const bb = base.asBig(&sb);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.pow(allocator, bb.asInt(), exp);
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Non-negative greatest common divisor `gcd(|a|, |b|)` (`gcd(0, 0) = 0`, aliasing-safe).
    pub fn gcd(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isZero() and b.isZero()) {
            self.setSmallInPlace(allocator, 0);
            return;
        }
        if (a.isSmall() and b.isSmall()) {
            const g = std.math.gcd(@abs(a.smallVal()), @abs(b.smallVal()));
            try self.setU64(allocator, g);
            return;
        }
        if (b.isSmall()) {
            const bv = @abs(b.smallVal());
            if (bv == 0) return self.abs(allocator, a);
            const g = try lump.Int.gcdU64(null, allocator, a.heapPtr(), bv);
            try self.setU64(allocator, g);
            return;
        }
        if (a.isSmall()) {
            const av = @abs(a.smallVal());
            if (av == 0) return self.abs(allocator, b);
            const g = try lump.Int.gcdU64(null, allocator, b.heapPtr(), av);
            try self.setU64(allocator, g);
            return;
        }
        if (!self.isSmall()) {
            errdefer self.demoteIfSmall(allocator);
            try self.heapPtr().gcd(allocator, a.heapPtr(), b.heapPtr());
            self.demoteIfSmall(allocator);
            return;
        }
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.gcd(allocator, a.heapPtr(), b.heapPtr());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Extended GCD: sets `self = gcd(|a|, |b|) >= 0` and optional Bézout coefficients `s, t`
    /// satisfying `a * s + b * t = self` (aliasing-safe with `a`/`b`; output pointers must be distinct).
    pub fn gcdExt(
        self: *Integer,
        allocator: Allocator,
        s_out: ?*Integer,
        t_out: ?*Integer,
        a: *const Integer,
        b: *const Integer,
    ) Allocator.Error!void {
        if (s_out) |sp| std.debug.assert(sp != self);
        if (t_out) |tp| std.debug.assert(tp != self);
        if (s_out != null and t_out != null) std.debug.assert(s_out.? != t_out.?);

        var sa: [1]lump.Limb = undefined;
        var sb: [1]lump.Limb = undefined;
        const ba = a.asBig(&sa);
        const bb = b.asBig(&sb);

        var bg = lump.Int.zero;
        defer bg.deinit(allocator);
        var bs = lump.Int.zero;
        defer bs.deinit(allocator);
        var bt = lump.Int.zero;
        defer bt.deinit(allocator);

        try bg.extendedGcd(
            allocator,
            if (s_out != null) &bs else null,
            if (t_out != null) &bt else null,
            ba.asInt(),
            bb.asInt(),
        );

        var new_g = Integer.zero;
        errdefer new_g.deinit(allocator);
        var new_s = Integer.zero;
        errdefer new_s.deinit(allocator);
        var new_t = Integer.zero;
        errdefer new_t.deinit(allocator);

        try new_g.assignOwnedBig(allocator, &bg);
        if (s_out != null) {
            try new_s.assignOwnedBig(allocator, &bs);
        }
        if (t_out != null) {
            try new_t.assignOwnedBig(allocator, &bt);
        }

        self.deinit(allocator);
        self.* = new_g;
        if (s_out) |sp| {
            sp.deinit(allocator);
            sp.* = new_s;
        }
        if (t_out) |tp| {
            tp.deinit(allocator);
            tp.* = new_t;
        }
    }

    /// Non-negative least common multiple (`lcm(a, 0) = 0`, aliasing-safe).
    pub fn lcm(self: *Integer, allocator: Allocator, a: *const Integer, b: *const Integer) Allocator.Error!void {
        if (a.isZero() or b.isZero()) {
            self.setSmallInPlace(allocator, 0);
            return;
        }
        if (a.isSmall() and b.isSmall()) {
            const ua: u64 = @abs(a.smallVal());
            const ub: u64 = @abs(b.smallVal());
            const g = std.math.gcd(ua, ub);
            const prod: u128 = @as(u128, ua / g) * @as(u128, ub);
            if (prod <= @as(u128, @intCast(max_small))) {
                self.setSmallInPlace(allocator, @intCast(prod));
                return;
            }
            try self.setInt(allocator, prod);
            return;
        }
        if (!self.isSmall() and b.isSmall()) {
            const ub: u64 = @abs(b.smallVal());
            if (ub == 1) {
                try self.abs(allocator, a);
                return;
            }
            var sa: [1]lump.Limb = undefined;
            const ba = a.asBig(&sa);
            const rem = lump.limbs.modLimb(ba.limbs(), ub);
            const g = std.math.gcd(ub, rem);
            const mult = ub / g;
            if (self != a) try self.heapPtr().set(allocator, ba.asInt());
            self.heapPtr().absInPlace();
            if (mult != 1) try self.heapPtr().mulU64(allocator, self.heapPtr(), mult);
            return;
        }
        var s1: [1]lump.Limb = undefined;
        var s2: [1]lump.Limb = undefined;
        const ba = a.asBig(&s1);
        const bb = b.asBig(&s2);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.lcm(allocator, ba.asInt(), bb.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Modular inverse `a^-1 mod |m|` in `[0, |m| - 1]`.
    pub fn invertMod(self: *Integer, allocator: Allocator, a: *const Integer, m: *const Integer) InvertError!void {
        if (m.isZero()) return error.DivisionByZero;
        var sa: [1]lump.Limb = undefined;
        var sm: [1]lump.Limb = undefined;
        const ba = a.asBig(&sa);
        const bm = m.asBig(&sm);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.invertMod(allocator, ba.asInt(), bm.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Integer floor square root `floor(sqrt(a))` (`error.NegativeOperand` if `a < 0`).
    pub fn sqrt(self: *Integer, allocator: Allocator, a: *const Integer) SqrtError!void {
        if (a.isNegative()) return error.NegativeOperand;
        if (a.isSmall()) {
            const r = std.math.sqrt(@as(u64, @intCast(a.smallVal())));
            self.setSmallInPlace(allocator, @intCast(r));
            return;
        }
        var sa: [1]lump.Limb = undefined;
        const ba = a.asBig(&sa);
        var tmp = lump.Int.zero;
        defer tmp.deinit(allocator);
        try tmp.sqrt(allocator, ba.asInt());
        try self.assignOwnedBig(allocator, &tmp);
    }

    /// Floor square root and remainder: `a = root^2 + rem` with `0 <= rem <= 2*root`.
    pub fn sqrtRem(root: *Integer, allocator: Allocator, rem: *Integer, a: *const Integer) SqrtError!void {
        std.debug.assert(root != rem);
        if (a.isNegative()) return error.NegativeOperand;
        if (a.isSmall()) {
            const v: u64 = @intCast(a.smallVal());
            const r: u64 = std.math.sqrt(v);
            root.setSmallInPlace(allocator, @intCast(r));
            rem.setSmallInPlace(allocator, @intCast(v - r * r));
            return;
        }
        var sa: [1]lump.Limb = undefined;
        const ba = a.asBig(&sa);
        var brt = lump.Int.zero;
        defer brt.deinit(allocator);
        var brm = lump.Int.zero;
        defer brm.deinit(allocator);
        try brt.sqrtRem(allocator, &brm, ba.asInt());

        var new_root = Integer.zero;
        errdefer new_root.deinit(allocator);
        var new_rem = Integer.zero;
        errdefer new_rem.deinit(allocator);

        try new_root.assignOwnedBig(allocator, &brt);
        try new_rem.assignOwnedBig(allocator, &brm);

        root.deinit(allocator);
        root.* = new_root;
        rem.deinit(allocator);
        rem.* = new_rem;
    }
};
