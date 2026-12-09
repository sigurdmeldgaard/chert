// SPDX-License-Identifier: MIT OR Apache-2.0
//! Comprehensive unit, boundary, aliasing, OOM, and reference cross-check tests for Layer 0.

const std = @import("std");
const lump = @import("lump");
const chert = @import("chert.zig");

const Integer = chert.Integer;
const Rational = chert.Rational;
const Modulus = chert.Modulus;
const primes = chert.primes;

fn expectIntegerMatchesLump(alloc: std.mem.Allocator, a: *const Integer, expected: *const lump.Int) !void {
    const s1 = try a.toStringAlloc(alloc, 10);
    defer alloc.free(s1);
    const s2 = try expected.toStringAlloc(alloc, 10);
    defer alloc.free(s2);
    try std.testing.expectEqualStrings(s2, s1);

    // Check canonical inline/heap invariant: heap iff strictly outside [min_small, max_small].
    const fits = expected.toInt(i63);
    if (fits) |_| {
        try std.testing.expect(a.isSmall());
    } else |_| {
        try std.testing.expect(!a.isSmall());
    }
}

fn expectRationalMatchesLump(alloc: std.mem.Allocator, r: *const Rational, expected: *const lump.Rational) !void {
    const s1 = try r.toStringAlloc(alloc, 10);
    defer alloc.free(s1);
    const s2 = try expected.toStringAlloc(alloc, 10);
    defer alloc.free(s2);
    try std.testing.expectEqualStrings(s2, s1);
    try std.testing.expect(r.den.isPositive());
    if (r.isZero()) {
        try std.testing.expect(r.den.isOne());
    }
}

test "Integer layout, inline/heap boundaries, promotion and demotion" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Integer));
    try std.testing.expectEqual(@as(u64, 0), Integer.zero.raw);
    try std.testing.expect(Integer.zero.isSmall());
    try std.testing.expect(Integer.one.isSmall());
    try std.testing.expect(Integer.neg_one.isSmall());

    const boundaries = [_]i128{
        0,
        1,
        -1,
        2,
        -2,
        Integer.max_small - 1,
        Integer.max_small,
        @as(i128, Integer.max_small) + 1,
        @as(i128, Integer.max_small) + 2,
        Integer.min_small + 1,
        Integer.min_small,
        @as(i128, Integer.min_small) - 1,
        @as(i128, Integer.min_small) - 2,
        std.math.maxInt(i64),
        std.math.minInt(i64),
        @as(i128, std.math.maxInt(u64)),
        @as(i128, std.math.maxInt(u64)) + 1,
        -(@as(i128, 1) << 100) - 1,
        (@as(i128, 1) << 100) + 1,
    };

    for (boundaries) |v| {
        var a = try Integer.initInt(alloc, v);
        defer a.deinit(alloc);
        var b = try lump.Int.initInt(alloc, v);
        defer b.deinit(alloc);
        try expectIntegerMatchesLump(alloc, &a, &b);
        try std.testing.expectEqual(v, try a.toInt(i128));
        try std.testing.expectEqual(b.bitLength(), a.bitLen());
        try std.testing.expectEqual(b.sign(), a.sign());
        try std.testing.expectEqual(b.isOdd(), a.isOdd());
        try std.testing.expectEqual(b.isEven(), a.isEven());
    }

    // Crucial boundary: -min_small == +2^62 promotes to heap, and negating again demotes back to inline!
    var x = try Integer.initI64(alloc, Integer.min_small);
    defer x.deinit(alloc);
    try std.testing.expect(x.isSmall());
    try x.negate(alloc);
    try std.testing.expect(!x.isSmall());
    try std.testing.expectEqual(@as(i64, @as(i64, 1) << 62), try x.toInt(i64));
    try x.negate(alloc);
    try std.testing.expect(x.isSmall());
    try std.testing.expectEqual(Integer.min_small, try x.toInt(i64));

    // Promotion via add and demotion via sub
    var y = try Integer.initI64(alloc, Integer.max_small);
    defer y.deinit(alloc);
    try std.testing.expect(y.isSmall());
    try y.add(alloc, &y, &Integer.one);
    try std.testing.expect(!y.isSmall());
    try std.testing.expectEqual(@as(i64, @as(i64, 1) << 62), try y.toInt(i64));
    try y.sub(alloc, &y, &Integer.one);
    try std.testing.expect(y.isSmall());
    try std.testing.expectEqual(Integer.max_small, try y.toInt(i64));

    // gcd(min_small, min_small) = +2^62 promotes cleanly
    var g = Integer.zero;
    defer g.deinit(alloc);
    try g.gcd(alloc, &x, &x);
    try std.testing.expect(!g.isSmall());
    try std.testing.expectEqual(@as(u64, @as(u64, 1) << 62), try g.toInt(u64));
}

test "Integer exhaustive pairwise arithmetic, division, gcd, shifts vs lump.Int" {
    const alloc = std.testing.allocator;
    const vals = [_]i128{
        0,
        1,
        -1,
        2,
        -2,
        7,
        -13,
        Integer.max_small,
        Integer.min_small,
        @as(i128, Integer.max_small) + 1,
        @as(i128, Integer.min_small) - 1,
        std.math.maxInt(i64),
        std.math.minInt(i64),
        (@as(i128, 1) << 90) + 123456789,
        -((@as(i128, 1) << 90) + 987654321),
    };

    var res = Integer.zero;
    defer res.deinit(alloc);
    var rem = Integer.zero;
    defer rem.deinit(alloc);
    var lres = lump.Int.zero;
    defer lres.deinit(alloc);
    var lrem = lump.Int.zero;
    defer lrem.deinit(alloc);

    for (vals) |av| {
        var a = try Integer.initInt(alloc, av);
        defer a.deinit(alloc);
        var la = try lump.Int.initInt(alloc, av);
        defer la.deinit(alloc);

        for (vals) |bv| {
            var b = try Integer.initInt(alloc, bv);
            defer b.deinit(alloc);
            var lb = try lump.Int.initInt(alloc, bv);
            defer lb.deinit(alloc);

            // order & eql
            try std.testing.expectEqual(la.order(&lb), a.order(&b));
            try std.testing.expectEqual(la.orderAbs(&lb), a.orderAbs(&b));
            try std.testing.expectEqual(la.eql(&lb), a.eql(&b));

            // add / sub / mul
            try res.add(alloc, &a, &b);
            try lres.add(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            try res.sub(alloc, &a, &b);
            try lres.sub(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            try res.mul(alloc, &a, &b);
            try lres.mul(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            // gcd / lcm / gcdExt
            try res.gcd(alloc, &a, &b);
            try lres.gcd(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            try res.lcm(alloc, &a, &b);
            try lres.lcm(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            var s = Integer.zero;
            defer s.deinit(alloc);
            var t = Integer.zero;
            defer t.deinit(alloc);
            try res.gcdExt(alloc, &s, &t, &a, &b);
            try lres.gcd(alloc, &la, &lb);
            try expectIntegerMatchesLump(alloc, &res, &lres);
            // Verify Bezout identity a*s + b*t == gcd(a, b).
            var check = Integer.zero;
            defer check.deinit(alloc);
            try check.mul(alloc, &a, &s);
            try check.addMul(alloc, &b, &t);
            try std.testing.expect(check.eql(&res));

            // divRemTrunc & divRemFloor
            if (bv == 0) {
                try std.testing.expectError(error.DivisionByZero, res.divRemTrunc(alloc, &rem, &a, &b));
                try std.testing.expectError(error.DivisionByZero, res.divRemFloor(alloc, &rem, &a, &b));
                try std.testing.expectError(error.DivisionByZero, res.divExactChecked(alloc, &a, &b));
            } else {
                try res.divRemTrunc(alloc, &rem, &a, &b);
                try lres.divRemTruncating(alloc, &lrem, &la, &lb);
                try expectIntegerMatchesLump(alloc, &res, &lres);
                try expectIntegerMatchesLump(alloc, &rem, &lrem);

                try res.divRemFloor(alloc, &rem, &a, &b);
                try lres.divRemFloor(alloc, &lrem, &la, &lb);
                try expectIntegerMatchesLump(alloc, &res, &lres);
                try expectIntegerMatchesLump(alloc, &rem, &lrem);

                if (rem.isZero()) {
                    try res.divExactChecked(alloc, &a, &b);
                    try expectIntegerMatchesLump(alloc, &res, &lres);
                } else {
                    try std.testing.expectError(error.NonExactDivision, res.divExactChecked(alloc, &a, &b));
                }
            }
        }

        // Shifts & sqrt
        for ([_]usize{ 0, 1, 2, 61, 62, 63, 64, 100 }) |sh| {
            try res.shiftLeft(alloc, &a, sh);
            try lres.shiftLeft(alloc, &la, sh);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            try res.shiftRightTrunc(alloc, &a, sh);
            try lres.shiftRightTruncating(alloc, &la, sh);
            try expectIntegerMatchesLump(alloc, &res, &lres);

            try res.shiftRightFloor(alloc, &a, sh);
            try lres.shiftRightFloor(alloc, &la, sh);
            try expectIntegerMatchesLump(alloc, &res, &lres);
        }

        if (av < 0) {
            try std.testing.expectError(error.NegativeOperand, res.sqrt(alloc, &a));
            try std.testing.expectError(error.NegativeOperand, res.sqrtRem(alloc, &rem, &a));
        } else {
            try res.sqrtRem(alloc, &rem, &a);
            try lres.sqrtRem(alloc, &lrem, &la);
            try expectIntegerMatchesLump(alloc, &res, &lres);
            try expectIntegerMatchesLump(alloc, &rem, &lrem);
        }
    }
}

test "Integer aliasing safety (inline and heap operands)" {
    const alloc = std.testing.allocator;
    const seeds = [_]i128{
        42,
        Integer.min_small,
        (@as(i128, 1) << 70) + 17,
        -((@as(i128, 1) << 70) + 31),
    };

    for (seeds) |s| {
        var a = try Integer.initInt(alloc, s);
        defer a.deinit(alloc);
        var la = try lump.Int.initInt(alloc, s);
        defer la.deinit(alloc);

        // a = a + a
        try a.add(alloc, &a, &a);
        try la.add(alloc, &la, &la);
        try expectIntegerMatchesLump(alloc, &a, &la);

        // a = a * a
        try a.mul(alloc, &a, &a);
        try la.mul(alloc, &la, &la);
        try expectIntegerMatchesLump(alloc, &a, &la);

        // a = a - a (demotes back to inline 0!)
        try a.sub(alloc, &a, &a);
        try la.sub(alloc, &la, &la);
        try expectIntegerMatchesLump(alloc, &a, &la);
        try std.testing.expect(a.isZero() and a.isSmall());

        // a = -a, a = |a|, divRemTrunc with q aliased to n, r aliased to d
        try a.setInt(alloc, s);
        try la.setInt(alloc, s);
        try a.neg(alloc, &a);
        try la.neg(alloc, &la);
        try expectIntegerMatchesLump(alloc, &a, &la);

        var d = try Integer.initI64(alloc, -7);
        defer d.deinit(alloc);
        var ld = try lump.Int.initInt(alloc, -7);
        defer ld.deinit(alloc);

        try a.divRemTrunc(alloc, &d, &a, &d);
        try la.divRemTruncating(alloc, &ld, &la, &ld);
        try expectIntegerMatchesLump(alloc, &a, &la);
        try expectIntegerMatchesLump(alloc, &d, &ld);
    }
}

test "Rational arithmetic, canonicalization, aliasing, and comparison vs lump.Rational" {
    const alloc = std.testing.allocator;
    const pairs = [_][2]i128{
        .{ 0, 1 },
        .{ 0, -5 },
        .{ 1, 1 },
        .{ -1, 1 },
        .{ 6, -9 },
        .{ -15, -25 },
        .{ Integer.min_small, Integer.max_small },
        .{ (@as(i128, 1) << 80) + 3, (@as(i128, 1) << 70) + 9 },
        .{ -((@as(i128, 1) << 75) + 7), (@as(i128, 1) << 65) + 3 },
    };

    var res = Rational.zero;
    defer res.deinit(alloc);
    var lres = try lump.Rational.init(alloc);
    defer lres.deinit(alloc);

    for (pairs) |pa| {
        var a = try Rational.initRatio(alloc, pa[0], pa[1]);
        defer a.deinit(alloc);
        var la = try lump.Rational.initRatio(alloc, pa[0], pa[1]);
        defer la.deinit(alloc);
        try expectRationalMatchesLump(alloc, &a, &la);

        for (pairs) |pb| {
            var b = try Rational.initRatio(alloc, pb[0], pb[1]);
            defer b.deinit(alloc);
            var lb = try lump.Rational.initRatio(alloc, pb[0], pb[1]);
            defer lb.deinit(alloc);

            try std.testing.expectEqual(try la.order(alloc, &lb), try a.order(alloc, &b));
            try std.testing.expectEqual(la.eql(&lb), a.eql(&b));

            try res.add(alloc, &a, &b);
            try lres.add(alloc, &la, &lb);
            try expectRationalMatchesLump(alloc, &res, &lres);

            try res.sub(alloc, &a, &b);
            try lres.sub(alloc, &la, &lb);
            try expectRationalMatchesLump(alloc, &res, &lres);

            try res.mul(alloc, &a, &b);
            try lres.mul(alloc, &la, &lb);
            try expectRationalMatchesLump(alloc, &res, &lres);

            if (b.isZero()) {
                try std.testing.expectError(error.DivisionByZero, res.div(alloc, &a, &b));
            } else {
                try res.div(alloc, &a, &b);
                try lres.div(alloc, &la, &lb);
                try expectRationalMatchesLump(alloc, &res, &lres);
            }
        }

        // Aliasing & pow
        var alias = try a.clone(alloc);
        defer alias.deinit(alloc);
        var lalias = try la.clone(alloc);
        defer lalias.deinit(alloc);
        try alias.add(alloc, &alias, &alias);
        try lalias.add(alloc, &lalias, &lalias);
        try expectRationalMatchesLump(alloc, &alias, &lalias);

        if (!a.isZero()) {
            try res.pow(alloc, &a, -3);
            var inv_a = Rational.zero;
            defer inv_a.deinit(alloc);
            try inv_a.inv(alloc, &a);
            var p3 = Rational.one;
            defer p3.deinit(alloc);
            try p3.mul(alloc, &inv_a, &inv_a);
            try p3.mul(alloc, &p3, &inv_a);
            try std.testing.expect(res.eql(&p3));
        } else {
            try std.testing.expectError(error.DivisionByZero, res.pow(alloc, &a, -1));
            try res.pow(alloc, &a, 0);
            try std.testing.expect(res.isOne());
        }
    }

    // Parse & errors
    try std.testing.expectError(error.DivisionByZero, Rational.initRatio(alloc, 1, 0));
    try std.testing.expectError(error.DivisionByZero, Rational.initParse(alloc, "5/0", 10));
    try std.testing.expectError(error.InvalidSyntax, Rational.initParse(alloc, "1/2/3", 10));
    try std.testing.expectError(error.InvalidBase, Rational.initParse(alloc, "1/2", 1));
    var parsed = try Rational.initParse(alloc, "-12/18", 10);
    defer parsed.deinit(alloc);
    const s = try parsed.toStringAlloc(alloc, 10);
    defer alloc.free(s);
    try std.testing.expectEqualStrings("-2/3", s);
}

test "Modulus invariant reduction, arithmetic, pow, inv across all 64-bit modulus classes" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.ZeroModulus, Modulus.init(0));

    const moduli = [_]u64{
        1,
        2,
        3,
        5,
        12,
        65537,
        2147483647, // 2^31 - 1
        4294967291, // < 2^32
        (@as(u64, 1) << 62) - 57,
        (@as(u64, 1) << 63) - 25,
        @as(u64, 1) << 63,
        (@as(u64, 1) << 63) + 1,
        std.math.maxInt(u64) - 58, // largest 64-bit prime 2^64 - 59
        std.math.maxInt(u64), // 2^64 - 1
    };

    var prng = std.Random.DefaultPrng.init(0xC4E27_0001);
    const rng = prng.random();

    for (moduli) |m| {
        const ctx = try Modulus.init(m);

        // Edge u64 & u128 reductions
        const u64_edges = [_]u64{ 0, 1, 2, m -| 1, m, m +% 1, std.math.maxInt(u64) - 1, std.math.maxInt(u64) };
        for (u64_edges) |x| {
            try std.testing.expectEqual(x % m, ctx.reduceU64(x));
        }

        const u128_edges = [_]u128{
            0,
            1,
            m,
            @as(u128, m) * @as(u128, m) - 1,
            (@as(u128, 1) << 64) - 1,
            @as(u128, 1) << 64,
            std.math.maxInt(u128) - 1,
            std.math.maxInt(u128),
        };
        for (u128_edges) |x| {
            try std.testing.expectEqual(@as(u64, @intCast(x % @as(u128, m))), ctx.reduceU128(x));
        }

        for (0..200) |_| {
            const x128: u128 = (@as(u128, rng.int(u64)) << 64) | rng.int(u64);
            try std.testing.expectEqual(@as(u64, @intCast(x128 % @as(u128, m))), ctx.reduceU128(x128));

            const a = ctx.reduceU64(rng.int(u64));
            const b = ctx.reduceU64(rng.int(u64));
            const c = ctx.reduceU64(rng.int(u64));

            try std.testing.expectEqual(@as(u64, @intCast((@as(u128, a) + @as(u128, b)) % m)), ctx.add(a, b));
            const sub_ref: u64 = if (a >= b) a - b else m - (b - a);
            try std.testing.expectEqual(sub_ref, ctx.sub(a, b));
            try std.testing.expectEqual(@as(u64, @intCast((@as(u128, a) * @as(u128, b)) % m)), ctx.mul(a, b));
            try std.testing.expectEqual(
                @as(u64, @intCast((@as(u128, c) + @as(u128, a) * @as(u128, b)) % m)),
                ctx.addMul(c, a, b),
            );
            try std.testing.expectEqual(@as(u64, 0), ctx.add(a, ctx.neg(a)));

            if (std.math.gcd(a, m) == 1) {
                const a_inv = try ctx.inv(a);
                try std.testing.expectEqual(if (m == 1) @as(u64, 0) else @as(u64, 1), ctx.mul(a, a_inv));
                const q = try ctx.div(b, a);
                try std.testing.expectEqual(b, ctx.mul(q, a));
            } else {
                try std.testing.expectError(error.NotInvertible, ctx.inv(a));
            }
        }

        // Cross-check fromInt on large negative & positive Ints
        var big_neg = try Integer.initInt(alloc, -((@as(i128, 1) << 110) + 1234567890123));
        defer big_neg.deinit(alloc);
        try std.testing.expectEqual(try big_neg.modU64(m), ctx.fromInteger(&big_neg));
    }
}

test "primes deterministic 64-bit primality, nextPrime, prevPrime, and NTT primes" {
    // Small cases & known strong pseudoprimes / Carmichael numbers
    try std.testing.expect(!primes.isPrimeU64(0));
    try std.testing.expect(!primes.isPrimeU64(1));
    try std.testing.expect(primes.isPrimeU64(2));
    try std.testing.expect(primes.isPrimeU64(3));
    try std.testing.expect(!primes.isPrimeU64(4));
    try std.testing.expect(!primes.isPrimeU64(561)); // Carmichael
    try std.testing.expect(!primes.isPrimeU64(341550071728321)); // strong pseudoprime to bases 2..17
    try std.testing.expect(!primes.isPrimeU64(std.math.maxInt(u64)));
    try std.testing.expect(primes.isPrimeU64(std.math.maxInt(u64) - 58)); // 2^64 - 59

    // Exact sieve comparison up to 5000
    var is_comp: [5001]bool = @splat(false);
    is_comp[0] = true;
    is_comp[1] = true;
    var p: usize = 2;
    while (p * p <= 5000) : (p += 1) {
        if (!is_comp[p]) {
            var k = p * p;
            while (k <= 5000) : (k += p) is_comp[k] = true;
        }
    }
    for (0..5001) |n| {
        try std.testing.expectEqual(!is_comp[n], primes.isPrimeU64(n));
    }

    try std.testing.expectEqual(@as(?u64, 2), primes.nextPrimeU64(0));
    try std.testing.expectEqual(@as(?u64, 2), primes.nextPrimeU64(1));
    try std.testing.expectEqual(@as(?u64, 3), primes.nextPrimeU64(2));
    try std.testing.expectEqual(@as(?u64, 101), primes.nextPrimeU64(97));
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64) - 58), primes.nextPrimeU64(std.math.maxInt(u64) - 59));
    try std.testing.expectEqual(@as(?u64, null), primes.nextPrimeU64(std.math.maxInt(u64) - 58));

    try std.testing.expectEqual(@as(?u64, null), primes.prevPrimeU64(2));
    try std.testing.expectEqual(@as(?u64, 2), primes.prevPrimeU64(3));
    try std.testing.expectEqual(@as(?u64, 97), primes.prevPrimeU64(101));

    const ntt_p = primes.nttFriendlyPrime(@as(u64, 1) << 60, 24).?;
    try std.testing.expect(primes.isPrimeU64(ntt_p));
    try std.testing.expectEqual(@as(u64, 1), ntt_p & ((@as(u64, 1) << 24) - 1));
}

fn oomWorkloadInteger(alloc: std.mem.Allocator) !void {
    var a = try Integer.initInt(alloc, (@as(i128, 1) << 100) + 12345);
    defer a.deinit(alloc);
    var b = try Integer.initInt(alloc, -((@as(i128, 1) << 80) + 6789));
    defer b.deinit(alloc);
    var c = Integer.zero;
    defer c.deinit(alloc);
    var r = Integer.zero;
    defer r.deinit(alloc);

    try c.add(alloc, &a, &b);
    try c.mul(alloc, &c, &a);
    try c.divRemTrunc(alloc, &r, &c, &b);
    var s = Integer.zero;
    defer s.deinit(alloc);
    var t = Integer.zero;
    defer t.deinit(alloc);
    try c.gcdExt(alloc, &s, &t, &a, &b);
    try a.sub(alloc, &a, &a); // demote back to inline
}

fn oomWorkloadRational(alloc: std.mem.Allocator) !void {
    var a = try Rational.initParse(alloc, "1234567890123456789012345/9876543210987654321098765", 10);
    defer a.deinit(alloc);
    var b = try Rational.initParse(alloc, "-333333333333333333333333/777777777777777777777777", 10);
    defer b.deinit(alloc);
    var c = Rational.zero;
    defer c.deinit(alloc);
    try c.add(alloc, &a, &b);
    try c.mul(alloc, &c, &a);
    try c.div(alloc, &c, &b);
    try c.pow(alloc, &c, -2);
}

test "OOM safety and zero leaks under checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadInteger, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadRational, .{});
}

test "Integer.shiftLeft and divExact self-aliasing with heap operands" {
    const alloc = std.testing.allocator;

    // Heap shiftLeft growth when self == a.
    var x = try Integer.initU64(alloc, @as(u64, 1) << 62);
    defer x.deinit(alloc);
    try x.shiftLeft(alloc, &x, 2);
    var exp_shift = try Integer.initU64(alloc, 1);
    defer exp_shift.deinit(alloc);
    try exp_shift.shiftLeft(alloc, &exp_shift, 64);
    try std.testing.expect(x.eql(&exp_shift));

    var one = try Integer.initI64(alloc, 1);
    defer one.deinit(alloc);
    var three = try Integer.initI64(alloc, 3);
    defer three.deinit(alloc);

    // Multi-limb divExact with self == d (same allocation) and self == n.
    var d_orig = try Integer.initU64(alloc, 1);
    defer d_orig.deinit(alloc);
    try d_orig.shiftLeft(alloc, &d_orig, 64);
    try d_orig.add(alloc, &d_orig, &one);

    for ([_]usize{ 64, 128 }) |shift| {
        var q_exp = try Integer.initU64(alloc, 1);
        defer q_exp.deinit(alloc);
        try q_exp.shiftLeft(alloc, &q_exp, shift);
        try q_exp.add(alloc, &q_exp, &three);

        var n = Integer.zero;
        defer n.deinit(alloc);
        try n.mul(alloc, &d_orig, &q_exp);

        var d_alias = try d_orig.clone(alloc);
        defer d_alias.deinit(alloc);
        try d_alias.divExact(alloc, &n, &d_alias);
        try std.testing.expect(d_alias.eql(&q_exp));

        try n.divExact(alloc, &n, &d_orig);
        try std.testing.expect(n.eql(&q_exp));
    }
}

fn oomWorkloadIntegerGcdCanonical(alloc: std.mem.Allocator, a: *const Integer, b: *const Integer) !void {
    var out = try Integer.initU64(alloc, @as(u64, 1) << 63);
    defer {
        if (!out.isSmall()) {
            if (out.toInt(i63)) |_| @panic("non-canonical heap Integer after gcd OOM") else |_| {}
        }
        out.deinit(alloc);
    }
    try out.gcd(alloc, a, b);
}

test "Integer.gcd keeps canonical inline representation on OOM" {
    const alloc = std.testing.allocator;
    var a = try Integer.initU64(alloc, 3);
    defer a.deinit(alloc);
    try a.shiftLeft(alloc, &a, 128);
    var b = try Integer.initU64(alloc, 5);
    defer b.deinit(alloc);
    try b.shiftLeft(alloc, &b, 128);
    try std.testing.checkAllAllocationFailures(alloc, oomWorkloadIntegerGcdCanonical, .{ &a, &b });
}
