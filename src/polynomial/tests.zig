// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit, property, boundary, and OOM tests for `chert.polynomial.{Modular, Integer, Rational}`.

const std = @import("std");
const chert = @import("../chert.zig");

const Integer = chert.Integer;
const Rational = chert.Rational;
const Modulus = chert.Modulus;
const PolyMod = chert.polynomial.Modular;
const PolyInt = chert.polynomial.Integer;
const PolyRat = chert.polynomial.Rational;

test "polynomial.Modular arithmetic, Karatsuba, divRem, gcdExt, and factoring (char 2, odd, 63-bit)" {
    const alloc = std.testing.allocator;

    const prime_moduli = [_]u64{ 2, 3, 5, 17, 65537, (@as(u64, 1) << 62) - 57 };
    var prng = std.Random.DefaultPrng.init(0x5017_0001);
    const rng = prng.random();

    for (prime_moduli) |p| {
        const m = try Modulus.init(p);

        // Degree > karatsuba_threshold multiplication & exact divRem roundtrip
        const a_raw = try alloc.alloc(u64, 35);
        defer alloc.free(a_raw);
        const b_raw = try alloc.alloc(u64, 29);
        defer alloc.free(b_raw);
        for (a_raw) |*x| x.* = m.reduceU64(rng.int(u64));
        for (b_raw) |*x| x.* = m.reduceU64(rng.int(u64));
        a_raw[34] = 1;
        b_raw[28] = if (p > 2) 2 else 1;

        var a = try PolyMod.fromSlice(alloc, m, a_raw);
        defer a.deinit(alloc);
        var b = try PolyMod.fromSlice(alloc, m, b_raw);
        defer b.deinit(alloc);

        var prod = try a.mul(alloc, &b);
        defer prod.deinit(alloc);

        var qr = try prod.divRem(alloc, &b);
        defer qr.deinit(alloc);
        try std.testing.expect(qr.r.isZero());
        try std.testing.expect(qr.q.eql(a));

        // gcdExt Bezout identity: a*s + b*t == g and g is monic
        var ext = try a.gcdExt(alloc, &b);
        defer ext.deinit(alloc);
        try std.testing.expect(ext.g.isMonic());
        var as = try a.mul(alloc, &ext.s);
        defer as.deinit(alloc);
        var bt = try b.mul(alloc, &ext.t);
        defer bt.deinit(alloc);
        var lhs = try as.add(alloc, &bt);
        defer lhs.deinit(alloc);
        try std.testing.expect(lhs.eql(ext.g));
    }

    // Factoring in char 2: (x^2 + x + 1)^2 * (x + 1)^3 * x^2
    {
        const m2 = try Modulus.init(2);
        var f1 = try PolyMod.fromSlice(alloc, m2, &.{ 1, 1, 1 }); // x^2 + x + 1 (irred over GF(2))
        defer f1.deinit(alloc);
        var f2 = try PolyMod.fromSlice(alloc, m2, &.{ 1, 1 }); // x + 1
        defer f2.deinit(alloc);
        var f3 = try PolyMod.fromSlice(alloc, m2, &.{ 0, 1 }); // x
        defer f3.deinit(alloc);

        var p1 = try f1.pow(alloc, 2);
        defer p1.deinit(alloc);
        var p2 = try f2.pow(alloc, 3);
        defer p2.deinit(alloc);
        var p3 = try f3.pow(alloc, 2);
        defer p3.deinit(alloc);

        var p12 = try p1.mul(alloc, &p2);
        defer p12.deinit(alloc);
        var full = try p12.mul(alloc, &p3);
        defer full.deinit(alloc);

        var fac = try full.factor(alloc);
        defer fac.deinit(alloc);
        try std.testing.expectEqual(@as(u64, 1), fac.leading);
        try std.testing.expectEqual(@as(usize, 3), fac.factors.len);

        // Reconstruct product and verify exact equality
        var recon = try PolyMod.fromU64(alloc, m2, fac.leading);
        defer recon.deinit(alloc);
        for (fac.factors) |item| {
            var pw = try item.poly.pow(alloc, item.exp);
            defer pw.deinit(alloc);
            const next = try recon.mul(alloc, &pw);
            recon.deinit(alloc);
            recon = next;
        }
        try std.testing.expect(recon.eql(full));
    }

    // Factoring in char 3 with p-th power (x^3 + 2x + 1)^3 * (x + 1)
    {
        const m3 = try Modulus.init(3);
        var irred = try PolyMod.fromSlice(alloc, m3, &.{ 1, 2, 0, 1 }); // x^3 + 2x + 1 (irred over GF(3))
        defer irred.deinit(alloc);
        var lin = try PolyMod.fromSlice(alloc, m3, &.{ 1, 1 });
        defer lin.deinit(alloc);
        var pw3 = try irred.pow(alloc, 3);
        defer pw3.deinit(alloc);
        var full = try pw3.mul(alloc, &lin);
        defer full.deinit(alloc);

        var fac = try full.factor(alloc);
        defer fac.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), fac.factors.len);
        try std.testing.expectEqual(@as(u32, 1), fac.factors[0].exp);
        try std.testing.expectEqual(@as(u32, 3), fac.factors[1].exp);
        try std.testing.expect(fac.factors[0].poly.eql(lin));
        try std.testing.expect(fac.factors[1].poly.eql(irred));
    }

    // Non-prime modulus rejected by factor
    const m6 = try Modulus.init(6);
    var p6 = try PolyMod.fromSlice(alloc, m6, &.{ 1, 1 });
    defer p6.deinit(alloc);
    try std.testing.expectError(error.NonPrimeModulus, p6.factor(alloc));
}

test "polynomial.Integer Karatsuba, modular GCD, resultant, discriminant, and Hensel factorization" {
    const alloc = std.testing.allocator;

    // Karatsuba vs schoolbook & exact division
    var big_a = try PolyInt.fromI64Slice(alloc, &.{
        1,  -2,  3,  -4,  5,  -6,  7,  -8,  9,  -10, 11, -12,
        13, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24,
    });
    defer big_a.deinit(alloc);
    var big_b = try PolyInt.fromI64Slice(alloc, &.{
        -3,  5,  -7,  11, -13, 17, -19, 23, -29, 31, -37, 41,
        -43, 47, -53, 59, -61, 67, -71, 73, -79, 83,
    });
    defer big_b.deinit(alloc);
    var big_prod = try big_a.mul(alloc, &big_b);
    defer big_prod.deinit(alloc);
    var q_back = try big_prod.divExact(alloc, &big_b);
    defer q_back.deinit(alloc);
    try std.testing.expect(q_back.eql(big_a));

    // Non-monic GCD with content: 6*(2x - 1)*(x^2 + 1) and -9*(2x - 1)*(3x + 5)
    var f1 = try PolyInt.fromI64Slice(alloc, &.{ -1, 2 });
    defer f1.deinit(alloc);
    var f2 = try PolyInt.fromI64Slice(alloc, &.{ 1, 0, 1 });
    defer f2.deinit(alloc);
    var f3 = try PolyInt.fromI64Slice(alloc, &.{ 5, 3 });
    defer f3.deinit(alloc);

    var a_raw = try f1.mul(alloc, &f2);
    defer a_raw.deinit(alloc);
    var six = try Integer.initI64(alloc, 6);
    defer six.deinit(alloc);
    var a = try a_raw.scale(alloc, &six);
    defer a.deinit(alloc);

    var b_raw = try f1.mul(alloc, &f3);
    defer b_raw.deinit(alloc);
    var neg9 = try Integer.initI64(alloc, -9);
    defer neg9.deinit(alloc);
    var b = try b_raw.scale(alloc, &neg9);
    defer b.deinit(alloc);

    var g = try a.gcd(alloc, &b);
    defer g.deinit(alloc);
    var expected_g = try PolyInt.fromI64Slice(alloc, &.{ -3, 6 }); // 3*(2x - 1)
    defer expected_g.deinit(alloc);
    try std.testing.expect(g.eql(expected_g));

    // Resultant & discriminant: disc(a*x^2 + b*x + c) = b^2 - 4ac
    var quad = try PolyInt.fromI64Slice(alloc, &.{ 5, -7, 3 }); // 3x^2 - 7x + 5 => disc = 49 - 60 = -11
    defer quad.deinit(alloc);
    var disc = try quad.discriminant(alloc);
    defer disc.deinit(alloc);
    try std.testing.expectEqual(@as(i64, -11), try disc.toInt(i64));

    // Factorization: -12 * x^2 * (2x - 3)^2 * (3x^2 + x + 1) * (x^4 + 1)
    // Note: x^4 + 1 is irreducible over Z[x] even though it splits mod EVERY prime p!
    // This is the classic Swinnerton-Dyer / Zassenhaus recombination torture test!
    var swinnerton = try PolyInt.fromI64Slice(alloc, &.{ 1, 0, 0, 0, 1 }); // x^4 + 1
    defer swinnerton.deinit(alloc);
    var lin_nm = try PolyInt.fromI64Slice(alloc, &.{ -3, 2 }); // 2x - 3
    defer lin_nm.deinit(alloc);
    var quad_nm = try PolyInt.fromI64Slice(alloc, &.{ 1, 1, 3 }); // 3x^2 + x + 1
    defer quad_nm.deinit(alloc);
    var x2 = try PolyInt.fromI64Slice(alloc, &.{ 0, 0, 1 }); // x^2
    defer x2.deinit(alloc);

    var lin_sq = try lin_nm.pow(alloc, 2);
    defer lin_sq.deinit(alloc);
    var t1 = try x2.mul(alloc, &lin_sq);
    defer t1.deinit(alloc);
    var t2 = try t1.mul(alloc, &quad_nm);
    defer t2.deinit(alloc);
    var t3 = try t2.mul(alloc, &swinnerton);
    defer t3.deinit(alloc);
    var neg12 = try Integer.initI64(alloc, -12);
    defer neg12.deinit(alloc);
    var poly_full = try t3.scale(alloc, &neg12);
    defer poly_full.deinit(alloc);

    var fac = try poly_full.factor(alloc);
    defer fac.deinit(alloc);
    try std.testing.expectEqual(@as(i64, -12), try fac.content.toInt(i64));
    try std.testing.expectEqual(@as(usize, 4), fac.factors.len);

    // Reconstruct and verify exact equality
    var recon = try PolyInt.fromConstant(alloc, &fac.content);
    defer recon.deinit(alloc);
    for (fac.factors) |item| {
        try std.testing.expect(item.poly.leadingCoeff().isPositive());
        var pw = try item.poly.pow(alloc, item.exp);
        defer pw.deinit(alloc);
        const next = try recon.mul(alloc, &pw);
        recon.deinit(alloc);
        recon = next;
    }
    try std.testing.expect(recon.eql(poly_full));
}

test "polynomial.Rational division, XGCD, factoring, power series identities, and orthogonal polys" {
    const alloc = std.testing.allocator;

    // Factoring over Q[x]: x^2 - 1/6 x - 1/6 = 1/6 * (2x - 1) * (3x + 1)
    var r0 = try Rational.initRatio(alloc, -1, 6);
    defer r0.deinit(alloc);
    var r1 = try Rational.initRatio(alloc, -1, 6);
    defer r1.deinit(alloc);
    const r2 = Rational.one;
    var qpoly = try PolyRat.fromRationalSlice(alloc, &.{ r0, r1, r2 });
    defer qpoly.deinit(alloc);

    var fac = try qpoly.factor(alloc);
    defer fac.deinit(alloc);
    var expected_c = try Rational.initRatio(alloc, 1, 6);
    defer expected_c.deinit(alloc);
    try std.testing.expect(fac.content.eql(&expected_c));
    try std.testing.expectEqual(@as(usize, 2), fac.factors.len);

    // Power series identities mod x^12:
    // 1. exp(log(1 + x + 2x^2)) == 1 + x + 2x^2 (mod x^12)
    var base_log = try PolyRat.fromI64Slice(alloc, &.{ 1, 1, 2 });
    defer base_log.deinit(alloc);
    var lg = try base_log.logSeries(alloc, 12);
    defer lg.deinit(alloc);
    var exp_lg = try lg.expSeries(alloc, 12);
    defer exp_lg.deinit(alloc);
    try std.testing.expect(exp_lg.eql(base_log));

    // 2. sin(f)^2 + cos(f)^2 == 1 (mod x^12) for f = x - 1/3 x^2 + 2 x^3
    const c1 = Rational.one;
    var c2 = try Rational.initRatio(alloc, -1, 3);
    defer c2.deinit(alloc);
    var c3 = try Rational.initInt(alloc, 2);
    defer c3.deinit(alloc);
    var f_trig = try PolyRat.fromRationalSlice(alloc, &.{ Rational.zero, c1, c2, c3 });
    defer f_trig.deinit(alloc);

    var sc = try f_trig.sinCosSeries(alloc, 12);
    defer sc.deinit(alloc);
    var s2 = try sc.sin.mulLow(alloc, &sc.sin, 12);
    defer s2.deinit(alloc);
    var c2_sq = try sc.cos.mulLow(alloc, &sc.cos, 12);
    defer c2_sq.deinit(alloc);
    var pyth = try s2.add(alloc, &c2_sq);
    defer pyth.deinit(alloc);
    var one_p = try PolyRat.fromI64(alloc, 1);
    defer one_p.deinit(alloc);
    try std.testing.expect(pyth.eql(one_p));

    // 3. sqrt(1 + 2x - x^2)^2 == 1 + 2x - x^2 (mod x^12)
    var f_sq = try PolyRat.fromI64Slice(alloc, &.{ 1, 2, -1 });
    defer f_sq.deinit(alloc);
    var sq = try f_sq.sqrtSeries(alloc, 12);
    defer sq.deinit(alloc);
    var sq_back = try sq.mulLow(alloc, &sq, 12);
    defer sq_back.deinit(alloc);
    try std.testing.expect(sq_back.eql(f_sq));

    // 4. revertSeries: f(revert(f)) == x (mod x^10)
    var rev = try f_trig.revertSeries(alloc, 10);
    defer rev.deinit(alloc);
    var comp = try f_trig.composeSeries(alloc, &rev, 10);
    defer comp.deinit(alloc);
    var x_p = try PolyRat.fromI64Slice(alloc, &.{ 0, 1 });
    defer x_p.deinit(alloc);
    try std.testing.expect(comp.eql(x_p));

    // 5. Orthogonal polynomials spot check: P_3(x) = (5x^3 - 3x)/2
    var p3 = try PolyRat.legendreP(alloc, 3);
    defer p3.deinit(alloc);
    var p3_exp_num = try PolyInt.fromI64Slice(alloc, &.{ 0, -3, 0, 5 });
    defer p3_exp_num.deinit(alloc);
    try std.testing.expect(p3.num.eql(p3_exp_num));
    try std.testing.expectEqual(@as(i64, 2), try p3.den.toInt(i64));
}

fn oomWorkloadPoly(alloc: std.mem.Allocator) !void {
    var a = try PolyInt.fromI64Slice(alloc, &.{ -6, 11, -6, 1 }); // (x-1)(x-2)(x-3)
    defer a.deinit(alloc);
    var b = try PolyInt.fromI64Slice(alloc, &.{ 2, -3, 1 }); // (x-1)(x-2)
    defer b.deinit(alloc);
    var g = try a.gcd(alloc, &b);
    defer g.deinit(alloc);
    var fac = try a.factor(alloc);
    defer fac.deinit(alloc);

    var r = try PolyRat.fromI64Slice(alloc, &.{ 0, 1, -1 });
    defer r.deinit(alloc);
    var e = try r.expSeries(alloc, 6);
    defer e.deinit(alloc);
}

test "polynomial OOM safety under checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadPoly, .{});
}

fn verifyIsolatedRoots(alloc: std.mem.Allocator, p: *const PolyInt, expected_count: usize) !void {
    const roots_mod = @import("roots.zig");
    var chain = try roots_mod.SturmChain.init(alloc, p);
    defer chain.deinit(alloc);
    try std.testing.expectEqual(expected_count, chain.countAllRealRoots());

    var iso = try p.isolateRealRoots(alloc);
    defer iso.deinit(alloc);
    try std.testing.expectEqual(expected_count, iso.intervals.len);

    // Square-free part for exact endpoint sign verification.
    var dp = try p.derivative(alloc);
    defer dp.deinit(alloc);
    var g = try p.gcd(alloc, &dp);
    defer g.deinit(alloc);
    var sqf = try p.divExact(alloc, &g);
    defer sqf.deinit(alloc);

    for (iso.intervals, 0..) |*iv, i| {
        try std.testing.expect(iv.multiplicity >= 1);
        try std.testing.expect((try iv.lower.order(alloc, &iv.upper)) != .gt);
        if (i + 1 < iso.intervals.len) {
            // Strict separation between consecutive intervals!
            try std.testing.expectEqual(
                std.math.Order.lt,
                try iv.upper.order(alloc, &iso.intervals[i + 1].lower),
            );
        }
        if (iv.isExact()) {
            try std.testing.expectEqual(@as(i2, 0), try roots_mod.evalSignRational(alloc, &sqf, &iv.lower));
        } else {
            const s_lo = try roots_mod.evalSignRational(alloc, &sqf, &iv.lower);
            const s_hi = try roots_mod.evalSignRational(alloc, &sqf, &iv.upper);
            try std.testing.expect(s_lo != 0 and s_hi != 0 and s_lo != s_hi);
            // Sturm must confirm strictly 1 distinct root inside (lower, upper) and [lower, upper].
            try std.testing.expectEqual(@as(usize, 1), try chain.countRealRootsOpen(alloc, &iv.lower, &iv.upper));
            try std.testing.expectEqual(@as(usize, 1), try chain.countRealRootsClosed(alloc, &iv.lower, &iv.upper));
        }
    }
}

test "polynomial real root isolation and Sturm verification" {
    const alloc = std.testing.allocator;
    const roots_mod = @import("roots.zig");

    // 1. x^2 + 1 has 0 real roots.
    {
        var p = try PolyInt.fromI64Slice(alloc, &.{ 1, 0, 1 });
        defer p.deinit(alloc);
        try verifyIsolatedRoots(alloc, &p, 0);
    }

    // 2. Swinnerton-Dyer x^4 - 10x^2 + 1 has 4 irrational real roots (+/-sqrt(2) +/- sqrt(3)).
    {
        var p = try PolyInt.fromI64Slice(alloc, &.{ 1, 0, -10, 0, 1 });
        defer p.deinit(alloc);
        try verifyIsolatedRoots(alloc, &p, 4);
    }

    // 3. Mixed exact rational, zero, negative, positive, irrational, and multiple roots:
    //    x^2 * (x - 1) * (2x + 3)^3 * (x^2 - 2)^2 * (x^2 + 5)
    //    Distinct real roots: -3/2 (mult 3), -sqrt(2) (mult 2), 0 (mult 2), 1 (mult 1), +sqrt(2) (mult 2)
    //    Notice -3/2 = -1.5 and -sqrt(2) = -1.414... are very close!
    {
        var f_x2 = try PolyInt.fromI64Slice(alloc, &.{ 0, 0, 1 });
        defer f_x2.deinit(alloc);
        var f_xm1 = try PolyInt.fromI64Slice(alloc, &.{ -1, 1 });
        defer f_xm1.deinit(alloc);
        var f_2x3 = try PolyInt.fromI64Slice(alloc, &.{ 3, 2 });
        defer f_2x3.deinit(alloc);
        var f_2x3_3 = try f_2x3.pow(alloc, 3);
        defer f_2x3_3.deinit(alloc);
        var f_s2 = try PolyInt.fromI64Slice(alloc, &.{ -2, 0, 1 });
        defer f_s2.deinit(alloc);
        var f_s2_2 = try f_s2.pow(alloc, 2);
        defer f_s2_2.deinit(alloc);
        var f_c = try PolyInt.fromI64Slice(alloc, &.{ 5, 0, 1 });
        defer f_c.deinit(alloc);

        var p1 = try f_x2.mul(alloc, &f_xm1);
        defer p1.deinit(alloc);
        var p2 = try p1.mul(alloc, &f_2x3_3);
        defer p2.deinit(alloc);
        var p3 = try p2.mul(alloc, &f_s2_2);
        defer p3.deinit(alloc);
        var p = try p3.mul(alloc, &f_c);
        defer p.deinit(alloc);

        try verifyIsolatedRoots(alloc, &p, 5);
        var iso = try p.isolateRealRoots(alloc);
        defer iso.deinit(alloc);
        // Check exact multiplicities in ascending order: 3, 2, 2, 1, 2
        try std.testing.expectEqual(@as(u32, 3), iso.intervals[0].multiplicity);
        try std.testing.expectEqual(@as(u32, 2), iso.intervals[1].multiplicity);
        try std.testing.expectEqual(@as(u32, 2), iso.intervals[2].multiplicity);
        try std.testing.expectEqual(@as(u32, 1), iso.intervals[3].multiplicity);
        try std.testing.expectEqual(@as(u32, 2), iso.intervals[4].multiplicity);
        // Verify exact roots -3/2, 0, 1 are exact (or refine sqrt(2) to 1/1000000).
        var neg32 = try Rational.initRatio(alloc, @as(i64, -3), @as(i64, 2));
        defer neg32.deinit(alloc);
        try std.testing.expect(iso.intervals[0].isExact() and iso.intervals[0].lower.eql(&neg32));
        try std.testing.expect(iso.intervals[2].isExact() and iso.intervals[2].lower.isZero());
        try std.testing.expect(iso.intervals[3].isExact() and iso.intervals[3].lower.isOne());

        // Refine +sqrt(2) interval to width <= 1/1000000 and check 1.414213 < lower < upper < 1.414215
        var tol = try Rational.initRatio(alloc, @as(i64, 1), @as(i64, 1_000_000));
        defer tol.deinit(alloc);
        var ref = try p.refineRealRoot(alloc, &iso.intervals[4], &tol);
        defer ref.deinit(alloc);
        var w = try ref.width(alloc);
        defer w.deinit(alloc);
        try std.testing.expect((try w.order(alloc, &tol)) != .gt);
        var lo_chk = try Rational.initRatio(alloc, @as(i64, 1414212), @as(i64, 1_000_000));
        defer lo_chk.deinit(alloc);
        var hi_chk = try Rational.initRatio(alloc, @as(i64, 1414215), @as(i64, 1_000_000));
        defer hi_chk.deinit(alloc);
        try std.testing.expectEqual(std.math.Order.gt, try ref.lower.order(alloc, &lo_chk));
        try std.testing.expectEqual(std.math.Order.lt, try ref.upper.order(alloc, &hi_chk));
    }

    // 4. Chebyshev T_10(x) has 10 distinct real roots in (-1, 1).
    {
        var t10 = try PolyRat.chebyshevT(alloc, 10);
        defer t10.deinit(alloc);
        try verifyIsolatedRoots(alloc, &t10.num, 10);
        try std.testing.expectEqual(@as(usize, 10), try t10.countRealRoots(alloc));
    }

    // 5. Mignotte-like closely spaced roots: x^6 - 2*(10x - 1)^2 has 2 very close roots near 1/10
    //    plus 2 larger real roots (4 real roots total).
    {
        var a = try PolyInt.fromI64Slice(alloc, &.{ 0, 0, 0, 0, 0, 0, 1 });
        defer a.deinit(alloc);
        var b = try PolyInt.fromI64Slice(alloc, &.{ -2, 40, -200 }); // -2*(1 - 20x + 100x^2)
        defer b.deinit(alloc);
        var p = try a.add(alloc, &b);
        defer p.deinit(alloc);
        try verifyIsolatedRoots(alloc, &p, 4);
    }

    // 6. Wilkinson-style (x-1)(x-2)...(x-8) with non-dyadic roots too: (3x-1)(5x-2)(7x-3)
    {
        var f1 = try PolyInt.fromI64Slice(alloc, &.{ -1, 3 });
        defer f1.deinit(alloc);
        var f2 = try PolyInt.fromI64Slice(alloc, &.{ -2, 5 });
        defer f2.deinit(alloc);
        var f3 = try PolyInt.fromI64Slice(alloc, &.{ -3, 7 });
        defer f3.deinit(alloc);
        var p12 = try f1.mul(alloc, &f2);
        defer p12.deinit(alloc);
        var p = try p12.mul(alloc, &f3);
        defer p.deinit(alloc);
        try verifyIsolatedRoots(alloc, &p, 3);
    }

    // 7. Same-multiplicity exact + irrational sharing a dyadic boundary: (x - 1)(x^2 - 2)
    {
        var f1 = try PolyInt.fromI64Slice(alloc, &.{ -1, 1 });
        defer f1.deinit(alloc);
        var f2 = try PolyInt.fromI64Slice(alloc, &.{ -2, 0, 1 });
        defer f2.deinit(alloc);
        var p = try f1.mul(alloc, &f2);
        defer p.deinit(alloc);
        try verifyIsolatedRoots(alloc, &p, 3);
    }

    // 8. Zero polynomial error check
    var z = PolyInt.initZero();
    try std.testing.expectError(error.ZeroPolynomial, roots_mod.isolateRealRootsInt(alloc, &z));
    try std.testing.expectError(error.ZeroPolynomial, roots_mod.countRealRootsInt(alloc, &z));
}

fn oomWorkloadRoots(alloc: std.mem.Allocator) !void {
    var p = try PolyInt.fromI64Slice(alloc, &.{ 1, 0, -10, 0, 1 }); // x^4 - 10x^2 + 1
    defer p.deinit(alloc);
    _ = try p.countRealRoots(alloc);
    var iso = try p.isolateRealRoots(alloc);
    defer iso.deinit(alloc);
    var tol = try Rational.initRatio(alloc, @as(i64, 1), @as(i64, 16));
    defer tol.deinit(alloc);
    var ref = try p.refineRealRoot(alloc, &iso.intervals[0], &tol);
    defer ref.deinit(alloc);
}

test "polynomial real root isolation OOM safety" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadRoots, .{});
}

/// Exact trace Tr_{Q[t]/(r(t)) / Q}(a(t)) computed as the trace of the multiplication-by-a(t) matrix.
fn fieldTrace(alloc: std.mem.Allocator, a: *const PolyRat, mod_r: *const PolyRat) !Rational {
    const d = mod_r.num.coeffs.len - 1;
    var acc = Rational.zero;
    errdefer acc.deinit(alloc);
    for (0..d) |j| {
        // Compute (a(t) * t^j) mod mod_r(t) and extract coefficient of t^j.
        var tj = try PolyRat.fromI64(alloc, 1);
        defer tj.deinit(alloc);
        if (j > 0) {
            var x_p = try PolyRat.fromI64Slice(alloc, &.{ 0, 1 });
            defer x_p.deinit(alloc);
            const xp = try x_p.pow(alloc, @intCast(j));
            tj.deinit(alloc);
            tj = xp;
        }
        var prod = try a.mul(alloc, &tj);
        defer prod.deinit(alloc);
        var dr = try prod.divRem(alloc, mod_r);
        defer dr.deinit(alloc);
        if (j < dr.r.num.coeffs.len and !dr.r.num.coeffs[j].isZero()) {
            var diag = try Rational.initFromIntegers(alloc, &dr.r.num.coeffs[j], &dr.r.den);
            defer diag.deinit(alloc);
            try acc.add(alloc, &acc, &diag);
        }
    }
    return acc;
}

/// Exact symbolic derivative verification of `integrateRational(num, den)`:
/// verifies d/dx(poly_part + rat_num/rat_den + sum_k Tr(t * v_k'(t,x) / v_k(t,x))) == num / den.
fn verifyRationalIntegral(alloc: std.mem.Allocator, num: *const PolyRat, den: *const PolyRat) !void {
    const rf = @import("rational_function.zig");

    // 1. Verify partialFractions and partialFractionsSquareFree recombine to num/den.
    for ([_]bool{ false, true }) |sqf_only| {
        var pf = if (sqf_only)
            try rf.partialFractionsSquareFree(alloc, num, den)
        else
            try rf.partialFractions(alloc, num, den);
        defer pf.deinit(alloc);

        var acc_n = try pf.poly.clone(alloc);
        defer acc_n.deinit(alloc);
        var acc_d = try PolyRat.fromI64(alloc, 1);
        defer acc_d.deinit(alloc);

        for (pf.terms) |*t| {
            try std.testing.expect(t.exp >= 1);
            try std.testing.expect(!t.num.isZero());
            try std.testing.expect(t.num.num.coeffs.len < t.base.coeffs.len);
            var b_rat = try PolyRat.fromIntegerPoly(alloc, &t.base);
            defer b_rat.deinit(alloc);
            var b_pow = try b_rat.pow(alloc, t.exp);
            defer b_pow.deinit(alloc);

            var lhs1 = try acc_n.mul(alloc, &b_pow);
            defer lhs1.deinit(alloc);
            var lhs2 = try t.num.mul(alloc, &acc_d);
            defer lhs2.deinit(alloc);
            const new_n = try lhs1.add(alloc, &lhs2);
            const new_d = try acc_d.mul(alloc, &b_pow);
            acc_n.deinit(alloc);
            acc_d.deinit(alloc);
            acc_n = new_n;
            acc_d = new_d;
        }
        var lhs = try acc_n.mul(alloc, den);
        defer lhs.deinit(alloc);
        var rhs = try acc_d.mul(alloc, num);
        defer rhs.deinit(alloc);
        try std.testing.expect(lhs.eql(rhs));
    }

    // 2. Verify Hermite reduction identity & square-free remainder denominator.
    var herm = try rf.hermiteReduce(alloc, num, den);
    defer herm.deinit(alloc);
    {
        var d_rem_den = try herm.rem_den.derivative(alloc);
        defer d_rem_den.deinit(alloc);
        var g_sqf = try herm.rem_den.gcd(alloc, &d_rem_den);
        defer g_sqf.deinit(alloc);
        try std.testing.expect(g_sqf.isConstant());
    }

    // 3. Verify full Rothstein-Trager integral via exact symbolic differentiation.
    var integ = try rf.integrateRational(alloc, num, den);
    defer integ.deinit(alloc);

    // Start with d/dx(poly_part) + d/dx(rat_num / rat_den).
    var d_poly = try integ.poly_part.derivative(alloc);
    defer d_poly.deinit(alloc);
    var d_rn = try integ.rat_num.derivative(alloc);
    defer d_rn.deinit(alloc);
    var d_rd = try integ.rat_den.derivative(alloc);
    defer d_rd.deinit(alloc);

    var r1 = try d_rn.mul(alloc, &integ.rat_den);
    defer r1.deinit(alloc);
    var r2 = try integ.rat_num.mul(alloc, &d_rd);
    defer r2.deinit(alloc);
    var r_num = try r1.sub(alloc, &r2);
    defer r_num.deinit(alloc);
    var r_den = try integ.rat_den.mul(alloc, &integ.rat_den);
    defer r_den.deinit(alloc);

    var dp_rden = try d_poly.mul(alloc, &r_den);
    defer dp_rden.deinit(alloc);
    var tot_num = try dp_rden.add(alloc, &r_num);
    defer tot_num.deinit(alloc);
    var tot_den = try r_den.clone(alloc);
    defer tot_den.deinit(alloc);

    // Add logarithmic derivative contribution: sum_k Tr_{K/Q}(t * v_k'(t,x) * (C(x)/v_k(t,x))) / C(x),
    // where C(x) = herm.rem_den.
    if (integ.log_terms.len > 0) {
        const c_poly = &herm.rem_den;
        const c_deg = c_poly.num.coeffs.len - 1;
        var log_num_acc = PolyRat.initZero();
        defer log_num_acc.deinit(alloc);

        for (integ.log_terms) |*lt| {
            var mod_r = try PolyRat.fromIntegerPoly(alloc, &lt.residue_poly);
            defer mod_r.deinit(alloc);

            // Reconstruct v(t, x) as slice of PolyRat (in t) indexed by x-degree.
            var v_deg: usize = 0;
            for (0..lt.arg_poly.len()) |idx| {
                const ex = lt.arg_poly.num.expAt(idx, 1);
                if (ex > v_deg) v_deg = @intCast(ex);
            }
            const v_x = try alloc.alloc(PolyRat, v_deg + 1);
            @memset(v_x, PolyRat.initZero());
            defer {
                for (v_x) |*p| p.deinit(alloc);
                alloc.free(v_x);
            }
            for (0..lt.arg_poly.len()) |idx| {
                const et: usize = @intCast(lt.arg_poly.num.expAt(idx, 0));
                const ex: usize = @intCast(lt.arg_poly.num.expAt(idx, 1));
                var rc = try Rational.initFromIntegers(alloc, &lt.arg_poly.num.coeffs[idx], &lt.arg_poly.den);
                defer rc.deinit(alloc);
                const t_coeffs = try alloc.alloc(Rational, et + 1);
                @memset(t_coeffs, .zero);
                defer {
                    for (t_coeffs) |*cc| cc.deinit(alloc);
                    alloc.free(t_coeffs);
                }
                t_coeffs[et] = try rc.clone(alloc);
                var term_t = try PolyRat.fromRationalSlice(alloc, t_coeffs);
                defer term_t.deinit(alloc);
                const sum_t = try v_x[ex].add(alloc, &term_t);
                v_x[ex].deinit(alloc);
                v_x[ex] = sum_t;
            }

            // Divide C(x) by monic v(t, x) in K[x] to get cofactor w(t, x).
            const rem_x = try alloc.alloc(PolyRat, c_deg + 1);
            @memset(rem_x, PolyRat.initZero());
            defer {
                for (rem_x) |*p| p.deinit(alloc);
                alloc.free(rem_x);
            }
            for (0..c_deg + 1) |i| {
                if (c_poly.num.coeffs[i].isZero()) continue;
                var rc = try Rational.initFromIntegers(alloc, &c_poly.num.coeffs[i], &c_poly.den);
                defer rc.deinit(alloc);
                rem_x[i] = try PolyRat.fromConstant(alloc, &rc);
            }
            const w_len = c_deg - v_deg + 1;
            const w_x = try alloc.alloc(PolyRat, w_len);
            @memset(w_x, PolyRat.initZero());
            defer {
                for (w_x) |*p| p.deinit(alloc);
                alloc.free(w_x);
            }

            var ri: usize = c_deg + 1;
            while (ri > v_deg) {
                ri -= 1;
                const shift = ri - v_deg;
                w_x[shift] = try rem_x[ri].clone(alloc);
                rem_x[ri].deinit(alloc);
                rem_x[ri] = PolyRat.initZero();
                for (0..v_deg) |j| {
                    if (v_x[j].isZero() or w_x[shift].isZero()) continue;
                    var prod = try w_x[shift].mul(alloc, &v_x[j]);
                    defer prod.deinit(alloc);
                    var dr = try prod.divRem(alloc, &mod_r);
                    defer dr.deinit(alloc);
                    const diff = try rem_x[shift + j].sub(alloc, &dr.r);
                    rem_x[shift + j].deinit(alloc);
                    rem_x[shift + j] = diff;
                }
            }
            // Exact divisibility check: v(t, x) MUST divide C(x) in K[x].
            for (0..v_deg) |j| try std.testing.expect(rem_x[j].isZero());

            // Compute N_k(t, x) = t * v'(t, x) * w(t, x) in K[x], then take Tr_{K/Q} per x-degree.
            const n_coeffs = try alloc.alloc(Rational, c_deg);
            @memset(n_coeffs, .zero);
            defer {
                for (n_coeffs) |*cc| cc.deinit(alloc);
                alloc.free(n_coeffs);
            }
            var t_var = try PolyRat.fromI64Slice(alloc, &.{ 0, 1 });
            defer t_var.deinit(alloc);

            for (1..v_deg + 1) |iv| {
                if (v_x[iv].isZero()) continue;
                var iv_r = try Rational.initInt(alloc, @as(i64, @intCast(iv)));
                defer iv_r.deinit(alloc);
                var dv_iv = try v_x[iv].scale(alloc, &iv_r);
                defer dv_iv.deinit(alloc);
                var t_dv = try dv_iv.mul(alloc, &t_var);
                defer t_dv.deinit(alloc);

                for (0..w_len) |iw| {
                    if (w_x[iw].isZero()) continue;
                    var prod = try t_dv.mul(alloc, &w_x[iw]);
                    defer prod.deinit(alloc);
                    var dr = try prod.divRem(alloc, &mod_r);
                    defer dr.deinit(alloc);
                    var tr = try fieldTrace(alloc, &dr.r, &mod_r);
                    defer tr.deinit(alloc);
                    const deg_out = (iv - 1) + iw;
                    try n_coeffs[deg_out].add(alloc, &n_coeffs[deg_out], &tr);
                }
            }
            var term_poly = try PolyRat.fromRationalSlice(alloc, n_coeffs);
            defer term_poly.deinit(alloc);
            const next_acc = try log_num_acc.add(alloc, &term_poly);
            log_num_acc.deinit(alloc);
            log_num_acc = next_acc;
        }

        // Add log_num_acc / c_poly into (tot_num, tot_den).
        var a1 = try tot_num.mul(alloc, c_poly);
        defer a1.deinit(alloc);
        var a2 = try log_num_acc.mul(alloc, &tot_den);
        defer a2.deinit(alloc);
        const new_tot_n = try a1.add(alloc, &a2);
        const new_tot_d = try tot_den.mul(alloc, c_poly);
        tot_num.deinit(alloc);
        tot_den.deinit(alloc);
        tot_num = new_tot_n;
        tot_den = new_tot_d;
    }

    // Final exact symbolic derivative check: tot_num / tot_den == num / den.
    var lhs_final = try tot_num.mul(alloc, den);
    defer lhs_final.deinit(alloc);
    var rhs_final = try tot_den.mul(alloc, num);
    defer rhs_final.deinit(alloc);
    try std.testing.expect(lhs_final.eql(rhs_final));
}

test "partial fractions, Hermite reduction, and Rothstein-Trager integration" {
    const alloc = std.testing.allocator;
    const rf = @import("rational_function.zig");

    // 1. 1 / (x^2 - 1): rational logs (1/2)log(x-1) - (1/2)log(x+1)
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{1});
        defer num.deinit(alloc);
        var den = try PolyRat.fromI64Slice(alloc, &.{ -1, 0, 1 });
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);

        var integ = try rf.integrateRational(alloc, &num, &den);
        defer integ.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), integ.log_terms.len);
        for (integ.log_terms) |*lt| {
            var rl = (try lt.asRationalLog(alloc)).?;
            defer rl.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 2), rl.arg.num.coeffs.len);
        }
    }

    // 2. 1 / (x^2 + 1): algebraic log with r(t) = 4t^2 + 1
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{1});
        defer num.deinit(alloc);
        var den = try PolyRat.fromI64Slice(alloc, &.{ 1, 0, 1 });
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);

        var integ = try rf.integrateRational(alloc, &num, &den);
        defer integ.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 1), integ.log_terms.len);
        try std.testing.expect((try integ.log_terms[0].asRationalLog(alloc)) == null);
    }

    // 3. 1 / (x^4 + 1): classic degree-4 Rothstein-Trager benchmark
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{1});
        defer num.deinit(alloc);
        var den = try PolyRat.fromI64Slice(alloc, &.{ 1, 0, 0, 0, 1 });
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);
    }

    // 4. Classic Rioboo-Trager benchmark: (x^4 - 3x^2 + 6) / (x^6 - 5x^4 + 5x^2 + 4)
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{ 6, 0, -3, 0, 1 });
        defer num.deinit(alloc);
        var den = try PolyRat.fromI64Slice(alloc, &.{ 4, 0, 5, 0, -5, 0, 1 });
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);
    }

    // 5. Heavy mixed polynomial + Hermite + rational log + algebraic log:
    //    (x^8 + 3x^2 + 2x + 1) / ((x - 1)^3 * (x^2 + 1)^2)
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{ 1, 2, 3, 0, 0, 0, 0, 0, 1 });
        defer num.deinit(alloc);
        var xm1 = try PolyRat.fromI64Slice(alloc, &.{ -1, 1 });
        defer xm1.deinit(alloc);
        var xm1_3 = try xm1.pow(alloc, 3);
        defer xm1_3.deinit(alloc);
        var x2p1 = try PolyRat.fromI64Slice(alloc, &.{ 1, 0, 1 });
        defer x2p1.deinit(alloc);
        var x2p1_2 = try x2p1.pow(alloc, 2);
        defer x2p1_2.deinit(alloc);
        var den = try xm1_3.mul(alloc, &x2p1_2);
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);
    }

    // 6. Pure Hermite (zero log part): (2x + 1) / (x^2 + x + 1)^3
    {
        var num = try PolyRat.fromI64Slice(alloc, &.{ 1, 2 });
        defer num.deinit(alloc);
        var q = try PolyRat.fromI64Slice(alloc, &.{ 1, 1, 1 });
        defer q.deinit(alloc);
        var den = try q.pow(alloc, 3);
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);

        var integ = try rf.integrateRational(alloc, &num, &den);
        defer integ.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), integ.log_terms.len);
        try std.testing.expect(!integ.rat_num.isZero());
    }

    // 7. Improper non-monic with common factor cancellation:
    //    ((2x - 1)(x^3 - 2x + 5)) / ((2x - 1)(2x^2 - 3x - 2))
    {
        var cf = try PolyRat.fromI64Slice(alloc, &.{ -1, 2 });
        defer cf.deinit(alloc);
        var n0 = try PolyRat.fromI64Slice(alloc, &.{ 5, -2, 0, 1 });
        defer n0.deinit(alloc);
        var d0 = try PolyRat.fromI64Slice(alloc, &.{ -2, -3, 2 });
        defer d0.deinit(alloc);
        var num = try cf.mul(alloc, &n0);
        defer num.deinit(alloc);
        var den = try cf.mul(alloc, &d0);
        defer den.deinit(alloc);
        try verifyRationalIntegral(alloc, &num, &den);
    }

    // 8. Division by zero errors
    var z = PolyRat.initZero();
    var one = try PolyRat.fromI64(alloc, 1);
    defer one.deinit(alloc);
    try std.testing.expectError(error.DivisionByZero, rf.partialFractions(alloc, &one, &z));
    try std.testing.expectError(error.DivisionByZero, rf.hermiteReduce(alloc, &one, &z));
    try std.testing.expectError(error.DivisionByZero, rf.integrateRational(alloc, &one, &z));
}

fn oomWorkloadRationalFunction(alloc: std.mem.Allocator) !void {
    const rf = @import("rational_function.zig");
    var num = try PolyRat.fromI64Slice(alloc, &.{ 1, 2, 1 });
    defer num.deinit(alloc);
    var xm1 = try PolyRat.fromI64Slice(alloc, &.{ -1, 1 });
    defer xm1.deinit(alloc);
    var xm1_2 = try xm1.pow(alloc, 2);
    defer xm1_2.deinit(alloc);
    var x2p1 = try PolyRat.fromI64Slice(alloc, &.{ 1, 0, 1 });
    defer x2p1.deinit(alloc);
    var den = try xm1_2.mul(alloc, &x2p1);
    defer den.deinit(alloc);

    var pf = try rf.partialFractions(alloc, &num, &den);
    defer pf.deinit(alloc);
    var integ = try rf.integrateRational(alloc, &num, &den);
    defer integ.deinit(alloc);
}

test "partial fractions and Rothstein-Trager OOM safety" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadRationalFunction, .{});
}

test "extended series (asin/atan/sinh/cosh/tanh/powQ), helpers, and modular CRT resultant" {
    const alloc = std.testing.allocator;

    // 1. sin(asin(f)) == f and tan(atan(f)) == f (mod x^10)
    var f = try PolyRat.fromI64Slice(alloc, &.{ 0, 1, -2, 1 });
    defer f.deinit(alloc);
    var as = try f.asinSeries(alloc, 10);
    defer as.deinit(alloc);
    var sin_as = try as.sinSeries(alloc, 10);
    defer sin_as.deinit(alloc);
    try std.testing.expect(sin_as.eql(f));

    var at = try f.atanSeries(alloc, 10);
    defer at.deinit(alloc);
    var tan_at = try at.tanSeries(alloc, 10);
    defer tan_at.deinit(alloc);
    try std.testing.expect(tan_at.eql(f));

    // 2. cosh(f)^2 - sinh(f)^2 == 1 and tanh(f) * cosh(f) == sinh(f) (mod x^10)
    var sh = try f.sinhSeries(alloc, 10);
    defer sh.deinit(alloc);
    var ch = try f.coshSeries(alloc, 10);
    defer ch.deinit(alloc);
    var th = try f.tanhSeries(alloc, 10);
    defer th.deinit(alloc);
    var ch2 = try ch.mulLow(alloc, &ch, 10);
    defer ch2.deinit(alloc);
    var sh2 = try sh.mulLow(alloc, &sh, 10);
    defer sh2.deinit(alloc);
    var hyp_id = try ch2.sub(alloc, &sh2);
    defer hyp_id.deinit(alloc);
    var one = try PolyRat.fromI64(alloc, 1);
    defer one.deinit(alloc);
    try std.testing.expect(hyp_id.eql(one));

    var th_ch = try th.mulLow(alloc, &ch, 10);
    defer th_ch.deinit(alloc);
    try std.testing.expect(th_ch.eql(sh));

    // 3. powSeriesQ: ((1 + 2x - x^2)^(2/3))^3 == (1 + 2x - x^2)^2 (mod x^10)
    var g = try PolyRat.fromI64Slice(alloc, &.{ 1, 2, -1 });
    defer g.deinit(alloc);
    var p23 = try g.powSeriesQ(alloc, 2, 3, 10);
    defer p23.deinit(alloc);
    var p23_2 = try p23.mulLow(alloc, &p23, 10);
    defer p23_2.deinit(alloc);
    var p23_3 = try p23_2.mulLow(alloc, &p23, 10);
    defer p23_3.deinit(alloc);
    var g2 = try g.mulLow(alloc, &g, 10);
    defer g2.deinit(alloc);
    try std.testing.expect(p23_3.eql(g2));

    // 4. Chebyshev U_3(x) = 8x^3 - 4x
    var u3_poly = try PolyRat.chebyshevU(alloc, 3);
    defer u3_poly.deinit(alloc);
    var u3_exp = try PolyRat.fromI64Slice(alloc, &.{ 0, -4, 0, 8 });
    defer u3_exp.deinit(alloc);
    try std.testing.expect(u3_poly.eql(u3_exp));

    // 5. reverse, taylorShift, derivativeOrder, lcm, mulLow, evalDouble, hash, toStringAlloc, rationalRoots
    var p = try PolyInt.fromI64Slice(alloc, &.{ -6, 11, -6, 1 }); // (x-1)(x-2)(x-3)
    defer p.deinit(alloc);
    try std.testing.expect(p.isMonic());
    try std.testing.expect(p.hash() == p.hash());
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p.evalDouble(2.0), 1e-12);
    const ps = try p.toStringAlloc(alloc, 10);
    defer alloc.free(ps);
    try std.testing.expectEqualStrings("x^3 - 6*x^2 + 11*x - 6", ps);

    var rev = try p.reverse(alloc, 3);
    defer rev.deinit(alloc);
    var rev_exp = try PolyInt.fromI64Slice(alloc, &.{ 1, -6, 11, -6 });
    defer rev_exp.deinit(alloc);
    try std.testing.expect(rev.eql(rev_exp));

    var c2 = try Integer.initI64(alloc, 2);
    defer c2.deinit(alloc);
    var shifted = try p.taylorShift(alloc, &c2); // (x+1)x(x-1) = x^3 - x
    defer shifted.deinit(alloc);
    var sh_exp = try PolyInt.fromI64Slice(alloc, &.{ 0, -1, 0, 1 });
    defer sh_exp.deinit(alloc);
    try std.testing.expect(shifted.eql(sh_exp));

    var d2 = try p.derivativeOrder(alloc, 2); // 6x - 12
    defer d2.deinit(alloc);
    var d2_exp = try PolyInt.fromI64Slice(alloc, &.{ -12, 6 });
    defer d2_exp.deinit(alloc);
    try std.testing.expect(d2.eql(d2_exp));

    const rroots = try p.rationalRoots(alloc);
    defer {
        for (rroots) |*r| r.deinit(alloc);
        alloc.free(rroots);
    }
    try std.testing.expectEqual(@as(usize, 3), rroots.len);
    try std.testing.expectEqual(@as(i64, 1), try rroots[0].num.toInt(i64));
    try std.testing.expectEqual(@as(i64, 2), try rroots[1].num.toInt(i64));
    try std.testing.expectEqual(@as(i64, 3), try rroots[2].num.toInt(i64));

    // 6. Modular CRT resultant (deg 10 x deg 10)
    var r1 = try PolyInt.fromI64Slice(alloc, &.{ 1, -2, 3, -1, 2, 0, -3, 1, 2, -1, 1 });
    defer r1.deinit(alloc);
    var r2 = try PolyInt.fromI64Slice(alloc, &.{ -1, 1, 0, 2, -1, 3, -2, 1, 0, 1, 2 });
    defer r2.deinit(alloc);
    var res_crt = try r1.resultant(alloc, &r2);
    defer res_crt.deinit(alloc);
    try std.testing.expect(!res_crt.isZero());
}

test "polynomial.Modular wrapped cyclic NTT CRT bounds and powMod edge cases" {
    const alloc = std.testing.allocator;
    const ntt = @import("ntt.zig");

    // 49-bit FMA boundary (d = 512, q_len = 512, m = 1048573) and 30-bit boundary (d = 320, q_len = 514, m = 1759).
    const cases = [_]struct { m: u64, d: usize, q_len: usize }{
        .{ .m = 1048573, .d = 512, .q_len = 512 },
        .{ .m = 1759, .d = 320, .q_len = 514 },
    };
    for (cases) |tc| {
        const mod = try Modulus.init(tc.m);
        const qc = try alloc.alloc(u64, tc.q_len);
        defer alloc.free(qc);
        @memset(qc, tc.m - 1);
        const bc = try alloc.alloc(u64, tc.d + 1);
        defer alloc.free(bc);
        @memset(bc, tc.m - 1);
        var q = try PolyMod.fromSlice(alloc, mod, qc);
        defer q.deinit(alloc);
        var b = try PolyMod.fromSlice(alloc, mod, bc);
        defer b.deinit(alloc);
        var a = try q.mul(alloc, &b);
        defer a.deinit(alloc);
        var qr = try a.divRem(alloc, &b);
        defer qr.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), qr.r.coeffs.len);
        try std.testing.expect(qr.q.eql(q));
    }

    // Direct mulModNtt wrap-around (a.len = 65, b.len = 4, n_lo = 64, bucket 3 has 5 terms).
    for ([_]u64{ 11863279, 15797 }) |m| {
        const mod = try Modulus.init(m);
        var a: [65]u64 = undefined;
        var b: [4]u64 = undefined;
        @memset(&a, m - 1);
        @memset(&b, m - 1);
        var dst: [68]u64 = undefined;
        try ntt.mulModNtt(alloc, mod, &dst, &a, &b);
        try std.testing.expectEqual(@as(u64, 4), dst[3]);
    }

    // powMod and powModInteger with unreduced base of degree >= 2 * deg(modulus) >= 640.
    const mod17 = try Modulus.init(17);
    const fc = try alloc.alloc(u64, 321);
    defer alloc.free(fc);
    @memset(fc, 0);
    fc[0] = 1;
    fc[320] = 1;
    const ac = try alloc.alloc(u64, 641);
    defer alloc.free(ac);
    @memset(ac, 0);
    ac[640] = 1; // x^640 ≡ (-1)^2 ≡ 1 mod (x^320 + 1)
    var f = try PolyMod.fromSlice(alloc, mod17, fc);
    defer f.deinit(alloc);
    var a = try PolyMod.fromSlice(alloc, mod17, ac);
    defer a.deinit(alloc);
    var pm1 = try a.powMod(alloc, 3, &f);
    defer pm1.deinit(alloc);
    try std.testing.expectEqualSlices(u64, &.{1}, pm1.coeffs);

    var exp3 = try Integer.initI64(alloc, 3);
    defer exp3.deinit(alloc);
    var pm2 = try a.powModInteger(alloc, &exp3, &f);
    defer pm2.deinit(alloc);
    try std.testing.expectEqualSlices(u64, &.{1}, pm2.coeffs);

    // powModInteger when an intermediate square reduces to 0 (x^4 mod x^2 == 0).
    var x = try PolyMod.fromSlice(alloc, mod17, &.{ 0, 1 });
    defer x.deinit(alloc);
    var x2 = try PolyMod.fromSlice(alloc, mod17, &.{ 0, 0, 1 });
    defer x2.deinit(alloc);
    var exp4 = try Integer.initI64(alloc, 4);
    defer exp4.deinit(alloc);
    var pm_zero = try x.powModInteger(alloc, &exp4, &x2);
    defer pm_zero.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), pm_zero.coeffs.len);
}

fn oomWorkloadPolyRationalSeries(alloc: std.mem.Allocator) !void {
    var p_two = try PolyRat.fromI64Slice(alloc, &.{ 2, 1, -1 });
    defer p_two.deinit(alloc);
    var integ = try p_two.integral(alloc);
    defer integ.deinit(alloc);
    var inv = try p_two.invSeries(alloc, 5);
    defer inv.deinit(alloc);

    var p_one = try PolyRat.fromI64Slice(alloc, &.{ 1, 1, -1 });
    defer p_one.deinit(alloc);
    var lg = try p_one.logSeries(alloc, 5);
    defer lg.deinit(alloc);
    var isq = try p_one.invSqrtSeries(alloc, 5);
    defer isq.deinit(alloc);

    var p_zero = try PolyRat.fromI64Slice(alloc, &.{ 0, 1, -1 });
    defer p_zero.deinit(alloc);
    var sc = try p_zero.sinCosSeries(alloc, 5);
    defer sc.sin.deinit(alloc);
    defer sc.cos.deinit(alloc);
}

fn oomWorkloadPolyIntDivExact(alloc: std.mem.Allocator, prod: *const PolyInt, divisor: *const PolyInt) !void {
    var q = try prod.divExact(alloc, divisor);
    q.deinit(alloc);
}

test "polynomial.Rational series OOM safety and saturating Newton horizon" {
    const alloc = std.testing.allocator;
    try std.testing.checkAllAllocationFailures(alloc, oomWorkloadPolyRationalSeries, .{});

    var coeffs_25: [25]i64 = undefined;
    for (&coeffs_25, 0..) |*c, i| c.* = @as(i64, @intCast((i % 5))) + 1;
    var d24 = try PolyInt.fromI64Slice(alloc, &coeffs_25);
    defer d24.deinit(alloc);
    var p48 = try d24.mul(alloc, &d24);
    defer p48.deinit(alloc);
    try std.testing.checkAllAllocationFailures(alloc, oomWorkloadPolyIntDivExact, .{ &p48, &d24 });

    const huge_n: usize = (@as(usize, 1) << (@bitSizeOf(usize) - 1)) + 1;
    var c2 = try PolyRat.fromI64Slice(alloc, &.{2});
    defer c2.deinit(alloc);
    var inv2 = try c2.invSeries(alloc, huge_n);
    defer inv2.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 1), try inv2.num.coeffs[0].toInt(i64));
    try std.testing.expectEqual(@as(i64, 2), try inv2.den.toInt(i64));

    var c1 = try PolyRat.fromI64Slice(alloc, &.{1});
    defer c1.deinit(alloc);
    var isq1 = try c1.invSqrtSeries(alloc, huge_n);
    defer isq1.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 1), try isq1.num.coeffs[0].toInt(i64));
    try std.testing.expect(isq1.den.isOne());
}
