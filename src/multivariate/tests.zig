// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit, boundary, monomial-order, GCD, square-free, and OOM tests for `chert.multivariate`.

const std = @import("std");
const chert = @import("../chert.zig");

const Integer = chert.Integer;
const Rational = chert.Rational;
const MonomialOrder = chert.multivariate.MonomialOrder;
const MPolyInt = chert.multivariate.Integer;
const MPolyRat = chert.multivariate.Rational;

test "multivariate.Integer monomial orders, heap mul/divExact, auto-widening exponents, and GCD" {
    const alloc = std.testing.allocator;

    for ([_]MonomialOrder{ .lex, .deglex, .degrevlex }) |order| {
        // Build f = (2x - y + 3z), g = (x^2 + xy - z^2), h = (3x + 2y - 1)
        var f = try MPolyInt.fromTermsI64(alloc, 3, order, &.{ 2, -1, 3 }, &.{ 1, 0, 0, 0, 1, 0, 0, 0, 1 });
        defer f.deinit(alloc);
        var g = try MPolyInt.fromTermsI64(alloc, 3, order, &.{ 1, 1, -1 }, &.{ 2, 0, 0, 1, 1, 0, 0, 0, 2 });
        defer g.deinit(alloc);
        var h = try MPolyInt.fromTermsI64(alloc, 3, order, &.{ 3, 2, -1 }, &.{ 1, 0, 0, 0, 1, 0, 0, 0, 0 });
        defer h.deinit(alloc);

        // a = 6 * x * f * g, b = -9 * x * f * h  => gcd(a, b) = 3 * x * f (with lc > 0)
        var x_var = try MPolyInt.fromVariable(alloc, 3, order, 0);
        defer x_var.deinit(alloc);

        var fg = try f.mul(alloc, &g);
        defer fg.deinit(alloc);
        var xfg = try x_var.mul(alloc, &fg);
        defer xfg.deinit(alloc);
        var six = try Integer.initI64(alloc, 6);
        defer six.deinit(alloc);
        var a = try xfg.scale(alloc, &six);
        defer a.deinit(alloc);

        var fh = try f.mul(alloc, &h);
        defer fh.deinit(alloc);
        var xfh = try x_var.mul(alloc, &fh);
        defer xfh.deinit(alloc);
        var neg9 = try Integer.initI64(alloc, -9);
        defer neg9.deinit(alloc);
        var b = try xfh.scale(alloc, &neg9);
        defer b.deinit(alloc);

        // Verify exact division roundtrip
        var q1 = try a.divExact(alloc, &f);
        defer q1.deinit(alloc);
        var back = try q1.mul(alloc, &f);
        defer back.deinit(alloc);
        try std.testing.expect(back.eql(&a));

        // Non-exact division returns error
        try std.testing.expectError(error.NonExactDivision, a.divExact(alloc, &h));

        // Multivariate GCD
        var gcd_ab = try a.gcd(alloc, &b);
        defer gcd_ab.deinit(alloc);
        var xf = try x_var.mul(alloc, &f);
        defer xf.deinit(alloc);
        var xf_pp = try xf.primitivePart(alloc);
        defer xf_pp.deinit(alloc);
        var three = try Integer.initI64(alloc, 3);
        defer three.deinit(alloc);
        var expected_gcd = try xf_pp.prim.scale(alloc, &three);
        defer expected_gcd.deinit(alloc);
        try std.testing.expect(gcd_ab.eql(&expected_gcd));

        // Square-free decomposition of -4 * f^2 * h^3
        var f2 = try f.pow(alloc, 2);
        defer f2.deinit(alloc);
        var h3 = try h.pow(alloc, 3);
        defer h3.deinit(alloc);
        var prod = try f2.mul(alloc, &h3);
        defer prod.deinit(alloc);
        var neg4 = try Integer.initI64(alloc, -4);
        defer neg4.deinit(alloc);
        var full = try prod.scale(alloc, &neg4);
        defer full.deinit(alloc);

        var sqf = try full.squareFree(alloc);
        defer sqf.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), sqf.factors.len);
        var recon = try MPolyInt.fromConstant(alloc, 3, order, &sqf.content);
        defer recon.deinit(alloc);
        for (sqf.factors) |item| {
            var pw = try item.poly.pow(alloc, item.exp);
            defer pw.deinit(alloc);
            const next = try recon.mul(alloc, &pw);
            recon.deinit(alloc);
            recon = next;
        }
        try std.testing.expect(recon.eql(&full));
    }

    // Auto-widening exponents: bits8 -> bits16 -> bits32
    var hi = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 1, 2 }, &.{ 200, 0, 0, 200 });
    defer hi.deinit(alloc);
    try std.testing.expectEqual(chert.multivariate.ExpWidth.bits8, hi.exp_width);
    var hi2 = try hi.mul(alloc, &hi);
    defer hi2.deinit(alloc);
    try std.testing.expectEqual(chert.multivariate.ExpWidth.bits16, hi2.exp_width);
    try std.testing.expectEqual(@as(u64, 400), (try hi2.degree(0)).?);
    var hi_back = try hi2.divExact(alloc, &hi);
    defer hi_back.deinit(alloc);
    try std.testing.expect(hi_back.eql(&hi));
}

test "multivariate.Rational arithmetic, exact division, and monic GCD" {
    const alloc = std.testing.allocator;
    var r1 = try Rational.initRatio(alloc, 1, 2);
    defer r1.deinit(alloc);
    var r2 = try Rational.initRatio(alloc, -1, 3);
    defer r2.deinit(alloc);
    var r3 = try Rational.initRatio(alloc, 2, 5);
    defer r3.deinit(alloc);

    var p = try MPolyRat.fromTerms(alloc, 2, .degrevlex, &.{ r1, r2 }, &.{ 1, 0, 0, 1 }); // 1/2 x - 1/3 y
    defer p.deinit(alloc);
    var q = try MPolyRat.fromTerms(alloc, 2, .degrevlex, &.{ r3, r1 }, &.{ 1, 1, 0, 0 }); // 2/5 xy + 1/2
    defer q.deinit(alloc);
    var r = try MPolyRat.fromTerms(alloc, 2, .degrevlex, &.{ r2, r3 }, &.{ 0, 2, 1, 0 }); // -1/3 y^2 + 2/5 x
    defer r.deinit(alloc);

    var pq = try p.mul(alloc, &q);
    defer pq.deinit(alloc);
    var pr = try p.mul(alloc, &r);
    defer pr.deinit(alloc);

    var g = try pq.gcd(alloc, &pr);
    defer g.deinit(alloc);
    var p_monic = try p.makeMonic(alloc);
    defer p_monic.deinit(alloc);
    try std.testing.expect(g.eql(&p_monic));

    var q_back = try pq.divExact(alloc, &p);
    defer q_back.deinit(alloc);
    try std.testing.expect(q_back.eql(&q));
}

fn oomWorkloadMPoly(alloc: std.mem.Allocator) !void {
    var f = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 2, -1, 3 }, &.{ 1, 0, 0, 1, 0, 0 });
    defer f.deinit(alloc);
    var g = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 1, 1 }, &.{ 1, 0, 0, 1 });
    defer g.deinit(alloc);
    var fg = try f.mul(alloc, &g);
    defer fg.deinit(alloc);
    var back = try fg.divExact(alloc, &f);
    defer back.deinit(alloc);
    var gc = try fg.gcd(alloc, &f);
    defer gc.deinit(alloc);
}

test "multivariate OOM safety under checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadMPoly, .{});
}

fn verifyMPolyIntFactorization(alloc: std.mem.Allocator, p: *const MPolyInt, expected_distinct_factors: usize) !void {
    var fac = try p.factor(alloc);
    defer fac.deinit(alloc);
    try std.testing.expectEqual(expected_distinct_factors, fac.factors.len);

    var recon = try MPolyInt.fromConstant(alloc, p.nvars, p.order, &fac.content);
    defer recon.deinit(alloc);
    for (fac.factors) |*f| {
        try std.testing.expect(f.exp >= 1);
        try std.testing.expect(f.poly.leadingCoeff().isPositive());
        var fp = try f.poly.pow(alloc, f.exp);
        defer fp.deinit(alloc);
        const next = try recon.mul(alloc, &fp);
        recon.deinit(alloc);
        recon = next;
    }
    try std.testing.expect(recon.eql(p));
}

test "multivariate.Integer and multivariate.Rational complete factorization" {
    const alloc = std.testing.allocator;

    // 1. x^3 - y^3 = (x - y)(x^2 + xy + y^2) across all 3 monomial orders
    for ([_]MonomialOrder{ .lex, .deglex, .degrevlex }) |order| {
        var p = try MPolyInt.fromTermsI64(alloc, 2, order, &.{ 1, -1 }, &.{ 3, 0, 0, 3 });
        defer p.deinit(alloc);
        try verifyMPolyIntFactorization(alloc, &p, 2);
    }

    // 2. Non-monic leading coefficient in ALL variables:
    //    -6 * x^2 * y * (2xy + 3x - y + 1)^2 * (3x^2*y - 2y^2 + 5)
    {
        var f1 = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 2, 3, -1, 1 }, &.{ 1, 1, 1, 0, 0, 1, 0, 0 });
        defer f1.deinit(alloc);
        var f1_2 = try f1.pow(alloc, 2);
        defer f1_2.deinit(alloc);
        var f2 = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 3, -2, 5 }, &.{ 2, 1, 0, 2, 0, 0 });
        defer f2.deinit(alloc);
        var mon = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{-6}, &.{ 2, 1 });
        defer mon.deinit(alloc);
        var p1 = try mon.mul(alloc, &f1_2);
        defer p1.deinit(alloc);
        var p = try p1.mul(alloc, &f2);
        defer p.deinit(alloc);
        // Factors: x (exp 2), y (exp 1), f1 (exp 2), f2 (exp 1) -> 4 distinct irreducible factors!
        try verifyMPolyIntFactorization(alloc, &p, 4);
    }

    // 3. 3-variable factorization: (x + y + z)(x^2 + y^2 + z^2 - xy - xz - yz) = x^3 + y^3 + z^3 - 3xyz
    {
        var p = try MPolyInt.fromTermsI64(alloc, 3, .degrevlex, &.{ 1, 1, 1, -3 }, &.{ 3, 0, 0, 0, 3, 0, 0, 0, 3, 1, 1, 1 });
        defer p.deinit(alloc);
        try verifyMPolyIntFactorization(alloc, &p, 2);
    }

    // 4. 3-variable with non-trivial content in main variable: (x^2 - 1)(y + z)(2y - 3z + 1)
    {
        var a = try MPolyInt.fromTermsI64(alloc, 3, .lex, &.{ 1, -1 }, &.{ 2, 0, 0, 0, 0, 0 });
        defer a.deinit(alloc);
        var b = try MPolyInt.fromTermsI64(alloc, 3, .lex, &.{ 1, 1 }, &.{ 0, 1, 0, 0, 0, 1 });
        defer b.deinit(alloc);
        var c = try MPolyInt.fromTermsI64(alloc, 3, .lex, &.{ 2, -3, 1 }, &.{ 0, 1, 0, 0, 0, 1, 0, 0, 0 });
        defer c.deinit(alloc);
        var ab = try a.mul(alloc, &b);
        defer ab.deinit(alloc);
        var p = try ab.mul(alloc, &c);
        defer p.deinit(alloc);
        // (x - 1)(x + 1)(y + z)(2y - 3z + 1) -> 4 distinct factors
        try verifyMPolyIntFactorization(alloc, &p, 4);
    }

    // 5. Irreducible multivariate polynomial: x^2 + y^2 + 1
    {
        var p = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 1, 1, 1 }, &.{ 2, 0, 0, 2, 0, 0 });
        defer p.deinit(alloc);
        try verifyMPolyIntFactorization(alloc, &p, 1);
    }

    // 6. Rational multivariate factorization: (1/6) * (2x - y) * (3x + 2y)
    {
        var r1 = try Rational.initRatio(alloc, @as(i64, 1), @as(i64, 1));
        defer r1.deinit(alloc);
        var r2 = try Rational.initRatio(alloc, @as(i64, 1), @as(i64, 6));
        defer r2.deinit(alloc);
        var r3 = try Rational.initRatio(alloc, @as(i64, -1), @as(i64, 3));
        defer r3.deinit(alloc);
        // (2x - y)(3x + 2y)/6 = x^2 + (1/6)xy - (1/3)y^2
        var p = try MPolyRat.fromTerms(alloc, 2, .degrevlex, &.{ r1, r2, r3 }, &.{ 2, 0, 1, 1, 0, 2 });
        defer p.deinit(alloc);
        var fac = try p.factor(alloc);
        defer fac.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), fac.factors.len);
        try std.testing.expect(fac.content.eql(&r2));
    }
}

fn oomWorkloadMPolyFactor(alloc: std.mem.Allocator) !void {
    var p = try MPolyInt.fromTermsI64(alloc, 2, .degrevlex, &.{ 1, -1 }, &.{ 2, 0, 0, 2 }); // x^2 - y^2
    defer p.deinit(alloc);
    var fac = try p.factor(alloc);
    defer fac.deinit(alloc);
}

test "multivariate factorization OOM safety" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadMPolyFactor, .{});
}

fn verifyReducedGroebnerBasis(alloc: std.mem.Allocator, gens: []const MPolyRat, gb: []const MPolyRat) !void {
    const gr = @import("groebner.zig");
    const nv = gens[0].num.nvars;

    // 1. Every original generator must reduce to 0 modulo gb.
    for (gens) |*g| {
        try std.testing.expect(try gr.idealContains(alloc, g, gb));
    }

    // 2. Reducedness: every element is monic, and NO term of gb[i] is divisible by LM(gb[j]) for j != i.
    for (gb, 0..) |*gi, i| {
        try std.testing.expect(!gi.isZero());
        var lc = try Rational.initFromIntegers(alloc, gi.num.leadingCoeff(), &gi.den);
        defer lc.deinit(alloc);
        try std.testing.expect(lc.isOne());
        for (gb, 0..) |*gj, j| {
            if (i == j) continue;
            for (0..gi.num.coeffs.len) |t| {
                var divides = true;
                for (0..nv) |v| {
                    if (gj.num.expAt(0, v) > gi.num.expAt(t, v)) {
                        divides = false;
                        break;
                    }
                }
                try std.testing.expect(!divides);
            }
        }
    }

    // 3. Buchberger's criterion: every S-polynomial S(gb[i], gb[j]) reduces to 0 modulo gb!
    const lcm_buf = try alloc.alloc(u64, nv);
    defer alloc.free(lcm_buf);
    const sh_i = try alloc.alloc(u64, nv);
    defer alloc.free(sh_i);
    const sh_j = try alloc.alloc(u64, nv);
    defer alloc.free(sh_j);

    for (0..gb.len) |i| {
        for (i + 1..gb.len) |j| {
            for (0..nv) |v| {
                lcm_buf[v] = @max(gb[i].num.expAt(0, v), gb[j].num.expAt(0, v));
                sh_i[v] = lcm_buf[v] - gb[i].num.expAt(0, v);
                sh_j[v] = lcm_buf[v] - gb[j].num.expAt(0, v);
            }
            var mi = try MPolyRat.fromTerms(alloc, nv, gens[0].num.order, &.{Rational.one}, sh_i);
            defer mi.deinit(alloc);
            var mj = try MPolyRat.fromTerms(alloc, nv, gens[0].num.order, &.{Rational.one}, sh_j);
            defer mj.deinit(alloc);
            var ti = try mi.mul(alloc, &gb[i]);
            defer ti.deinit(alloc);
            var tj = try mj.mul(alloc, &gb[j]);
            defer tj.deinit(alloc);
            var sp = try ti.sub(alloc, &tj);
            defer sp.deinit(alloc);
            try std.testing.expect(try gr.idealContains(alloc, &sp, gb));
        }
    }
}

fn mpRatI64(alloc: std.mem.Allocator, nvars: u32, order: MonomialOrder, cs: []const i64, exps: []const u32) !MPolyRat {
    var mi = try MPolyInt.fromTermsI64(alloc, nvars, order, cs, exps);
    defer mi.deinit(alloc);
    return MPolyRat.fromIntegerMPoly(alloc, &mi);
}

test "multivariate Groebner bases and normal forms" {
    const alloc = std.testing.allocator;
    const gr = @import("groebner.zig");

    // 1. Circle-line intersection: <x^2 + y^2 - 1, x - y> in lex => {y^2 - 1/2, x - y}
    {
        var g1 = try mpRatI64(alloc, 2, .lex, &.{ 1, 1, -1 }, &.{ 2, 0, 0, 2, 0, 0 });
        defer g1.deinit(alloc);
        var g2 = try mpRatI64(alloc, 2, .lex, &.{ 1, -1 }, &.{ 1, 0, 0, 1 });
        defer g2.deinit(alloc);
        var basis = try gr.groebnerBasis(alloc, &.{ g1, g2 });
        defer basis.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), basis.polys.len);
        try verifyReducedGroebnerBasis(alloc, &.{ g1, g2 }, basis.polys);

        // Normal form of x^3 mod <x^2 + y^2 - 1, x - y> should be (1/2) y!
        var x3 = try mpRatI64(alloc, 2, .lex, &.{1}, &.{ 3, 0 });
        defer x3.deinit(alloc);
        var nf = try x3.normalForm(alloc, basis.polys);
        defer nf.deinit(alloc);
        var half = try Rational.initRatio(alloc, @as(i64, 1), @as(i64, 2));
        defer half.deinit(alloc);
        var exp_nf = try MPolyRat.fromTerms(alloc, 2, .lex, &.{half}, &.{ 0, 1 });
        defer exp_nf.deinit(alloc);
        try std.testing.expect(nf.eql(&exp_nf));
    }

    // 2. Twisted cubic elimination: <t - x, t^2 - y, t^3 - z> in lex (vars: t=0, x=1, y=2, z=3)
    {
        var g1 = try mpRatI64(alloc, 4, .lex, &.{ 1, -1 }, &.{ 1, 0, 0, 0, 0, 1, 0, 0 });
        defer g1.deinit(alloc);
        var g2 = try mpRatI64(alloc, 4, .lex, &.{ 1, -1 }, &.{ 2, 0, 0, 0, 0, 0, 1, 0 });
        defer g2.deinit(alloc);
        var g3 = try mpRatI64(alloc, 4, .lex, &.{ 1, -1 }, &.{ 3, 0, 0, 0, 0, 0, 0, 1 });
        defer g3.deinit(alloc);
        var basis = try gr.groebnerBasis(alloc, &.{ g1, g2, g3 });
        defer basis.deinit(alloc);
        try verifyReducedGroebnerBasis(alloc, &.{ g1, g2, g3 }, basis.polys);
        // Must contain y^2 - x*z in the ideal!
        var y2_xz = try mpRatI64(alloc, 4, .lex, &.{ 1, -1 }, &.{ 0, 0, 2, 0, 0, 1, 0, 1 });
        defer y2_xz.deinit(alloc);
        try std.testing.expect(try gr.idealContains(alloc, &y2_xz, basis.polys));
    }

    // 3. Cyclic-3 in both lex and degrevlex: <x+y+z, xy+yz+zx, xyz-1>
    for ([_]MonomialOrder{ .lex, .degrevlex }) |order| {
        var g1 = try mpRatI64(alloc, 3, order, &.{ 1, 1, 1 }, &.{ 1, 0, 0, 0, 1, 0, 0, 0, 1 });
        defer g1.deinit(alloc);
        var g2 = try mpRatI64(alloc, 3, order, &.{ 1, 1, 1 }, &.{ 1, 1, 0, 0, 1, 1, 1, 0, 1 });
        defer g2.deinit(alloc);
        var g3 = try mpRatI64(alloc, 3, order, &.{ 1, -1 }, &.{ 1, 1, 1, 0, 0, 0 });
        defer g3.deinit(alloc);
        var basis = try gr.groebnerBasis(alloc, &.{ g1, g2, g3 });
        defer basis.deinit(alloc);
        try verifyReducedGroebnerBasis(alloc, &.{ g1, g2, g3 }, basis.polys);
        // In lex, Cyclic-3 has univariate z^3 - 1 as its lowest-LM element!
        if (order == .lex) {
            var z3m1 = try mpRatI64(alloc, 3, .lex, &.{ 1, -1 }, &.{ 0, 0, 3, 0, 0, 0 });
            defer z3m1.deinit(alloc);
            try std.testing.expect(basis.polys[0].eql(&z3m1));
        }
    }

    // 4. Katsura-3 in degrevlex: <x+2y+2z-1, x^2+2y^2+2z^2-x, 2xy+2yz-y>
    {
        var g1 = try mpRatI64(alloc, 3, .degrevlex, &.{ 1, 2, 2, -1 }, &.{ 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 });
        defer g1.deinit(alloc);
        var g2 = try mpRatI64(alloc, 3, .degrevlex, &.{ 1, 2, 2, -1 }, &.{ 2, 0, 0, 0, 2, 0, 0, 0, 2, 1, 0, 0 });
        defer g2.deinit(alloc);
        var g3 = try mpRatI64(alloc, 3, .degrevlex, &.{ 2, 2, -1 }, &.{ 1, 1, 0, 0, 1, 1, 0, 1, 0 });
        defer g3.deinit(alloc);
        var basis = try gr.groebnerBasis(alloc, &.{ g1, g2, g3 });
        defer basis.deinit(alloc);
        try verifyReducedGroebnerBasis(alloc, &.{ g1, g2, g3 }, basis.polys);
    }

    // 5. Inconsistent system (unit ideal): <x^2 + y^2 - 1, x^2 + y^2 - 2> => {1}
    {
        var g1 = try mpRatI64(alloc, 2, .degrevlex, &.{ 1, 1, -1 }, &.{ 2, 0, 0, 2, 0, 0 });
        defer g1.deinit(alloc);
        var g2 = try mpRatI64(alloc, 2, .degrevlex, &.{ 1, 1, -2 }, &.{ 2, 0, 0, 2, 0, 0 });
        defer g2.deinit(alloc);
        var basis = try gr.groebnerBasis(alloc, &.{ g1, g2 });
        defer basis.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 1), basis.polys.len);
        var one_p = try mpRatI64(alloc, 2, .degrevlex, &.{1}, &.{ 0, 0 });
        defer one_p.deinit(alloc);
        try std.testing.expect(basis.polys[0].eql(&one_p));
    }
}

fn oomWorkloadGroebner(alloc: std.mem.Allocator) !void {
    const gr = @import("groebner.zig");
    var g1 = try mpRatI64(alloc, 2, .lex, &.{ 1, 1, -1 }, &.{ 2, 0, 0, 2, 0, 0 });
    defer g1.deinit(alloc);
    var g2 = try mpRatI64(alloc, 2, .lex, &.{ 1, -1 }, &.{ 1, 0, 0, 1 });
    defer g2.deinit(alloc);
    var basis = try gr.groebnerBasis(alloc, &.{ g1, g2 });
    defer basis.deinit(alloc);
    var nf = try g1.normalForm(alloc, basis.polys);
    defer nf.deinit(alloc);
}

test "multivariate Groebner OOM safety" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadGroebner, .{});
}

test "multivariate.Integer.mul handles maxInt(u64) degree without overflow" {
    const alloc = std.testing.allocator;
    const max_deg = std.math.maxInt(u64);
    var a = try MPolyInt.fromTerms(alloc, 1, .lex, &.{Integer.one}, &.{max_deg});
    defer a.deinit(alloc);
    var b = try MPolyInt.fromTerms(alloc, 1, .lex, &.{Integer.one}, &.{0});
    defer b.deinit(alloc);
    var prod = try a.mul(alloc, &b);
    defer prod.deinit(alloc);
    try std.testing.expect(prod.eql(&a));
}
