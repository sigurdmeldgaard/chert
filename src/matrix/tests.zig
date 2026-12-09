// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit, boundary, exact linear algebra, and OOM tests for `chert.matrix`.

const std = @import("std");
const chert = @import("../chert.zig");

const Integer = chert.Integer;
const Rational = chert.Rational;
const Modulus = chert.Modulus;
const MatMod = chert.matrix.Modular;
const MatInt = chert.matrix.Integer;
const MatRat = chert.matrix.Rational;

test "matrix.Modular RREF, det, inv, nullspace, and Berkowitz charPoly" {
    const alloc = std.testing.allocator;
    const p = try Modulus.init(101);

    var a = try MatMod.fromSlice(alloc, p, 3, 3, &.{
        2, 1, 3,
        4, 5, 6,
        7, 8, 10,
    });
    defer a.deinit(alloc);

    var a_inv = try a.inv(alloc);
    defer a_inv.deinit(alloc);
    var prod = try a.mul(alloc, &a_inv);
    defer prod.deinit(alloc);
    var eye = try MatMod.initIdentity(alloc, p, 3);
    defer eye.deinit(alloc);
    try std.testing.expect(prod.eql(&eye));

    // det(a) == (-1)^3 * charPoly(0)
    const d = try a.det(alloc);
    var cp = try a.charPoly(alloc);
    defer cp.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 3), cp.degree().?);
    try std.testing.expectEqual(d, p.neg(cp.coeff(0)));

    // Rank-deficient matrix nullspace check: A * N == 0
    var s = try MatMod.fromSlice(alloc, p, 3, 4, &.{
        1, 2, 3, 4,
        2, 4, 6, 8,
        1, 0, 1, 2,
    });
    defer s.deinit(alloc);
    var ns = try s.nullspace(alloc);
    defer ns.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 4), ns.rows);
    try std.testing.expectEqual(@as(usize, 2), ns.cols);
    var check = try s.mul(alloc, &ns);
    defer check.deinit(alloc);
    var zero_m = try MatMod.initZero(alloc, p, 3, 2);
    defer zero_m.deinit(alloc);
    try std.testing.expect(check.eql(&zero_m));
}

test "matrix.Integer Bareiss det/rref/nullspace and Berkowitz charPoly" {
    const alloc = std.testing.allocator;

    var a = try MatInt.fromI64Slice(alloc, 3, 3, &.{
        2,  -1, 0,
        -1, 2,  -1,
        0,  -1, 2,
    });
    defer a.deinit(alloc);

    var d = try a.det(alloc);
    defer d.deinit(alloc);
    try std.testing.expectEqual(@as(i64, 4), try d.toInt(i64));

    // charPoly = x^3 - 6x^2 + 10x - 4
    var cp = try a.charPoly(alloc);
    defer cp.deinit(alloc);
    var expected_cp = try chert.polynomial.Integer.fromI64Slice(alloc, &.{ -4, 10, -6, 1 });
    defer expected_cp.deinit(alloc);
    try std.testing.expect(cp.eql(expected_cp));

    // Nullspace of rank-2 3x4 integer matrix
    var m = try MatInt.fromI64Slice(alloc, 3, 4, &.{
        1, 2, -1, 3,
        2, 4, -2, 6,
        3, 1, 2,  -1,
    });
    defer m.deinit(alloc);
    var ns = try m.nullspace(alloc);
    defer ns.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), ns.cols);
    var prod = try m.mul(alloc, &ns);
    defer prod.deinit(alloc);
    try std.testing.expect(prod.isZero());
}

test "matrix.Rational det, inv, charPoly, and solve (unique, underdetermined, inconsistent)" {
    const alloc = std.testing.allocator;

    // Unique solve: [[1/2, 1/3], [1/4, -1/5]] * x = [[1], [0]]
    var r1 = try Rational.initRatio(alloc, 1, 2);
    defer r1.deinit(alloc);
    var r2 = try Rational.initRatio(alloc, 1, 3);
    defer r2.deinit(alloc);
    var r3 = try Rational.initRatio(alloc, 1, 4);
    defer r3.deinit(alloc);
    var r4 = try Rational.initRatio(alloc, -1, 5);
    defer r4.deinit(alloc);

    var a = try MatRat.fromRationalSlice(alloc, 2, 2, &.{ r1, r2, r3, r4 });
    defer a.deinit(alloc);
    var b = try MatRat.fromI64Slice(alloc, 2, 1, &.{ 1, 0 });
    defer b.deinit(alloc);

    var sol = try a.solve(alloc, &b);
    defer sol.deinit(alloc);
    switch (sol) {
        .unique => |*x| {
            var ax = try a.mul(alloc, x);
            defer ax.deinit(alloc);
            try std.testing.expect(ax.eql(&b));
        },
        else => return error.TestUnexpectedResult,
    }

    // Inverse check: A * A^-1 == I
    var a_inv = try a.inv(alloc);
    defer a_inv.deinit(alloc);
    var prod = try a.mul(alloc, &a_inv);
    defer prod.deinit(alloc);
    var eye = try MatRat.initIdentity(alloc, 2);
    defer eye.deinit(alloc);
    try std.testing.expect(prod.eql(&eye));

    // Underdetermined system
    var u_mat = try MatRat.fromI64Slice(alloc, 2, 3, &.{ 1, 2, 3, 2, 4, 6 });
    defer u_mat.deinit(alloc);
    var u_rhs = try MatRat.fromI64Slice(alloc, 2, 1, &.{ 5, 10 });
    defer u_rhs.deinit(alloc);
    var u_sol = try u_mat.solve(alloc, &u_rhs);
    defer u_sol.deinit(alloc);
    switch (u_sol) {
        .underdetermined => |*u| {
            var ax = try u_mat.mul(alloc, &u.particular);
            defer ax.deinit(alloc);
            try std.testing.expect(ax.eql(&u_rhs));
            try std.testing.expectEqual(@as(usize, 2), u.nullspace.cols());
            var an = try u_mat.mul(alloc, &u.nullspace);
            defer an.deinit(alloc);
            try std.testing.expect(an.num.isZero());
        },
        else => return error.TestUnexpectedResult,
    }

    // Inconsistent system
    var inc_rhs = try MatRat.fromI64Slice(alloc, 2, 1, &.{ 5, 11 });
    defer inc_rhs.deinit(alloc);
    var inc_sol = try u_mat.solve(alloc, &inc_rhs);
    defer inc_sol.deinit(alloc);
    try std.testing.expect(inc_sol == .inconsistent);
}

fn oomWorkloadMat(alloc: std.mem.Allocator) !void {
    var a = try MatRat.fromI64Slice(alloc, 3, 3, &.{
        2,  1,  -1,
        -3, -1, 2,
        -2, 1,  2,
    });
    defer a.deinit(alloc);
    var b = try MatRat.fromI64Slice(alloc, 3, 1, &.{ 8, -11, -3 });
    defer b.deinit(alloc);
    var sol = try a.solve(alloc, &b);
    defer sol.deinit(alloc);
    var cp = try a.charPoly(alloc);
    defer cp.deinit(alloc);
    var inv_a = try a.inv(alloc);
    defer inv_a.deinit(alloc);
}

test "matrix OOM safety under checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomWorkloadMat, .{});
}

test "matrix.Integer.rref rescales earlier free columns in Bareiss and rejects unlucky Dixon pivots" {
    const alloc = std.testing.allocator;

    // Bareiss: [[1, 1, 0], [0, 0, 2]] -> [[1, 1, 0], [0, 0, 1]].
    var a = try MatInt.initZero(alloc, 2, 3);
    defer a.deinit(alloc);
    try a.data[0].setI64(alloc, 1);
    try a.data[1].setI64(alloc, 1);
    try a.data[5].setI64(alloc, 2);
    var rr = try a.rref(alloc);
    defer rr.deinit(alloc);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2 }, rr.pivots);
    try std.testing.expect(rr.den.isOne());
    try std.testing.expectEqual(@as(i64, 1), try rr.num.data[0].toInt(i64));
    try std.testing.expectEqual(@as(i64, 1), try rr.num.data[1].toInt(i64));
    try std.testing.expectEqual(@as(i64, 1), try rr.num.data[5].toInt(i64));

    // Bareiss multi-step pivot change (2 -> 3 -> 1) over an earlier free column.
    var b = try MatInt.initZero(alloc, 3, 4);
    defer b.deinit(alloc);
    try b.data[0].setI64(alloc, 2);
    try b.data[1].setI64(alloc, 1);
    try b.data[6].setI64(alloc, 3);
    try b.data[11].setI64(alloc, 1);
    var rrb = try b.rref(alloc);
    defer rrb.deinit(alloc);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 3 }, rrb.pivots);
    try std.testing.expectEqual(@as(i64, 2), try rrb.den.toInt(i64));
    try std.testing.expectEqual(@as(i64, 2), try rrb.num.data[0].toInt(i64));
    try std.testing.expectEqual(@as(i64, 1), try rrb.num.data[1].toInt(i64));

    // Unlucky CRT prime p = crt_primes_60[0] zeroing col 0 in 6x7 RREF and 6x6 MatRat.inv.
    const p: i64 = @intCast(chert.primes.crt_primes_60[0]);
    var m67 = try MatInt.initZero(alloc, 6, 7);
    defer m67.deinit(alloc);
    try m67.data[0].setI64(alloc, p);
    try m67.data[1].setI64(alloc, 1);
    for (1..6) |r| try m67.data[r * 7 + (r + 1)].setI64(alloc, 1);
    var rr67 = try m67.rref(alloc);
    defer rr67.deinit(alloc);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 3, 4, 5, 6 }, rr67.pivots);
    try std.testing.expectEqual(p, try rr67.den.toInt(i64));
    try std.testing.expectEqual(p, try rr67.num.data[0].toInt(i64));
    try std.testing.expectEqual(@as(i64, 1), try rr67.num.data[1].toInt(i64));

    var diag_p = try MatRat.initZero(alloc, 6, 6);
    defer diag_p.deinit(alloc);
    try diag_p.num.data[0].setI64(alloc, p);
    for (1..6) |i| try diag_p.num.data[i * 6 + i].setI64(alloc, 1);
    var inv_p = try diag_p.inv(alloc);
    defer inv_p.deinit(alloc);
    try std.testing.expectEqual(p, try inv_p.den.toInt(i64));
    try std.testing.expectEqual(@as(i64, 1), try inv_p.num.data[0].toInt(i64));
    for (1..6) |i| try std.testing.expectEqual(p, try inv_p.num.data[i * 6 + i].toInt(i64));
}

test "matrix.Rational trySolveDixon edge shapes and zero-column singular solve" {
    const alloc = std.testing.allocator;

    var empty_a = try MatInt.initZero(alloc, 0, 0);
    defer empty_a.deinit(alloc);
    var empty_b = try MatInt.initZero(alloc, 0, 1);
    defer empty_b.deinit(alloc);
    var empty_sol = (try MatRat.trySolveDixon(alloc, &empty_a, &empty_b)).?;
    defer empty_sol.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), empty_sol.num.rows);
    try std.testing.expectEqual(@as(usize, 1), empty_sol.num.cols);

    var rect = try MatInt.initZero(alloc, 2, 3);
    defer rect.deinit(alloc);
    try std.testing.expect((try MatRat.trySolveDixon(alloc, &rect, &empty_b)) == null);

    for ([_]i64{ 1, 2 }) |den| {
        var zero4 = try MatRat.initZero(alloc, 4, 4);
        defer zero4.deinit(alloc);
        try zero4.den.setI64(alloc, den);
        var rhs0 = try MatRat.initZero(alloc, 4, 0);
        defer rhs0.deinit(alloc);
        var res = try zero4.solve(alloc, &rhs0);
        defer res.deinit(alloc);
        try std.testing.expect(res == .underdetermined);
        try std.testing.expectEqual(@as(usize, 4), res.underdetermined.nullspace.num.cols);
    }
}
