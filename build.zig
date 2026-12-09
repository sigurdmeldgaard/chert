// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zig build script for `chert` (clean-room computer algebra kernel built on `lump`).
//!
//! Emitted artifacts:
//! - Pure-Zig module `chert` (`src/chert.zig`, zero `libc` dependency).
//! - Narrow C-ABI libraries `libchert` (static + shared) and header `include/chert.h`.
//! - Dev/test steps (gated on `b.isRoot()` so package consumers never require `tests/`):
//!   - `zig build test`: unit, boundary, aliasing, OOM, and `lump` cross-check tests.
//!   - `zig build c-smoke`: C99 smoke test compiled and linked against `include/chert.h` + `libchert`.
//!   - `zig build diff`: black-box differential test runner against reference FLINT.

const std = @import("std");

/// Returns `include/chert.h` directly unless building a Windows DLL-only install (`-Dlinkage=dynamic`),
/// in which case `CHERT_USE_DLL` defaults to `1` in the installed header.
fn resolveChertHeader(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    linkage: ?std.builtin.LinkMode,
) std.Build.LazyPath {
    if (!(target.result.os.tag == .windows and linkage == .dynamic)) {
        return b.path("include/chert.h");
    }
    b.dependOnFileContents(b.path("include/chert.h"));
    const rel = b.root.join(b.allocator, "include/chert.h") catch @panic("OOM");
    const raw = rel.root_dir.handle.readFileAlloc(
        b.graph.io,
        rel.sub_path,
        b.allocator,
        .limited(1024 * 1024),
    ) catch @panic("failed to read include/chert.h");
    const needle = "#    define CHERT_USE_DLL 0";
    const repl = "#    define CHERT_USE_DLL 1";
    const idx = std.mem.indexOf(u8, raw, needle) orelse @panic("missing CHERT_USE_DLL default in include/chert.h");
    const patched = std.fmt.allocPrint(
        b.allocator,
        "{s}{s}{s}",
        .{ raw[0..idx], repl, raw[idx + needle.len ..] },
    ) catch @panic("OOM");
    const wf = b.addWriteFiles();
    return wf.add("chert.h", patched);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const linkage = b.option(std.builtin.LinkMode, "linkage", "Library linkage (static or dynamic)");
    const strip_opt = b.option(bool, "strip", "Strip debug symbols");
    const strip = strip_opt orelse (optimize != .debug);
    const libc_file_opt = b.option(
        []const u8,
        "libc",
        "Path to a Zig libc specification file applied to target C-ABI libraries (e.g. Android NDK or iOS SDK)",
    );
    const target_libc_file: ?std.Build.LazyPath = if (libc_file_opt) |p| .{ .cwd_relative = p } else null;
    const chert_header_lp = resolveChertHeader(b, target, linkage);

    // On x86_64 Debug builds, `lump` links an auxiliary `+bmi2,+adx` object requiring LLVM codegen.
    const use_llvm: ?bool = if (target.result.cpu.arch == .x86_64 and optimize == .debug) true else null;

    const lump_dep = b.dependency("lump", .{
        .target = target,
        .optimize = optimize,
    });
    const lump_mod = lump_dep.module("lump");

    // Pure-Zig public module (zero libc).
    const chert_mod = b.addModule("chert", .{
        .root_source_file = b.path("src/chert.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip_opt,
        .imports = &.{
            .{ .name = "lump", .module = lump_mod },
        },
    });

    // Narrow opaque-handle C ABI library (`libchert` + `include/chert.h`).
    const link_libc = target.result.os.tag != .freestanding;
    const is_android = target.result.abi.isAndroid();
    const c_api_static_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
        .pic = if (is_android) true else null,
        .strip = strip,
        .imports = &.{
            .{ .name = "lump", .module = lump_mod },
        },
    });
    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "chert",
        .root_module = c_api_static_mod,
        .use_llvm = use_llvm,
    });
    static_lib.installHeader(chert_header_lp, "chert.h");

    const supports_shared = !target.result.cpu.arch.isWasm() and target.result.os.tag != .freestanding;
    const c_api_shared_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
        .strip = strip,
        .imports = &.{
            .{ .name = "lump", .module = lump_mod },
        },
    });
    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "chert",
        .root_module = c_api_shared_mod,
        .version = .{ .major = 0, .minor = 1, .patch = 0 },
        .use_llvm = use_llvm,
    });
    shared_lib.installHeader(chert_header_lp, "chert.h");
    if (is_android) {
        // Android API 35+ requires 16 KB ELF PT_LOAD alignment (ps16k).
        shared_lib.link_z_max_page_size = 16384;
    }
    if (target.result.os.tag.isDarwin()) {
        shared_lib.install_name = "@rpath/libchert.0.dylib";
        shared_lib.headerpad_max_install_names = true;
    }
    if (target_libc_file) |lf| {
        static_lib.setLibCFile(lf);
        shared_lib.setLibCFile(lf);
    }

    if (b.isRoot()) {
        const want_static = linkage == null or linkage == .static;
        const want_shared = (linkage == null and supports_shared) or linkage == .dynamic;
        if (target.result.os.tag == .windows) {
            if (want_static) {
                b.getInstallStep().dependOn(&b.addInstallFileWithDir(static_lib.getEmittedBin(), .lib, "libchert.a").step);
            }
            if (want_shared) {
                b.getInstallStep().dependOn(&b.addInstallArtifact(shared_lib, .{
                    .h_dir = .disabled,
                    .implib_dir = .{ .override = .lib },
                }).step);
            }
        } else {
            if (want_static) b.installArtifact(static_lib);
            if (want_shared) b.installArtifact(shared_lib);
        }
        b.getInstallStep().dependOn(&b.addInstallFileWithDir(chert_header_lp, .header, "chert.h").step);

        // Standalone wasm32-freestanding reactor module exporting all chert_* C ABI symbols
        const wasm_target = b.resolveTargetQuery(.{
            .cpu_arch = .wasm32,
            .os_tag = .freestanding,
        });
        const lump_wasm_dep = b.dependency("lump", .{
            .target = wasm_target,
            .optimize = optimize,
        });
        const wasm_mod = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "lump", .module = lump_wasm_dep.module("lump") },
            },
        });
        const wasm_exe = b.addExecutable(.{
            .name = "chert",
            .root_module = wasm_mod,
        });
        wasm_exe.entry = .disabled;
        wasm_exe.rdynamic = true;
        const install_wasm = b.addInstallArtifact(wasm_exe, .{});
        const wasm_step = b.step("wasm", "Build standalone wasm32-freestanding chert.wasm reactor module");
        wasm_step.dependOn(&install_wasm.step);

        // Unit tests
        const unit_tests = b.addTest(.{
            .name = "chert-tests",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/chert.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "lump", .module = lump_mod },
                },
            }),
            .use_llvm = true,
        });
        const run_unit_tests = b.addRunArtifact(unit_tests);
        const test_step = b.step("test", "Run chert unit, boundary, aliasing, and OOM tests");
        test_step.dependOn(&run_unit_tests.step);

        // C ABI smoke test
        const c_smoke_mod = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        c_smoke_mod.addIncludePath(b.path("include"));
        c_smoke_mod.addCSourceFile(.{
            .file = b.path("tests/c_smoke.c"),
            .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" },
        });
        c_smoke_mod.linkLibrary(static_lib);
        c_smoke_mod.linkSystemLibrary("m", .{});
        const c_smoke_exe = b.addExecutable(.{
            .name = "chert-c-smoke",
            .root_module = c_smoke_mod,
            .use_llvm = use_llvm,
        });
        const run_c_smoke = b.addRunArtifact(c_smoke_exe);
        const c_smoke_step = b.step("c-smoke", "Compile and run C99 smoke test against libchert");
        c_smoke_step.dependOn(&run_c_smoke.step);

        // Black-box differential tests against FLINT
        const flint_prefix = b.option([]const u8, "flint-prefix", "Prefix of reference FLINT installation");
        const require_flint = b.option(bool, "require-flint", "Fail if reference libflint is not available") orelse false;
        const diff_cases = b.option(usize, "diff-cases", "Number of randomized cases per diff suite") orelse 500;

        const chert_driver = b.addExecutable(.{
            .name = "chert-diff-driver",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/diff/chert_driver.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "chert", .module = chert_mod },
                },
            }),
            .use_llvm = use_llvm,
        });
        const diff_runner = b.addExecutable(.{
            .name = "chert-diff-runner",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/diff/run_diff.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }),
        });
        const run_diff = b.addRunArtifact(diff_runner);
        run_diff.addPrefixedArtifactArg("--chert-driver=", chert_driver);
        run_diff.addPrefixedFileArg("--flint-oracle-src=", b.path("tests/diff/flint_oracle.c"));
        run_diff.addArg(b.fmt("--cases={d}", .{diff_cases}));
        if (flint_prefix) |pfx| {
            run_diff.addArg(b.fmt("--flint-prefix={s}", .{pfx}));
        }
        if (require_flint) {
            run_diff.addArg("--require-flint");
        }
        const diff_step = b.step("diff", "Run black-box differential test suite against reference FLINT");
        diff_step.dependOn(&run_diff.step);

        // Black-box benchmark suite against FLINT
        const bench_filter = b.option([]const u8, "bench-filter", "Only run benchmarks whose name contains this substring");
        const chert_bench = b.addExecutable(.{
            .name = "chert-bench",
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/chert_bench.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "chert", .module = chert_mod },
                },
            }),
            .use_llvm = use_llvm,
        });
        const bench_runner = b.addExecutable(.{
            .name = "chert-bench-runner",
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/run_bench.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }),
        });
        const run_bench = b.addRunArtifact(bench_runner);
        run_bench.addPrefixedArtifactArg("--chert-bench=", chert_bench);
        run_bench.addPrefixedFileArg("--flint-bench-src=", b.path("bench/flint_bench.c"));
        if (bench_filter) |flt| {
            run_bench.addArg(b.fmt("--filter={s}", .{flt}));
        }
        const bench_step = b.step("bench", "Run black-box benchmarks comparing chert vs. reference FLINT");
        bench_step.dependOn(&run_bench.step);
    } else {
        switch (linkage orelse .static) {
            .static => b.installArtifact(static_lib),
            .dynamic => b.installArtifact(shared_lib),
        }
    }
}
