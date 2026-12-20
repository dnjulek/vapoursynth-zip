const std = @import("std");
const zon = @import("build.zig.zon");

pub fn build(b: *std.Build) !void {
    ensureZigVersion(try .parse(zon.minimum_zig_version)) catch return;
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug symbols from fast builds (default: true)") orelse true;

    // The VapourSynth plugin is the default product (pip/hatch builds run a
    // plain `zig build`); the AviSynth+ plugin is opt-in.
    const build_vs = b.option(bool, "vapoursynth", "Build the VapourSynth plugin (default: true)") orelse true;
    const build_avs = b.option(bool, "avisynth", "Build the AviSynth+ plugin (default: false)") orelse false;
    const enable_vulkan = b.option(bool, "vulkan", "Build Vulkan 1.4 GPU backends and embed SPIR-V kernels (default: true)") orelse true;
    const vk_xml_override = b.option([]const u8, "vk-xml", "Override path to Vulkan registry vk.xml");

    const options = b.addOptions();
    const version = try std.SemanticVersion.parse(zon.version);
    options.addOption(std.SemanticVersion, "version", version);
    // Dev builds: register only these filters (comma-separated, e.g.
    // -Dfilters=NLMeans,Limiter); the rest is never analyzed or compiled.
    const filters = b.option([]const u8, "filters", "Register only these VapourSynth filters (comma-separated; default: all)") orelse "";
    options.addOption([]const u8, "filters", filters);
    const embed_weights = b.option(bool, "embed_weights", "Embed nnedi3_weights.bin inside vszip instead of installing it alongside (default: false; avszip always embeds)") orelse false;
    options.addOption(bool, "embed_weights", embed_weights);
    options.addOption(bool, "vulkan", enable_vulkan);

    const zigimg_dependency = b.dependency("zigimg", .{
        .target = target,
        .optimize = optimize,
    });

    const vapoursynth_dep = if (build_vs or enable_vulkan)
        b.dependency("vapoursynth", .{
            .target = target,
            .optimize = optimize,
        })
    else
        null;

    // Optional Vulkan host modules (only resolved when build_vs && enable_vulkan).
    var host_gpu_mod: ?*std.Build.Module = null;
    var host_shared_mod: ?*std.Build.Module = null;
    var vulkan_mod: ?*std.Build.Module = null;

    if (build_vs and enable_vulkan) {
        const vk_headers_opt = if (vk_xml_override == null) b.lazyDependency("vulkan_headers", .{}) else null;
        const vk_xml_opt: ?std.Build.LazyPath = if (vk_xml_override) |p|
            .{ .cwd_relative = p }
        else if (vk_headers_opt) |h|
            h.path("registry/vk.xml")
        else
            null;

        if (vk_xml_opt) |vk_xml| {
            if (b.lazyDependency("vulkan_zig", .{ .registry = vk_xml })) |vk_dep| {
                vulkan_mod = vk_dep.module("vulkan-zig");
            }
        }

        const gmod = b.createModule(.{
            .root_source_file = b.path("src/vk/gpu/gpu.zig"),
            .target = target,
            .optimize = optimize,
        });
        const smod = b.createModule(.{
            .root_source_file = b.path("src/vk/shared/shared.zig"),
            .target = target,
            .optimize = optimize,
        });
        smod.addImport("gpu", gmod);
        host_gpu_mod = gmod;
        host_shared_mod = smod;
    }

    // Build audit-shaders step when Vulkan is enabled.
    const audit_step = b.step("audit-shaders", "Disassemble and audit compiled SPIR-V shaders");
    var audit_exe: ?*std.Build.Step.Compile = null;
    var spirv_dis_exe: ?[]const u8 = null;
    if (build_vs and enable_vulkan) {
        const audit_mod = b.createModule(.{
            .root_source_file = b.path("tools/audit_spirv.zig"),
            .target = b.graph.host,
            .optimize = .fast,
        });
        audit_exe = b.addExecutable(.{
            .name = "audit-spirv",
            .root_module = audit_mod,
        });
        const audit_tests = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/audit_spirv.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }),
        });
        audit_step.dependOn(&b.addRunArtifact(audit_tests).step);
        spirv_dis_exe = findVulkanTool(b, "spirv-dis");
    }

    if (build_vs) {
        const lib = b.addLibrary(.{
            .name = "vszip",
            .linkage = .dynamic,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/vszip.zig"),
                .target = target,
                .optimize = optimize,
            }),
        });

        lib.use_llvm = true;
        lib.root_module.addOptions("zon", options);
        lib.root_module.addImport("zigimg", zigimg_dependency.module("zigimg"));
        lib.root_module.addImport("vapoursynth", vapoursynth_dep.?.module("vapoursynth"));
        lib.root_module.link_libc = true;

        if (enable_vulkan) {
            if (vulkan_mod) |vmod| lib.root_module.addImport("vulkan", vmod);
            lib.root_module.addImport("gpu", host_gpu_mod.?);
            lib.root_module.addImport("shared", host_shared_mod.?);

            const spirv_opt_exe = findVulkanTool(b, "spirv-opt");
            const spirv_val_exe = findVulkanTool(b, "spirv-val");

            var spirv_envs: [std.meta.tags(SpirvProfile).len]SpirvEnv = undefined;
            for (std.meta.tags(SpirvProfile)) |profile| {
                spirv_envs[@backingInt(profile)] = createSpirvEnv(b, profile);
            }

            var scheduled_audits: usize = 0;
            for (vk_kernels) |k| {
                const validate_on_install = filterEnabled(filters, k.filter);
                const spv = addSpirvKernel(b, .{
                    .name = k.name,
                    .root_source_file = b.path(k.path),
                    .env = &spirv_envs[@backingInt(k.profile)],
                    .spirv_opt_exe = spirv_opt_exe,
                    .spirv_val_exe = spirv_val_exe,
                    .validate_on_install = validate_on_install,
                });
                lib.root_module.addAnonymousImport(b.fmt("spv_{s}", .{k.name}), .{
                    .root_source_file = spv,
                });

                if (spirv_dis_exe) |dis_exe| {
                    const dis_cmd = b.addSystemCommand(&.{dis_exe});
                    dis_cmd.addFileArg(spv);
                    dis_cmd.addArg("-o");
                    const dis_out = dis_cmd.addOutputFileArg(b.fmt("{s}.spvasm", .{k.name}));

                    const run_audit = b.addRunArtifact(audit_exe.?);
                    run_audit.addArg(k.name);
                    run_audit.addFileArg(dis_out);
                    audit_step.dependOn(&run_audit.step);
                    scheduled_audits += 1;
                }
            }
            if (spirv_dis_exe == null) {
                const fail_step = b.addFail("audit-shaders requires spirv-dis from the Vulkan SDK (not found on PATH or VULKAN_SDK)");
                audit_step.dependOn(&fail_step.step);
            } else if (scheduled_audits != vk_kernels.len) {
                const fail_step = b.addFail(b.fmt("audit-shaders scheduled {d}/{d} kernels", .{ scheduled_audits, vk_kernels.len }));
                audit_step.dependOn(&fail_step.step);
            }
        }

        if (lib.root_module.optimize == .fast) {
            lib.root_module.strip = strip;
        }

        b.installArtifact(lib);
    }

    if (build_avs) {
        // Lazy: fetched only for -Davisynth builds, so VapourSynth-only builds
        // (and the sdist/wheel builds) never need it.
        if (b.lazyDependency("avisynth", .{
            .target = target,
            .optimize = optimize,
        })) |avisynth_dep| {
            const avisynth_mod = avisynth_dep.builder.modules.get("avisynth") orelse {
                std.log.err("-Davisynth: the avisynth dependency (build.zig.zon) has no \"avisynth\" module; point it at an avisynth-zig checkout or `zig fetch --save git+https://github.com/dnjulek/avisynth-zig.git`", .{});
                return error.MissingAvisynthModule;
            };
            const lib = b.addLibrary(.{
                .name = "avszip",
                .linkage = .dynamic,
                .root_module = b.createModule(.{
                    .root_source_file = b.path("src/avszip.zig"),
                    .target = target,
                    .optimize = optimize,
                }),
            });

            lib.use_llvm = true;
            lib.root_module.addOptions("zon", options);
            lib.root_module.addImport("zigimg", zigimg_dependency.module("zigimg"));
            lib.root_module.addImport("avisynth", avisynth_mod);
            lib.root_module.link_libc = true;

            if (lib.root_module.optimize == .fast) {
                lib.root_module.strip = strip;
            }

            b.installArtifact(lib);
        }
    }

    if (!embed_weights and build_vs) {
        const install_dir: std.Build.InstallDir = if (target.result.os.tag == .windows) .bin else .lib;
        const install_weights = b.addInstallFileWithDir(b.path("src/assets/nnedi3_weights.bin"), install_dir, "nnedi3_weights.bin");
        b.getInstallStep().dependOn(&install_weights.step);
    }

    // Host-free unit tests: every shared CPU kernel compiles without a host binding.
    const test_opts = b.addOptions();
    test_opts.addOptionPath("nnedi3_weights_path", b.path("src/assets/nnedi3_weights.bin"));
    const unit = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/kernel_tests.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    unit.use_llvm = true;
    unit.root_module.link_libc = true;
    unit.root_module.addImport("zigimg", zigimg_dependency.module("zigimg"));
    unit.root_module.addOptions("test_opts", test_opts);
    const test_step = b.step("test", "Run host-free kernel tests (and Vulkan ABI tests when -Dvulkan=true)");
    test_step.dependOn(&b.addRunArtifact(unit).step);

    if (build_vs and enable_vulkan) {
        const vk_test_mod = b.createModule(.{
            .root_source_file = b.path("src/vk/abi_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        vk_test_mod.addImport("vapoursynth", vapoursynth_dep.?.module("vapoursynth"));
        vk_test_mod.addImport("gpu", host_gpu_mod.?);
        vk_test_mod.addImport("shared", host_shared_mod.?);
        const vk_unit = b.addTest(.{ .root_module = vk_test_mod });
        test_step.dependOn(&b.addRunArtifact(vk_unit).step);
    }
}

const SpirvProfile = enum {
    base,
    subgroup_ballot,
    subgroup_vote_ballot,
    subgroup_arith,
    subgroup_arith_ballot,
    subgroup_shuffle,
    subgroup_shuffle_ballot,

    fn extraFeatures(self: SpirvProfile) []const std.Target.spirv.Feature {
        return switch (self) {
            .base => &.{},
            .subgroup_ballot => &.{ .group_non_uniform, .group_non_uniform_ballot },
            .subgroup_vote_ballot => &.{ .group_non_uniform, .group_non_uniform_vote, .group_non_uniform_ballot },
            .subgroup_arith => &.{ .group_non_uniform, .group_non_uniform_arithmetic },
            .subgroup_arith_ballot => &.{ .group_non_uniform, .group_non_uniform_arithmetic, .group_non_uniform_ballot },
            .subgroup_shuffle => &.{ .group_non_uniform, .group_non_uniform_shuffle },
            .subgroup_shuffle_ballot => &.{ .group_non_uniform, .group_non_uniform_shuffle, .group_non_uniform_ballot },
        };
    }
};

const KernelSpec = struct {
    name: []const u8,
    path: []const u8,
    filter: []const u8,
    profile: SpirvProfile = .base,
};

const vk_kernels = [_]KernelSpec{
    .{ .name = "gaussblur", .path = "src/vk/kernels/gaussblur.zig", .filter = "GaussBlur" },
    .{ .name = "deband", .path = "src/vk/kernels/deband.zig", .filter = "DebandPlacebo" },
    .{ .name = "deband_lds", .path = "src/vk/kernels/deband_lds.zig", .filter = "DebandPlacebo" },
    .{ .name = "deband_lds_u16", .path = "src/vk/kernels/deband_lds_u16.zig", .filter = "DebandPlacebo" },
    .{ .name = "bilateral_sm8k", .path = "src/vk/kernels/bilateral_sm8k.zig", .filter = "BilateralDirect" },
    .{ .name = "bilateral_sm16k", .path = "src/vk/kernels/bilateral_sm16k.zig", .filter = "BilateralDirect" },
    .{ .name = "bilateral_sm24k", .path = "src/vk/kernels/bilateral_sm24k.zig", .filter = "BilateralDirect" },
    .{ .name = "bilateral_sm32k", .path = "src/vk/kernels/bilateral_sm32k.zig", .filter = "BilateralDirect" },
    .{ .name = "bilateral_sm48k", .path = "src/vk/kernels/bilateral_sm48k.zig", .filter = "BilateralDirect" },
    .{ .name = "bilateral_global", .path = "src/vk/kernels/bilateral_global.zig", .filter = "BilateralDirect" },
    .{ .name = "fgrain_bins_h_sm24k", .path = "src/vk/kernels/fgrain_bins_h_sm24k.zig", .filter = "FGrain" },
    .{ .name = "fgrain_bins_h_sm48k", .path = "src/vk/kernels/fgrain_bins_h_sm48k.zig", .filter = "FGrain" },
    .{ .name = "fgrain_filter_v", .path = "src/vk/kernels/fgrain_filter_v.zig", .filter = "FGrain" },
    .{ .name = "fgrain_exact", .path = "src/vk/kernels/fgrain_exact.zig", .filter = "FGrain", .profile = .subgroup_vote_ballot },
    .{ .name = "fgrain_exact_sm32k", .path = "src/vk/kernels/fgrain_exact_sm32k.zig", .filter = "FGrain", .profile = .subgroup_vote_ballot },
    .{ .name = "fgrain_legacy", .path = "src/vk/kernels/fgrain_legacy.zig", .filter = "FGrain" },
    .{ .name = "resample", .path = "src/vk/kernels/resample.zig", .filter = "Resample" },
    .{ .name = "resample_polar_smem", .path = "src/vk/kernels/resample_polar_smem.zig", .filter = "Resample" },
    .{ .name = "nnedi3_pad_ps", .path = "src/vk/kernels/nnedi3_pad_ps.zig", .filter = "NNEDI3", .profile = .subgroup_arith_ballot },
    .{ .name = "nnedi3_predict_s", .path = "src/vk/kernels/nnedi3_predict_s.zig", .filter = "NNEDI3", .profile = .subgroup_shuffle_ballot },
    .{ .name = "nnedi3_predict_m", .path = "src/vk/kernels/nnedi3_predict_m.zig", .filter = "NNEDI3", .profile = .subgroup_shuffle_ballot },
    .{ .name = "nnedi3_predict_l", .path = "src/vk/kernels/nnedi3_predict_l.zig", .filter = "NNEDI3", .profile = .subgroup_shuffle_ballot },
    .{ .name = "eedi3_aux", .path = "src/vk/kernels/eedi3_aux.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_transpose", .path = "src/vk/kernels/eedi3_transpose.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_mask", .path = "src/vk/kernels/eedi3_mask.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_m20", .path = "src/vk/kernels/eedi3_interp_m20.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_m20_wide", .path = "src/vk/kernels/eedi3_interp_m20_wide.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_m40", .path = "src/vk/kernels/eedi3_interp_m40.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_hp_m20", .path = "src/vk/kernels/eedi3_interp_hp_m20.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_hp_m20_wide", .path = "src/vk/kernels/eedi3_interp_hp_m20_wide.zig", .filter = "EEDI3" },
    .{ .name = "eedi3_interp_hp_m40", .path = "src/vk/kernels/eedi3_interp_hp_m40.zig", .filter = "EEDI3" },
    .{ .name = "nlmeans_split", .path = "src/vk/kernels/nlmeans_split.zig", .filter = "NLMeans" },
    .{ .name = "nlmeans_fused_32x8_16k", .path = "src/vk/kernels/nlmeans_fused_32x8_16k.zig", .filter = "NLMeans" },
    .{ .name = "nlmeans_fused_32x8_24k", .path = "src/vk/kernels/nlmeans_fused_32x8_24k.zig", .filter = "NLMeans" },
    .{ .name = "nlmeans_fused_32x8_48k", .path = "src/vk/kernels/nlmeans_fused_32x8_48k.zig", .filter = "NLMeans" },
    .{ .name = "nlmeans_fused_16x8_24k", .path = "src/vk/kernels/nlmeans_fused_16x8_24k.zig", .filter = "NLMeans" },
    .{ .name = "dfttest_fused_r0", .path = "src/vk/kernels/dfttest_fused_r0.zig", .filter = "DFTTest", .profile = .subgroup_ballot },
    .{ .name = "dfttest_fused_r1", .path = "src/vk/kernels/dfttest_fused_r1.zig", .filter = "DFTTest", .profile = .subgroup_ballot },
    .{ .name = "dfttest_fused_r2", .path = "src/vk/kernels/dfttest_fused_r2.zig", .filter = "DFTTest", .profile = .subgroup_ballot },
    .{ .name = "dfttest_fused_r3", .path = "src/vk/kernels/dfttest_fused_r3.zig", .filter = "DFTTest", .profile = .subgroup_ballot },
    .{ .name = "dfttest_col2im", .path = "src/vk/kernels/dfttest_col2im.zig", .filter = "DFTTest" },
    .{ .name = "bm3d", .path = "src/vk/kernels/bm3d.zig", .filter = "BM3D", .profile = .subgroup_shuffle },
    .{ .name = "bm3d_aux", .path = "src/vk/kernels/bm3d_aux.zig", .filter = "BM3D" },
    .{ .name = "ssimulacra2_prep", .path = "src/vk/kernels/ssimulacra2_prep.zig", .filter = "SSIMULACRA2" },
    .{ .name = "ssimulacra2_scales", .path = "src/vk/kernels/ssimulacra2_scales.zig", .filter = "SSIMULACRA2", .profile = .subgroup_arith },
    .{ .name = "ssimulacra2_mega", .path = "src/vk/kernels/ssimulacra2_mega.zig", .filter = "SSIMULACRA2", .profile = .subgroup_arith },
};

fn filterEnabled(filters: []const u8, target_filter: []const u8) bool {
    if (filters.len == 0) return true;
    var it = std.mem.tokenizeScalar(u8, filters, ',');
    while (it.next()) |raw| {
        const want = std.mem.trim(u8, raw, " ");
        if (std.ascii.eqlIgnoreCase(want, target_filter)) return true;
        if (std.ascii.eqlIgnoreCase(target_filter, "EEDI3") and std.ascii.eqlIgnoreCase(want, "EEDI3H")) return true;
    }
    return false;
}

const SpirvEnv = struct {
    target: std.Build.ResolvedTarget,
    gpu_mod: *std.Build.Module,
    shared_mod: *std.Build.Module,
};

fn createSpirvEnv(b: *std.Build, profile: SpirvProfile) SpirvEnv {
    // Verified BDA Vulkan 1.4 feature baseline (no vulkan_memory_model / SPV_EXT_physical_storage_buffer).
    var feat_set = std.Target.spirv.featureSet(&.{
        .v1_6,
        .int64,
        .int16,
        .int8,
        .storage_buffer16bit_access,
        .storage_buffer8bit_access,
    });
    for (profile.extraFeatures()) |f| {
        feat_set.addFeature(@backingInt(f));
    }

    const spirv_target = b.resolveTargetQuery(.{
        .cpu_arch = .spirv64,
        .os_tag = .vulkan,
        .cpu_model = .{ .explicit = &std.Target.spirv.cpu.vulkan_v1_2 },
        .cpu_features_add = feat_set,
        .ofmt = .spirv,
    });

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("src/vk/gpu/gpu.zig"),
        .target = spirv_target,
        .optimize = .fast,
        .strip = true,
    });
    const shared_mod = b.createModule(.{
        .root_source_file = b.path("src/vk/shared/shared.zig"),
        .target = spirv_target,
        .optimize = .fast,
        .strip = true,
    });
    shared_mod.addImport("gpu", gpu_mod);

    return .{
        .target = spirv_target,
        .gpu_mod = gpu_mod,
        .shared_mod = shared_mod,
    };
}

const SpirvKernelOptions = struct {
    name: []const u8,
    root_source_file: std.Build.LazyPath,
    env: *const SpirvEnv,
    spirv_opt_exe: ?[]const u8,
    spirv_val_exe: ?[]const u8,
    validate_on_install: bool,
};

fn addSpirvKernel(b: *std.Build, opts: SpirvKernelOptions) std.Build.LazyPath {
    const kernel_mod = b.createModule(.{
        .root_source_file = opts.root_source_file,
        .target = opts.env.target,
        .optimize = .fast,
        .strip = true,
    });
    kernel_mod.addImport("gpu", opts.env.gpu_mod);
    kernel_mod.addImport("shared", opts.env.shared_mod);

    const obj = b.addObject(.{
        .name = b.fmt("spv_{s}", .{opts.name}),
        .root_module = kernel_mod,
        .use_llvm = false,
        .use_lld = false,
    });
    const raw_spv = obj.getEmittedBin();

    var final_spv = raw_spv;
    if (opts.spirv_opt_exe) |opt_exe| {
        const opt_cmd = b.addSystemCommand(&.{ opt_exe, "-O", "--target-env=vulkan1.4" });
        opt_cmd.addFileArg(raw_spv);
        opt_cmd.addArg("-o");
        final_spv = opt_cmd.addOutputFileArg(b.fmt("{s}.opt.spv", .{opts.name}));
    } else if (opts.validate_on_install) {
        std.log.warn("spirv-opt not found; embedding unoptimized SPIR-V for {s}", .{opts.name});
    }

    if (opts.validate_on_install) {
        if (opts.spirv_val_exe) |val_exe| {
            const val_cmd = b.addSystemCommand(&.{
                val_exe,
                "--target-env",
                "vulkan1.4",
                "--scalar-block-layout",
            });
            val_cmd.addFileArg(final_spv);
            b.getInstallStep().dependOn(&val_cmd.step);
        } else {
            std.log.warn("spirv-val not found; skipping build-time SPIR-V validation for {s}", .{opts.name});
        }
    }

    return final_spv;
}

fn findVulkanTool(b: *std.Build, base_name: []const u8) ?[]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(b.allocator);

    names.append(b.allocator, base_name) catch {};
    if (b.graph.environ_map.get("VULKAN_SDK")) |sdk| {
        const trimmed = std.mem.trim(u8, sdk, " \t\r\n");
        if (trimmed.len > 0) {
            names.append(b.allocator, b.pathJoin(&.{ trimmed, "Bin", base_name })) catch {};
            names.append(b.allocator, b.pathJoin(&.{ trimmed, "bin", base_name })) catch {};
        }
    }
    if (b.graph.host.result.os.tag == .windows) {
        const io = b.graph.io;
        if (std.Io.Dir.openDirAbsolute(io, "C:/VulkanSDK", .{ .iterate = true })) |sdk_dir_val| {
            var sdk_dir = sdk_dir_val;
            defer sdk_dir.close(io);
            var it = sdk_dir.iterate();
            while (it.next(io) catch null) |entry| {
                if (entry.kind == .directory) {
                    names.append(b.allocator, b.pathJoin(&.{ "C:/VulkanSDK", entry.name, "Bin", base_name })) catch {};
                }
            }
        } else |_| {}
    }

    return b.findProgram(.{ .names = names.items });
}

fn ensureZigVersion(min_zig_version: std.SemanticVersion) !void {
    var installed_ver = @import("builtin").zig_version;
    installed_ver.build = null;

    if (installed_ver.order(min_zig_version) == .lt) {
        std.log.err("\n" ++
            \\---------------------------------------------------------------------------
            \\
            \\Installed Zig compiler version is too old.
            \\
            \\Min. required version: {any}
            \\Installed version: {any}
            \\
            \\Please install newer version and try again.
            \\Latest version can be found here: https://ziglang.org/download/
            \\
            \\---------------------------------------------------------------------------
            \\
        , .{ min_zig_version, installed_ver });
        return error.ZigIsTooOld;
    }
}
