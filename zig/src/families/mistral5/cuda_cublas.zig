//! Minimal cuBLASLt runtime loader for Mistral 5 FP8 & BF16 Tensor Core prefill GEMMs.
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;

const Status = c_int;
const Handle = ?*opaque {};
const MatmulDesc = ?*opaque {};
const Layout = ?*opaque {};
const Preference = ?*opaque {};

const Algo = extern struct { data: [8]u64 };
const Heuristic = extern struct {
    algo: Algo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [4]c_int,
};

const R_32F: c_int = 0;
const R_16BF: c_int = 14;
const R_8F_E4M3: c_int = 28;
const COMPUTE_32F: c_int = 68;
const OP_N: c_int = 0;
const OP_T: c_int = 1;

const DESC_TRANSA: c_int = 3;
const DESC_TRANSB: c_int = 4;
const DESC_A_SCALE_POINTER: c_int = 17;
const DESC_B_SCALE_POINTER: c_int = 18;
const DESC_A_SCALE_MODE: c_int = 31;
const DESC_B_SCALE_MODE: c_int = 32;
const SCALE_OUTER_VEC_32F: c_int = 3;
const PREF_MAX_WORKSPACE_BYTES: c_int = 1;

const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const MAX_PLANS: usize = 512;

const PlanKey = struct {
    m_pad: u32,
    n: u32,
    k: u32,
    kind: u8, // 1=fp8_scalar_f32, 2=bf16_bf16, 3=bf16_f32
};

const CachedPlan = struct {
    key: PlanKey,
    ok: bool,
    desc: MatmulDesc = null,
    a_lay: Layout = null,
    b_lay: Layout = null,
    c_lay: Layout = null,
    algo: Algo = undefined,
    ws_need: usize = 0,
};

pub const CublasLt = struct {
    lib: std.DynLib,
    handle: Handle = null,
    pref: Preference = null,
    workspace: CUdeviceptr = 0,
    fp8_x: CUdeviceptr = 0,
    fp8_x_scale: CUdeviceptr = 0,
    f32_out: CUdeviceptr = 0,
    d_one: CUdeviceptr = 0,
    plans: [MAX_PLANS]CachedPlan = undefined,
    num_plans: usize = 0,
    loaded: bool = false,

    cublasLtCreate: *const fn (*Handle) callconv(.c) Status,
    cublasLtDestroy: *const fn (Handle) callconv(.c) Status,
    cublasLtMatmulDescCreate: *const fn (*MatmulDesc, c_int, c_int) callconv(.c) Status,
    cublasLtMatmulDescDestroy: *const fn (MatmulDesc) callconv(.c) Status,
    cublasLtMatmulDescSetAttribute: *const fn (MatmulDesc, c_int, ?*const anyopaque, usize) callconv(.c) Status,
    cublasLtMatrixLayoutCreate: *const fn (*Layout, c_int, u64, u64, i64) callconv(.c) Status,
    cublasLtMatrixLayoutDestroy: *const fn (Layout) callconv(.c) Status,
    cublasLtMatmulPreferenceCreate: *const fn (*Preference) callconv(.c) Status,
    cublasLtMatmulPreferenceDestroy: *const fn (Preference) callconv(.c) Status,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Preference, c_int, ?*const anyopaque, usize) callconv(.c) Status,
    cublasLtMatmulAlgoGetHeuristic: *const fn (
        Handle,
        MatmulDesc,
        Layout,
        Layout,
        Layout,
        Layout,
        Preference,
        c_int,
        [*]Heuristic,
        *c_int,
    ) callconv(.c) Status,
    cublasLtMatmul: *const fn (
        Handle,
        MatmulDesc,
        ?*const anyopaque,
        CUdeviceptr,
        Layout,
        CUdeviceptr,
        Layout,
        ?*const anyopaque,
        CUdeviceptr,
        Layout,
        CUdeviceptr,
        Layout,
        ?*const Algo,
        CUdeviceptr,
        usize,
        CUstream,
    ) callconv(.c) Status,

    pub fn tryInit(cuda: *const cuda_api.Cuda, max_chunk: usize, max_cols: usize) ?CublasLt {
        const names = [_][]const u8{
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so",
        };
        var lib: std.DynLib = undefined;
        var opened = false;
        for (names) |name| {
            if (std.DynLib.open(name)) |l| {
                lib = l;
                opened = true;
                break;
            } else |_| {}
        }
        if (!opened) return null;

        var self = CublasLt{
            .lib = lib,
            .cublasLtCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtCreate), "cublasLtCreate") orelse return failClose(&lib),
            .cublasLtDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtDestroy), "cublasLtDestroy") orelse return failClose(&lib),
            .cublasLtMatmulDescCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescCreate), "cublasLtMatmulDescCreate") orelse return failClose(&lib),
            .cublasLtMatmulDescDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescDestroy), "cublasLtMatmulDescDestroy") orelse return failClose(&lib),
            .cublasLtMatmulDescSetAttribute = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescSetAttribute), "cublasLtMatmulDescSetAttribute") orelse return failClose(&lib),
            .cublasLtMatrixLayoutCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatrixLayoutCreate), "cublasLtMatrixLayoutCreate") orelse return failClose(&lib),
            .cublasLtMatrixLayoutDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatrixLayoutDestroy), "cublasLtMatrixLayoutDestroy") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceCreate), "cublasLtMatmulPreferenceCreate") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceDestroy), "cublasLtMatmulPreferenceDestroy") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceSetAttribute = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceSetAttribute), "cublasLtMatmulPreferenceSetAttribute") orelse return failClose(&lib),
            .cublasLtMatmulAlgoGetHeuristic = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulAlgoGetHeuristic), "cublasLtMatmulAlgoGetHeuristic") orelse return failClose(&lib),
            .cublasLtMatmul = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmul), "cublasLtMatmul") orelse return failClose(&lib),
        };

        if (self.cublasLtCreate(&self.handle) != 0) return failClose(&self.lib);
        if (self.cublasLtMatmulPreferenceCreate(&self.pref) != 0) {
            _ = self.cublasLtDestroy(self.handle);
            return failClose(&self.lib);
        }
        const ws_lim: u64 = WORKSPACE_BYTES;
        _ = self.cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WORKSPACE_BYTES, &ws_lim, @sizeOf(u64));

        self.workspace = cuda.alloc(WORKSPACE_BYTES) catch return failInit(&self, cuda);
        self.fp8_x = cuda.alloc(max_chunk * max_cols) catch return failInit(&self, cuda);
        self.fp8_x_scale = cuda.alloc(max_chunk * 4) catch return failInit(&self, cuda);
        self.d_one = cuda.alloc(4) catch return failInit(&self, cuda);
        const one: f32 = 1.0;
        cuda.htod(self.d_one, std.mem.asBytes(&one)) catch return failInit(&self, cuda);
        self.loaded = true;
        return self;
    }

    fn failClose(lib: *std.DynLib) ?CublasLt {
        lib.close();
        return null;
    }

    fn failInit(self: *CublasLt, cuda: *const cuda_api.Cuda) ?CublasLt {
        self.deinit(cuda);
        return null;
    }

    pub fn deinit(self: *CublasLt, cuda: *const cuda_api.Cuda) void {
        if (!self.loaded and self.handle == null) return;
        for (self.plans[0..self.num_plans]) |p| {
            if (p.c_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.c_lay);
            if (p.b_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.b_lay);
            if (p.a_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.a_lay);
            if (p.desc != null) _ = self.cublasLtMatmulDescDestroy(p.desc);
        }
        if (self.pref != null) _ = self.cublasLtMatmulPreferenceDestroy(self.pref);
        if (self.handle != null) _ = self.cublasLtDestroy(self.handle);
        cuda.free(self.d_one);
        cuda.free(self.f32_out);
        cuda.free(self.fp8_x_scale);
        cuda.free(self.fp8_x);
        cuda.free(self.workspace);
        self.lib.close();
        self.loaded = false;
        self.handle = null;
    }

    fn getOrCreatePlan(self: *CublasLt, key: PlanKey) ?*CachedPlan {
        for (self.plans[0..self.num_plans]) |*p| {
            if (p.key.m_pad == key.m_pad and p.key.n == key.n and p.key.k == key.k and p.key.kind == key.kind) {
                return if (p.ok) p else null;
            }
        }
        if (self.num_plans >= MAX_PLANS) return null;
        var plan = CachedPlan{ .key = key, .ok = false };
        const in_dt: c_int = if (key.kind <= 1) R_8F_E4M3 else R_16BF;
        const out_dt: c_int = if (key.kind == 1 or key.kind == 2) R_16BF else R_32F;

        if (self.cublasLtMatmulDescCreate(&plan.desc, COMPUTE_32F, R_32F) != 0) return self.storeFailed(plan);
        const ta: c_int = OP_T;
        const tb: c_int = OP_N;
        _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_TRANSA, &ta, @sizeOf(c_int));
        _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_TRANSB, &tb, @sizeOf(c_int));
        if (key.kind == 0) {
            const sm: c_int = SCALE_OUTER_VEC_32F;
            if (self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_A_SCALE_MODE, &sm, @sizeOf(c_int)) != 0 or
                self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_B_SCALE_MODE, &sm, @sizeOf(c_int)) != 0)
            {
                return self.storeFailed(plan);
            }
        } else if (key.kind == 1) {
            var p1 = self.d_one;
            _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_A_SCALE_POINTER, &p1, @sizeOf(CUdeviceptr));
            _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_B_SCALE_POINTER, &p1, @sizeOf(CUdeviceptr));
        }

        // Col-major: A = W[n, k] stored (k x n) OP_T -> (n x k); B = X[m, k] stored (k x m) OP_N; D = Y[m, n] (n x m).
        if (self.cublasLtMatrixLayoutCreate(&plan.a_lay, in_dt, key.k, key.n, @intCast(key.k)) != 0 or
            self.cublasLtMatrixLayoutCreate(&plan.b_lay, in_dt, key.k, key.m_pad, @intCast(key.k)) != 0 or
            self.cublasLtMatrixLayoutCreate(&plan.c_lay, out_dt, key.n, key.m_pad, @intCast(key.n)) != 0)
        {
            return self.storeFailed(plan);
        }

        var h: [1]Heuristic = undefined;
        var cnt: c_int = 0;
        const st = self.cublasLtMatmulAlgoGetHeuristic(
            self.handle,
            plan.desc,
            plan.a_lay,
            plan.b_lay,
            plan.c_lay,
            plan.c_lay,
            self.pref,
            1,
            &h,
            &cnt,
        );
        if (st != 0 or cnt < 1 or h[0].state != 0 or h[0].workspace_size > WORKSPACE_BYTES) {
            return self.storeFailed(plan);
        }
        plan.algo = h[0].algo;
        plan.ws_need = h[0].workspace_size;
        plan.ok = true;
        self.plans[self.num_plans] = plan;
        self.num_plans += 1;
        return &self.plans[self.num_plans - 1];
    }

    fn storeFailed(self: *CublasLt, plan: CachedPlan) ?*CachedPlan {
        if (plan.c_lay != null) _ = self.cublasLtMatrixLayoutDestroy(plan.c_lay);
        if (plan.b_lay != null) _ = self.cublasLtMatrixLayoutDestroy(plan.b_lay);
        if (plan.a_lay != null) _ = self.cublasLtMatrixLayoutDestroy(plan.a_lay);
        if (plan.desc != null) _ = self.cublasLtMatmulDescDestroy(plan.desc);
        self.plans[self.num_plans] = .{ .key = plan.key, .ok = false };
        self.num_plans += 1;
        return null;
    }

    /// Runs FP8 Tensor Core GEMM (X_fp8 already quantized in self.fp8_x with scales in self.fp8_x_scale).
    /// Returns 1 if FP8 wrote unscaled BF16 directly into y_bf16, 0 on fallback.
    pub fn runFp8(
        self: *CublasLt,
        w_fp8: CUdeviceptr,
        w_scale: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        stream: CUstream,
    ) u8 {
        _ = w_scale;
        if (!self.loaded or (n & 15) != 0 or (k & 15) != 0) return 0;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        if (self.getOrCreatePlan(.{ .m_pad = m_pad, .n = n, .k = k, .kind = 1 })) |p| {
            if (self.cublasLtMatmul(
                self.handle,
                p.desc,
                &one,
                w_fp8,
                p.a_lay,
                self.fp8_x,
                p.b_lay,
                &zero,
                y_bf16,
                p.c_lay,
                y_bf16,
                p.c_lay,
                &p.algo,
                self.workspace,
                WORKSPACE_BYTES,
                stream,
            ) == 0) return 1;
        }
        return 0;
    }

    /// Runs BF16 Tensor Core GEMM (Y = X @ W^T) writing BF16 or FP32. Returns true on success.
    pub fn runBf16(
        self: *CublasLt,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_out: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        out_f32: bool,
        stream: CUstream,
    ) bool {
        if (!self.loaded or (n & 7) != 0 or (k & 7) != 0) return false;
        const kind: u8 = if (out_f32) 3 else 2;
        const p = self.getOrCreatePlan(.{ .m_pad = m_pad, .n = n, .k = k, .kind = kind }) orelse return false;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        return self.cublasLtMatmul(
            self.handle,
            p.desc,
            &one,
            w_bf16,
            p.a_lay,
            x_bf16,
            p.b_lay,
            &zero,
            y_out,
            p.c_lay,
            y_out,
            p.c_lay,
            &p.algo,
            self.workspace,
            WORKSPACE_BYTES,
            stream,
        ) == 0;
    }
};
