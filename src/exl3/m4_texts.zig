//! M4 Max version of the checked DIG-X and nonoptional attention/index texts.
//! Overlay splices keep the upstream/M5 files and registry pins untouched.
const std = @import("std");

pub const Texts = struct { source: [:0]const u8, header: [:0]const u8 };
const dir = "../kernels/exl3/";

const Splice = struct { at: usize, end: usize, text: []const u8 };
fn overlay(comptime original: []const u8, comptime edits: []const Splice) []const u8 {
    @setEvalBranchQuota(500_000);
    comptime var text: []const u8 = "";
    comptime var prev: usize = 0;
    inline for (edits) |e| {
        text = text ++ original[prev..e.at] ++ e.text;
        prev = e.end;
    }
    return text ++ original[prev..] ++ "\x00";
}

fn withOriginalSentinel(comptime file: []const u8, comptime edits: []const Splice) [:0]const u8 {
    const bytes = overlay(@embedFile(dir ++ file), edits);
    return bytes[0 .. bytes.len - 1 :0];
}

pub fn choose(kernel: anytype) ?Texts {
    return switch (kernel) {
        .q3_prefill_dig_gemm_5120x2304_gu_xmul1hk3 => .{ .source = q3_prefill_dig_gemm_5120x2304_gu_xmul1hk3, .header = header_dig_mul1h_k3 },
        .q3_prefill_dig_gemm_2304x5120_xmul1hk3 => .{ .source = q3_prefill_dig_gemm_2304x5120_xmul1hk3, .header = header_dig_mul1h_k3 },
        .q3_ph_index_score => .{ .source = q3_ph_index_score, .header = header_attnhalf_idx },
        .q3_ph_qkvec_win, .q3_ph_qkvec_win__kvf32, .q3_ph_qkvec_win__qf32, .q3_ph_qkvec_win__qf32_kvf32 => .{ .source = q3_ph_qkvec_win, .header = header_attnfuse_s2 },
        .q3_ph_qkvec_cmp, .q3_ph_qkvec_cmp__kvbf16, .q3_ph_qkvec_cmp__qf32 => .{ .source = q3_ph_qkvec_cmp, .header = header_attnfuse_s2 },
        .q3_ph_pvvec_win, .q3_ph_pvvec_win__kvf32 => .{ .source = q3_ph_pvvec_win, .header = header_attnfuse_s2 },
        .q3_ph_pvvec_cmp, .q3_ph_pvvec_cmp__kvbf16 => .{ .source = q3_ph_pvvec_cmp, .header = header_attnfuse_s2 },
        .q3_ph_qkrope_win, .q3_ph_qkrope_win__kvf32, .q3_ph_qkrope_win__qf32, .q3_ph_qkrope_win__qf32_kvf32 => .{ .source = q3_ph_qkrope_win, .header = header_attnfuse_s2 },
        .q3_ph_qkrope_cmp, .q3_ph_qkrope_cmp__kvbf16, .q3_ph_qkrope_cmp__qf32 => .{ .source = q3_ph_qkrope_cmp, .header = header_attnfuse_s2 },
        .q3_ph_pvrope_win, .q3_ph_pvrope_win__kvf32 => .{ .source = q3_ph_pvrope_win, .header = header_attnfuse_s2 },
        .q3_ph_pvrope_cmp, .q3_ph_pvrope_cmp__kvbf16 => .{ .source = q3_ph_pvrope_cmp, .header = header_attnfuse_s2 },
        .dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128 => .{ .source = dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128, .header = header_dig_mul1h_k3 },
        .dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128lut => .{ .source = dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128lut, .header = header_dig_mul1h_k3_lut },
        .dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128 => .{ .source = dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128, .header = header_dig_mul1h_k3 },
        .dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128w1 => .{ .source = dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128w1, .header = header_dig_mul1h_k3 },
        .dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk2_m128 => .{ .source = dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk2_m128, .header = header_dig_mul1h_k2 },
        .dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128 => .{ .source = dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128, .header = header_dig_mul1h_k2 },
        .dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128w1 => .{ .source = dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128w1, .header = header_dig_mul1h_k2 },
        else => null,
    };
}

const dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128 = withOriginalSentinel("dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128.metal", &.{
    .{ .at = 3954, .end = 3999, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128w1 = withOriginalSentinel("dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128w1.metal", &.{
    .{ .at = 4171, .end = 4216, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128 = withOriginalSentinel("dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128.metal", &.{
    .{ .at = 4005, .end = 4050, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128w1 = withOriginalSentinel("dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128w1.metal", &.{
    .{ .at = 4222, .end = 4267, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk2_m128 = withOriginalSentinel("dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk2_m128.metal", &.{
    .{ .at = 3993, .end = 4038, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128 = withOriginalSentinel("dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128.metal", &.{
    .{ .at = 4044, .end = 4089, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128lut = withOriginalSentinel("dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128lut.metal", &.{
    .{ .at = 4210, .end = 4255, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const header_attnfuse_s2 = withOriginalSentinel("header_attnfuse_s2.metal", &.{
    .{ .at = 6869, .end = 6869, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 7094, .end = 7153, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 7436, .end = 7505, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 8230, .end = 8305, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 8441, .end = 8505, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 9325, .end = 9404, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9550, .end = 9616, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10573, .end = 10615, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10650, .end = 10714, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11547, .end = 11622, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11723, .end = 11768, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12695, .end = 12772, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12881, .end = 12928, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13852, .end = 13935, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14895, .end = 14935, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17658, .end = 17795, .text = "    static_assert(!transpose_a, \"M4 fixture covers non-transposed left operand\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17801, .end = 17981, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      const short row = transpose_b ? q[0] : q[1];\n" ++
        "      const short col = transpose_b ? q[1] : q[0];\n" ++
        "      ct_b[i] = col < 16 ? Bn0[slot(row, col)] : Bn1[slot(row, col)];\n" },
    .{ .at = 17987, .end = 18186, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 18246, .end = 18406, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 20516, .end = 20516, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "};\n" ++
        "\n" },
});

const header_attnhalf_idx = withOriginalSentinel("header_attnhalf_idx.metal", &.{
    .{ .at = 6869, .end = 6869, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 7094, .end = 7153, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 7436, .end = 7505, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 8230, .end = 8305, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 8441, .end = 8505, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 9325, .end = 9404, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9550, .end = 9616, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10573, .end = 10615, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10650, .end = 10714, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11547, .end = 11622, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11723, .end = 11768, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12695, .end = 12772, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12881, .end = 12928, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13852, .end = 13935, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14895, .end = 14935, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17658, .end = 17795, .text = "    static_assert(!transpose_a && transpose_b, \"DIG-X M4 covers the transposed-right variant\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17801, .end = 17981, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      ct_b[i] = q[1] < 16 ? Bn0[slot(q[0], q[1])] : Bn1[slot(q[0], q[1])];\n" },
    .{ .at = 17987, .end = 18186, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 18246, .end = 18406, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 20516, .end = 20516, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename LimX, typename LimY, typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load_safe(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                                  StrX str_x, StrY str_y, LimX lim_x,\n" ++
        "                                  LimY lim_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        const short r=sc.x+off_x+BaseNAXFrag::col_offset(j);\n" ++
        "        const short c=sc.y+off_y+i*kElemRowsJump;\n" ++
        "        dst[i*kElemCols+j] = r<lim_x && c<lim_y ? static_cast<T>(src[r*str_x+c*str_y]) : T(0);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "\n" ++
        "};\n" ++
        "\n" },
    .{ .at = 32698, .end = 32730, .text = "      NAXTile<T, RB, CB, TransposedOperandM4Frag> Btile;\n" },
    .{ .at = 34066, .end = 34098, .text = "      NAXTile<T, RB, CB, TransposedOperandM4Frag> Btile;\n" },
});

const header_dig_mul1_k3 = withOriginalSentinel("header_dig_mul1_k3.metal", &.{
    .{ .at = 6329, .end = 6329, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 6554, .end = 6613, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 6896, .end = 6965, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 7690, .end = 7765, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 7901, .end = 7965, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 8785, .end = 8864, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9010, .end = 9076, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10033, .end = 10075, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10110, .end = 10174, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11007, .end = 11082, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11183, .end = 11228, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12155, .end = 12232, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12341, .end = 12388, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13312, .end = 13395, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14355, .end = 14395, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17118, .end = 17255, .text = "    static_assert(!transpose_a && transpose_b, \"DIG-X M4 covers the transposed-right variant\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17261, .end = 17441, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      ct_b[i] = q[1] < 16 ? Bn0[slot(q[0], q[1])] : Bn1[slot(q[0], q[1])];\n" },
    .{ .at = 17447, .end = 17646, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 17706, .end = 17866, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 19976, .end = 19976, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "};\n" ++
        "\n" },
});

const header_dig_mul1h_k2 = withOriginalSentinel("header_dig_mul1h_k2.metal", &.{
    .{ .at = 6329, .end = 6329, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 6554, .end = 6613, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 6896, .end = 6965, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 7690, .end = 7765, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 7901, .end = 7965, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 8785, .end = 8864, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9010, .end = 9076, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10033, .end = 10075, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10110, .end = 10174, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11007, .end = 11082, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11183, .end = 11228, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12155, .end = 12232, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12341, .end = 12388, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13312, .end = 13395, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14355, .end = 14395, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17118, .end = 17255, .text = "    static_assert(!transpose_a && transpose_b, \"DIG-X M4 covers the transposed-right variant\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17261, .end = 17441, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      ct_b[i] = q[1] < 16 ? Bn0[slot(q[0], q[1])] : Bn1[slot(q[0], q[1])];\n" },
    .{ .at = 17447, .end = 17646, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 17706, .end = 17866, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 19976, .end = 19976, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "};\n" ++
        "\n" },
});

const header_dig_mul1h_k3 = withOriginalSentinel("header_dig_mul1h_k3.metal", &.{
    .{ .at = 6329, .end = 6329, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 6554, .end = 6613, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 6896, .end = 6965, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 7690, .end = 7765, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 7901, .end = 7965, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 8785, .end = 8864, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9010, .end = 9076, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10033, .end = 10075, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10110, .end = 10174, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11007, .end = 11082, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11183, .end = 11228, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12155, .end = 12232, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12341, .end = 12388, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13312, .end = 13395, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14355, .end = 14395, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17118, .end = 17255, .text = "    static_assert(!transpose_a && transpose_b, \"DIG-X M4 covers the transposed-right variant\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17261, .end = 17441, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      ct_b[i] = q[1] < 16 ? Bn0[slot(q[0], q[1])] : Bn1[slot(q[0], q[1])];\n" },
    .{ .at = 17447, .end = 17646, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 17706, .end = 17866, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 19976, .end = 19976, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "};\n" ++
        "\n" },
});

const header_dig_mul1h_k3_lut = withOriginalSentinel("header_dig_mul1h_k3_lut.metal", &.{
    .{ .at = 6329, .end = 6329, .text = "  METAL_FUNC static constexpr short col_offset(short i) {\n" ++
        "    return (i & 1) + ((i & 2) << 2);\n" ++
        "  }\n" ++
        "\n" ++
        "  METAL_FUNC static constexpr short slot(short row, short col) {\n" ++
        "    return ((row & 8) >> 1) + ((col & 8) >> 2) + (col & 1);\n" ++
        "  }\n" ++
        "\n" },
    .{ .at = 6554, .end = 6613, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2;\n" },
    .{ .at = 6896, .end = 6965, .text = "    const short fn = (qid & 2) * 2 + (simd_lane_id & 1) * 2 + col_offset(idx % 4);\n" },
    .{ .at = 7690, .end = 7765, .text = "          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + col_offset(j)]);\n" },
    .{ .at = 7901, .end = 7965, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 8785, .end = 8864, .text = "            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + col_offset(j))]);\n" },
    .{ .at = 9010, .end = 9076, .text = "                static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 10033, .end = 10075, .text = "        if ((r < lx) && ((c + col_offset(j)) < ly)) {\n" },
    .{ .at = 10110, .end = 10174, .text = "              static_cast<T>(src[r * str_x + (c + col_offset(j)) * str_y]);\n" },
    .{ .at = 11007, .end = 11082, .text = "          dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 11183, .end = 11228, .text = "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 12155, .end = 12232, .text = "            dst[r * str_x + c + col_offset(j)] = static_cast<U>(src[i * kElemCols + j]);\n" },
    .{ .at = 12341, .end = 12388, .text = "            dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 13312, .end = 13395, .text = "        if (r < lx && (c + col_offset(j)) < ly) {\n" ++
        "          dst[r * str_x + (c + col_offset(j)) * str_y] =\n" },
    .{ .at = 14355, .end = 14395, .text = "        const auto c = off_y + col_offset(idx_col);\n" },
    .{ .at = 17118, .end = 17255, .text = "    static_assert(!transpose_a && transpose_b, \"DIG-X M4 covers the transposed-right variant\");\n" ++
        "    for (short i = 0; i < ct_a.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_a.get_multidimensional_index(i);\n" ++
        "      ct_a[i] = A[slot(q[1], q[0])];\n" },
    .{ .at = 17261, .end = 17441, .text = "    for (short i = 0; i < ct_b.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_b.get_multidimensional_index(i);\n" ++
        "      ct_b[i] = q[1] < 16 ? Bn0[slot(q[0], q[1])] : Bn1[slot(q[0], q[1])];\n" },
    .{ .at = 17447, .end = 17646, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      ct_c[i] = q[0] < 16 ? Cn0[slot(q[1], q[0])] : Cn1[slot(q[1], q[0])];\n" },
    .{ .at = 17706, .end = 17866, .text = "    for (short i = 0; i < ct_c.get_capacity(); ++i) {\n" ++
        "      const auto q = ct_c.get_multidimensional_index(i);\n" ++
        "      if (q[0] < 16)\n" ++
        "        Cn0[slot(q[1], q[0])] = ct_c[i];\n" ++
        "      else\n" ++
        "        Cn1[slot(q[1], q[0])] = ct_c[i];\n" },
    .{ .at = 19976, .end = 19976, .text = "// Keep the rhs fragment mapped by logical K,N while reading row-major N,K storage.\n" ++
        "struct TransposedOperandM4Frag {\n" ++
        "  STEEL_CONST short kFragRows = BaseNAXFrag::kFragRows;\n" ++
        "  STEEL_CONST short kFragCols = BaseNAXFrag::kFragCols;\n" ++
        "  STEEL_CONST short kElemsPerFrag = BaseNAXFrag::kElemsPerFrag;\n" ++
        "  STEEL_CONST short kElemRows = BaseNAXFrag::kElemRows;\n" ++
        "  STEEL_CONST short kElemCols = BaseNAXFrag::kElemCols;\n" ++
        "  STEEL_CONST short kElemRowsJump = BaseNAXFrag::kElemRowsJump;\n" ++
        "  template<typename T> using dtype_frag_t = typename BaseNAXFrag::dtype_frag_t<T>;\n" ++
        "\n" ++
        "  template <typename T, typename Ptr, typename StrX, typename StrY,\n" ++
        "            typename OffX, typename OffY>\n" ++
        "  METAL_FUNC static void load(thread dtype_frag_t<T>& dst, Ptr src,\n" ++
        "                             StrX str_x, StrY str_y, OffX off_x, OffY off_y) {\n" ++
        "    const short2 sc = BaseNAXFrag::get_coord();\n" ++
        "    src += sc.x * str_x + sc.y * str_y;\n" ++
        "    STEEL_PRAGMA_UNROLL\n" ++
        "    for (short i = 0; i < kElemRows; ++i) {\n" ++
        "      STEEL_PRAGMA_UNROLL\n" ++
        "      for (short j = 0; j < kElemCols; ++j) {\n" ++
        "        dst[i*kElemCols+j] = static_cast<T>(\n" ++
        "            src[(off_x+BaseNAXFrag::col_offset(j))*str_x + (off_y+i*kElemRowsJump)*str_y]);\n" ++
        "      }\n" ++
        "    }\n" ++
        "  }\n" ++
        "};\n" ++
        "\n" },
});

const q3_ph_index_score = withOriginalSentinel("q3_ph_index_score.metal", &.{
    .{ .at = 2806, .end = 2909, .text = "                    sh[head * PAD + sc.x + BaseNAXFrag::col_offset(j)] = q3pf_relu_w(Dt.frag_at(fr, fc)[i * 4 + j], wv) + 0.0f;\n" },
});

const q3_ph_pvrope_cmp = withOriginalSentinel("q3_ph_pvrope_cmp.metal", &.{
    .{ .at = 3034, .end = 3133, .text = "                        const short kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);       // A col (key) inside the chunk\n" },
    .{ .at = 5183, .end = 5288, .text = "                        const float cv = qc[p + 4 * h];\n" ++
        "                        const float nv = -qs[p + 4 * h];\n" },
    .{ .at = 5702, .end = 5741, .text = "                    og[d0 + BaseNAXFrag::col_offset(j)] = v[j];\n" },
});

const q3_ph_pvrope_win = withOriginalSentinel("q3_ph_pvrope_win.metal", &.{
    .{ .at = 2711, .end = 2810, .text = "                        const short kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);       // A col (key) inside the chunk\n" },
    .{ .at = 4860, .end = 4965, .text = "                        const float cv = qc[p + 4 * h];\n" ++
        "                        const float nv = -qs[p + 4 * h];\n" },
    .{ .at = 5379, .end = 5418, .text = "                    og[d0 + BaseNAXFrag::col_offset(j)] = v[j];\n" },
});

const q3_ph_pvvec_cmp = withOriginalSentinel("q3_ph_pvvec_cmp.metal", &.{
    .{ .at = 2694, .end = 2793, .text = "                        const short kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);       // A col (key) inside the chunk\n" },
    .{ .at = 4246, .end = 4315, .text = "                    const int dim = c_col + tn + fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_ph_pvvec_win = withOriginalSentinel("q3_ph_pvvec_win.metal", &.{
    .{ .at = 2371, .end = 2470, .text = "                        const short kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);       // A col (key) inside the chunk\n" },
    .{ .at = 3923, .end = 3992, .text = "                    const int dim = c_col + tn + fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_ph_qkrope_cmp = withOriginalSentinel("q3_ph_qkrope_cmp.metal", &.{
    .{ .at = 2501, .end = 2578, .text = "    const device TKV* brow[2][4];\n" ++
        "    int64_t bes[2][4];\n" ++
        "    bool bin[2][4];\n" },
    .{ .at = 2816, .end = 2912, .text = "        }\n" ++
        "        STEEL_PRAGMA_UNROLL\n" ++
        "        for (short j = 0; j < 4; j++) {\n" ++
        "            const short rr = fr * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "            bin[fr][j] = rr < sgp_sn;\n" },
    .{ .at = 2932, .end = 3024, .text = "            brow[fr][j] = kv_row(bin[fr][j] ? c_col + tn + rr : c_col + tn, v, bes[fr][j]);\n" },
    .{ .at = 3997, .end = 4293, .text = "                            const float x0 = static_cast<float>(arow[fr][i][kb + 8 * h]);\n" ++
        "                            const float x1 = static_cast<float>(arow[fr][i][kb + 8 * h + 1]);\n" ++
        "                            const float cv = qc[p + 4 * h];\n" ++
        "                            const float sv = qs[p + 4 * h];\n" },
    .{ .at = 4796, .end = 4880, .text = "                            a[i * 4 + j] = static_cast<float>(arow[fr][i][kb + BaseNAXFrag::col_offset(j)]);\n" },
    .{ .at = 4928, .end = 4928, .text = "                    const int k_bt = k0 + fc * 16 + sc.y + 8 * i;\n" },
    .{ .at = 5020, .end = 5124, .text = "                        b[i * 4 + j] = bin[fr][j] ? static_cast<float>(brow[fr][j][k_bt]) : float(0);\n" },
    .{ .at = 5343, .end = 5386, .text = "        const int kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_ph_qkrope_win = withOriginalSentinel("q3_ph_qkrope_win.metal", &.{
    .{ .at = 2178, .end = 2255, .text = "    const device TKV* brow[2][4];\n" ++
        "    int64_t bes[2][4];\n" ++
        "    bool bin[2][4];\n" },
    .{ .at = 2493, .end = 2589, .text = "        }\n" ++
        "        STEEL_PRAGMA_UNROLL\n" ++
        "        for (short j = 0; j < 4; j++) {\n" ++
        "            const short rr = fr * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "            bin[fr][j] = rr < sgp_sn;\n" },
    .{ .at = 2609, .end = 2701, .text = "            brow[fr][j] = kv_row(bin[fr][j] ? c_col + tn + rr : c_col + tn, v, bes[fr][j]);\n" },
    .{ .at = 3674, .end = 3970, .text = "                            const float x0 = static_cast<float>(arow[fr][i][kb + 8 * h]);\n" ++
        "                            const float x1 = static_cast<float>(arow[fr][i][kb + 8 * h + 1]);\n" ++
        "                            const float cv = qc[p + 4 * h];\n" ++
        "                            const float sv = qs[p + 4 * h];\n" },
    .{ .at = 4473, .end = 4557, .text = "                            a[i * 4 + j] = static_cast<float>(arow[fr][i][kb + BaseNAXFrag::col_offset(j)]);\n" },
    .{ .at = 4605, .end = 4605, .text = "                    const int k_bt = k0 + fc * 16 + sc.y + 8 * i;\n" },
    .{ .at = 4697, .end = 4801, .text = "                        b[i * 4 + j] = bin[fr][j] ? static_cast<float>(brow[fr][j][k_bt]) : float(0);\n" },
    .{ .at = 5020, .end = 5063, .text = "        const int kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_ph_qkvec_cmp = withOriginalSentinel("q3_ph_qkvec_cmp.metal", &.{
    .{ .at = 2215, .end = 2292, .text = "    const device TKV* brow[2][4];\n" ++
        "    int64_t bes[2][4];\n" ++
        "    bool bin[2][4];\n" },
    .{ .at = 2530, .end = 2626, .text = "        }\n" ++
        "        STEEL_PRAGMA_UNROLL\n" ++
        "        for (short j = 0; j < 4; j++) {\n" ++
        "            const short rr = fr * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "            bin[fr][j] = rr < sgp_sn;\n" },
    .{ .at = 2646, .end = 2738, .text = "            brow[fr][j] = kv_row(bin[fr][j] ? c_col + tn + rr : c_col + tn, v, bes[fr][j]);\n" },
    .{ .at = 3295, .end = 3535, .text = "                        const int ka = k0 + fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "                        const int kb = k0 + fc * 16 + sc.y + 8 * i;\n" ++
        "                        a[i * 4 + j] = static_cast<float>(arow[fr][i][ka]);\n" ++
        "                        b[i * 4 + j] = bin[fr][j] ? static_cast<float>(brow[fr][j][kb]) : float(0);\n" },
    .{ .at = 3754, .end = 3797, .text = "        const int kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_ph_qkvec_win = withOriginalSentinel("q3_ph_qkvec_win.metal", &.{
    .{ .at = 1892, .end = 1969, .text = "    const device TKV* brow[2][4];\n" ++
        "    int64_t bes[2][4];\n" ++
        "    bool bin[2][4];\n" },
    .{ .at = 2207, .end = 2303, .text = "        }\n" ++
        "        STEEL_PRAGMA_UNROLL\n" ++
        "        for (short j = 0; j < 4; j++) {\n" ++
        "            const short rr = fr * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "            bin[fr][j] = rr < sgp_sn;\n" },
    .{ .at = 2323, .end = 2415, .text = "            brow[fr][j] = kv_row(bin[fr][j] ? c_col + tn + rr : c_col + tn, v, bes[fr][j]);\n" },
    .{ .at = 2972, .end = 3212, .text = "                        const int ka = k0 + fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" ++
        "                        const int kb = k0 + fc * 16 + sc.y + 8 * i;\n" ++
        "                        a[i * 4 + j] = static_cast<float>(arow[fr][i][ka]);\n" ++
        "                        b[i * 4 + j] = bin[fr][j] ? static_cast<float>(brow[fr][j][kb]) : float(0);\n" },
    .{ .at = 3431, .end = 3474, .text = "        const int kc = fc * 16 + sc.x + BaseNAXFrag::col_offset(j);\n" },
});

const q3_prefill_dig_gemm_2304x5120_xmul1hk3 = withOriginalSentinel("q3_prefill_dig_gemm_2304x5120_xmul1hk3.metal", &.{
    .{ .at = 3573, .end = 3618, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

const q3_prefill_dig_gemm_5120x2304_gu_xmul1hk3 = withOriginalSentinel("q3_prefill_dig_gemm_5120x2304_gu_xmul1hk3.metal", &.{
    .{ .at = 3609, .end = 3654, .text = "                NAXTile<half, TN, TK, TransposedOperandM4Frag> Btile;\n" },
});

test "dsv41 DIG-X prefill: M4 overlay produces the tested texts" {
    try expectDigest(dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128, "ad50a81c7119596da2d19c3c857d6a73c544cb5bff59ae0075aea6cc1a4ae8cf");
    try expectDigest(dsv41_prefill_dig_gemm_2304x5120_xmul1hk2_m128w1, "e1df63d6c1e013cf39d79007ec0ba6621d531b298ddf0d8a115da6a1a8836c91");
    try expectDigest(dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128, "2ae2f8945153f96b2133289920198589fbf19b45b041decc16713cee90b35660");
    try expectDigest(dsv41_prefill_dig_gemm_2304x5120_xmul1hk3_m128w1, "5524932e8e0b21e8ade8bd3d64fdafcab11be251742fcc4dd77b4ded2fe2984a");
    try expectDigest(dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk2_m128, "3d24e170ddfb18662307ab4ec6a6149070053d0e73f03374b9fe56225d132640");
    try expectDigest(dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128, "aa2b67bb1e620e0c78497ff2dcb1b6613a273af7eb58b37ed644b1fba5acf19e");
    try expectDigest(dsv41_prefill_dig_gemm_5120x2304_gu_xmul1hk3_m128lut, "ddc991e0303188b233097c541d8fba2cb0579555e509d74eef5b6f27240a0617");
    try expectDigest(header_attnfuse_s2, "acc48843d9cf0b3e23d62b0269274e290be5b1cf6a14edbb3ddbcfe117cfc974");
    try expectDigest(header_attnhalf_idx, "3327431eb9c9bb09e864b179736feaa3490108379519bf61697e391b089e3228");
    try expectDigest(header_dig_mul1_k3, "d599ba18c1a558f02db9280ad09fd42fd8a2c2bbccc30c3d72f03d869ce6b00e");
    try expectDigest(header_dig_mul1h_k2, "d320ee1557a31c8082c25416bf2de31087e2891728023d3ba82f1418e6441bf2");
    try expectDigest(header_dig_mul1h_k3, "074e98cebc1beef84e6783050b4bab6e0be2bc1d57a8707f4aaa119362bc5e78");
    try expectDigest(header_dig_mul1h_k3_lut, "9b84523e337287ae05cf7516b4b7df05c1714003b2962ff40bef5475bb78c9a8");
    try expectDigest(q3_ph_index_score, "2e9d2d7ca9950803f8a18fd8634acc2d996b074ad57556868631d760a2a5e24b");
    try expectDigest(q3_ph_pvrope_cmp, "9e45fea84a607d1782794acfec0b1e0dbd8bef03b1d3c2c99e89065baea6a7fb");
    try expectDigest(q3_ph_pvrope_win, "dd25911ad5cecee9045a1794854db5c56e94a016d6295eaf40843efd6338ba3f");
    try expectDigest(q3_ph_pvvec_cmp, "e3e7a54b5727cb9f10db2b2cfc6a71d13f5c98000e36ae36e1f5a408f33ace23");
    try expectDigest(q3_ph_pvvec_win, "e6200107866066a41e1681cfa7444cd5667c60402f422158f9d41264db7f1763");
    try expectDigest(q3_ph_qkrope_cmp, "5ae6b6660cd3d14255f9c74009e921d29fb5a9f5acc842fc711b59b78c315453");
    try expectDigest(q3_ph_qkrope_win, "63979091eda2d07865c94c92a523779100cd9aed408481ed8f57ae25e22086f5");
    try expectDigest(q3_ph_qkvec_cmp, "89b95f04353e5602051c4b3ab232a49a966343fbb3d33c2fff48173ba83b286d");
    try expectDigest(q3_ph_qkvec_win, "0677e8f4e44e25f60d39e899f0580159b8402569e9dd16164456216a9e5ccad7");
    try expectDigest(q3_prefill_dig_gemm_2304x5120_xmul1hk3, "f162bf494c3ea9a9c894fa0ff91add99e6fae339db2d2b90f7ad153eb4474cea");
    try expectDigest(q3_prefill_dig_gemm_5120x2304_gu_xmul1hk3, "f955471db6bcbfef76894fe6d80de5456332a80aac4443f67d39409ac2725dab");
}

fn expectDigest(bytes: []const u8, digest: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    try std.testing.expectEqualStrings(digest, &std.fmt.bytesToHex(hash, .lower));
}
