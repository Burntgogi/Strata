// Standalone scratch S8_K -> S4_K Config-B fixed-trunk repacker for devcloud2 B70 benchmarks.
// Uses bundled ncsy_zstd for Section 0 decode and writes an RFC-8878 raw-block zstd frame for updated Section 0.
#define _CRT_SECURE_NO_WARNINGS
#ifndef _WIN32
#define _fseeki64 fseeko
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "zstd.h"
#include "ncx/ncx_pack.hpp"

static constexpr uint64_t PAGE_ALIGN = 16384;
static constexpr uint64_t TENSOR_ALIGN = 256;

static inline uint64_t align_up(uint64_t n, uint64_t a) { return ((n + a - 1) / a) * a; }

static inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            u = s | (ee << 23) | ((mm & 0x03FFu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        const uint32_t sh = (uint32_t)(14 - e);
        uint32_t h = (m + (1u << (sh - 1))) >> sh;
        return (uint16_t)(s | h);
    }
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    uint32_t h = (uint32_t)(e << 10) | ((m + 0x1000u) >> 13);
    return (uint16_t)(s | h);
}

static std::vector<uint8_t> zstd_raw_frame(const uint8_t* data, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(len + 64);
    // Magic
    out.push_back(0x28); out.push_back(0xB5); out.push_back(0x2F); out.push_back(0xFD);
    // FHD: FCS_Field_Size=2 (4 bytes), Single_Segment=1 -> 0b10_1_00_0_00 = 0xA0
    out.push_back(0xA0);
    const uint32_t fcs = (uint32_t)len;
    out.push_back((uint8_t)(fcs & 0xFF));
    out.push_back((uint8_t)((fcs >> 8) & 0xFF));
    out.push_back((uint8_t)((fcs >> 16) & 0xFF));
    out.push_back((uint8_t)((fcs >> 24) & 0xFF));
    size_t pos = 0;
    while (pos < len || (len == 0 && pos == 0)) {
        const size_t blk = std::min<size_t>(131072, len - pos);
        const uint32_t last = (pos + blk >= len) ? 1u : 0u;
        const uint32_t bh = last | (0u << 1) | ((uint32_t)blk << 3);
        out.push_back((uint8_t)(bh & 0xFF));
        out.push_back((uint8_t)((bh >> 8) & 0xFF));
        out.push_back((uint8_t)((bh >> 16) & 0xFF));
        if (blk > 0) out.insert(out.end(), data + pos, data + pos + blk);
        pos += blk;
        if (len == 0) break;
    }
    return out;
}

static bool is_config_b_s8(const std::string& name, const std::vector<int64_t>& shape) {
    if (name == "output.weight") return true;
    if (name == "tok_embeddings.weight") return false;
    if (name.find("attention.w_gdp_in") != std::string::npos) return true;
    if (name.find("attention.wq") != std::string::npos) return true;
    if (name.find("attention.wo") != std::string::npos && shape.size() == 2 && shape[0] == 3072 && (shape[1] == 1536 || shape[1] == 4096)) return true;
    if (name.find("ffn.ffn.") != std::string::npos) return true;
    if (name.find("shared_experts.") != std::string::npos) return true;
    return false;
}

static void quantize_s8k_to_s4k(const uint8_t* src, uint8_t* dst, size_t nsb) {
    const unsigned nth = std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            const size_t beg = (nsb * ti) / nth;
            const size_t end = (nsb * (ti + 1)) / nth;
            float w[256];
            for (size_t sb = beg; sb < end; ++sb) {
                const uint8_t* bp = src + sb * 262;
                const uint16_t d16 = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
                const float D_in = f16_to_f32(d16);
                const int8_t* q_in = reinterpret_cast<const int8_t*>(bp + 6);
                float cur_s[4];
                float amax[4];
                for (int g = 0; g < 4; ++g) {
                    const float eff_in = D_in * (float)bp[2 + g] * (1.0f / 255.0f);
                    float am = 0.f;
                    for (int k = 0; k < 64; ++k) {
                        const float v = (float)q_in[g * 64 + k] * eff_in;
                        w[g * 64 + k] = v;
                        const float av = std::fabs(v);
                        if (av > am) am = av;
                    }
                    amax[g] = am;
                    if (am <= 0.f) { cur_s[g] = 0.f; continue; }
                    // 11-point clip search + 3-step Lloyd-Max polish (matches repack_ncx_trunk.py)
                    float best_err = 1e38f;
                    float best_s = am / 7.5f;
                    for (int ri = 0; ri <= 10; ++ri) {
                        const float r = 0.72f + 0.032f * (float)ri;
                        const float s = (am * r) / 7.5f;
                        const float inv = 1.0f / s;
                        float err = 0.f;
                        for (int k = 0; k < 64; ++k) {
                            const float v = w[g * 64 + k];
                            float qf = std::floor(v * inv + 8.0f);
                            if (qf < 0.f) qf = 0.f;
                            if (qf > 15.f) qf = 15.f;
                            const float diff = v - (qf - 7.5f) * s;
                            err += diff * diff;
                        }
                        if (err < best_err) { best_err = err; best_s = s; }
                    }
                    float s = best_s;
                    for (int it = 0; it < 3; ++it) {
                        const float inv = 1.0f / s;
                        float num = 0.f, den = 0.f;
                        for (int k = 0; k < 64; ++k) {
                            const float v = w[g * 64 + k];
                            float qf = std::floor(v * inv + 8.0f);
                            if (qf < 0.f) qf = 0.f;
                            if (qf > 15.f) qf = 15.f;
                            const float q = qf - 7.5f;
                            num += v * q;
                            den += q * q;
                        }
                        if (den > 1e-12f && num > 1e-12f) s = num / den;
                    }
                    cur_s[g] = s;
                }
                const float smax = std::max(std::max(cur_s[0], cur_s[1]), std::max(cur_s[2], cur_s[3]));
                const uint16_t out_d16 = f32_to_f16(smax);
                const float D_eff = f16_to_f32(out_d16);
                uint8_t* op = dst + sb * 134;
                op[0] = (uint8_t)(out_d16 & 0xFF);
                op[1] = (uint8_t)(out_d16 >> 8);
                uint8_t q_out[256];
                for (int g = 0; g < 4; ++g) {
                    uint8_t ug = 0;
                    if (D_eff > 0.f && amax[g] > 0.f) {
                        int ui = (int)std::lrint((cur_s[g] / D_eff) * 255.0f);
                        if (ui < 1) ui = 1;
                        if (ui > 255) ui = 255;
                        ug = (uint8_t)ui;
                    }
                    op[2 + g] = ug;
                    const float eff = D_eff * ((float)ug * (1.0f / 255.0f));
                    const float inv = (eff > 0.f) ? (1.0f / eff) : 0.f;
                    for (int k = 0; k < 64; ++k) {
                        int qi = (int)std::floor(w[g * 64 + k] * inv + 8.0f);
                        if (qi < 0) qi = 0;
                        if (qi > 15) qi = 15;
                        q_out[g * 64 + k] = (uint8_t)qi;
                    }
                }
                for (int k = 0; k < 128; ++k) {
                    op[6 + k] = (uint8_t)(q_out[2 * k] | (q_out[2 * k + 1] << 4));
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

static void json_dump(const ncx::Json& j, std::string& out) {
    switch (j.type) {
        case ncx::Json::Null: out += "null"; break;
        case ncx::Json::Bool: out += j.b ? "true" : "false"; break;
        case ncx::Json::Num: {
            char buf[64];
            if (std::fabs(j.num - std::round(j.num)) < 1e-12 && std::fabs(j.num) < 9e15)
                std::snprintf(buf, sizeof(buf), "%lld", (long long)std::llround(j.num));
            else std::snprintf(buf, sizeof(buf), "%.17g", j.num);
            out += buf;
            break;
        }
        case ncx::Json::Str: {
            out.push_back('"');
            for (unsigned char c : j.str) {
                if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back((char)c); }
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else out.push_back((char)c);
            }
            out.push_back('"');
            break;
        }
        case ncx::Json::Arr: {
            out.push_back('[');
            for (size_t i = 0; i < j.arr.size(); ++i) {
                if (i) out.push_back(',');
                json_dump(j.arr[i], out);
            }
            out.push_back(']');
            break;
        }
        case ncx::Json::Obj: {
            out.push_back('{');
            for (size_t i = 0; i < j.obj.size(); ++i) {
                if (i) out.push_back(',');
                ncx::Json k; k.type = ncx::Json::Str; k.str = j.obj[i].first;
                json_dump(k, out);
                out.push_back(':');
                json_dump(j.obj[i].second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

static void copy_range(std::FILE* sf, std::FILE* df, uint64_t off, uint64_t len) {
    _fseeki64(sf, (int64_t)off, SEEK_SET);
    std::vector<uint8_t> buf(64ull << 20);
    uint64_t rem = len;
    while (rem > 0) {
        const size_t n = (size_t)std::min<uint64_t>(rem, buf.size());
        if (std::fread(buf.data(), 1, n, sf) != n) { std::fprintf(stderr, "read err\n"); std::exit(1); }
        if (std::fwrite(buf.data(), 1, n, df) != n) { std::fprintf(stderr, "write err\n"); std::exit(1); }
        rem -= n;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: repack_s4_devcloud <src.strata> <dst.strata>\n"); return 2; }
    std::FILE* sf = std::fopen(argv[1], "rb");
    if (!sf) { std::fprintf(stderr, "open src failed\n"); return 1; }
    std::vector<uint8_t> hdr(PAGE_ALIGN);
    if (std::fread(hdr.data(), 1, PAGE_ALIGN, sf) != PAGE_ALIGN) return 1;
    uint64_t sec_off[6], sec_len[6];
    for (int i = 0; i < 6; ++i) {
        std::memcpy(&sec_off[i], hdr.data() + 0x20 + 64 * i, 8);
        std::memcpy(&sec_len[i], hdr.data() + 0x20 + 64 * i + 8, 8);
    }
    std::vector<uint8_t> z0(sec_len[0]);
    _fseeki64(sf, (int64_t)sec_off[0], SEEK_SET);
    if (std::fread(z0.data(), 1, sec_len[0], sf) != sec_len[0]) return 1;
    const size_t csz = ZSTD_findFrameCompressedSize(z0.data(), z0.size());
    const unsigned long long dsz = ZSTD_getFrameContentSize(z0.data(), csz);
    std::string man_raw((size_t)dsz, '\0');
    const size_t dr = ZSTD_decompress(man_raw.data(), man_raw.size(), z0.data(), csz);
    if (ZSTD_isError(dr)) { std::fprintf(stderr, "zstd dec err\n"); return 1; }
    man_raw.resize(dr);

    ncx::Json man;
    std::string err;
    if (!ncx::json_parse(man_raw.data(), man_raw.size(), man, err)) { std::fprintf(stderr, "json err: %s\n", err.c_str()); return 1; }

    std::FILE* df = std::fopen(argv[2], "wb");
    if (!df) { std::fprintf(stderr, "open dst failed\n"); return 1; }
    std::vector<uint8_t> zeros(PAGE_ALIGN, 0);
    std::fwrite(zeros.data(), 1, PAGE_ALIGN, df);

    ncx::Json* tarr = nullptr;
    for (auto& kv : man.obj) if (kv.first == "trunk_tensors") { tarr = &kv.second; break; }
    if (!tarr || tarr->type != ncx::Json::Arr) { std::fprintf(stderr, "no trunk_tensors\n"); return 1; }

    uint64_t cur_s1 = 0;
    int repacked = 0;
    uint64_t old_tot = 0, new_tot = 0;
    for (auto& tj : tarr->arr) {
        std::string name, fmt;
        uint64_t old_off = 0, old_bytes = 0;
        std::vector<int64_t> shp;
        ncx::Json *j_fmt = nullptr, *j_off = nullptr, *j_bytes = nullptr;
        for (auto& kv : tj.obj) {
            if (kv.first == "name") name = kv.second.str;
            else if (kv.first == "format") { fmt = kv.second.str; j_fmt = &kv.second; }
            else if (kv.first == "offset") { old_off = (uint64_t)kv.second.i64(); j_off = &kv.second; }
            else if (kv.first == "bytes") { old_bytes = (uint64_t)kv.second.i64(); j_bytes = &kv.second; }
            else if (kv.first == "shape") { for (auto& x : kv.second.arr) shp.push_back(x.i64()); }
        }
        const uint64_t pad = align_up(cur_s1, TENSOR_ALIGN) - cur_s1;
        if (pad) { std::fwrite(zeros.data(), 1, (size_t)pad, df); cur_s1 += pad; }

        if (fmt == "S8_K" && is_config_b_s8(name, shp)) {
            const size_t nsb = (size_t)(old_bytes / 262);
            std::vector<uint8_t> sb_in(old_bytes), sb_out(nsb * 134);
            _fseeki64(sf, (int64_t)(sec_off[1] + old_off), SEEK_SET);
            if (std::fread(sb_in.data(), 1, old_bytes, sf) != old_bytes) return 1;
            quantize_s8k_to_s4k(sb_in.data(), sb_out.data(), nsb);
            if (std::fwrite(sb_out.data(), 1, sb_out.size(), df) != sb_out.size()) return 1;
            j_fmt->str = "S4_K";
            j_off->num = (double)cur_s1;
            j_bytes->num = (double)sb_out.size();
            cur_s1 += sb_out.size();
            old_tot += old_bytes;
            new_tot += sb_out.size();
            ++repacked;
        } else {
            j_off->num = (double)cur_s1;
            copy_range(sf, df, sec_off[1] + old_off, old_bytes);
            cur_s1 += old_bytes;
        }
    }
    const uint64_t new_s1_len = align_up(cur_s1, PAGE_ALIGN);
    if (new_s1_len > cur_s1) std::fwrite(zeros.data(), 1, (size_t)(new_s1_len - cur_s1), df);
    std::printf("[repack] repacked %d S8_K -> S4_K tensors (%.2f GiB -> %.2f GiB, sec1 %.2f GiB -> %.2f GiB)\n",
                repacked, old_tot / 1073741824.0, new_tot / 1073741824.0, sec_len[1] / 1073741824.0, new_s1_len / 1073741824.0);
    std::fflush(stdout);

    uint64_t new_off[6], new_len[6];
    new_off[1] = PAGE_ALIGN; new_len[1] = new_s1_len;
    uint64_t cur_file = PAGE_ALIGN + new_s1_len;
    for (int si = 2; si <= 5; ++si) {
        const uint64_t aoff = align_up(cur_file, PAGE_ALIGN);
        if (aoff > cur_file) std::fwrite(zeros.data(), 1, (size_t)(aoff - cur_file), df);
        cur_file = aoff;
        new_off[si] = cur_file;
        new_len[si] = sec_len[si];
        copy_range(sf, df, sec_off[si], sec_len[si]);
        cur_file += sec_len[si];
    }
    const uint64_t s0_off = align_up(cur_file, PAGE_ALIGN);
    if (s0_off > cur_file) std::fwrite(zeros.data(), 1, (size_t)(s0_off - cur_file), df);
    std::string new_man;
    json_dump(man, new_man);
    std::vector<uint8_t> znew = zstd_raw_frame(reinterpret_cast<const uint8_t*>(new_man.data()), new_man.size());
    const uint64_t new_s0_len = align_up(znew.size(), PAGE_ALIGN);
    std::fwrite(znew.data(), 1, znew.size(), df);
    if (new_s0_len > znew.size()) std::fwrite(zeros.data(), 1, (size_t)(new_s0_len - znew.size()), df);
    new_off[0] = s0_off;
    new_len[0] = new_s0_len;

    for (int i = 0; i < 6; ++i) {
        std::memcpy(hdr.data() + 0x20 + 64 * i, &new_off[i], 8);
        std::memcpy(hdr.data() + 0x20 + 64 * i + 8, &new_len[i], 8);
    }
    _fseeki64(df, 0, SEEK_SET);
    std::fwrite(hdr.data(), 1, PAGE_ALIGN, df);
    std::fclose(df);
    std::fclose(sf);
    std::printf("[repack] DONE -> %s (sec0 %zu -> %zu bytes)\n", argv[2], man_raw.size(), new_man.size());
    return 0;
}
