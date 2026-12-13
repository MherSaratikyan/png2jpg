// png2jpg.cpp - self-contained PNG -> baseline JPEG converter.
// PNG: own zlib/DEFLATE inflater + scanline unfiltering.
// JPEG: RGB->YCbCr, 8x8 2-D DCT-II (the real, even-symmetric cousin of the DFT),
//       quantization, zig-zag, standard Huffman tables, 4:4:4 sampling.
// OpenMP parallelizes pixel conversion and the per-block DCT/quantization;
// entropy coding stays serial (DC prediction and the bitstream are sequential).
//
// Build: g++ -O2 -fopenmp png2jpg.cpp -o png2jpg      |  cl /O2 /openmp:llvm /EHsc png2jpg.cpp
// Usage: png2jpg input.png output.jpg [quality 1-100, default 90]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using u8 = uint8_t;

// ============================================================ DEFLATE (RFC 1951)
struct BitReader {
    const u8* p; size_t n, pos = 0; unsigned buf = 0; int cnt = 0;
    int bit() {
        if (!cnt) {
            if (pos >= n) throw std::runtime_error("inflate: unexpected end of data");
            buf = p[pos++]; cnt = 8;
        }
        int b = buf & 1; buf >>= 1; --cnt; return b;
    }
    int bits(int k) { int v = 0; for (int i = 0; i < k; ++i) v |= bit() << i; return v; }
};

struct Huff { int count[16]; std::vector<int> sym; };

static void buildHuff(Huff& h, const int* lens, int n) {
    std::fill(h.count, h.count + 16, 0);
    h.sym.assign(n, 0);
    for (int i = 0; i < n; ++i) h.count[lens[i]]++;
    h.count[0] = 0;
    int offs[16] = {0};
    for (int i = 1; i < 16; ++i) offs[i] = offs[i - 1] + h.count[i - 1];
    for (int i = 0; i < n; ++i) if (lens[i]) h.sym[offs[lens[i]]++] = i;
}

static int decodeSym(BitReader& br, const Huff& h) {   // canonical Huffman, bit by bit
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; ++len) {
        code |= br.bit();
        int c = h.count[len];
        if (code - c < first) return h.sym[index + (code - first)];
        index += c; first += c; first <<= 1; code <<= 1;
    }
    throw std::runtime_error("inflate: bad Huffman code");
}

static std::vector<u8> inflateZlib(const std::vector<u8>& in) {
    static const int LBASE[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    static const int LEXT[29]  = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    static const int DBASE[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static const int DEXT[30]  = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    static const int ORD[19]   = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

    if (in.size() < 2 || (in[0] & 0x0F) != 8) throw std::runtime_error("zlib: bad header");
    BitReader br{in.data() + 2, in.size() - 2};   // skip CMF/FLG; adler32 trailer ignored
    std::vector<u8> out;
    int last;
    do {
        last = br.bits(1);
        int type = br.bits(2);
        if (type == 0) {                                   // stored block
            br.cnt = 0;                                    // byte-align
            if (br.pos + 4 > br.n) throw std::runtime_error("inflate: truncated stored block");
            size_t len = br.p[br.pos] | (br.p[br.pos + 1] << 8);
            br.pos += 4;
            if (br.pos + len > br.n) throw std::runtime_error("inflate: truncated stored block");
            out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
            br.pos += len;
        } else if (type == 1 || type == 2) {
            Huff lit, dist;
            int lens[320];
            if (type == 1) {                               // fixed Huffman
                int i = 0;
                for (; i < 144; ++i) lens[i] = 8;
                for (; i < 256; ++i) lens[i] = 9;
                for (; i < 280; ++i) lens[i] = 7;
                for (; i < 288; ++i) lens[i] = 8;
                buildHuff(lit, lens, 288);
                for (i = 0; i < 30; ++i) lens[i] = 5;
                buildHuff(dist, lens, 30);
            } else {                                       // dynamic Huffman
                int hlit = br.bits(5) + 257, hdist = br.bits(5) + 1, hclen = br.bits(4) + 4;
                int cl[19] = {0};
                for (int i = 0; i < hclen; ++i) cl[ORD[i]] = br.bits(3);
                Huff ch; buildHuff(ch, cl, 19);
                int i = 0, total = hlit + hdist;
                while (i < total) {
                    int s = decodeSym(br, ch);
                    if (s < 16) { lens[i++] = s; continue; }
                    int rep, val = 0;
                    if (s == 16) {
                        if (!i) throw std::runtime_error("inflate: repeat with no previous length");
                        val = lens[i - 1]; rep = 3 + br.bits(2);
                    } else if (s == 17) rep = 3 + br.bits(3);
                    else rep = 11 + br.bits(7);
                    if (i + rep > total) throw std::runtime_error("inflate: too many lengths");
                    while (rep--) lens[i++] = val;
                }
                buildHuff(lit, lens, hlit);
                buildHuff(dist, lens + hlit, hdist);
            }
            for (;;) {
                int s = decodeSym(br, lit);
                if (s < 256) { out.push_back((u8)s); continue; }
                if (s == 256) break;
                s -= 257;
                if (s >= 29) throw std::runtime_error("inflate: bad length symbol");
                int len = LBASE[s] + br.bits(LEXT[s]);
                int ds = decodeSym(br, dist);
                if (ds >= 30) throw std::runtime_error("inflate: bad distance symbol");
                size_t d = DBASE[ds] + br.bits(DEXT[ds]);
                if (d > out.size()) throw std::runtime_error("inflate: distance too far back");
                size_t from = out.size() - d;
                for (int k = 0; k < len; ++k) { u8 c = out[from + k]; out.push_back(c); }
            }
        } else throw std::runtime_error("inflate: invalid block type");
    } while (!last);
    return out;
}

// ============================================================ PNG decoder
static uint32_t be32(const u8* p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

static std::vector<u8> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    return std::vector<u8>(std::istreambuf_iterator<char>(f), {});
}

// Returns 8-bit RGB; alpha is composited onto white.
static std::vector<u8> decodePNG(const std::vector<u8>& f, int& W, int& H) {
    static const u8 SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (f.size() < 8 || !std::equal(SIG, SIG + 8, f.begin())) throw std::runtime_error("not a PNG file");

    int depth = 0, ct = -1, interlace = 0, palN = 0;
    u8 pal[256][4];
    for (auto& e : pal) { e[0] = e[1] = e[2] = 0; e[3] = 255; }
    std::vector<u8> idat;
    W = H = 0;

    // shortcut: chunk CRCs are not verified; add a CRC-32 check if inputs are untrusted/corrupt-prone.
    size_t p = 8;
    while (p + 8 <= f.size()) {
        uint32_t len = be32(&f[p]);
        std::string type(f.begin() + p + 4, f.begin() + p + 8);
        p += 8;
        if (len > f.size() || p + len + 4 > f.size()) throw std::runtime_error("PNG: truncated chunk");
        const u8* d = f.data() + p;
        if (type == "IHDR") {
            if (len < 13) throw std::runtime_error("PNG: bad IHDR");
            W = (int)be32(d); H = (int)be32(d + 4); depth = d[8]; ct = d[9]; interlace = d[12];
        } else if (type == "PLTE") {
            palN = std::min<int>(256, len / 3);
            for (int i = 0; i < palN; ++i) { pal[i][0] = d[3*i]; pal[i][1] = d[3*i+1]; pal[i][2] = d[3*i+2]; }
        } else if (type == "tRNS" && ct == 3) {
            for (uint32_t i = 0; i < len && i < 256; ++i) pal[i][3] = d[i];
        } else if (type == "IDAT") {
            idat.insert(idat.end(), d, d + len);
        } else if (type == "IEND") break;
        p += len + 4;   // data + CRC
    }

    if (W <= 0 || H <= 0 || W > 65535 || H > 65535) throw std::runtime_error("PNG: size unsupported (JPEG max 65535)");
    // shortcut: Adam7 interlaced PNGs are rejected; add the 7-pass deinterlace if you need them.
    if (interlace) throw std::runtime_error("PNG: interlaced images not supported");
    int ch;
    switch (ct) {
        case 0: ch = 1; break;  case 2: ch = 3; break;  case 3: ch = 1; break;
        case 4: ch = 2; break;  case 6: ch = 4; break;
        default: throw std::runtime_error("PNG: bad color type");
    }
    bool okDepth = (ct == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) ||
                   (ct == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) ||
                   ((ct == 2 || ct == 4 || ct == 6) && (depth == 8 || depth == 16));
    if (!okDepth) throw std::runtime_error("PNG: bad bit depth for color type");

    std::vector<u8> raw = inflateZlib(idat);
    size_t stride = ((size_t)W * ch * depth + 7) / 8;
    int bpp = std::max(1, ch * depth / 8);
    if (raw.size() < (stride + 1) * H) throw std::runtime_error("PNG: not enough image data");

    // Unfilter: serial, each row depends on the previous one.
    std::vector<u8> img(stride * H);
    std::vector<u8> zero(stride, 0);
    for (int y = 0; y < H; ++y) {
        const u8* src = &raw[(stride + 1) * y];
        int ft = *src++;
        u8* cur = &img[stride * y];
        const u8* prev = y ? &img[stride * (y - 1)] : zero.data();
        for (size_t x = 0; x < stride; ++x) {
            int a = x >= (size_t)bpp ? cur[x - bpp] : 0;
            int b = prev[x];
            int c = x >= (size_t)bpp ? prev[x - bpp] : 0;
            int v = src[x];
            switch (ft) {
                case 0: break;
                case 1: v += a; break;
                case 2: v += b; break;
                case 3: v += (a + b) >> 1; break;
                case 4: {
                    int pp = a + b - c, pa = std::abs(pp - a), pb = std::abs(pp - b), pc = std::abs(pp - c);
                    v += (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                    break;
                }
                default: throw std::runtime_error("PNG: bad filter type");
            }
            cur[x] = (u8)v;
        }
    }

    // Samples -> RGB: rows are independent, so parallelize.
    std::vector<u8> rgb((size_t)W * H * 3);
    const int maxv = (1 << depth) - 1;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const u8* row = &img[stride * y];
        auto sample = [&](int i) -> int {
            if (depth == 8) return row[i];
            if (depth == 16) return row[2 * i];            // keep the high byte
            int bp = i * depth;
            return (row[bp >> 3] >> (8 - depth - (bp & 7))) & maxv;
        };
        for (int x = 0; x < W; ++x) {
            int r, g, b, a = 255;
            switch (ct) {
                case 0: r = g = b = depth < 8 ? sample(x) * 255 / maxv : sample(x); break;
                case 2: r = sample(3*x); g = sample(3*x+1); b = sample(3*x+2); break;
                case 3: { int k = sample(x); const u8* e = pal[k < palN ? k : 0];
                          r = e[0]; g = e[1]; b = e[2]; a = e[3]; break; }
                case 4: r = g = b = sample(2*x); a = sample(2*x+1); break;
                default: r = sample(4*x); g = sample(4*x+1); b = sample(4*x+2); a = sample(4*x+3); break;
            }
            u8* o = &rgb[((size_t)y * W + x) * 3];
            o[0] = (u8)((r * a + 255 * (255 - a) + 127) / 255);
            o[1] = (u8)((g * a + 255 * (255 - a) + 127) / 255);
            o[2] = (u8)((b * a + 255 * (255 - a) + 127) / 255);
        }
    }
    return rgb;
}

// ============================================================ JPEG encoder
static const int ZZ[64] = {
     0, 1, 8,16, 9, 2, 3,10,17,24,32,25,18,11, 4, 5,12,19,26,33,40,48,41,34,27,20,13, 6, 7,14,21,28,
    35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63};

static const int QLUM[64] = {
    16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55, 14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
    18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92, 49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99};
static const int QCHR[64] = {
    17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99, 24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99};

static const u8 DC_LUM_BITS[16] = {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
static const u8 DC_CHR_BITS[16] = {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
static const u8 DC_VALS[12]     = {0,1,2,3,4,5,6,7,8,9,10,11};
static const u8 AC_LUM_BITS[16] = {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d};
static const u8 AC_LUM_VALS[162] = {
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,
    0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
    0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,
    0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,
    0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
    0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa};
static const u8 AC_CHR_BITS[16] = {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77};
static const u8 AC_CHR_VALS[162] = {
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,
    0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
    0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,
    0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,
    0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
    0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa};

struct HuffCode { uint16_t code[256] = {0}; u8 size[256] = {0}; };

static HuffCode makeHuffCode(const u8* bits, const u8* vals) {
    HuffCode t; int code = 0, k = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int i = 0; i < bits[len - 1]; ++i, ++k, ++code) { t.code[vals[k]] = (uint16_t)code; t.size[vals[k]] = (u8)len; }
        code <<= 1;
    }
    return t;
}

// Orthonormal 8-point DCT-II basis: C[u][x] = c(u)/2 * cos((2x+1)u*pi/16), c(0)=1/sqrt2.
// (DCT-II == real part of a 16-point DFT of the mirrored block, up to a phase twiddle;
//  for N=8 the direct separable form is as fast as an FFT and much simpler.)
static float DCTM[8][8];
static void initDCT() {
    const double PI = 3.14159265358979323846;
    for (int u = 0; u < 8; ++u)
        for (int x = 0; x < 8; ++x)
            DCTM[u][x] = (float)((u == 0 ? std::sqrt(0.125) : 0.5) * std::cos((2 * x + 1) * u * PI / 16.0));
}

// 2-D DCT as two 1-D passes (rows then columns), then quantize into zig-zag order.
static void dctQuantize(const float* in, const float* q, int16_t* outZZ) {
    float tmp[64], F[64];
    for (int y = 0; y < 8; ++y)
        for (int u = 0; u < 8; ++u) {
            float s = 0.f;
            for (int x = 0; x < 8; ++x) s += DCTM[u][x] * in[y * 8 + x];
            tmp[y * 8 + u] = s;
        }
    for (int v = 0; v < 8; ++v)
        for (int u = 0; u < 8; ++u) {
            float s = 0.f;
            for (int y = 0; y < 8; ++y) s += DCTM[v][y] * tmp[y * 8 + u];
            F[v * 8 + u] = s;
        }
    for (int k = 0; k < 64; ++k) {
        int n = ZZ[k];
        long c = std::lround(F[n] / q[n]);
        outZZ[k] = (int16_t)std::max(-1023L, std::min(1023L, c));   // keep AC within 10-bit category
    }
}

struct BitWriter {
    std::vector<u8>& out; unsigned buf = 0; int cnt = 0;
    void put(unsigned code, int size) {
        for (int i = size - 1; i >= 0; --i) {
            buf = (buf << 1) | ((code >> i) & 1);
            if (++cnt == 8) { out.push_back((u8)buf); if (buf == 0xFF) out.push_back(0); buf = 0; cnt = 0; }
        }
    }
    void flush() { while (cnt) put(1, 1); }   // pad last byte with 1-bits
};

static int bitLen(int v) { v = std::abs(v); int n = 0; while (v) { ++n; v >>= 1; } return n; }
static unsigned magBits(int v, int n) { return (unsigned)(v < 0 ? v + (1 << n) - 1 : v); }

static void encodeBlock(BitWriter& bw, const int16_t* zz, int& prevDC, const HuffCode& dc, const HuffCode& ac) {
    int diff = zz[0] - prevDC; prevDC = zz[0];
    int n = bitLen(diff);
    bw.put(dc.code[n], dc.size[n]);
    if (n) bw.put(magBits(diff, n), n);
    int run = 0;
    for (int k = 1; k < 64; ++k) {
        if (!zz[k]) { ++run; continue; }
        while (run > 15) { bw.put(ac.code[0xF0], ac.size[0xF0]); run -= 16; }   // ZRL
        n = bitLen(zz[k]);
        int sym = (run << 4) | n;
        bw.put(ac.code[sym], ac.size[sym]);
        bw.put(magBits(zz[k], n), n);
        run = 0;
    }
    if (run) bw.put(ac.code[0x00], ac.size[0x00]);                             // EOB
}

static void put16(std::vector<u8>& o, int v) { o.push_back((u8)(v >> 8)); o.push_back((u8)v); }

static void writeDHT(std::vector<u8>& o, int classId, const u8* bits, const u8* vals, int n) {
    o.push_back(0xFF); o.push_back(0xC4); put16(o, 2 + 1 + 16 + n);
    o.push_back((u8)classId);
    o.insert(o.end(), bits, bits + 16);
    o.insert(o.end(), vals, vals + n);
}

static std::vector<u8> encodeJPEG(const std::vector<u8>& rgb, int W, int H, int quality) {
    quality = std::max(1, std::min(100, quality));
    int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;   // libjpeg's quality curve
    int qY[64], qC[64]; float fY[64], fC[64];
    for (int i = 0; i < 64; ++i) {
        qY[i] = std::max(1, std::min(255, (QLUM[i] * scale + 50) / 100));
        qC[i] = std::max(1, std::min(255, (QCHR[i] * scale + 50) / 100));
        fY[i] = (float)qY[i]; fC[i] = (float)qC[i];
    }

    // --- parallel stage: color conversion + DCT + quantization per 8x8 block
    const int bw = (W + 7) / 8, bh = (H + 7) / 8;
    std::vector<int16_t> coef((size_t)bw * bh * 192);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int by = 0; by < bh; ++by)
        for (int bx = 0; bx < bw; ++bx) {
            float Y[64], Cb[64], Cr[64];
            for (int j = 0; j < 8; ++j)
                for (int i = 0; i < 8; ++i) {
                    int x = std::min(bx * 8 + i, W - 1), y = std::min(by * 8 + j, H - 1);   // replicate edges
                    const u8* px = &rgb[((size_t)y * W + x) * 3];
                    float r = px[0], g = px[1], b = px[2];
                    Y [j * 8 + i] =  0.299f    * r + 0.587f    * g + 0.114f    * b - 128.f;   // level shift
                    Cb[j * 8 + i] = -0.168736f * r - 0.331264f * g + 0.5f      * b;           // +128 -128
                    Cr[j * 8 + i] =  0.5f      * r - 0.418688f * g - 0.081312f * b;
                }
            int16_t* o = &coef[((size_t)by * bw + bx) * 192];
            dctQuantize(Y, fY, o);
            dctQuantize(Cb, fC, o + 64);
            dctQuantize(Cr, fC, o + 128);
        }

    // --- headers
    std::vector<u8> out;
    out.reserve(rgb.size() / 4);
    out.insert(out.end(), {0xFF, 0xD8});                                                // SOI
    out.insert(out.end(), {0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0}); // APP0
    out.insert(out.end(), {0xFF, 0xDB}); put16(out, 2 + 2 * 65);                        // DQT
    out.push_back(0); for (int k = 0; k < 64; ++k) out.push_back((u8)qY[ZZ[k]]);
    out.push_back(1); for (int k = 0; k < 64; ++k) out.push_back((u8)qC[ZZ[k]]);
    out.insert(out.end(), {0xFF, 0xC0}); put16(out, 17); out.push_back(8);               // SOF0
    put16(out, H); put16(out, W); out.push_back(3);
    out.insert(out.end(), {1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1});                         // 4:4:4
    writeDHT(out, 0x00, DC_LUM_BITS, DC_VALS, 12);
    writeDHT(out, 0x10, AC_LUM_BITS, AC_LUM_VALS, 162);
    writeDHT(out, 0x01, DC_CHR_BITS, DC_VALS, 12);
    writeDHT(out, 0x11, AC_CHR_BITS, AC_CHR_VALS, 162);
    out.insert(out.end(), {0xFF, 0xDA, 0, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0});  // SOS

    // --- serial stage: entropy coding (DC prediction chains across blocks)
    const HuffCode dcL = makeHuffCode(DC_LUM_BITS, DC_VALS), acL = makeHuffCode(AC_LUM_BITS, AC_LUM_VALS);
    const HuffCode dcC = makeHuffCode(DC_CHR_BITS, DC_VALS), acC = makeHuffCode(AC_CHR_BITS, AC_CHR_VALS);
    BitWriter bwr{out};
    int prev[3] = {0, 0, 0};
    for (size_t b = 0; b < (size_t)bw * bh; ++b) {
        const int16_t* o = &coef[b * 192];
        encodeBlock(bwr, o,       prev[0], dcL, acL);
        encodeBlock(bwr, o + 64,  prev[1], dcC, acC);
        encodeBlock(bwr, o + 128, prev[2], dcC, acC);
    }
    bwr.flush();
    out.insert(out.end(), {0xFF, 0xD9});                                                // EOI
    return out;
}

// ============================================================ main
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s input.png output.jpg [quality 1-100]\n", argv[0]); return 1; }
    int quality = argc > 3 ? std::atoi(argv[3]) : 90;
    try {
        initDCT();
#ifdef _OPENMP
        double t0 = omp_get_wtime();
#endif
        int W, H;
        std::vector<u8> rgb = decodePNG(readFile(argv[1]), W, H);
        std::vector<u8> jpg = encodeJPEG(rgb, W, H, quality);
        std::ofstream f(argv[2], std::ios::binary);
        if (!f.write((const char*)jpg.data(), (std::streamsize)jpg.size()))
            throw std::runtime_error(std::string("cannot write ") + argv[2]);
        std::printf("%s: %dx%d -> %s (%zu bytes, quality %d)\n", argv[1], W, H, argv[2], jpg.size(), quality);
#ifdef _OPENMP
        std::printf("threads: %d, time: %.3f s\n", omp_get_max_threads(), omp_get_wtime() - t0);
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
