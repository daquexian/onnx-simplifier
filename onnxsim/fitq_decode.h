// Decodes the trellis codes of the FITQ 2.0 weight format
// (https://github.com/Morrowmake/fitq, FORMAT.md sections 2 and 3, CC BY 4.0,
// Copyright 2026 Morrowmake). Shared by ported_fitq.cpp, which reads
// checkpoints, and fitq_ort_kernels.cpp, the ONNX Runtime plugin.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace onnxsim::fitq {

enum class Family { kV16Lin, kV16Tern, kU4V8, kQ2, kQ3, kQ4 };

struct Code {
  const char* op_name;
  Family family;
  int values_per_step;  // V
  int window;           // L: bits of coarse state each step reads
  int coarse_bits;      // kS_c: new coarse bits per step
  int fine_bits;        // f_bits: extra bits per weight
  uint32_t scale;       // sc
  uint32_t delta;
  float centre;
};

inline constexpr std::array<Code, 15> kCodes = {{
    {"TrellisDecode_fq0p5", Family::kV16Lin, 16, 32, 8, 0, 1, 0, 1.5f},
    {"TrellisDecode_fq0p75", Family::kV16Tern, 16, 32, 12, 0, 1, 0, 1.0f},
    {"TrellisDecode_fq1", Family::kU4V8, 8, 32, 8, 0, 1, 0, 7.5f},
    {"TrellisDecode_fq1p25", Family::kQ2, 8, 32, 10, 0, 1, 0, 15.0f},
    {"TrellisDecode_fq1p5", Family::kQ2, 8, 32, 12, 0, 1, 0, 15.0f},
    {"TrellisDecode_fq1p75", Family::kQ2, 4, 32, 7, 0, 1, 0, 15.0f},
    {"TrellisDecode_fq2", Family::kQ3, 4, 32, 8, 0, 1, 0, 22.5f},
    {"TrellisDecode_fq2p5", Family::kQ3, 4, 32, 10, 0, 1, 0, 22.5f},
    {"TrellisDecode_fq3", Family::kQ2, 4, 32, 8, 1, 1, 8, 19.0f},
    {"TrellisDecode_fq3p5", Family::kQ2, 4, 24, 6, 2, 1, 4, 21.0f},
    {"TrellisDecode_fq4", Family::kQ3, 4, 32, 8, 2, 1, 4, 28.5f},
    {"TrellisDecode_fq4p5", Family::kQ3, 4, 32, 10, 2, 1, 4, 28.5f},
    {"TrellisDecode_fq5", Family::kQ3, 4, 32, 8, 3, 4, 7, 114.5f},
    {"TrellisDecode_fq5p5", Family::kQ3, 4, 24, 6, 4, 3, 4, 97.5f},
    {"TrellisDecode_fq6", Family::kQ4, 4, 32, 8, 4, 3, 4, 120.0f},
}};

inline constexpr int kTileSide = 16;
inline constexpr int kTileValues = kTileSide * kTileSide;

constexpr int CoarseWords(const Code& code) {
  return kTileValues / code.values_per_step * code.coarse_bits / 32;
}

constexpr int TileWords(const Code& code) {
  return CoarseWords(code) + kTileValues * code.fine_bits / 32;
}

// Low plus high nibble of each byte.
constexpr uint32_t NibbleSum(uint32_t x) {
  return x - 15 * ((x >> 4) & 0x0F0F0F0F);
}

// The four fine values of step `t`, one per byte.
template <int kBits>
constexpr uint32_t FineLanes(const uint32_t* fine, int t) {
  if constexpr (kBits == 3) {
    const uint32_t* u = fine + 3 * (t >> 3);
    const int s = t & 7;
    if (s < 6) return (u[s >> 1] >> (3 * (s & 1))) & 0x07070707;
    if (s == 6) return ((u[0] >> 6) & 0x03030303) | ((u[1] >> 4) & 0x04040404);
    return ((u[1] >> 7) & 0x01010101) | ((u[2] >> 5) & 0x06060606);
  } else {
    constexpr int kPerWord = 8 / kBits;
    constexpr uint32_t kMask = ((1u << kBits) - 1) * 0x01010101u;
    return (fine[t / kPerWord] >> (kBits * (t % kPerWord))) & kMask;
  }
}

// The `window` bits of coarse state that end with step `t`'s own, read
// MSB-first from a ring of `ring_bits` bits.
constexpr uint32_t StepState(const Code& code, const uint32_t* ring,
                             int ring_bits, int t) {
  const int start =
      ((t + 1) * code.coarse_bits - code.window + ring_bits) % ring_bits;
  if (ring_bits % 32 == 0) {
    const int word = start / 32;
    const uint64_t pair = (static_cast<uint64_t>(ring[word]) << 32) |
                          ring[(word + 1) % (ring_bits / 32)];
    return static_cast<uint32_t>(pair >> (64 - code.window - start % 32)) &
           static_cast<uint32_t>((uint64_t{1} << code.window) - 1);
  }
  // A short table ring can end inside a word, so it does not wrap at a word
  // boundary.
  uint32_t state = 0;
  for (int i = 0; i < code.window; ++i) {
    const int bit = (start + i) % ring_bits;
    state = (state << 1) | ((ring[bit / 32] >> (31 - bit % 32)) & 1);
  }
  return state;
}

// Weights 4 * quad to 4 * quad + 3 of step `t`, as the bytes of a word. No
// value exceeds 240, so the bytes never carry into each other.
template <size_t kIndex>
constexpr uint32_t DecodeQuad(uint32_t state, const uint32_t* fine, int t,
                              int quad) {
  constexpr Code kCode = kCodes[kIndex];
  constexpr uint32_t kK0[4] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423};
  constexpr uint32_t kK1[4] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37};
  constexpr uint32_t kNibbles = 0x0F0F0F0F;
  constexpr uint32_t kCrumbs = 0x03030303;
  const uint32_t a = state * kK0[t & 3];
  const uint32_t b = state * kK1[t & 3];
  uint32_t value = 0;
  if constexpr (kCode.family == Family::kV16Lin) {
    value = (a >> (2 * quad)) & kCrumbs;
  } else if constexpr (kCode.family == Family::kV16Tern) {
    value = ((a - ((a >> 1) & 0x55555555)) >> (2 * quad)) & kCrumbs;
  } else if constexpr (kCode.family == Family::kU4V8) {
    value = (a >> (4 * quad)) & kNibbles;
  } else if constexpr (kCode.family == Family::kQ2) {
    value = NibbleSum(quad == 0 ? a : b);
  } else if constexpr (kCode.family == Family::kQ3) {
    value = NibbleSum(a) + (b & kNibbles);
  } else {
    value = NibbleSum(a) + NibbleSum(b);
  }
  if constexpr (kCode.fine_bits > 0) {
    value =
        kCode.scale * value + kCode.delta * FineLanes<kCode.fine_bits>(fine, t);
  }
  return value;
}

// Decodes one 16x16 tile of code kCodes[kIndex] from its TileWords() words to
// row-major bytes, `row_stride` apart.
template <size_t kIndex>
void DecodeTile(const uint32_t* words, uint8_t* out, size_t row_stride) {
  constexpr Code kCode = kCodes[kIndex];
  constexpr int kSteps = kTileValues / kCode.values_per_step;
  constexpr int kQuads = kCode.values_per_step / 4;
  constexpr int kWords = CoarseWords(kCode);
  for (int t = 0; t < kSteps; ++t) {
    const uint32_t state = StepState(kCode, words, 32 * kWords, t);
    for (int q = 0; q < kQuads; ++q) {
      const uint32_t value = DecodeQuad<kIndex>(state, words + kWords, t, q);
      const int position = t * kCode.values_per_step + 4 * q;
      uint8_t* lanes =
          out + position / kTileSide * row_stride + position % kTileSide;
      for (int e = 0; e < 4; ++e) {
        lanes[e] = static_cast<uint8_t>(value >> (8 * e));
      }
    }
  }
}

// How many words `values` consecutive table values take: the coarse ring, then
// the fine bits.
constexpr int RingCoarseWords(const Code& code, int values) {
  return (values / code.values_per_step * code.coarse_bits + 31) / 32;
}

constexpr int RingWords(const Code& code, int values) {
  return RingCoarseWords(code, values) + (values * code.fine_bits + 31) / 32;
}

// Decodes `values` consecutive table values, a ring of their own.
template <size_t kIndex>
void DecodeRing(const uint32_t* words, int values, uint8_t* out) {
  constexpr Code kCode = kCodes[kIndex];
  const int steps = values / kCode.values_per_step;
  const uint32_t* fine = words + RingCoarseWords(kCode, values);
  for (int t = 0; t < steps; ++t) {
    const uint32_t state =
        StepState(kCode, words, steps * kCode.coarse_bits, t);
    for (int q = 0; q < kCode.values_per_step / 4; ++q) {
      const uint32_t value = DecodeQuad<kIndex>(state, fine, t, q);
      for (int e = 0; e < 4; ++e) {
        *out++ = static_cast<uint8_t>(value >> (8 * e));
      }
    }
  }
}

// Decodes a matrix of `tile_rows` x `tile_cols` tiles. The words are stored
// input-major, [tile_cols, tile_rows, TileWords()]; `out` is the row-major
// [16 * tile_rows, 16 * tile_cols] matrix.
template <size_t kIndex>
void DecodeMatrix(const uint32_t* streams, int64_t tile_rows, int64_t tile_cols,
                  uint8_t* out) {
  constexpr int kWords = TileWords(kCodes[kIndex]);
  const size_t row_stride = static_cast<size_t>(tile_cols) * kTileSide;
  for (int64_t row = 0; row < tile_rows; ++row) {
    for (int64_t col = 0; col < tile_cols; ++col) {
      DecodeTile<kIndex>(streams + (col * tile_rows + row) * kWords,
                         out + row * kTileSide * row_stride + col * kTileSide,
                         row_stride);
    }
  }
}

}  // namespace onnxsim::fitq
