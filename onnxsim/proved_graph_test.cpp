// SPDX-License-Identifier: Apache-2.0
//
// The proved loop trip counts, memory plans and view chains (nfcxx's
// lean/Arith, through proved_arith.h) against the C++ that builds without the
// library use: the same answers on random requests. And both against the plain
// meaning of the request, by running loops and looking for tensors that
// overlap (view_lattice_core_test.cpp has the meaning of chains).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "arena.h"
#include "counted_loop.h"
#include "proved_arith.h"
#include "view_lattice_core.h"

using namespace onnxsim;

namespace {

void Check(bool ok, const std::string& what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  std::exit(1);
}

std::mt19937_64 rng(11);
int Below(int n) { return static_cast<int>(rng() % n); }
std::int64_t Pick(const std::vector<std::int64_t>& from) {
  return from[Below(static_cast<int>(from.size()))];
}

// ---- loops

std::string Number() {
  if (Below(3)) return std::to_string(Below(16) - 6);
  return std::to_string(
      Pick({1 << 20, std::int64_t{1} << 40, -(std::int64_t{1} << 40),
            (std::int64_t{1} << 40) + 1, INT64_MAX, INT64_MIN}));
}

std::string Value(int depth, int carried, bool on_a_pass) {
  const int k = Below(10);
  if (k == 0) return "?" + std::to_string(Below(5));
  if (on_a_pass && k == 1) return "i";
  if (on_a_pass && k < 6) return "c" + std::to_string(Below(carried + 1));
  if (depth == 0 || k < 8) return Number();
  return (Below(2) ? "+ " : "- ") + Value(depth - 1, carried, on_a_pass) + " " +
         Value(depth - 1, carried, on_a_pass);
}

std::string Condition(int carried, bool on_a_pass) {
  const int k = Below(12);
  if (k == 0) return "?7";
  if (k == 1) return "false";
  if (k == 2 || (k < 7 && !on_a_pass)) return "true";
  if (k == 3 && on_a_pass) return "same";
  return (Below(2) ? "< " : "<= ") + Value(2, carried, on_a_pass) + " " +
         Value(2, carried, on_a_pass);
}

// The number of passes by running the loop, unknown values at random; -1 when
// it still runs after `most`.
std::int64_t RunLoop(const std::vector<std::string>& lines, std::int64_t most) {
  const auto split = [](const std::string& s, char at) {
    std::vector<std::string> parts(1);
    for (char c : s)
      if (c == at)
        parts.emplace_back();
      else
        parts.back() += c;
    return parts;
  };
  std::vector<std::uint64_t> carried(lines.size() - 3);
  std::vector<std::string> words;
  std::size_t at = 0;
  std::uint64_t pass = 0;
  auto value = [&](auto&& self) -> std::uint64_t {
    const std::string w = words.at(at++);
    if (w == "+" || w == "-") {
      const std::uint64_t a = self(self), b = self(self);
      return w == "+" ? a + b : a - b;
    }
    if (w == "i") return pass;
    if (w[0] == 'c') {
      const std::size_t j = std::stoul(w.substr(1));
      return j < carried.size() ? carried[j] : rng() % 9;
    }
    if (w[0] == '?') return rng() % 9;
    return static_cast<std::uint64_t>(std::stoll(w));
  };
  const auto holds = [&](const std::string& text, bool before) {
    if (text == "true") return true;
    if (text == "false") return false;
    if (text == "same") return before;
    if (text[0] == '?') return rng() % 2 == 0;
    words = split(text, ' ');
    at = 1;
    const auto a = static_cast<std::int64_t>(value(value));
    const auto b = static_cast<std::int64_t>(value(value));
    return text[1] == '=' ? a <= b : a < b;
  };
  const std::string limit = lines[0].substr(12);
  bool go = holds(lines[1], true);
  for (std::size_t j = 0; j < carried.size(); ++j) {
    words = {split(lines[j + 3], ';')[0]};
    at = 0;
    carried[j] = value(value);
  }
  for (; go &&
         (limit == "-" || static_cast<std::int64_t>(pass) < std::stoll(limit));
       ++pass) {
    if (static_cast<std::int64_t>(pass) == most) return -1;
    go = holds(lines[2], go);
    std::vector<std::uint64_t> next;
    for (std::size_t j = 0; j < carried.size(); ++j) {
      words = split(split(lines[j + 3], ';')[1], ' ');
      at = 0;
      next.push_back(value(value));
    }
    carried = next;
  }
  return static_cast<std::int64_t>(pass);
}

int TestLoops() {
  int known = 0;
  for (int k = 0; k < 40000; ++k) {
    const int carried = Below(3);
    std::vector<std::string> lines{
        "arith trips " + (Below(2) ? std::string("-") : Number()),
        Condition(0, false), Condition(carried, true)};
    for (int j = 0; j < carried; ++j) {
      const std::string itself = "c" + std::to_string(j);
      const std::string next[] = {itself, "+ " + itself + " " + Number(),
                                  "+ " + Number() + " " + itself,
                                  "- " + itself + " " + Number(),
                                  Value(1, carried, true)};
      lines.push_back((Below(9) ? Number() : "?8") + ";" + next[Below(5)]);
    }
    std::string request = lines[0];
    for (std::size_t i = 1; i < lines.size(); ++i) request += "\n" + lines[i];
    const auto proved = CountTrips(request);
    Check(proved == unproved::CountTrips(request), request);
    if (!proved) continue;
    ++known;
    const std::int64_t ran = RunLoop(lines, 3000);
    Check(ran == (*proved > 3000 ? -1 : *proved), "running " + request);
  }
  return known;
}

// ---- memory

int TestArena() {
  int reused = 0;
  for (int k = 0; k < 4000; ++k) {
    std::vector<ArenaTensor> tensors;
    const int n = Below(30);
    for (int i = 0; i < n; ++i) {
      ArenaTensor t;
      t.size = Pick({0, 4, 8, 16, 16, 64, 100, std::int64_t{1} << 33});
      t.first = i - 1;
      t.last = std::min(n, i - 1 + Below(6));
      for (int j = 0; j < i; ++j) {
        if (tensors[j].last != t.first || Below(4) == 0) continue;
        t.donors.push_back(j);
        if (Below(4)) t.size = tensors[j].size;
      }
      tensors.push_back(t);
    }
    const Arena proved = PlaceInArena(tensors);
    const Arena other = unproved::PlaceInArena(tensors);
    const std::string what = "memory plan " + std::to_string(k);
    Check(proved.bytes == other.bytes && proved.offsets == other.offsets, what);
    for (int j = 0; j < n; ++j) {
      const ArenaTensor& b = tensors[j];
      const std::int64_t at = proved.offsets[j];
      Check(at >= 0 && at + b.size <= proved.bytes, what + ": outside");
      for (int i = 0; i < j; ++i) {
        const ArenaTensor& a = tensors[i];
        if (a.last < b.first || b.last < a.first) continue;
        const std::int64_t before = proved.offsets[i];
        if (before + a.size <= at || at + b.size <= before) continue;
        bool donor = false;
        for (std::size_t d : b.donors)
          donor |= d == static_cast<std::size_t>(i);
        Check(donor && a.last == b.first && a.size == b.size && at == before,
              what + ": overlap");
        ++reused;
      }
    }
  }
  return reused;
}

// ---- views

using view_lattice::FoldResult;
using view_lattice::Op;
using view_lattice::Outcome;
using view_lattice::Shape;

// A size as a product of factors; a letter is a symbol.
using Factors = std::vector<std::string>;

SymExpr Size(const Factors& f) {
  SymExpr size(1);
  for (const std::string& x : f)
    size = size * (x[0] >= 'A' ? SymExpr::Symbol(x) : SymExpr(std::stoll(x)));
  return size;
}
Shape Sizes(const std::vector<Factors>& dims) {
  Shape shape;
  for (const Factors& f : dims) shape.push_back(Size(f));
  return shape;
}

std::string Show(const std::vector<Op>& ops, const Shape& in) {
  std::string s = "[";
  const auto shape = [&](const Shape& dims) {
    for (const SymExpr& d : dims) s += d.str() + " ";
  };
  shape(in);
  for (const Op& op : ops) {
    s += "] " + std::to_string(static_cast<int>(op.kind)) + "[";
    for (auto p : op.perm) s += std::to_string(p) + " ";
    for (const auto& a : op.axes)
      s += std::to_string(a.axis) + ":" + std::to_string(a.start) + ":" +
           std::to_string(a.end) + ":" + std::to_string(a.step) + " ";
    shape(op.shape);
  }
  return s + "]";
}

int TestViews() {
  std::map<Outcome, int> seen;
  for (int k = 0; k < 20000; ++k) {
    const bool symbolic = Below(2) != 0;
    std::vector<Factors> dims(1 + Below(4));
    for (Factors& f : dims) {
      const Factors choices[] = {{"2"}, {"3"},      {"2", "2"},
                                 {"5"}, {"2", "3"}, {}};
      f = symbolic && Below(2) ? Factors{std::string(1, 'M' + Below(3))}
                               : choices[Below(6)];
    }
    const Shape in = Sizes(dims);
    std::vector<Op> ops;
    for (int n = 1 + Below(5); n > 0; --n) {
      const int kind = Below(20);
      if (kind < 8) {
        std::vector<std::int64_t> perm(dims.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<Factors> next;
        for (auto p : perm) next.push_back(dims[p]);
        dims = next;
        ops.push_back(Op::Transpose(perm));
      } else if (kind < 16) {
        std::vector<Factors> next(1 + Below(4));
        std::size_t at = 0;
        for (const Factors& f : dims)
          for (const std::string& x : f) {
            while (at + 1 < next.size() && Below(3) == 0) ++at;
            next[at].push_back(x);
          }
        dims = next;
        ops.push_back(Op::Reshape(Sizes(dims)));
      } else if (kind == 16) {
        ops.push_back(Op::Identity());
      } else if (kind == 17) {
        for (Factors& f : dims)
          if (f.empty() && Below(2)) f = {"3"};
        dims.insert(dims.begin(), Factors{"2"});
        ops.push_back(Op::Expand(Sizes(dims)));
      } else {
        std::vector<view_lattice::SliceAxis> axes;
        for (std::size_t a = 0; a < dims.size(); ++a) {
          if (Below(2)) continue;
          const std::int64_t axis = static_cast<std::int64_t>(a);
          const int what = Below(3);
          if (what == 0) axes.push_back({axis, 0, INT64_MAX, 1});
          if (what == 1) axes.push_back({axis, -1, INT64_MIN, -1});
          if (what == 2)
            axes.push_back(
                {axis, Below(9) - 4, Below(12) - 4, Pick({1, 1, 2, -1})});
        }
        ops.push_back(Op::Slice(axes));
        // Its shape is not followed here: a last operator.
        break;
      }
    }
    const std::int64_t most = Below(8) ? 1 << 22 : 10;
    const FoldResult a = view_lattice::FoldChain(ops, in, nullptr, most);
    const FoldResult b =
        view_lattice::unproved::FoldChain(ops, in, nullptr, most);
    const std::string what = Show(ops, in) + " " +
                             view_lattice::OutcomeName(a.outcome) + " " +
                             view_lattice::OutcomeName(b.outcome);
    // The C++ writes every element out after a copy, and gives up when an
    // Expand makes that too many; the proved code does not write them out.
    if (most == 10 && b.outcome == Outcome::kSkipped) continue;
    Check(a.outcome == b.outcome && a.perm == b.perm, what);
    Check(view_lattice::ShapeEq(a.out_shape, b.out_shape), "shape of " + what);
    ++seen[a.outcome];
  }
  for (const Outcome o :
       {Outcome::kIdentity, Outcome::kReshape, Outcome::kTranspose,
        Outcome::kIrreducible, Outcome::kSkipped})
    Check(seen[o] > 50,
          std::string("too few chains are ") + view_lattice::OutcomeName(o));
  return 20000 - seen[Outcome::kSkipped];
}

}  // namespace

int main() {
  Check(ProvedArith("arith add\n1\n1").has_value(), "no proved library");
  const int loops = TestLoops(), reused = TestArena(), views = TestViews();
  Check(loops > 1000 && reused > 1000, "too few answers");
  std::printf(
      "ok: %d loops counted, %d tensors written over others, %d chains\n",
      loops, reused, views);
  return 0;
}
