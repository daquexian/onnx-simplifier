// SPDX-License-Identifier: Apache-2.0
//
// The proved arithmetic (nfcxx's lean/Arith, through proved_arith.h) against
// the C++ that builds without the library use: the same answers on random
// polynomials, and both refuse what does not fit 64 bits.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "proved_arith.h"
#include "sym_expr.h"

using onnxsim::SymExpr;

namespace {

void Check(bool ok, const std::string& what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  std::exit(1);
}

std::mt19937_64 rng(7);
int Below(int n) { return static_cast<int>(rng() % n); }

SymExpr Random(int max_terms) {
  static const char* names[] = {"N", "batch", "seq", "seq_1"};
  static const std::int64_t sizes[] = {1, 1, 2, 3, 8, 512, 1000003};
  std::map<SymExpr::Monomial, std::int64_t> terms;
  for (int t = Below(max_terms + 1); t > 0; --t) {
    SymExpr::Monomial mono;
    for (int k = Below(4); k > 0; --k) mono.push_back(names[Below(4)]);
    std::sort(mono.begin(), mono.end());
    terms[mono] = (Below(3) ? 1 : -1) * sizes[Below(7)];
  }
  return SymExpr::FromTerms(terms);
}

template <typename T>
std::string Show(const std::optional<T>& v) {
  if (!v) return "unknown";
  if constexpr (std::is_same_v<T, SymExpr>)
    return v->str();
  else
    return std::to_string(*v);
}

template <typename F>
bool Overflows(const F& f) {
  try {
    f();
  } catch (const std::overflow_error&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  namespace un = onnxsim::unproved;
  Check(onnxsim::ProvedArith("arith add\n1 0\n2 0") == "3 0",
        "this build has no proved library");
  Check(onnxsim::MaxSafeInt32Depth() == 66311, "MaxSafeInt32Depth");

  int divided = 0, ordered = 0;
  for (int i = 0; i < 20000; ++i) {
    const SymExpr a = Random(4), b = Random(4), d = Random(1);
    const std::string at = " of " + a.str() + " and " + b.str();
    Check((a + b).terms() == un::Add(a, b).terms(), "sum" + at);
    Check((a - b).terms() == un::Sub(a, b).terms(), "difference" + at);
    Check((a * b).terms() == un::Mul(a, b).terms(), "product" + at);
    const SymExpr num = Below(2) ? a * d : a;
    const auto q = onnxsim::TryExactDivide(num, d);
    Check(Show(q) == Show(un::Divide(num, d)),
          "quotient of " + num.str() + " by " + d.str());
    divided += q.has_value();
    Check(Show(onnxsim::TryEqual(a, b)) == Show(un::Equal(a, b)),
          "equality" + at);
    const auto c = onnxsim::TryCompare(a, b);
    Check(Show(c) == Show(un::Compare(a, b)), "order" + at);
    ordered += c.has_value();
    Check(onnxsim::ProvablyNonNegative(a) == un::NonNegative(a), "sign" + at);
  }
  Check(divided > 1000 && ordered > 1000, "too few cases with an answer");

  const SymExpr n = SymExpr::Symbol("N");
  const SymExpr big(std::numeric_limits<std::int64_t>::max());
  Check(Overflows([&] { return big * n + n; }), "max*N + N fits?");
  Check(Overflows([&] { return (big * n) * SymExpr(2); }), "2*max*N fits?");
  Check(Overflows([&] { return big + SymExpr(1); }), "max + 1 fits?");
  Check(Overflows([&] { return big * SymExpr(-3); }), "max * -3 fits?");
  Check((big * n - big * n).is_zero(), "max*N - max*N");
  // The difference has a coefficient beyond 64 bits; the library has integers
  // of any size, so it can tell.
  const auto below = onnxsim::TryCompare(SymExpr(-2) * n, big * n);
  Check(below && *below < 0, "order past 64 bits");
  Check((n + n).str() == "2*N", "a call after a refused one");
  std::puts("the proved arithmetic agrees with the C++ on 20000 pairs");
}
