#include "sym_expr.h"

#include <charconv>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "proved_arith.h"

namespace onnxsim {
namespace {

using Monomial = SymExpr::Monomial;

std::int64_t gcd_i(std::int64_t a, std::int64_t b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  while (b != 0) {
    std::int64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// Per-symbol powers of a monomial: {"batch","seq","seq"} -> {batch:1, seq:2}.
std::map<std::string, std::size_t> powers_of(const Monomial& mono) {
  std::map<std::string, std::size_t> c;
  for (const std::string& s : mono) ++c[s];
  return c;
}

// "batch*seq**2" for {"batch","seq","seq"}; "" for the empty (constant) mono.
std::string monomial_str(const Monomial& mono) {
  std::string out;
  for (std::size_t i = 0; i < mono.size();) {
    std::size_t j = i;
    while (j < mono.size() && mono[j] == mono[i]) ++j;
    const std::size_t power = j - i;
    if (!out.empty()) out += "*";
    out += mono[i];
    if (power > 1) out += "**" + std::to_string(power);
    i = j;
  }
  return out;
}

// One term rendered without its sign: "512*batch", "batch", "42".
std::string term_str(const Monomial& mono, std::int64_t coeff) {
  const std::string ms = monomial_str(mono);
  if (ms.empty()) return std::to_string(coeff);  // constant term
  if (coeff == 1) return ms;
  return std::to_string(coeff) + "*" + ms;
}

// Readable term order: higher total degree first, then lexicographic. This puts
// the leading term first and the constant last, as sympy's str printer does.
std::vector<std::pair<Monomial, std::int64_t>> ordered(
    const std::map<Monomial, std::int64_t>& terms) {
  std::vector<std::pair<Monomial, std::int64_t>> v(terms.begin(), terms.end());
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
    if (a.first.size() != b.first.size())
      return a.first.size() > b.first.size();
    return a.first < b.first;
  });
  return v;
}

std::string join_terms(const std::map<Monomial, std::int64_t>& terms) {
  const auto v = ordered(terms);
  if (v.empty()) return "0";
  std::string out = term_str(v[0].first, v[0].second);  // keeps its own sign
  for (std::size_t i = 1; i < v.size(); ++i) {
    const std::int64_t c = v[i].second;
    out += (c < 0) ? " - " : " + ";
    out += term_str(v[i].first, c < 0 ? -c : c);
  }
  return out;
}

// The largest factor common to a set of expressions: gcd of every coefficient,
// and the minimum power of each symbol present in *every* term.
struct CommonFactor {
  std::int64_t content = 0;  // gcd of |coeff|; 0 only if there are no terms
  std::map<std::string, std::size_t> monomial;
};

CommonFactor common_factor(std::initializer_list<const SymExpr*> exprs) {
  CommonFactor cf;
  bool first = true;
  for (const SymExpr* e : exprs) {
    for (const auto& [mono, coeff] : e->terms()) {
      cf.content = gcd_i(cf.content, coeff);
      const auto p = powers_of(mono);
      if (first) {
        cf.monomial = p;
        first = false;
      } else {
        for (auto it = cf.monomial.begin(); it != cf.monomial.end();) {
          const auto f = p.find(it->first);
          const std::size_t here = (f == p.end()) ? 0 : f->second;
          it->second = std::min(it->second, here);
          if (it->second == 0)
            it = cf.monomial.erase(it);
          else
            ++it;
        }
      }
    }
  }
  return cf;
}

// The common factor as a polynomial of one term.
SymExpr factor_expr(const CommonFactor& cf) {
  Monomial mono;
  for (const auto& [name, power] : cf.monomial)
    mono.insert(mono.end(), power, name);
  return SymExpr::FromTerms({{mono, cf.content == 0 ? 1 : cf.content}});
}

// e divided by the common factor. Every term of e is divisible by it (that is
// what "common" means), so this is exact.
SymExpr divide_by(const SymExpr& e, const CommonFactor& cf) {
  return TryExactDivide(e, factor_expr(cf)).value();
}

std::string factor_str(const CommonFactor& cf) {
  const SymExpr f = factor_expr(cf);
  return term_str(f.terms().begin()->first, f.terms().begin()->second);
}

// Wrap a sum in parentheses so it composes safely into a larger product/ratio.
std::string wrap(const SymExpr& e) {
  const std::string s = e.str();
  return e.terms().size() > 1 ? "(" + s + ")" : s;
}

}  // namespace

namespace {

using Terms = std::map<Monomial, std::int64_t>;

[[noreturn]] void Overflow() {
  throw std::overflow_error(
      "symbolic arithmetic: a coefficient does not fit 64 bits");
}

std::int64_t CheckedAdd(std::int64_t a, std::int64_t b) {
  using L = std::numeric_limits<std::int64_t>;
  if (b > 0 ? a > L::max() - b : a < L::min() - b) Overflow();
  return a + b;
}

std::int64_t CheckedMul(std::int64_t a, std::int64_t b) {
  using L = std::numeric_limits<std::int64_t>;
  if (a == 0 || b == 0) return 0;
  // Kept to one sign: a, b < 0 means a*b > max iff a < max / b.
  if (a > 0 ? (b > 0 ? a > L::max() / b : b < L::min() / a)
            : (b > 0 ? a < L::min() / b : a < L::max() / b))
    Overflow();
  return a * b;
}

bool IsOne(const SymExpr& e) { return !e.is_symbolic() && e.to_int() == 1; }

// ---- Requests to the proved library (nfcxx's lean/Arith/Text.lean) --------

// The symbols of two operands, numbered in the order of their names: the
// library's order of monomials is then the order of Terms.
class Symbols {
 public:
  Symbols(const SymExpr& a, const SymExpr& b) {
    for (const SymExpr* e : {&a, &b})
      for (const auto& [mono, coeff] : e->terms())
        for (const std::string& s : mono) ids_.emplace(s, 0);
    for (auto& [name, id] : ids_) {
      id = names_.size();
      names_.push_back(&name);
    }
  }

  void Write(const SymExpr& e, std::string* out) const {
    bool first = true;
    for (const auto& [mono, coeff] : e.terms()) {
      if (!first) *out += ',';
      first = false;
      *out += std::to_string(coeff);
      for (const std::string& s : mono)
        *out += ' ' + std::to_string(ids_.at(s));
    }
  }

  SymExpr Read(const std::string& text) const {
    Terms terms;
    const char* p = text.data();
    const char* const end = p + text.size();
    while (p < end) {
      std::int64_t coeff = 0;
      auto r = std::from_chars(p, end, coeff);
      bool ok = r.ec == std::errc();
      p = r.ptr;
      Monomial mono;
      while (ok && p < end && *p == ' ') {
        std::size_t id = 0;
        r = std::from_chars(p + 1, end, id);
        ok = r.ec == std::errc() && id < names_.size();
        p = r.ptr;
        if (ok) mono.push_back(*names_[id]);
      }
      if (ok && p < end) ok = *p++ == ',';
      const std::size_t before = terms.size();
      if (ok) terms.emplace_hint(terms.end(), std::move(mono), coeff);
      if (!ok || terms.size() == before)
        throw std::runtime_error(
            "unexpected answer from the proved "
            "arithmetic: " +
            text);
    }
    return SymExpr::FromTerms(std::move(terms));
  }

 private:
  std::map<std::string, std::size_t> ids_;
  std::vector<const std::string*> names_;
};

std::optional<std::string> Ask(const char* op, const Symbols& symbols,
                               const SymExpr& a, const SymExpr* b) {
  std::string request = std::string("arith ") + op + "\n";
  symbols.Write(a, &request);
  if (b != nullptr) {
    request += '\n';
    symbols.Write(*b, &request);
  }
  return ProvedArith(request);
}

// A question that may stay unanswered does when the numbers get too big.
template <typename F>
auto OrUnknown(const F& f) -> decltype(f()) {
  try {
    return f();
  } catch (const std::overflow_error&) {
    return {};
  }
}

std::optional<SymExpr> AskPoly(const char* op, const SymExpr& a,
                               const SymExpr& b) {
  const Symbols symbols(a, b);
  const auto answer = Ask(op, symbols, a, &b);
  if (!answer) return std::nullopt;
  return symbols.Read(*answer);
}

}  // namespace

// Two plain numbers, and the neutral operands every running sum and product
// starts from, are machine arithmetic; the rest goes to the library.

SymExpr operator+(const SymExpr& a, const SymExpr& b) {
  if (a.is_zero()) return b;
  if (b.is_zero()) return a;
  if (!a.is_symbolic() && !b.is_symbolic())
    return SymExpr(CheckedAdd(a.to_int(), b.to_int()));
  if (auto r = AskPoly("add", a, b)) return *std::move(r);
  return unproved::Add(a, b);
}

SymExpr operator-(const SymExpr& a, const SymExpr& b) {
  if (b.is_zero()) return a;
  if (a.terms() == b.terms()) return SymExpr();
  if (auto r = AskPoly("sub", a, b)) return *std::move(r);
  return unproved::Sub(a, b);
}

SymExpr operator*(const SymExpr& a, const SymExpr& b) {
  if (a.is_zero() || b.is_zero()) return SymExpr();
  if (IsOne(a)) return b;
  if (IsOne(b)) return a;
  if (!a.is_symbolic() && !b.is_symbolic())
    return SymExpr(CheckedMul(a.to_int(), b.to_int()));
  if (auto r = AskPoly("mul", a, b)) return *std::move(r);
  return unproved::Mul(a, b);
}

std::optional<SymExpr> TryExactDivide(const SymExpr& num, const SymExpr& den) {
  return OrUnknown([&]() -> std::optional<SymExpr> {
    if (IsOne(den)) return num;
    const Symbols symbols(num, den);
    const auto answer = Ask("divide", symbols, num, &den);
    if (!answer) return unproved::Divide(num, den);
    if (*answer == "none") return std::nullopt;
    return symbols.Read(*answer);
  });
}

std::optional<bool> TryEqual(const SymExpr& a, const SymExpr& b) {
  return OrUnknown([&]() -> std::optional<bool> {
    if (a.terms() == b.terms()) return true;
    if (!a.is_symbolic() && !b.is_symbolic()) return false;
    const auto answer = Ask("equal", Symbols(a, b), a, &b);
    if (!answer) return unproved::Equal(a, b);
    if (*answer == "none") return std::nullopt;
    return *answer == "true";
  });
}

bool ProvablyNonNegative(const SymExpr& a) {
  return OrUnknown([&]() -> bool {
    if (!a.is_symbolic()) return a.to_int() >= 0;
    const auto answer = Ask("nonneg", Symbols(a, a), a, nullptr);
    if (!answer) return unproved::NonNegative(a);
    return *answer == "true";
  });
}

std::optional<int> TryCompare(const SymExpr& a, const SymExpr& b) {
  return OrUnknown([&]() -> std::optional<int> {
    if (a.terms() == b.terms()) return 0;
    if (!a.is_symbolic() && !b.is_symbolic())
      return a.to_int() < b.to_int() ? -1 : 1;
    const auto answer = Ask("compare", Symbols(a, b), a, &b);
    if (!answer) return unproved::Compare(a, b);
    if (*answer == "none") return std::nullopt;
    return *answer == "eq" ? 0 : *answer == "le" ? -1 : 1;
  });
}

namespace unproved {

SymExpr Add(const SymExpr& a, const SymExpr& b) {
  Terms r = a.terms();
  for (const auto& [mono, coeff] : b.terms()) {
    std::int64_t& c = r[mono];
    c = CheckedAdd(c, coeff);
    if (c == 0) r.erase(mono);
  }
  return SymExpr::FromTerms(std::move(r));
}

SymExpr Sub(const SymExpr& a, const SymExpr& b) {
  return Add(a, Mul(SymExpr(-1), b));
}

SymExpr Mul(const SymExpr& a, const SymExpr& b) {
  Terms r;
  for (const auto& [m1, c1] : a.terms()) {
    for (const auto& [m2, c2] : b.terms()) {
      Monomial m;
      m.reserve(m1.size() + m2.size());
      // Both operands are sorted, so merge keeps the product sorted.
      std::merge(m1.begin(), m1.end(), m2.begin(), m2.end(),
                 std::back_inserter(m));
      std::int64_t& c = r[m];
      c = CheckedAdd(c, CheckedMul(c1, c2));
      if (c == 0) r.erase(m);
    }
  }
  return SymExpr::FromTerms(std::move(r));
}

std::optional<SymExpr> Divide(const SymExpr& num, const SymExpr& den) {
  // Only single-term divisors (a product of dimensions times a constant); a
  // genuine polynomial sum is never a shape-arithmetic divisor.
  if (den.terms().size() != 1) return std::nullopt;
  const auto& [den_mono, den_coeff] = *den.terms().begin();
  Terms quotient;  // starts at 0, so num == 0 divides to 0
  for (const auto& [mono, coeff] : num.terms()) {
    if (den_coeff == -1) {
      if (coeff == std::numeric_limits<std::int64_t>::min()) Overflow();
    } else if (coeff % den_coeff != 0) {
      return std::nullopt;
    }
    if (!std::includes(mono.begin(), mono.end(), den_mono.begin(),
                       den_mono.end()))
      return std::nullopt;
    Monomial rest;
    std::set_difference(mono.begin(), mono.end(), den_mono.begin(),
                        den_mono.end(), std::back_inserter(rest));
    quotient[std::move(rest)] = coeff / den_coeff;
  }
  return SymExpr::FromTerms(std::move(quotient));
}

std::optional<bool> Equal(const SymExpr& a, const SymExpr& b) {
  const SymExpr diff = Sub(a, b);
  if (diff.is_zero()) return true;        // a and b are structurally identical
  if (!diff.is_symbolic()) return false;  // concrete, non-zero difference
  return std::nullopt;                    // symbolic difference: undecidable
}

bool NonNegative(const SymExpr& a) {
  std::vector<std::pair<Monomial, std::int64_t>> pos, neg;
  for (const auto& [mono, coeff] : a.terms()) {
    if (coeff > 0)
      pos.emplace_back(mono, coeff);
    else
      neg.emplace_back(mono, -coeff);
  }
  // Most constrained (highest degree) negative terms first. A symbol is >= 1,
  // so a positive term whose monomial is a multiple of a negative term's is >=
  // it.
  std::stable_sort(neg.begin(), neg.end(), [](const auto& x, const auto& y) {
    return x.first.size() > y.first.size();
  });
  for (auto& [nm, need] : neg) {
    for (auto& [pm, have] : pos) {
      if (need == 0) break;
      if (have == 0 ||
          !std::includes(pm.begin(), pm.end(), nm.begin(), nm.end()))
        continue;
      const std::int64_t take = std::min(need, have);
      need -= take;
      have -= take;
    }
    if (need > 0) return false;
  }
  return true;
}

std::optional<int> Compare(const SymExpr& a, const SymExpr& b) {
  const SymExpr d = Sub(b, a);
  if (d.is_zero()) return 0;
  if (NonNegative(d)) return -1;
  if (NonNegative(Sub(a, b))) return 1;
  return std::nullopt;
}

}  // namespace unproved

std::string SymExpr::str() const { return join_terms(terms_); }

std::string SymExpr::str_factored() const {
  if (terms_.size() <= 1) return str();  // a single term is already factored
  const CommonFactor cf = common_factor({this});
  const bool nothing_to_pull =
      (cf.content == 0 || cf.content == 1) && cf.monomial.empty();
  if (nothing_to_pull) return str();
  return factor_str(cf) + "*(" + divide_by(*this, cf).str() + ")";
}

double SymRatio::representative() const {
  const std::int64_t d = den_.representative();
  if (d == 0) return 0.0;
  return static_cast<double>(num_.representative()) / static_cast<double>(d);
}

std::string SymRatio::str() const {
  if (!is_symbolic()) {
    std::ostringstream os;
    os.precision(2);
    os << std::fixed << representative();
    return os.str();
  }
  const CommonFactor cf = common_factor({&num_, &den_});
  const SymExpr n = divide_by(num_, cf);
  const SymExpr d = divide_by(den_, cf);
  if (!d.is_symbolic() && d.to_int() == 1) return wrap(n);
  return wrap(n) + "/" + wrap(d);
}

}  // namespace onnxsim
