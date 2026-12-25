// SPDX-License-Identifier: Apache-2.0
#include "view_lattice_core.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "proved_arith.h"

namespace onnxsim {
namespace view_lattice {

namespace {

constexpr int kMaxPermRank = 6;
// ONNX spells "to the end" with INT64_MAX / INT64_MIN style sentinels; anything
// this large is far past any real dim.
constexpr std::int64_t kHuge = std::int64_t(1) << 62;

// ---- static index arrays (the fallback for a copying Reshape) --------------

struct Array {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> data;  // row-major flat source positions
};

std::int64_t NumElems(const std::vector<std::int64_t>& s) {
  std::int64_t n = 1;
  for (std::int64_t d : s) {
    if (d != 0 && n > (std::int64_t(1) << 62) / d) return std::int64_t(1) << 62;
    n *= d;
  }
  return n;
}

// out[c] = src[offset + sum c_i * stride_i] for every c of `shape`.
std::vector<std::int64_t> Gather(const std::vector<std::int64_t>& src,
                                 const std::vector<std::int64_t>& shape,
                                 const std::vector<std::int64_t>& strides,
                                 std::int64_t offset) {
  const std::size_t r = shape.size();
  std::vector<std::int64_t> out;
  out.reserve(static_cast<std::size_t>(NumElems(shape)));
  std::vector<std::int64_t> c(r, 0);
  std::int64_t pos = offset;
  const std::int64_t n = NumElems(shape);
  for (std::int64_t i = 0; i < n; ++i) {
    out.push_back(src[static_cast<std::size_t>(pos)]);
    for (std::size_t a = r; a-- > 0;) {
      ++c[a];
      pos += strides[a];
      if (c[a] < shape[a]) break;
      pos -= strides[a] * shape[a];
      c[a] = 0;
    }
  }
  return out;
}

// The view as plain ints, or nullopt if anything is symbolic.
struct IntView {
  std::vector<std::int64_t> shape, strides;
  std::int64_t offset = 0;
};
std::optional<IntView> ToIntView(const StridedView& v) {
  auto sh = AsInts(v.shape);
  auto st = AsInts(v.strides);
  auto off = AsInt(v.offset);
  if (!sh || !st || !off) return std::nullopt;
  return IntView{std::move(*sh), std::move(*st), *off};
}

// The flat source position of every output element of a static view.
std::optional<Array> ViewToArray(const StridedView& v,
                                 std::int64_t max_elements) {
  auto iv = ToIntView(v);
  if (!iv) return std::nullopt;
  if (NumElems(iv->shape) > max_elements) return std::nullopt;
  Array a;
  a.shape = iv->shape;
  const std::size_t r = a.shape.size();
  const std::int64_t n = NumElems(a.shape);
  a.data.reserve(static_cast<std::size_t>(n));
  std::vector<std::int64_t> c(r, 0);
  std::int64_t pos = iv->offset;
  for (std::int64_t i = 0; i < n; ++i) {
    a.data.push_back(pos);
    for (std::size_t k = r; k-- > 0;) {
      ++c[k];
      pos += iv->strides[k];
      if (c[k] < a.shape[k]) break;
      pos -= iv->strides[k] * a.shape[k];
      c[k] = 0;
    }
  }
  return a;
}

// Applies `op` to an index array: Reshape just relabels, the rest are views of
// the array's own contiguous layout, then gathered.
std::optional<Array> ApplyOpArray(const Op& op, const Array& a,
                                  std::int64_t max_elements) {
  if (op.kind == Op::Kind::kIdentity) return a;
  if (op.kind == Op::Kind::kReshape) {
    auto ns = AsInts(op.shape);
    if (!ns || NumElems(*ns) != NumElems(a.shape)) return std::nullopt;
    for (std::int64_t d : *ns)
      if (d <= 0) return std::nullopt;
    Array r;
    r.shape = std::move(*ns);
    r.data = a.data;
    return r;
  }
  Shape sh;
  for (std::int64_t d : a.shape) sh.emplace_back(d);
  auto v = ApplyOp(op, StridedView::Contiguous(sh));
  if (!v) return std::nullopt;
  auto iv = ToIntView(*v);
  if (!iv || NumElems(iv->shape) > max_elements) return std::nullopt;
  Array r;
  r.shape = iv->shape;
  r.data = Gather(a.data, iv->shape, iv->strides, iv->offset);
  return r;
}

bool SameArray(const Array& a, const StridedView& cand) {
  auto ca = ViewToArray(cand, std::numeric_limits<std::int64_t>::max());
  return ca && ca->shape == a.shape && ca->data == a.data;
}

// ---- ONNX Slice ------------------------------------------------------------

struct AxisRange {
  SymExpr start;  // first selected index
  SymExpr len;    // number of selected indices (>= 1)
  std::int64_t step;
};

// What `Slice(start, end, step)` selects on an axis of length `dim`, or nullopt
// for an empty range or one that cannot be decided for a symbolic dim.
std::optional<AxisRange> SliceRange(const SymExpr& dim, std::int64_t start,
                                    std::int64_t end, std::int64_t step) {
  if (step == 0) return std::nullopt;
  if (auto dv = AsInt(dim)) {
    // ONNX clamping (not Python slicing: with a negative step ONNX clamps
    // `start` to [0, dim-1] and `end` to [-1, dim-1]).
    const std::int64_t d = *dv;
    if (start < 0) start += d;
    if (end < 0) end += d;
    if (step > 0) {
      start = std::min(std::max<std::int64_t>(start, 0), d);
      end = std::min(std::max<std::int64_t>(end, 0), d);
    } else {
      start = std::min(std::max<std::int64_t>(start, 0), d - 1);
      end = std::min(std::max<std::int64_t>(end, -1), d - 1);
    }
    std::int64_t n = 0;
    if (step > 0) {
      if (end > start) n = (end - start + step - 1) / step;
    } else {
      if (start > end) n = (start - end + (-step) - 1) / (-step);
    }
    if (n <= 0) return std::nullopt;
    return AxisRange{SymExpr(start), SymExpr(n), step};
  }
  // Symbolic dim (>= 1). Only provably-whole-axis ranges.
  if (step == 1 && (start == 0 || start <= -kHuge) && end >= kHuge) {
    return AxisRange{SymExpr(0), dim, 1};
  }
  if (step == -1 && (start >= kHuge || start == -1) && end <= -kHuge) {
    return AxisRange{dim - SymExpr(1), dim, -1};
  }
  return std::nullopt;
}

bool ValidPerm(const std::vector<std::int64_t>& perm, std::size_t rank) {
  if (perm.size() != rank) return false;
  std::vector<bool> seen(rank, false);
  for (std::int64_t p : perm) {
    if (p < 0 || static_cast<std::size_t>(p) >= rank ||
        seen[static_cast<std::size_t>(p)])
      return false;
    seen[static_cast<std::size_t>(p)] = true;
  }
  return true;
}

}  // namespace

// ---- SymExpr helpers -------------------------------------------------------

bool SymEq(const SymExpr& a, const SymExpr& b) {
  return a.terms() == b.terms();
}

std::optional<std::int64_t> AsInt(const SymExpr& a) {
  if (a.is_symbolic()) return std::nullopt;
  return a.to_int();
}

bool IsLiteral(const SymExpr& a, std::int64_t v) {
  auto i = AsInt(a);
  return i && *i == v;
}

std::optional<int> Compare(const SymExpr& a, const SymExpr& b) {
  return TryCompare(a, b);
}

SymExpr Prod(const Shape& s) {
  SymExpr p(1);
  for (const auto& d : s) p *= d;
  return p;
}

bool ShapeEq(const Shape& a, const Shape& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!SymEq(a[i], b[i])) return false;
  return true;
}

std::optional<std::vector<std::int64_t>> AsInts(const Shape& s) {
  std::vector<std::int64_t> out;
  out.reserve(s.size());
  for (const auto& d : s) {
    auto i = AsInt(d);
    if (!i) return std::nullopt;
    out.push_back(*i);
  }
  return out;
}

// ---- StridedView -----------------------------------------------------------

StridedView StridedView::Contiguous(const Shape& shape) {
  StridedView v;
  v.shape = shape;
  v.strides.assign(shape.size(), SymExpr(0));
  SymExpr acc(1);
  for (std::size_t i = shape.size(); i-- > 0;) {
    v.strides[i] = acc;
    acc *= shape[i];
  }
  return v;
}

Shape StridedView::CanonicalStrides() const {
  Shape out = strides;
  for (std::size_t i = 0; i < out.size(); ++i)
    if (IsLiteral(shape[i], 1)) out[i] = SymExpr(0);
  return out;
}

bool StridedView::SameMap(const StridedView& o) const {
  return ShapeEq(shape, o.shape) &&
         ShapeEq(CanonicalStrides(), o.CanonicalStrides()) &&
         SymEq(offset, o.offset);
}

StridedView StridedView::Transpose(
    const std::vector<std::int64_t>& perm) const {
  StridedView v;
  v.offset = offset;
  for (std::int64_t p : perm) {
    v.shape.push_back(shape[static_cast<std::size_t>(p)]);
    v.strides.push_back(strides[static_cast<std::size_t>(p)]);
  }
  return v;
}

std::optional<StridedView> StridedView::Slice(
    const std::vector<SliceAxis>& axes) const {
  StridedView v = *this;
  for (const SliceAxis& ax : axes) {
    if (ax.axis < 0 || static_cast<std::size_t>(ax.axis) >= shape.size())
      return std::nullopt;
    const auto a = static_cast<std::size_t>(ax.axis);
    auto r = SliceRange(v.shape[a], ax.start, ax.end, ax.step);
    if (!r) return std::nullopt;
    v.offset += r->start * v.strides[a];
    v.strides[a] = v.strides[a] * SymExpr(r->step);
    v.shape[a] = r->len;
  }
  return v;
}

std::optional<StridedView> StridedView::Expand(const Shape& new_shape) const {
  if (new_shape.size() < shape.size()) return std::nullopt;
  const std::size_t lead = new_shape.size() - shape.size();
  StridedView v;
  v.shape = new_shape;
  v.offset = offset;
  v.strides.assign(lead, SymExpr(0));
  for (std::size_t i = 0; i < shape.size(); ++i) {
    const SymExpr& d = shape[i];
    const SymExpr& n = new_shape[lead + i];
    if (SymEq(d, n))
      v.strides.push_back(strides[i]);
    else if (IsLiteral(d, 1))
      v.strides.emplace_back(0);
    else
      return std::nullopt;
  }
  return v;
}

// Same grouping rule as numpy's _attempt_nocopy_reshape: split old and new axes
// into groups of equal product; a group of old axes can be re-split only if it
// is contiguous, stride_k == dim_{k+1} * stride_{k+1}. "Equal" and "smaller"
// are SymExpr equality and Compare(); an undecidable order bails.
std::optional<StridedView> StridedView::Reshape(const Shape& new_shape) const {
  if (!SymEq(Prod(new_shape), Prod(shape)) || Prod(new_shape).is_zero())
    return std::nullopt;
  // A contiguous view reshapes to any shape of the same size, whatever the
  // groupings (this is what lets [N,S,M] -> [N*M,S] through without ordering
  // symbols). Same result as the grouping below for numeric dims.
  if (SameMap(StridedView::Contiguous(shape))) {
    StridedView v = StridedView::Contiguous(new_shape);
    v.offset = offset;
    return v;
  }
  Shape odims, ostr;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (IsLiteral(shape[i], 1)) continue;
    odims.push_back(shape[i]);
    ostr.push_back(strides[i]);
  }
  Shape nstr(new_shape.size(), SymExpr(0));
  std::size_t oi = 0, oj = 1, ni = 0, nj = 1;
  while (ni < new_shape.size() && oi < odims.size()) {
    SymExpr np = new_shape[ni];
    SymExpr op = odims[oi];
    while (!SymEq(np, op)) {
      std::optional<int> c =
          IsLiteral(np, 1) ? std::optional<int>(-1) : Compare(np, op);
      if (!c) return std::nullopt;  // would need an ordering of symbolic values
      if (*c < 0) {
        if (nj >= new_shape.size()) return std::nullopt;
        np *= new_shape[nj++];
      } else {
        if (oj >= odims.size()) return std::nullopt;
        op *= odims[oj++];
      }
    }
    for (std::size_t k = oi; k + 1 < oj; ++k)
      if (!SymEq(ostr[k], odims[k + 1] * ostr[k + 1])) return std::nullopt;
    nstr[nj - 1] = ostr[oj - 1];
    for (std::size_t k = nj - 1; k > ni; --k)
      nstr[k - 1] = nstr[k] * new_shape[k];
    ni = nj;
    nj = nj + 1;
    oi = oj;
    oj = oj + 1;
  }
  // Whatever is left in new_shape has size 1; its stride never matters.
  StridedView v;
  v.shape = new_shape;
  v.strides = std::move(nstr);
  v.offset = offset;
  return v;
}

// ---- Op --------------------------------------------------------------------

Op Op::Transpose(std::vector<std::int64_t> perm) {
  Op o;
  o.kind = Kind::kTranspose;
  o.perm = std::move(perm);
  return o;
}
Op Op::Reshape(Shape shape) {
  Op o;
  o.kind = Kind::kReshape;
  o.shape = std::move(shape);
  return o;
}
Op Op::Expand(Shape shape) {
  Op o;
  o.kind = Kind::kExpand;
  o.shape = std::move(shape);
  return o;
}
Op Op::Slice(std::vector<SliceAxis> axes) {
  Op o;
  o.kind = Kind::kSlice;
  o.axes = std::move(axes);
  return o;
}

std::optional<StridedView> ApplyOp(const Op& op, const StridedView& v) {
  switch (op.kind) {
    case Op::Kind::kIdentity:
      return v;
    case Op::Kind::kTranspose:
      if (!ValidPerm(op.perm, v.shape.size())) return std::nullopt;
      return v.Transpose(op.perm);
    case Op::Kind::kReshape:
      return v.Reshape(op.shape);
    case Op::Kind::kExpand:
      return v.Expand(op.shape);
    case Op::Kind::kSlice:
      return v.Slice(op.axes);
  }
  return std::nullopt;
}

std::optional<StridedView> ComposeView(const std::vector<Op>& ops,
                                       const Shape& in_shape) {
  std::optional<StridedView> v = StridedView::Contiguous(in_shape);
  for (const Op& op : ops) {
    v = ApplyOp(op, *v);
    if (!v) return std::nullopt;
  }
  return v;
}

const char* OutcomeName(Outcome o) {
  switch (o) {
    case Outcome::kIdentity:
      return "identity";
    case Outcome::kReshape:
      return "reshape";
    case Outcome::kTranspose:
      return "transpose";
    case Outcome::kIrreducible:
      return "irreducible";
    case Outcome::kSkipped:
      return "skipped";
  }
  return "skipped";
}

// ---- classification & folding ---------------------------------------------

namespace {

template <typename SameFn>
FoldResult Classify(const SameFn& same, const Shape& in_shape,
                    const Shape& out_shape) {
  FoldResult res;
  res.outcome = Outcome::kIrreducible;
  if (!SymEq(Prod(in_shape), Prod(out_shape))) return res;
  if (ShapeEq(in_shape, out_shape) && same(StridedView::Contiguous(in_shape))) {
    res.outcome = Outcome::kIdentity;
    return res;
  }
  if (same(StridedView::Contiguous(out_shape))) {
    res.outcome = Outcome::kReshape;
    return res;
  }
  if (in_shape.size() <= static_cast<std::size_t>(kMaxPermRank) &&
      in_shape.size() == out_shape.size()) {
    const StridedView base = StridedView::Contiguous(in_shape);
    std::vector<std::int64_t> perm(in_shape.size());
    std::iota(perm.begin(), perm.end(), 0);
    do {
      bool shape_ok = true;
      for (std::size_t i = 0; i < perm.size() && shape_ok; ++i)
        shape_ok =
            SymEq(in_shape[static_cast<std::size_t>(perm[i])], out_shape[i]);
      if (shape_ok && same(base.Transpose(perm))) {
        res.outcome = Outcome::kTranspose;
        res.perm = perm;
        return res;
      }
    } while (std::next_permutation(perm.begin(), perm.end()));
  }
  return res;
}

FoldResult Skipped() { return FoldResult{}; }

}  // namespace

namespace {

// The chain as a request of nfcxx's lean/Arith/Text.lean. A Slice of several
// axes is one of each axis after the other. nullopt when a size is not
// positive: an empty tensor is never folded.
std::optional<std::string> Request(const std::vector<Op>& ops,
                                   const Shape& in_shape,
                                   const SymbolNumbers& symbols,
                                   std::int64_t max_elements) {
  std::string text = "arith fold " + std::to_string(max_elements) + "\n";
  bool positive = true;
  const auto write = [&](const Shape& shape) {
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (i != 0) text += ';';
      if (!shape[i].is_symbolic() && shape[i].to_int() <= 0) positive = false;
      symbols.Write(shape[i], &text);
    }
  };
  write(in_shape);
  for (const Op& op : ops) {
    switch (op.kind) {
      case Op::Kind::kIdentity:
        text += "\ni";
        break;
      case Op::Kind::kTranspose:
        text += "\nt";
        for (std::int64_t p : op.perm) {
          if (p < 0) return std::nullopt;
          text += ' ' + std::to_string(p);
        }
        break;
      case Op::Kind::kReshape:
        text += "\nr ";
        write(op.shape);
        break;
      case Op::Kind::kExpand:
        text += "\ne ";
        write(op.shape);
        break;
      case Op::Kind::kSlice:
        for (const SliceAxis& a : op.axes) {
          if (a.axis < 0) return std::nullopt;
          text += "\ns " + std::to_string(a.axis) + ' ' +
                  std::to_string(a.start) + ' ' + std::to_string(a.end) + ' ' +
                  std::to_string(a.step);
        }
        break;
    }
  }
  if (!positive) return std::nullopt;
  return text;
}

FoldResult ReadFold(const std::string& answer, const SymbolNumbers& symbols) {
  FoldResult res;
  if (answer == "none") return res;
  const std::size_t line = answer.find('\n');
  const std::string name = answer.substr(0, line);
  if (line == std::string::npos)
    throw std::runtime_error("unexpected view chain: " + answer);
  if (name == "identity") {
    res.outcome = Outcome::kIdentity;
  } else if (name == "reshape") {
    res.outcome = Outcome::kReshape;
  } else if (name == "irreducible") {
    res.outcome = Outcome::kIrreducible;
  } else if (name.compare(0, 9, "transpose") == 0) {
    res.outcome = Outcome::kTranspose;
    // Not `stream >> axis`: that read nothing in the Windows wheel.
    for (std::size_t at = 9; at < name.size();) {
      const std::size_t stop = std::min(name.find(' ', at + 1), name.size());
      res.perm.push_back(std::stoll(name.substr(at + 1, stop - at - 1)));
      at = stop;
    }
  } else {
    throw std::runtime_error("unexpected view chain: " + answer);
  }
  const std::string shape = answer.substr(line + 1);
  if (shape.empty()) return res;
  std::size_t at = 0;
  while (true) {
    const std::size_t stop = shape.find(';', at);
    res.out_shape.push_back(symbols.Read(shape.substr(at, stop - at)));
    if (stop == std::string::npos) break;
    at = stop + 1;
  }
  if (res.outcome == Outcome::kTranspose &&
      res.perm.size() != res.out_shape.size())
    throw std::runtime_error("unexpected view chain: " + answer);
  return res;
}

}  // namespace

FoldResult FoldChain(const std::vector<Op>& ops, const Shape& in_shape,
                     const Shape* expected_out, std::int64_t max_elements) {
  std::vector<const SymExpr*> sizes;
  for (const SymExpr& d : in_shape) sizes.push_back(&d);
  for (const Op& op : ops)
    for (const SymExpr& d : op.shape) sizes.push_back(&d);
  const SymbolNumbers symbols(sizes);
  const auto request = Request(ops, in_shape, symbols, max_elements);
  if (!request) return Skipped();
  try {
    const auto answer = ProvedArith(*request);
    if (!answer)
      return unproved::FoldChain(ops, in_shape, expected_out, max_elements);
    FoldResult res = ReadFold(*answer, symbols);
    if (expected_out && res.outcome != Outcome::kSkipped &&
        !ShapeEq(res.out_shape, *expected_out))
      return Skipped();
    return res;
  } catch (const std::overflow_error&) {
    return Skipped();  // a size or an offset does not fit 64 bits
  }
}

namespace unproved {

FoldResult FoldChain(const std::vector<Op>& ops, const Shape& in_shape,
                     const Shape* expected_out, std::int64_t max_elements) {
  std::optional<StridedView> view = StridedView::Contiguous(in_shape);
  std::optional<Array> arr;  // once set, the chain is carried as an index array
  for (const Op& op : ops) {
    if (!arr) {
      auto nxt = ApplyOp(op, *view);
      if (nxt) {
        view = std::move(nxt);
      } else if (op.kind == Op::Kind::kReshape) {
        // A copying Reshape: write the map out as an array (static chains
        // only).
        arr = ViewToArray(*view, max_elements);
        if (!arr) return Skipped();
        arr = ApplyOpArray(op, *arr, max_elements);
        if (!arr) return Skipped();
      } else {
        return Skipped();
      }
    } else {
      arr = ApplyOpArray(op, *arr, max_elements);
      if (!arr) return Skipped();
    }
  }
  FoldResult res;
  if (!arr) {
    if (expected_out && !ShapeEq(view->shape, *expected_out)) return Skipped();
    res = Classify([&](const StridedView& cand) { return view->SameMap(cand); },
                   in_shape, view->shape);
    res.out_shape = view->shape;
    return res;
  }
  Shape out;
  for (std::int64_t d : arr->shape) out.emplace_back(d);
  if (!AsInts(in_shape) || (expected_out && !ShapeEq(out, *expected_out)))
    return Skipped();
  res = Classify([&](const StridedView& cand) { return SameArray(*arr, cand); },
                 in_shape, out);
  res.out_shape = std::move(out);
  return res;
}

}  // namespace unproved

}  // namespace view_lattice
}  // namespace onnxsim
