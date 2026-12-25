// SPDX-License-Identifier: Apache-2.0
#include "arena.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <string>

#include "proved_arith.h"

namespace onnxsim {
namespace {

Arena ReadArena(const std::string& answer, std::size_t count) {
  const char* p = answer.data();
  const char* const end = p + answer.size();
  const auto next = [&]() {
    std::int64_t n = 0;
    const auto r = std::from_chars(p, end, n);
    if (r.ec != std::errc() ||
        (r.ptr != end && *r.ptr != ' ' && *r.ptr != '\n'))
      throw std::runtime_error("unexpected memory plan: " + answer);
    p = r.ptr == end ? end : r.ptr + 1;
    return n;
  };
  Arena arena;
  arena.bytes = next();
  arena.offsets.assign(count, -1);
  while (p < end) {
    const std::int64_t index = next();
    arena.offsets.at(static_cast<std::size_t>(index)) = next();
  }
  if (std::count(arena.offsets.begin(), arena.offsets.end(), -1) != 0)
    throw std::runtime_error("a tensor is missing from the memory plan");
  return arena;
}

}  // namespace

Arena PlaceInArena(const std::vector<ArenaTensor>& tensors) {
  std::string request = "arith plan " + std::to_string(tensors.size());
  for (const ArenaTensor& t : tensors) {
    request += '\n' + std::to_string(t.size) + ' ' + std::to_string(t.first) +
               ' ' + std::to_string(t.last);
    for (std::size_t donor : t.donors) request += ' ' + std::to_string(donor);
  }
  if (const auto answer = ProvedArith(request))
    return ReadArena(*answer, tensors.size());
  return unproved::PlaceInArena(tensors);
}

namespace unproved {

Arena PlaceInArena(const std::vector<ArenaTensor>& tensors) {
  // Tensors that share one place, the newest last.
  struct Group {
    std::int64_t size, first, last, offset;
    std::vector<std::size_t> members;
  };
  std::vector<Group> groups;
  std::vector<std::size_t> group_of(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const ArenaTensor& t = tensors[i];
    group_of[i] = groups.size();
    for (std::size_t donor : t.donors) {
      if (donor >= i) continue;
      const Group& g = groups[group_of[donor]];
      if (g.members.back() == donor && g.size == t.size &&
          tensors[donor].last == t.first && tensors[donor].first < t.first) {
        group_of[i] = group_of[donor];
        break;
      }
    }
    if (group_of[i] == groups.size()) {
      groups.push_back({t.size, t.first, t.last, 0, {i}});
      continue;
    }
    Group& g = groups[group_of[i]];
    g.first = std::min(g.first, t.first);
    g.last = std::max(g.last, t.last);
    g.members.push_back(i);
  }

  std::vector<Group*> by_size;
  for (Group& g : groups) by_size.push_back(&g);
  std::stable_sort(
      by_size.begin(), by_size.end(),
      [](const Group* a, const Group* b) { return a->size > b->size; });
  Arena arena;
  std::vector<const Group*> placed;  // by offset
  for (Group* g : by_size) {
    // The smallest gap that holds it between those alive at the same time, or
    // the first place after them.
    std::int64_t cursor = 0, best_gap = -1;
    for (const Group* other : placed) {
      if (g->last < other->first || other->last < g->first) continue;
      const std::int64_t gap = other->offset - cursor;
      if (gap >= g->size && (best_gap < 0 || gap < best_gap)) {
        g->offset = cursor;
        best_gap = gap;
      }
      cursor = std::max(cursor, other->offset + other->size);
    }
    if (best_gap < 0) g->offset = cursor;
    placed.insert(std::find_if(placed.begin(), placed.end(),
                               [&](const Group* other) {
                                 return other->offset >= g->offset;
                               }),
                  g);
    arena.bytes = std::max(arena.bytes, g->offset + g->size);
  }
  for (std::size_t group : group_of)
    arena.offsets.push_back(groups[group].offset);
  return arena;
}

}  // namespace unproved
}  // namespace onnxsim
