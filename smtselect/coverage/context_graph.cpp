// Edge-labelled Weisfeiler–Lehman features of the shared formula DAG.
#include <z3++.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using Word = std::uint64_t;
constexpr unsigned bins = 2048, rounds = 4;
thread_local std::string error;

Word mix(Word x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

Word append(Word x, Word item) {
    return mix(x ^ mix(item + 0x9e3779b97f4a7c15ULL));
}

unsigned bits(Word n) {
    unsigned b = 0;
    while (n) { ++b; n >>= 1; }
    return b;
}

struct Edge { unsigned index, role; };
struct Node {
    Word type;
    unsigned roots = 0;
    std::vector<Edge> children, parents;
};

Word initial(const z3::expr& term) {
    Word type = append(term.decl().decl_kind(), term.get_sort().sort_kind());
    if (!term.is_numeral()) return type;
    std::int64_t value;
    if (!term.is_numeral_i64(value)) return append(type, 8192);
    Word a = value < 0 ? Word(0) - Word(value) : Word(value);
    Word magnitude = a <= 31 ? a : 32 + 8 * bits(a) + (a & 7);
    return append(type, 2 * magnitude + (value < 0));
}

void extract(const char* input, std::uint32_t* out) {
    z3::context ctx;
    auto assertions = ctx.parse_string(input);
    std::unordered_map<unsigned, unsigned> index;
    std::vector<Node> nodes;
    std::vector<std::pair<z3::expr, bool>> stack;
    for (unsigned i = 0; i < assertions.size(); ++i) stack.emplace_back(assertions[i], false);
    while (!stack.empty()) {
        auto [term, ready] = stack.back();
        stack.pop_back();
        if (index.count(term.id())) continue;
        if (!term.is_app()) throw std::runtime_error("quantifier-free applications required");
        if (term.num_args() && !ready) {
            stack.emplace_back(term, true);
            for (unsigned i = 0; i < term.num_args(); ++i) stack.emplace_back(term.arg(i), false);
            continue;
        }
        unsigned pos = nodes.size();
        index.emplace(term.id(), pos);
        nodes.push_back({initial(term), 0, {}, {}});
        auto kind = term.decl().decl_kind();
        bool symmetric = kind == Z3_OP_ADD || kind == Z3_OP_MUL || kind == Z3_OP_AND ||
                         kind == Z3_OP_OR || kind == Z3_OP_EQ || kind == Z3_OP_DISTINCT || kind == Z3_OP_XOR;
        for (unsigned i = 0; i < term.num_args(); ++i) {
            unsigned child = index.at(term.arg(i).id());
            unsigned role = symmetric ? 0 : 1 + i;
            nodes[pos].children.push_back({child, role});
            nodes[child].parents.push_back({pos, role});
        }
    }
    for (unsigned i = 0; i < assertions.size(); ++i) ++nodes[index.at(assertions[i].id())].roots;
    std::vector<Word> colors(nodes.size()), next(nodes.size()), neighbors;
    for (unsigned i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        colors[i] = append(append(node.type, node.roots), bits(node.parents.size()));
    }
    std::fill(out, out + (rounds + 1) * bins, 0u);
    for (unsigned r = 0; r <= rounds; ++r) {
        for (Word color : colors) ++out[r * bins + color % bins];
        if (r == rounds) break;
        for (unsigned i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            neighbors.clear();
            for (const auto& e : node.children) neighbors.push_back(append(colors[e.index], 2 * Word(e.role)));
            for (const auto& e : node.parents) neighbors.push_back(append(colors[e.index], 2 * Word(e.role) + 1));
            std::sort(neighbors.begin(), neighbors.end());
            Word color = colors[i];
            for (Word neighbor : neighbors) color = append(color, neighbor);
            next[i] = color;
        }
        colors.swap(next);
    }
}
} // namespace

extern "C" const char* count_context_graph(const char* input, std::uint32_t* out) {
    try {
        extract(input, out);
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}
