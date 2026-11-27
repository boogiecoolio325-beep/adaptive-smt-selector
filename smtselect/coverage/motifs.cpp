// Fixed-size counts of typed subtrees and typed edges in the formula DAG.
#include <z3++.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using Word = std::uint64_t;
constexpr unsigned bins = 128;
thread_local std::string error;

Word mix(Word value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

unsigned magnitude(unsigned n) {
    unsigned bucket = 0;
    while (n > 1) { ++bucket; n >>= 1; }
    return bucket;
}

struct Node {
    Word type;
    bool symmetric;
    std::vector<unsigned> children;
    std::array<Word,3> hash;
    unsigned parents = 0;
};

void histogram(const char* input, std::uint32_t* out) {
    z3::context ctx;
    auto roots = ctx.parse_string(input);
    std::vector<std::pair<z3::expr,bool>> pending;
    for (unsigned j=0; j<roots.size(); ++j) pending.emplace_back(roots[j],false);
    std::vector<Node> nodes;
    std::unordered_map<unsigned,unsigned> index;
    while (!pending.empty()) {
        auto [term,ready] = pending.back();
        pending.pop_back();
        if (index.count(term.id())) continue;
        if (!term.is_app()) throw std::runtime_error("quantifier-free applications required");
        unsigned n = term.num_args();
        if (n && !ready) {
            pending.emplace_back(term,true);
            for (unsigned j=0; j<n; ++j) pending.emplace_back(term.arg(j),false);
            continue;
        }
        auto kind = term.decl().decl_kind();
        Word type = Word(kind)*1024 + Word(term.get_sort().sort_kind());
        if (term.is_numeral()) {
            int64_t value;
            if (term.is_numeral_i64(value)) {
                Word a = value < 0 ? Word(0)-Word(value) : Word(value);
                unsigned bits = 0;
                for (Word b=a; b; b>>=1) ++bits;
                type = mix(type) ^ (a < 17 ? a : 32+bits*2+(a&1)) ^ (Word(value<0)<<16);
            } else type = mix(type) ^ 511;
        }
        bool symmetric = kind==Z3_OP_ADD || kind==Z3_OP_MUL || kind==Z3_OP_OR || kind==Z3_OP_AND ||
                         kind==Z3_OP_EQ || kind==Z3_OP_DISTINCT || kind==Z3_OP_XOR;
        Node node{type,symmetric,{},{},0};
        std::unordered_set<unsigned> unique;
        for (unsigned j=0; j<n; ++j) {
            unsigned child = index.at(term.arg(j).id());
            node.children.push_back(child);
            ++nodes[child].parents;
            unique.insert(child);
        }
        // A repeated operand (for example x*x) is distinct from two unrelated variables.
        node.type = mix(type ^ (Word(std::min(n,15u))<<36) ^ (Word(unique.size()<n)<<44));
        index.emplace(term.id(),unsigned(nodes.size()));
        nodes.push_back(std::move(node));
    }
    std::fill(out,out+4*bins,0u);
    for (auto& node : nodes) {
        node.hash[0] = node.type;
        for (unsigned radius=0; radius<3; ++radius) {
            if (radius) {
                std::vector<Word> neighborhood;
                for (unsigned c : node.children) neighborhood.push_back(nodes[c].hash[radius-1]);
                if (node.symmetric) std::sort(neighborhood.begin(),neighborhood.end());
                Word label = node.type;
                for (Word v : neighborhood) label = mix(label ^ mix(v+0x9e3779b97f4a7c15ULL));
                node.hash[radius] = label;
            }
            ++out[radius*bins+(node.hash[radius]%bins)];
        }
        for (unsigned c : node.children) {
            const auto& child = nodes[c];
            Word edge = mix(node.type ^ mix(child.hash[1]) ^ (Word(magnitude(child.parents))<<8));
            ++out[3*bins+(edge%bins)];
        }
    }
}
}

extern "C" const char* count_motifs(const char* input, std::uint32_t* out) {
    try {
        histogram(input,out);
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}
