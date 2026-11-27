// Arithmetic atom / integer variable incidence graph. No satisfiability search.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <z3++.h>

namespace {
thread_local std::string error;
using Index = unsigned;
constexpr Index none = ~0u;
constexpr unsigned long max_visits = 1500000;

struct Node {
    std::vector<Index> children;
    Index variable = none;
    bool has_variable = false;
    bool nonlinear = false;
    bool equality = false;
};

class Components {
    std::vector<Index> parent, size;

  public:
    explicit Components(Index n) : parent(n), size(n, 1) { std::iota(parent.begin(), parent.end(), 0); }
    Index find(Index i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    void join(Index a, Index b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return;
        if (size[a] < size[b])
            std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    }
    std::vector<Index> sizes(const std::vector<Index> &degree) {
        std::vector<Index> values;
        for (Index i = 0; i < parent.size(); ++i)
            if (degree[i] && find(i) == i)
                values.push_back(size[i]);
        return values;
    }
};

double mean(const std::vector<Index> &v) {
    return v.empty() ? 0. : std::accumulate(v.begin(), v.end(), 0.) / v.size();
}
double maximum(const std::vector<Index> &v) { return v.empty() ? 0. : *std::max_element(v.begin(), v.end()); }
double percentile(std::vector<Index> v, double p) {
    if (v.empty())
        return 0.;
    auto i = static_cast<std::size_t>(p * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + i, v.end());
    return v[i];
}

void measure(const char *input, double *out) {
    z3::context ctx;
    auto roots = ctx.parse_string(input);
    std::vector<std::pair<z3::expr, bool>> pending;
    for (Index i = roots.size(); i > 0; --i)
        pending.emplace_back(roots[i - 1], false);
    std::unordered_map<unsigned, Index> index;
    std::vector<Node> nodes;
    std::vector<Index> atoms;
    Index vars = 0, products = 0, squares = 0;
    while (!pending.empty()) {
        auto [t, ready] = pending.back();
        pending.pop_back();
        if (index.count(t.id()))
            continue;
        if (!t.is_app())
            throw std::runtime_error("QF_NIA application required");
        Index n = t.num_args();
        if (n && !ready) {
            pending.emplace_back(t, true);
            for (Index j = n; j > 0; --j)
                pending.emplace_back(t.arg(j - 1), false);
            continue;
        }
        auto kind = t.decl().decl_kind();
        Node node;
        if (n == 0 && t.is_int() && kind == Z3_OP_UNINTERPRETED) {
            node.variable = vars++;
            node.has_variable = true;
        }
        Index dependent = 0;
        for (Index j = 0; j < n; ++j) {
            Index c = index.at(t.arg(j).id());
            node.children.push_back(c);
            dependent += nodes[c].has_variable;
            node.nonlinear |= nodes[c].nonlinear;
        }
        node.has_variable |= dependent > 0;
        bool nonlinear_product = kind == Z3_OP_MUL && dependent >= 2;
        if (nonlinear_product) {
            ++products;
            std::vector<Index> v;
            for (Index c : node.children)
                if (nodes[c].has_variable)
                    v.push_back(c);
            std::sort(v.begin(), v.end());
            squares += std::adjacent_find(v.begin(), v.end()) != v.end();
        }
        bool nonlinear_power = false;
        if (kind == Z3_OP_POWER && n == 2 && nodes[node.children[0]].has_variable) {
            int exponent;
            nonlinear_power = !t.arg(1).is_numeral_i(exponent) || exponent < 0 || exponent >= 2;
        }
        node.nonlinear |= nonlinear_product || nonlinear_power ||
                          ((kind == Z3_OP_IDIV || kind == Z3_OP_MOD || kind == Z3_OP_REM) && n > 1 &&
                           nodes[node.children[1]].has_variable);
        bool atom = (kind == Z3_OP_EQ || kind == Z3_OP_LE || kind == Z3_OP_LT || kind == Z3_OP_GE ||
                     kind == Z3_OP_GT || kind == Z3_OP_DISTINCT) &&
                    n >= 2 && t.arg(0).is_arith();
        node.equality = kind == Z3_OP_EQ;
        Index pos = nodes.size();
        if (atom)
            atoms.push_back(pos);
        index.emplace(t.id(), pos);
        nodes.push_back(std::move(node));
    }
    Components all(vars), nonlinear(vars);
    std::vector<Index> degree(vars, 0), nonlinear_degree(vars, 0), width, nonlinear_width;
    std::vector<Index> mark(nodes.size(), none);
    Index equalities = 0, linear_eq = 0, single = 0, binary = 0, wide = 0, connected_atoms = 0;
    unsigned long visits = 0;
    for (Index a : atoms) {
        std::vector<Index> stack{a}, support;
        while (!stack.empty() && visits < max_visits) {
            Index u = stack.back();
            stack.pop_back();
            if (mark[u] == a)
                continue;
            mark[u] = a;
            ++visits;
            const auto &n = nodes[u];
            if (n.variable != none)
                support.push_back(n.variable);
            else if (n.has_variable)
                stack.insert(stack.end(), n.children.begin(), n.children.end());
        }
        if (!stack.empty())
            break; // Only completely traversed atoms contribute an incidence edge.
        auto size = static_cast<Index>(support.size());
        width.push_back(size);
        equalities += nodes[a].equality;
        linear_eq += nodes[a].equality && !nodes[a].nonlinear;
        single += size == 1;
        binary += size == 2;
        wide += size >= 8;
        connected_atoms += size > 0;
        if (nodes[a].nonlinear)
            nonlinear_width.push_back(size);
        for (Index v : support) {
            ++degree[v];
            all.join(support.front(), v);
            if (nodes[a].nonlinear) {
                ++nonlinear_degree[v];
                nonlinear.join(support.front(), v);
            }
        }
    }
    auto components = all.sizes(degree);
    auto nonlinear_components = nonlinear.sizes(nonlinear_degree);
    auto positive = [](Index i) { return i > 0; };
    Index active = std::count_if(degree.begin(), degree.end(), positive);
    Index nl_active = std::count_if(nonlinear_degree.begin(), nonlinear_degree.end(), positive);
    Index bridges = 0;
    for (Index i = 0; i < vars; ++i)
        bridges += nonlinear_degree[i] > 0 && degree[i] > nonlinear_degree[i];
    double edges = std::accumulate(degree.begin(), degree.end(), 0.);
    std::vector<double> stats{double(vars),
                              double(atoms.size()),
                              double(width.size()),
                              double(atoms.size() - width.size()),
                              double(products),
                              double(squares),
                              double(equalities),
                              double(linear_eq),
                              double(nonlinear_width.size()),
                              double(single),
                              double(binary),
                              double(wide),
                              mean(width),
                              percentile(width, .9),
                              maximum(width),
                              mean(nonlinear_width),
                              double(active),
                              double(nl_active),
                              double(bridges),
                              edges,
                              mean(degree),
                              percentile(degree, .9),
                              maximum(degree),
                              maximum(nonlinear_degree),
                              double(components.size()),
                              maximum(components),
                              double(nonlinear_components.size()),
                              maximum(nonlinear_components),
                              edges - connected_atoms - active + components.size()};
    std::copy(stats.begin(), stats.end(), out);
}
} // namespace
extern "C" const char *incidence_stats(const char *input, double *out) {
    try {
        measure(input, out);
        return nullptr;
    } catch (const std::exception &e) {
        error = e.what();
        return error.c_str();
    }
}
