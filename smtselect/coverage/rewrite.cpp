// Formula rewriting only. The program never invokes a satisfiability check.
#include <z3++.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using z3::expr;
using Terms = std::vector<expr>;
struct Range { int low = -1000001; int high = 1000001; };
using Bounds = std::unordered_map<unsigned, Range>;
thread_local std::string result, failure;

bool intvar(const expr& e) {
    return e.is_const() && e.is_int() && e.decl().decl_kind() == Z3_OP_UNINTERPRETED;
}

void bound(const expr& e, Bounds& intervals) {
    bool negated = e.is_not();
    expr a = negated ? e.arg(0) : e;
    if (a.num_args() != 2) return;
    auto kind = a.decl().decl_kind();
    if (kind != Z3_OP_EQ && kind != Z3_OP_LE && kind != Z3_OP_GE &&
        kind != Z3_OP_LT && kind != Z3_OP_GT) return;
    if (negated && kind == Z3_OP_EQ) return;
    auto var = a.arg(0), num = a.arg(1);
    bool flip = !intvar(var);
    if (flip) std::swap(var, num);
    int64_t p;
    if (!intvar(var) || !num.is_numeral() || !num.is_numeral_i64(p) || std::abs(double(p)) > 1000000) return;
    auto& r = intervals[var.id()];
    if (kind == Z3_OP_EQ) {
        r.low = std::max(r.low, int(p)); r.high = std::min(r.high, int(p)); return;
    }
    bool upper = (kind == Z3_OP_LE || kind == Z3_OP_LT) != flip;
    bool strict = kind == Z3_OP_LT || kind == Z3_OP_GT;
    if (negated) { upper = !upper; strict = !strict; }
    if (upper) r.high = std::min(r.high, int(p)-int(strict));
    else r.low = std::max(r.low, int(p)+int(strict));
}

expr linear_cases(const expr& x, const expr& other, int low, int high) {
    if (low == high) {
        if (low == 0) return x.ctx().int_val(0);
        if (low == 1) return other;
        return low * other;
    }
    int mid = low + (high-low)/2;
    return z3::ite(x <= mid, linear_cases(x,other,low,mid), linear_cases(x,other,mid+1,high));
}

std::string serialize(z3::context& ctx, const Terms& terms) {
    z3::solver s(ctx);
    for (const auto& term : terms) s.add(term);
    return std::string("(set-logic QF_NIA)\n") + Z3_solver_to_string(ctx,s) + "\n(check-sat)\n";
}

Terms canonical(z3::context& ctx, const z3::expr_vector& parsed, std::string& bytes) {
    z3::solver stored(ctx);
    z3::params params(ctx);
    params.set("arith_lhs",true); params.set("sort_sums",true); params.set("flat",true); params.set("som",false);
    Terms kept;
    std::unordered_set<unsigned> seen;
    for (unsigned i=0;i<parsed.size();++i) {
        Terms stack{parsed[i].simplify(params)};
        while (!stack.empty()) {
            expr t=stack.back(); stack.pop_back();
            if (t.is_true() || seen.count(t.id())) continue;
            if (t.is_false()) {
                bytes="(set-logic QF_NIA)\n(assert false)\n(check-sat)\n";
                return {t};
            }
            if (t.is_and()) {
                for (unsigned j=t.num_args(); j>0; --j) stack.push_back(t.arg(j-1));
            } else {
                seen.insert(t.id()); kept.push_back(t); stored.add(t);
            }
        }
    }
    bytes=std::string("(set-logic QF_NIA)\n")+Z3_solver_to_string(ctx,stored)+"\n(check-sat)\n";
    return kept;
}

// Traverse the shared DAG in postorder so an identical product is transformed once.
Terms transform(z3::context& ctx, const Terms& roots, double* stats) {
    Bounds intervals;
    for (const auto& t : roots) bound(t,intervals);
    for (const auto& [id,r]: intervals) {
        bool finite = r.low > -1000001 && r.high < 1000001 && r.low <= r.high;
        if (finite) ++stats[1];
        if (finite && r.high-r.low <= 15) ++stats[2];
    }
    std::unordered_map<unsigned,expr> rewritten;
    std::vector<std::pair<expr,bool>> pending;
    for (const auto& r: roots) pending.emplace_back(r,false);
    while (!pending.empty()) {
        auto [t,ready]=pending.back(); pending.pop_back();
        if (rewritten.count(t.id())) continue;
        unsigned n=t.num_args();
        if (!ready && n) {
            pending.emplace_back(t,true);
            for (unsigned i=0;i<n;++i) pending.emplace_back(t.arg(i),false);
            continue;
        }
        expr out=t;
        unsigned smallest=17, chosen=n, nonnumeric=0;
        std::vector<Z3_ast> children(n);
        bool changed=false;
        for (unsigned i=0;i<n;++i) {
            auto original=t.arg(i);
            const expr& child=rewritten.at(original.id());
            children[i]=child; changed |= original.id()!=child.id();
            if (!child.is_numeral()) ++nonnumeric;
            auto it=intervals.find(original.id());
            if (it==intervals.end()) continue;
            int width=it->second.high-it->second.low;
            if (it->second.low > -1000001 && it->second.high < 1000001 &&
                width>=0 && width<=15 && unsigned(width)<smallest) {
                smallest=unsigned(width); chosen=i;
            }
        }
        if (changed) out=expr(ctx,Z3_update_term(ctx,t,n,children.data()));
        auto kind=t.decl().decl_kind();
        if (kind==Z3_OP_MUL && nonnumeric>=2) {
            ++stats[3];
            if (chosen != n && stats[5]+smallest+1 <= 16384) {
                auto x=t.arg(chosen);
                expr other=ctx.int_val(1);
                for (unsigned i=0;i<n;++i) if (i!=chosen) other=other*expr(ctx,children[i]);
                const Range& r=intervals.at(x.id());
                out=linear_cases(x,other.simplify(),r.low,r.high);
                ++stats[4]; stats[5]+=smallest+1;
            }
        }
        if (kind==Z3_OP_OR) ++stats[6];
        if (kind==Z3_OP_ITE) ++stats[7];
        if (kind==Z3_OP_IDIV || kind==Z3_OP_MOD || kind==Z3_OP_REM) ++stats[8];
        if (intvar(t)) ++stats[9];
        rewritten.emplace(t.id(),out);
    }
    stats[0]=double(rewritten.size());
    if (!stats[4]) return roots;
    Terms reduced;
    for (const auto& r: roots) reduced.push_back(rewritten.at(r.id()).simplify());
    return reduced;
}
}

extern "C" const char* rewrite_formula(const char* text, double* stats) {
    try {
        std::fill(stats, stats+10, 0.);
        z3::context ctx;
        auto parsed=ctx.parse_string(text);
        std::string unchanged;
        auto raw=canonical(ctx,parsed,unchanged);
        auto reduced=transform(ctx,raw,stats);
        result=stats[4] ? serialize(ctx,reduced) : std::move(unchanged);
        failure.clear(); return result.c_str();
    } catch (const std::exception& e) {
        failure=e.what(); return nullptr;
    }
}
extern "C" const char* rewrite_error() { return failure.c_str(); }
