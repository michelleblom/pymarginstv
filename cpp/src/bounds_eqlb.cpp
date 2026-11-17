#include "marginstv/bounds_eqlb.hpp"

#include "marginstv/ballot_pass.hpp"

#include <algorithm>
#include <climits>
#include <functional>
#include <stdexcept>

namespace marginstv {

// ---------------------------------------------------------------- helpers

const TransferValue* Transfers::find(Cand c) const {
    for (const auto& t : items_) {
        if (t.c == c) {
            return &t;
        }
    }
    return nullptr;
}

void Transfers::set(Cand c, double lo, double hi) {
    for (auto& t : items_) {
        if (t.c == c) {
            t.lo = lo;
            t.hi = hi;
            return;
        }
    }
    items_.push_back({c, lo, hi});
}

std::vector<double> Transfers::dense_lo(int ncands) const {
    std::vector<double> out(static_cast<std::size_t>(ncands), 0.0);
    for (const auto& t : items_) {
        out[static_cast<std::size_t>(t.c)] = t.lo;
    }
    return out;
}

std::vector<double> Transfers::dense_hi(int ncands) const {
    std::vector<double> out(static_cast<std::size_t>(ncands), 0.0);
    for (const auto& t : items_) {
        out[static_cast<std::size_t>(t.c)] = t.hi;
    }
    return out;
}

CandSet RoundMasks::get(int round) const {
    const auto r = static_cast<std::size_t>(round);
    return r < rounds_.size() ? rounds_[r] : CandSet{};
}

void RoundMasks::merge(int round, const CandSet& add) {
    const auto r = static_cast<std::size_t>(round);
    if (r >= rounds_.size()) {
        rounds_.resize(r + 1);
    }
    rounds_[r].merge(add);
}

std::vector<int> gone_positions(std::span<const Cand> order_c, std::size_t len, int ncands) {
    std::vector<int> pos(static_cast<std::size_t>(ncands), -1);
    for (std::size_t i = 0; i < len && i < order_c.size(); ++i) {
        pos[static_cast<std::size_t>(order_c[i])] = static_cast<int>(i);
    }
    return pos;
}

std::vector<int> quota_rounds(const OrderQ& q, int ncands) {
    std::vector<int> out(static_cast<std::size_t>(ncands), INT_MAX);
    for (const auto& e : q) {
        out[static_cast<std::size_t>(e.c)] = e.lo;
    }
    return out;
}

namespace {

// The candidates processed so far in a walk, kept three ways as the
// Python keeps gone, gone_set and gone_pos.
struct Gone {
    Gone(std::span<const Cand> order_c, int len, int ncands)
        : list(order_c.begin(), order_c.begin() + len), set(ncands),
          pos(static_cast<std::size_t>(ncands), -1) {
        for (int i = 0; i < len; ++i) {
            set.set(list[static_cast<std::size_t>(i)]);
            pos[static_cast<std::size_t>(list[static_cast<std::size_t>(i)])] = i;
        }
    }
    void push(Cand c) {
        pos[static_cast<std::size_t>(c)] = static_cast<int>(list.size());
        list.push_back(c);
        set.set(c);
    }

    std::vector<Cand> list;
    CandSet set;
    std::vector<int> pos;
};

double py_max0(double v) { return v > 0 ? v : 0.0; }

// Lower bound from eliminating e while it stands above several continuing
// candidates at once (multi_elim_lb in stvtree.py). 'gaps' holds L(e) - U(c)
// per continuing c. Returns the best (sum of the m largest positive gaps +
// deficit_sum) / (m + 1) over m >= 1.
double multi_elim_lb(std::vector<double> gaps, double deficit_sum) {
    std::erase_if(gaps, [](double g) { return !(g > 0); });
    std::sort(gaps.begin(), gaps.end(), std::greater<>());
    double best = 0;
    double total = 0;
    double m = 0;
    for (const auto g : gaps) {
        m += 1;
        total += g;
        best = std::max(best, (total + deficit_sum) / (m + 1));
    }
    return best;
}

// Lower bound from eliminating e in a round where no standing candidate may
// hold a quota (elim_nq_lb in stvtree.py). 'gaps' holds T(e) - min(T(c),
// quota) per continuing c, and excess_sum the amounts by which they exceed
// the quota. Returns the best (sum of the m largest gaps + m * excess_sum +
// deficit_sum) / (m + 1) over m >= 1.
double elim_nq_lb(std::vector<double> gaps, double excess_sum, double deficit_sum) {
    std::sort(gaps.begin(), gaps.end(), std::greater<>());
    double best = 0;
    double total = 0;
    double m = 0;
    for (const auto g : gaps) {
        m += 1;
        total += g;
        best = std::max(best, (total + m * excess_sum + deficit_sum) / (m + 1));
    }
    return best;
}

// Per-thread scratch for calc_tallies' set of skipped seated candidates.
struct SeenStamps {
    std::vector<std::uint32_t> stamp;
    std::uint32_t gen = 0;

    std::uint32_t next(std::size_t n) {
        if (stamp.size() < n) {
            stamp.assign(n, 0);
            gen = 0;
        }
        if (++gen == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            gen = 1;
        }
        return gen;
    }
};

thread_local SeenStamps tls_seen;

// First preference on the ballot not yet processed, or -1.
int first_standing(std::span<const Pref> prefs, const CandSet& gone) {
    for (const auto p : prefs) {
        if (!gone.test(p)) {
            return p;
        }
    }
    return -1;
}

// First round of an outcome prefix that is padding. When a child fills the
// last seat, the candidates left are appended as eliminations, but the count
// ends once every seat is filled: those rounds never happen and must not add
// to any bound. Returns order_a.size() when there is no padding.
int padding_start(std::span<const int> order_a, int ncands) {
    auto i = static_cast<int>(order_a.size());
    if (i != ncands) {
        return i;
    }
    while (i > 0 && order_a[static_cast<std::size_t>(i - 1)] == 0) {
        --i;
    }
    return i;
}

} // namespace

double elim_round_lb(const std::vector<double>& tallies, Cand e, std::span<const Cand> others,
                     double quota, double deficit_sum, bool sumnq, bool multielim, bool elimnq) {
    const auto te = tallies[static_cast<std::size_t>(e)];
    std::vector<double> gaps;
    std::vector<double> capped;
    double most_gap = -std::numeric_limits<double>::infinity();
    double most_over = 0;
    double over_sum = 0;
    for (const auto c : others) {
        const auto tc = tallies[static_cast<std::size_t>(c)];
        gaps.push_back(te - tc);
        capped.push_back(te - std::min(tc, quota));
        most_gap = std::max(most_gap, te - tc);
        const auto over = py_max0(tc - quota);
        most_over = std::max(most_over, over);
        over_sum += over;
    }
    double lb = std::max({0.0, te - quota, 0.5 * most_gap, most_over});
    if (sumnq) {
        lb = std::max(lb, over_sum + py_max0(te - quota));
    }
    if (multielim) {
        lb = std::max(lb, multi_elim_lb(std::move(gaps), deficit_sum));
    }
    if (elimnq) {
        lb = std::max(lb, elim_nq_lb(std::move(capped), over_sum, deficit_sum));
    }
    return lb;
}

QValue calc_tallies_q_prefix(std::span<const Pref> prefs, double votes, std::span<const Cand> gone,
                             std::span<const int> gone_pos, const CandSet& winners,
                             std::span<const double> tv_lo, std::span<const int> qround) {
    auto value = votes;
    std::size_t bidx = 0;
    std::size_t eidx = 0;
    int move_r = -1;
    const auto nprefs = prefs.size();
    const auto ngone = gone.size();
    while (bidx < nprefs && eidx < ngone) {
        const auto bp = static_cast<Cand>(prefs[bidx]);
        const auto pos = gone_pos[static_cast<std::size_t>(bp)];
        if (pos >= 0 && static_cast<std::size_t>(pos) < eidx) {
            ++bidx;
            continue;
        }
        const auto ep = gone[eidx];
        if (!winners.test(ep)) {
            if (bp == ep) {
                move_r = static_cast<int>(eidx);
            }
            ++eidx;
        } else if (bidx > 0 && qround[static_cast<std::size_t>(bp)] <= move_r) {
            ++bidx;
        } else if (bp == ep) {
            value *= tv_lo[static_cast<std::size_t>(bp)];
            move_r = static_cast<int>(eidx);
            ++eidx;
            ++bidx;
        } else {
            ++eidx;
        }
    }
    return {value, move_r};
}

CalcTalliesPlan plan_calc_tallies(std::span<const Cand> gone, const CandSet& winners,
                                  const Transfers& transfer, int ncands) {
    CalcTalliesPlan plan;
    plan.gone = gone;
    plan.pos.assign(static_cast<std::size_t>(ncands), -1);
    plan.is_winner.resize(gone.size());
    for (std::size_t i = 0; i < gone.size(); ++i) {
        plan.pos[static_cast<std::size_t>(gone[i])] = static_cast<int>(i);
        plan.is_winner[i] = winners.test(gone[i]) ? 1 : 0;
    }
    plan.final_block = gone.size();
    while (plan.final_block > 0 && plan.is_winner[plan.final_block - 1] != 0) {
        --plan.final_block;
    }
    plan.tv_lo = transfer.dense_lo(ncands);
    plan.tv_hi = transfer.dense_hi(ncands);
    plan.has_tv.assign(static_cast<std::size_t>(ncands), 0);
    for (const auto& t : transfer.items()) {
        plan.has_tv[static_cast<std::size_t>(t.c)] = 1;
    }
    return plan;
}

Valuation calc_tallies(std::span<const Pref> prefs, double votes, const CalcTalliesPlan& plan) {
    auto slb = votes;
    auto elb = votes;
    auto ub = votes;
    const auto gen = tls_seen.next(plan.pos.size());
    auto& seen = tls_seen.stamp;

    std::size_t bidx = 0;
    std::size_t eidx = 0;
    bool seat_block = false;
    const auto ngone = plan.gone.size();
    while (bidx < prefs.size() && eidx < ngone) {
        const auto bp = static_cast<std::size_t>(prefs[bidx]);
        const auto ep = static_cast<std::size_t>(plan.gone[eidx]);
        const auto bpos = plan.pos[bp];
        if (plan.is_winner[eidx] == 0) {
            ++eidx;
        } else if (bpos >= 0 && static_cast<std::size_t>(bpos) < eidx &&
                   plan.is_winner[static_cast<std::size_t>(bpos)] == 0) {
            seat_block = false;
            ++bidx;
        } else if (bp == ep) {
            if (plan.has_tv[bp] == 0) {
                throw std::runtime_error("seated candidate has no transfer value");
            }
            elb *= plan.tv_lo[bp];
            if (eidx >= plan.final_block) {
                slb *= 0;
            } else {
                slb *= plan.tv_lo[bp];
            }
            if (!seat_block) {
                ub *= plan.tv_hi[bp];
            }
            seat_block = true;
            ++eidx;
            ++bidx;
        } else if (seen[bp] == gen) {
            ++bidx;
        } else {
            seen[ep] = gen;
            ++eidx;
        }
    }
    return {slb, elb, ub};
}

// ---------------------------------------------------------------- quota-prefix mode

namespace {

// Elimination bound for a -weakseed block, valid for every order in which
// its candidates go (block_elim_lb in stvtree.py). Tallies only rise while
// candidates are eliminated, so when c*, the block candidate with the
// largest tally at the block's start, is eliminated, c* holds at least
// start[c*] and each candidate standing after the block at most end[d].
double block_elim_lb(double elim_lb, const std::vector<double>& start,
                     const std::vector<double>& end, std::span<const Cand> block,
                     const std::vector<Cand>& standing, double quota, double deficit_sum,
                     bool multielim, bool elimnq) {
    // Python's max(): the first candidate with the largest tally.
    auto cstar = block[0];
    for (const auto c : block) {
        if (start[static_cast<std::size_t>(c)] > start[static_cast<std::size_t>(cstar)]) {
            cstar = c;
        }
    }
    const auto top = start[static_cast<std::size_t>(cstar)];
    std::vector<double> gaps;
    for (const auto d : standing) {
        gaps.push_back(top - end[static_cast<std::size_t>(d)]);
    }
    auto biggest = gaps[0];
    for (const auto g : gaps) {
        if (g > biggest) {
            biggest = g;
        }
    }
    elim_lb = std::max(elim_lb, py_max0(0.5 * biggest));
    if (multielim) {
        elim_lb = std::max(elim_lb, multi_elim_lb(gaps, deficit_sum));
    }
    if (elimnq) {
        double excess_sum = 0;
        std::vector<double> capped;
        for (const auto d : standing) {
            excess_sum += py_max0(start[static_cast<std::size_t>(d)] - quota);
        }
        for (const auto d : standing) {
            capped.push_back(top - std::min(end[static_cast<std::size_t>(d)], quota));
        }
        elim_lb = std::max(elim_lb, elim_nq_lb(std::move(capped), excess_sum, deficit_sum));
    }
    return elim_lb;
}

struct QPlan {
    std::vector<double> tv_lo;
    std::vector<int> qround;
};

// Round tallies when every ballot sits with its first standing candidate.
std::vector<double> round_tallies_q(const BoundInputs& bi, const Gone& gone,
                                    const CandSet& winners, const QPlan& plan) {
    const auto& ballots = bi.election->ballots;
    std::vector<double> tallies(static_cast<std::size_t>(bi.ncands), 0.0);
    struct Rec {
        int first;
        double value;
    };
    ordered_ballot_pass<Rec>(
        ballots.size(),
        [&](std::size_t b, Rec& rec) {
            const auto prefs = ballots.prefs(b);
            rec.first = first_standing(prefs, gone.set);
            if (rec.first < 0) {
                return false;
            }
            rec.value = calc_tallies_q_prefix(prefs, static_cast<double>(ballots.votes(b)),
                                              gone.list, gone.pos, winners, plan.tv_lo,
                                              plan.qround)
                            .value;
            return true;
        },
        [&](std::size_t, const Rec& rec) { tallies[static_cast<std::size_t>(rec.first)] += rec.value; });
    return tallies;
}

// The candidate a ballot is credited to when ballots that last moved at or
// after a candidate's quota round skip that candidate.
struct Credit {
    int target;
    double value;
};

// Shared by the seating rounds of the bound and by backcompute_nq_bound:
// skips gone candidates; a candidate with a quota round at or before the
// ballot's last move is passed over; otherwise the ballot stops there.
Credit credit_ballot(std::span<const Pref> prefs, double votes, const Gone& gone,
                     std::span<const int> gone_pos, const CandSet& winners, const QPlan& plan) {
    bool valued = false;
    QValue qv{0, -1};
    for (const auto p : prefs) {
        if (gone.set.test(p)) {
            continue;
        }
        if (!valued) {
            qv = calc_tallies_q_prefix(prefs, votes, gone.list, gone_pos, winners, plan.tv_lo,
                                       plan.qround);
            valued = true;
        }
        if (plan.qround[p] <= qv.move_r) {
            continue;
        }
        return {p, qv.value};
    }
    return {-1, 0};
}

std::vector<double> credited_tallies(const BoundInputs& bi, const Gone& gone,
                                     std::span<const int> gone_pos, const CandSet& winners,
                                     const QPlan& plan) {
    const auto& ballots = bi.election->ballots;
    std::vector<double> tallies(static_cast<std::size_t>(bi.ncands), 0.0);
    ordered_ballot_pass<Credit>(
        ballots.size(),
        [&](std::size_t b, Credit& rec) {
            rec = credit_ballot(ballots.prefs(b), static_cast<double>(ballots.votes(b)), gone,
                                gone_pos, winners, plan);
            return rec.target >= 0;
        },
        [&](std::size_t, const Credit& rec) {
            tallies[static_cast<std::size_t>(rec.target)] += rec.value;
        });
    return tallies;
}

// No-quota bound for the seating at round i, worked out after the walk
// (backcompute_nq_bound). Returns the bound and the candidates it covers.
std::pair<double, CandSet> backcompute_nq_bound(int i, const EqlbCtx& walked, const BoundInputs& bi,
                                                std::span<const Cand> order_c, const OrderQ& q,
                                                std::span<const int> walked_pos, bool sumnq) {
    const Gone gone(order_c, i, bi.ncands);
    const auto already = walked.nq_cons_added.get(i);
    // Standing candidates whose quota round is later than i: none may hold a
    // quota in round i.
    std::vector<Cand> held;
    std::vector<Cand> rem_qs;
    for (const auto& e : q) {
        if (!gone.set.test(e.c) && e.lo > i) {
            held.push_back(e.c);
            if (!already.test(e.c)) {
                rem_qs.push_back(e.c);
            }
        }
    }
    // -sumnq: a standing candidate not seated in the prefix cannot hold a quota
    // in round i either. An elimination follows round i, and no one may hold a
    // quota then; in a padded leaf, all seats are filled and there are never
    // more quotas than seats.
    if (sumnq) {
        for (int c = 0; c < bi.ncands; ++c) {
            if (!gone.set.test(c) && find_q(q, c) == nullptr) {
                held.push_back(c);
                if (!already.test(c)) {
                    rem_qs.push_back(c);
                }
            }
        }
    }
    CandSet added(bi.ncands);
    double nqlb = 0;
    if (rem_qs.empty()) {
        return {nqlb, added};
    }

    std::vector<double> tallies;
    if (i == 0) {
        tallies = bi.fp;
    } else {
        const QPlan plan{walked.transfer.dense_lo(bi.ncands), quota_rounds(q, bi.ncands)};
        tallies = credited_tallies(bi, gone, walked_pos, walked.winners, plan);
    }
    for (const auto c : rem_qs) {
        nqlb = std::max(nqlb, tallies[static_cast<std::size_t>(c)] - static_cast<double>(bi.quota));
        added.set(c);
    }

    // -sumnq: the excesses of everyone held under the quota in round i add up.
    if (sumnq) {
        double total = 0;
        for (const auto c : held) {
            total +=
                py_max0(tallies[static_cast<std::size_t>(c)] - static_cast<double>(bi.quota));
        }
        nqlb = std::max(nqlb, total);
    }
    return {nqlb, added};
}

} // namespace

RoundTallies compute_round_tallies_q_prefix(const EqlbCtx& ctx, const BoundInputs& bi,
                                            std::span<const Cand> order_c, const OrderQ& q) {
    const Gone gone(order_c, ctx.round, bi.ncands);
    const QPlan plan{ctx.transfer.dense_lo(bi.ncands), quota_rounds(q, bi.ncands)};
    RoundTallies rt;
    rt.tallies = round_tallies_q(bi, gone, ctx.winners, plan);
    return rt;
}

EqlbCtx compute_eqlb_stv26_qprefix(const EqlbCtx& in, const BoundInputs& bi, const PrefixRef& p,
                                   const RoundTallies* elim_tallies, bool transfers_only,
                                   bool sumq, bool multielim, bool sumnq, bool elimnq,
                                   int block_depth) {
    EqlbCtx out = in;
    const auto start = in.round;
    Gone gone(p.order_c, start, bi.ncands);
    const auto& q = *p.order_q;
    const auto n = bi.ncands;
    const auto quota = static_cast<double>(bi.quota);
    const auto pxlen = static_cast<int>(p.order_c.size());
    const auto qround = quota_rounds(q, n);
    const auto padfrom = padding_start(p.order_a, n);

    // -weakseed blocks: the block, as (start, end), holding each round.
    std::vector<std::pair<int, int>> block_at(static_cast<std::size_t>(std::max(pxlen, 0)), {-1, -1});
    if (p.blocks != nullptr) {
        for (const auto& se : *p.blocks) {
            for (int r = se.first; r < se.second && r < pxlen; ++r) {
                block_at[static_cast<std::size_t>(r)] = se;
            }
        }
    }
    std::vector<double> block_tallies;

    for (int i = start; i < pxlen; ++i) {
        const auto ce = p.order_c[static_cast<std::size_t>(i)];
        const auto cei = static_cast<std::size_t>(ce);

        if (p.order_a[static_cast<std::size_t>(i)] == 0) {
            // Padded rounds add nothing.
            if (transfers_only || i >= padfrom) {
                gone.push(ce);
                continue;
            }

            const auto [bs, be] = block_at[static_cast<std::size_t>(i)];
            if (bs >= 0) {
                // A block stands for every order of its candidates, so no
                // round inside it may assume who was eliminated when. Only
                // its start and end states are the same in every order.
                if (i == bs) {
                    if (i == 0) {
                        block_tallies = bi.fp;
                    } else if (i == start && elim_tallies != nullptr) {
                        block_tallies = elim_tallies->tallies;
                    } else {
                        const QPlan plan{out.transfer.dense_lo(n), qround};
                        block_tallies = round_tallies_q(bi, gone, out.winners, plan);
                    }

                    // Nobody holds a quota at the start of the block.
                    CandSet mask = out.nq_cons_added.get(i);
                    for (int c = 0; c < n; ++c) {
                        if (gone.set.test(c)) {
                            continue;
                        }
                        out.no_quota_lb = std::max(
                            out.no_quota_lb,
                            py_max0(block_tallies[static_cast<std::size_t>(c)] - quota));
                        if (c != ce) {
                            mask.set(c);
                        }
                    }
                    out.nq_cons_added.merge(i, mask);
                    if (sumnq) {
                        double total = 0;
                        for (int c = 0; c < n; ++c) {
                            if (!gone.set.test(c)) {
                                total += py_max0(block_tallies[static_cast<std::size_t>(c)] - quota);
                            }
                        }
                        out.no_quota_lb = std::max(out.no_quota_lb, total);
                    }
                }

                gone.push(ce);

                if (i == be - 1) {
                    const QPlan plan{out.transfer.dense_lo(n), qround};
                    const auto end_tallies = round_tallies_q(bi, gone, out.winners, plan);
                    std::vector<Cand> standing;
                    for (int c = 0; c < n; ++c) {
                        if (!gone.set.test(c)) {
                            standing.push_back(c);
                        }
                    }
                    const auto block = p.order_c.subspan(static_cast<std::size_t>(bs),
                                                         static_cast<std::size_t>(be - bs));
                    out.elim_lb = block_elim_lb(out.elim_lb, block_tallies, end_tallies, block,
                                                standing, quota, out.deficit_sum, multielim,
                                                elimnq);
                    // block_depth: for the block's largest candidates l, a
                    // survivor holds at most its tally with every other block
                    // candidate gone and l still standing when l goes.
                    std::vector<Cand> by_tally(block.begin(), block.end());
                    std::stable_sort(by_tally.begin(), by_tally.end(), [&](Cand a, Cand b) {
                        return -block_tallies[static_cast<std::size_t>(a)] <
                               -block_tallies[static_cast<std::size_t>(b)];
                    });
                    const auto depth = std::min<std::size_t>(
                        by_tally.size(), static_cast<std::size_t>(std::max(block_depth, 0)));
                    for (std::size_t li = 0; li < depth; ++li) {
                        const auto l = by_tally[li];
                        std::vector<Cand> list_l;
                        for (const auto c : gone.list) {
                            if (c != l) {
                                list_l.push_back(c);
                            }
                        }
                        const Gone gone_l(list_l, static_cast<int>(list_l.size()), n);
                        const auto end_l = round_tallies_q(bi, gone_l, out.winners, plan);
                        const Cand single[1] = {l};
                        out.elim_lb = block_elim_lb(out.elim_lb, block_tallies, end_l, single,
                                                    standing, quota, out.deficit_sum, multielim,
                                                    elimnq);
                    }
                }
                continue;
            }

            std::vector<double> computed;
            const std::vector<double>* tallies = nullptr;
            if (i == 0) {
                tallies = &bi.fp;
            } else if (i == start && elim_tallies != nullptr) {
                tallies = &elim_tallies->tallies;
            } else {
                const QPlan plan{out.transfer.dense_lo(n), qround};
                computed = round_tallies_q(bi, gone, out.winners, plan);
                tallies = &computed;
            }
            const auto& t = *tallies;
            out.no_quota_lb = std::max(out.no_quota_lb, py_max0(t[cei] - quota));
            CandSet mask = out.nq_cons_added.get(i);
            std::vector<double> gaps;
            for (int c = 0; c < n; ++c) {
                if (gone.set.test(c) || c == ce) {
                    continue;
                }
                const auto ci = static_cast<std::size_t>(c);
                out.elim_lb = std::max(out.elim_lb, py_max0(0.5 * (t[cei] - t[ci])));
                out.no_quota_lb = std::max(out.no_quota_lb, py_max0(t[ci] - quota));
                mask.set(c);
                if (multielim) {
                    gaps.push_back(t[cei] - t[ci]);
                }
            }
            out.nq_cons_added.merge(i, mask);

            // -sumnq: a changed ballot lowers the standing candidates' tallies
            // in this round by at most 1 in total, so their excesses over the
            // quota add up. Summed in the Python's order: others, then ce.
            if (sumnq) {
                double total = 0;
                for (int c = 0; c < n; ++c) {
                    if (!gone.set.test(c) && c != ce) {
                        total += py_max0(t[static_cast<std::size_t>(c)] - quota);
                    }
                }
                total += py_max0(t[cei] - quota);
                out.no_quota_lb = std::max(out.no_quota_lb, total);
            }

            if (multielim) {
                out.elim_lb = std::max(out.elim_lb, multi_elim_lb(std::move(gaps), out.deficit_sum));
            }

            // -elimnq: lowering e and lowering an over-quota candidate use up
            // the same budget, so the excesses join the elimination gaps.
            if (elimnq) {
                double excess_sum = 0;
                std::vector<double> capped;
                for (int c = 0; c < n; ++c) {
                    if (gone.set.test(c) || c == ce) {
                        continue;
                    }
                    const auto tc = t[static_cast<std::size_t>(c)];
                    excess_sum += py_max0(tc - quota);
                    capped.push_back(t[cei] - std::min(tc, quota));
                }
                out.elim_lb = std::max(
                    out.elim_lb, elim_nq_lb(std::move(capped), excess_sum, out.deficit_sum));
            }
        } else {
            // The precomputed round tallies stand in for the ballot walk when
            // every standing candidate with a quota round reaches it no
            // earlier than this round (see the Python for the argument).
            bool reuse = i > 0 && i == start && elim_tallies != nullptr;
            if (reuse) {
                const auto* ceq = find_q(q, ce);
                reuse = ceq != nullptr && ceq->lo == i;
                for (const auto& e : q) {
                    if (reuse && !gone.set.test(e.c) && e.lo < i) {
                        reuse = false;
                    }
                }
            }

            std::vector<double> computed;
            const std::vector<double>* max_tallies = nullptr;
            if (i == 0) {
                max_tallies = &bi.fp;
            } else if (reuse) {
                max_tallies = &elim_tallies->tallies;
            } else {
                const QPlan plan{out.transfer.dense_lo(n), qround};
                computed = credited_tallies(bi, gone, gone.pos, out.winners, plan);
                max_tallies = &computed;
            }
            const auto& mt = *max_tallies;

            if (!transfers_only) {
                double shortfall = 0;
                for (int c = 0; c < n; ++c) {
                    if (gone.set.test(c)) {
                        continue;
                    }
                    const auto* cq = find_q(q, c);
                    if (cq != nullptr && cq->lo <= i) {
                        const auto need = quota - mt[static_cast<std::size_t>(c)];
                        out.quota_lb = std::max(out.quota_lb, need);
                        shortfall += py_max0(need);
                    }
                }

                // -sumq: votes changed to lift a short candidate to the quota
                // are used up there, so shortfalls of different candidates add.
                if (sumq) {
                    out.quota_lb = std::max(out.quota_lb, out.deficit_sum + shortfall);
                }
            }

            if (find_q(q, ce) != nullptr) {
                out.winners.set(ce);
                const auto cmax = mt[cei];
                const auto value = quota > cmax ? quota : cmax;
                const auto tv = (value - quota) / value;
                out.transfer.set(ce, tv, tv);

                if (sumq && !transfers_only) {
                    out.deficit_sum += py_max0(quota - cmax);
                }

                if (!transfers_only) {
                    double displacement_cost = 0;
                    if (gone.list.empty()) {
                        bool any = false;
                        double fp_others_max = 0;
                        for (int c = 0; c < n; ++c) {
                            if (gone.set.test(c) || c == ce) {
                                continue;
                            }
                            const auto v = bi.fp[static_cast<std::size_t>(c)];
                            if (!any || v > fp_others_max) {
                                fp_others_max = v;
                                any = true;
                            }
                        }
                        displacement_cost = py_max0(0.5 * (fp_others_max - cmax));
                    }
                    out.quota_lb = std::max({out.quota_lb, quota - cmax, displacement_cost});
                }
            }
        }
        gone.push(ce);
    }

    // Coming out of a seating block into eliminations: work back over the
    // block, adding the no-quota bounds that are now unambiguous.
    int lastseat = pxlen - 1;
    while (lastseat >= 0 && p.order_a[static_cast<std::size_t>(lastseat)] == 0) {
        --lastseat;
    }
    if (!transfers_only && lastseat >= 0 && lastseat < pxlen - 1 &&
        (pxlen == n || (lastseat >= 1 && p.order_a[static_cast<std::size_t>(lastseat - 1)] == 1))) {
        for (int j = lastseat; j >= 0 && p.order_a[static_cast<std::size_t>(j)] == 1; --j) {
            const auto [nqlb, nqs] = backcompute_nq_bound(j, out, bi, p.order_c, q, gone.pos, sumnq);
            out.no_quota_lb = std::max(out.no_quota_lb, nqlb);
            out.nq_cons_added.merge(j, nqs);
        }
    }

    out.round = pxlen;
    return out;
}

double backcompute_seating_run(const EqlbCtx& walked, const BoundInputs& bi,
                               std::span<const Cand> order_c, std::span<const int> order_a,
                               const OrderQ& q, bool sumnq) {
    double val = 0.0;
    const auto last = static_cast<int>(order_a.size()) - 1;
    if (last >= 1 && order_a[static_cast<std::size_t>(last)] == 1 &&
        order_a[static_cast<std::size_t>(last - 1)] == 1) {
        const auto pos = gone_positions(order_c, order_c.size(), bi.ncands);
        for (int j = last; j >= 0 && order_a[static_cast<std::size_t>(j)] == 1; --j) {
            const auto [nqlb, nqs] = backcompute_nq_bound(j, walked, bi, order_c, q, pos, sumnq);
            (void)nqs;
            val = std::max(val, nqlb);
        }
    }
    return val;
}

// ---------------------------------------------------------------- range mode

RoundTallies compute_round_tallies(const EqlbCtx& ctx, const BoundInputs& bi,
                                   std::span<const Cand> order_c) {
    const Gone gone(order_c, ctx.round, bi.ncands);
    const auto plan = plan_calc_tallies(gone.list, ctx.winners, ctx.transfer, bi.ncands);
    const auto& ballots = bi.election->ballots;
    const auto n = static_cast<std::size_t>(bi.ncands);
    RoundTallies rt;
    rt.ub_first.assign(n, 0.0);
    rt.ub_present.assign(n, 0.0);
    rt.elb_gain.assign(n, 0.0);
    rt.slb_first.assign(n, 0.0);

    struct Rec {
        int first;
        Valuation v;
    };
    ordered_ballot_pass<Rec>(
        ballots.size(),
        [&](std::size_t b, Rec& rec) {
            const auto prefs = ballots.prefs(b);
            rec.first = first_standing(prefs, gone.set);
            if (rec.first < 0) {
                return false;
            }
            rec.v = calc_tallies(prefs, static_cast<double>(ballots.votes(b)), plan);
            return true;
        },
        [&](std::size_t b, const Rec& rec) {
            const auto f = static_cast<std::size_t>(rec.first);
            rt.ub_first[f] += rec.v.ub;
            rt.slb_first[f] += rec.v.slb;
            const auto prefs = ballots.prefs(b);
            if (prefs[0] != rec.first) {
                rt.elb_gain[f] += rec.v.elb;
            }
            for (const auto p : prefs) {
                if (!gone.set.test(p)) {
                    rt.ub_present[p] += rec.v.ub;
                }
            }
        });
    return rt;
}

EqlbCtx compute_eqlb_stv26(const EqlbCtx& in, const BoundInputs& bi, const PrefixRef& p,
                           const RoundTallies* precomputed, bool transfers_only, bool sumq,
                           bool multielim) {
    EqlbCtx out = in;
    const auto start = in.round;
    Gone gone(p.order_c, start, bi.ncands);
    const auto& q = *p.order_q;
    const auto n = bi.ncands;
    const auto quota = static_cast<double>(bi.quota);
    const auto pxlen = static_cast<int>(p.order_c.size());
    const auto& ballots = bi.election->ballots;
    const auto padfrom = padding_start(p.order_a, n);

    for (int i = start; i < pxlen; ++i) {
        const auto ce = p.order_c[static_cast<std::size_t>(i)];
        const auto cei = static_cast<std::size_t>(ce);

        if (p.order_a[static_cast<std::size_t>(i)] == 0) {
            // Padded rounds add nothing.
            if (transfers_only || i >= padfrom) {
                gone.push(ce);
                continue;
            }
            auto min_ce = bi.fp[cei];
            // max_others: candidate -> upper bound on their tally.
            std::vector<double> max_others(static_cast<std::size_t>(n), 0.0);
            std::vector<char> in_others(static_cast<std::size_t>(n), 0);
            if (i == 0) {
                for (int c = 0; c < n; ++c) {
                    if (c != ce) {
                        in_others[static_cast<std::size_t>(c)] = 1;
                        max_others[static_cast<std::size_t>(c)] = bi.fp[static_cast<std::size_t>(c)];
                    }
                }
            } else if (i == start && precomputed != nullptr) {
                for (int c = 0; c < n; ++c) {
                    if (!gone.set.test(c) && c != ce) {
                        in_others[static_cast<std::size_t>(c)] = 1;
                        max_others[static_cast<std::size_t>(c)] =
                            precomputed->ub_first[static_cast<std::size_t>(c)];
                    }
                }
                min_ce += precomputed->elb_gain[cei];
            } else {
                for (int c = 0; c < n; ++c) {
                    if (!gone.set.test(c) && c != ce) {
                        in_others[static_cast<std::size_t>(c)] = 1;
                    }
                }
                const auto plan = plan_calc_tallies(gone.list, out.winners, out.transfer, n);
                struct Rec {
                    int first;
                    double elb;
                    double ub;
                };
                ordered_ballot_pass<Rec>(
                    ballots.size(),
                    [&](std::size_t b, Rec& rec) {
                        const auto prefs = ballots.prefs(b);
                        rec.first = first_standing(prefs, gone.set);
                        if (rec.first < 0) {
                            return false;
                        }
                        if (rec.first == ce && prefs[0] == ce) {
                            return false; // first preferences are in fp already
                        }
                        const auto v =
                            calc_tallies(prefs, static_cast<double>(ballots.votes(b)), plan);
                        rec.elb = v.elb;
                        rec.ub = v.ub;
                        return true;
                    },
                    [&](std::size_t, const Rec& rec) {
                        if (rec.first != ce) {
                            max_others[static_cast<std::size_t>(rec.first)] += rec.ub;
                        } else {
                            min_ce += rec.elb;
                        }
                    });
            }
            std::vector<double> gaps;
            for (int c = 0; c < n; ++c) {
                if (in_others[static_cast<std::size_t>(c)] != 0) {
                    const auto gap = min_ce - max_others[static_cast<std::size_t>(c)];
                    out.elim_lb = std::max(out.elim_lb, py_max0(0.5 * gap));
                    if (multielim) {
                        gaps.push_back(gap);
                    }
                }
            }
            if (multielim) {
                out.elim_lb = std::max(out.elim_lb, multi_elim_lb(std::move(gaps), out.deficit_sum));
            }
        } else if (find_q(q, ce) != nullptr) {
            double lb_value = 0;
            double ub_value = 0;
            if (i == 0) {
                lb_value = bi.fp[cei];
                ub_value = lb_value;
            } else if (i == start && precomputed != nullptr) {
                lb_value = precomputed->slb_first[cei];
                ub_value = p.order_a[static_cast<std::size_t>(i - 1)] == 1
                               ? precomputed->ub_present[cei]
                               : precomputed->ub_first[cei];
            } else {
                const bool ambiguous = i >= 1 && p.order_a[static_cast<std::size_t>(i - 1)] == 1;
                const auto plan = plan_calc_tallies(gone.list, out.winners, out.transfer, n);
                struct Rec {
                    bool first_is_ce;
                    double slb;
                    double ub;
                };
                ordered_ballot_pass<Rec>(
                    ballots.size(),
                    [&](std::size_t b, Rec& rec) {
                        const auto prefs = ballots.prefs(b);
                        const auto first = first_standing(prefs, gone.set);
                        if (first < 0) {
                            return false;
                        }
                        rec.first_is_ce = first == ce;
                        bool counts = rec.first_is_ce;
                        if (!counts && ambiguous) {
                            for (const auto x : prefs) {
                                if (x == ce) {
                                    counts = true;
                                    break;
                                }
                            }
                        }
                        if (!counts) {
                            return false;
                        }
                        const auto v =
                            calc_tallies(prefs, static_cast<double>(ballots.votes(b)), plan);
                        rec.slb = v.slb;
                        rec.ub = v.ub;
                        return true;
                    },
                    [&](std::size_t, const Rec& rec) {
                        if (rec.first_is_ce) {
                            lb_value += rec.slb;
                        }
                        // Ambiguous rounds credit every ballot still ranking ce.
                        ub_value += rec.ub;
                    });
            }

            out.winners.set(ce);
            const auto cmax = ub_value;
            lb_value = quota > lb_value ? quota : lb_value;
            ub_value = lb_value > ub_value ? lb_value : ub_value;
            out.transfer.set(ce, (lb_value - quota) / lb_value, (ub_value - quota) / ub_value);

            if (!transfers_only) {
                double displacement_cost = 0;
                if (gone.list.empty()) {
                    bool any = false;
                    double fp_others_max = 0;
                    for (int c = 0; c < n; ++c) {
                        if (gone.set.test(c) || c == ce) {
                            continue;
                        }
                        const auto v = bi.fp[static_cast<std::size_t>(c)];
                        if (!any || v > fp_others_max) {
                            fp_others_max = v;
                            any = true;
                        }
                    }
                    displacement_cost = py_max0(0.5 * (fp_others_max - cmax));
                }
                out.quota_lb = std::max({out.quota_lb, quota - cmax, displacement_cost});
            }

            // -sumq: shortfalls of winners seated by quota add up.
            if (sumq && !transfers_only) {
                out.deficit_sum += py_max0(quota - cmax);
                out.quota_lb = std::max(out.quota_lb, out.deficit_sum);
            }
        }
        gone.push(ce);
    }

    EqlbCtx result;
    result.ncands = n;
    result.transfer = std::move(out.transfer);
    result.elim_lb = out.elim_lb;
    result.quota_lb = out.quota_lb;
    result.no_quota_lb = 0;
    result.winners = std::move(out.winners);
    result.round = pxlen;
    result.deficit_sum = out.deficit_sum;
    return result;
}

EqlbCtx compute_eqlb_bst19(const EqlbCtx& in, const BoundInputs& bi, const PrefixRef& p) {
    auto elim_lb = in.elim_lb;
    auto quota_lb = in.quota_lb;
    auto winners = in.winners;
    const auto start = in.round;
    Gone gone(p.order_c, start, bi.ncands);
    const auto& q = *p.order_q;
    const auto n = bi.ncands;
    const auto quota = static_cast<double>(bi.quota);
    const auto pxlen = static_cast<int>(p.order_c.size());
    const auto& ballots = bi.election->ballots;
    const auto padfrom = padding_start(p.order_a, n);

    for (int i = start; i < pxlen; ++i) {
        const auto ce = p.order_c[static_cast<std::size_t>(i)];
        const auto cei = static_cast<std::size_t>(ce);

        // Padded rounds add nothing.
        if (i >= padfrom) {
            gone.push(ce);
            continue;
        }

        if (p.order_a[static_cast<std::size_t>(i)] == 0) {
            auto min_ce = bi.fp[cei];
            std::vector<double> max_others(static_cast<std::size_t>(n), 0.0);
            std::vector<char> in_others(static_cast<std::size_t>(n), 0);
            if (i == 0) {
                for (int c = 0; c < n; ++c) {
                    if (c != ce) {
                        in_others[static_cast<std::size_t>(c)] = 1;
                        max_others[static_cast<std::size_t>(c)] = bi.fp[static_cast<std::size_t>(c)];
                    }
                }
            } else {
                for (int c = 0; c < n; ++c) {
                    if (!gone.set.test(c) && c != ce) {
                        in_others[static_cast<std::size_t>(c)] = 1;
                    }
                }
                // Vote counts are whole numbers, so these sums are exact in
                // any order.
                for (std::size_t b = 0; b < ballots.size(); ++b) {
                    const auto prefs = ballots.prefs(b);
                    int first = -1;
                    bool through_winner = false;
                    for (const auto x : prefs) {
                        if (first < 0 && !gone.set.test(x)) {
                            first = x;
                        }
                        if (winners.test(x)) {
                            through_winner = true;
                        }
                    }
                    if (first < 0) {
                        continue;
                    }
                    const auto votes = static_cast<double>(ballots.votes(b));
                    if (first != ce) {
                        max_others[static_cast<std::size_t>(first)] += votes;
                    } else if (prefs[0] != ce && !through_winner) {
                        min_ce += votes;
                    }
                }
            }
            for (int c = 0; c < n; ++c) {
                if (in_others[static_cast<std::size_t>(c)] != 0) {
                    elim_lb = std::max(
                        elim_lb, py_max0(0.5 * (min_ce - max_others[static_cast<std::size_t>(c)])));
                }
            }
        } else {
            winners.set(ce);
            if (find_q(q, ce) != nullptr) {
                double cmax = 0;
                if (i == 0) {
                    cmax = bi.fp[cei];
                } else {
                    for (std::size_t b = 0; b < ballots.size(); ++b) {
                        if (first_standing(ballots.prefs(b), gone.set) == ce) {
                            cmax += static_cast<double>(ballots.votes(b));
                        }
                    }
                }
                quota_lb = std::max(quota_lb, quota - cmax);
            }
        }
        gone.push(ce);
    }

    EqlbCtx result;
    result.ncands = n;
    result.elim_lb = elim_lb;
    result.quota_lb = quota_lb;
    result.no_quota_lb = 0;
    result.winners = std::move(winners);
    result.round = pxlen;
    return result;
}

} // namespace marginstv
