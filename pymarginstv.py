#
#    Copyright (C) 2025  Michelle Blom, Alexander Ek
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU Affero General Public License as published
#    by the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU Affero General Public License for more details.
#
#    You should have received a copy of the GNU Affero General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import argparse
import gc
import math
from time import perf_counter
import time

from utils import read_ballots_txt, read_ballots_json, \
    read_ballots_blt, simulate_stv, compute_weub, compute_simple_ub, \
    starting_ub_order

from stvtree import treestv


if __name__ == "__main__":
    t0_start = perf_counter()
    parser = argparse.ArgumentParser()

    # Input: stv data file
    parser.add_argument('-d', dest='data')

    # Input: number of seats in election
    parser.add_argument('-s', dest='seats', type=int)

    # Input: acceptable gap to which to solve MINLPs
    parser.add_argument('-g', dest='gap', type=float, default=0.01)

    # Input: acceptable difference between running lower and upper bounds
    # on "margin lower bound", will trigger termination of algorithm.
    parser.add_argument('-agap', dest='agap', type=int, default=1)
   
    # Input: whether to merge eliminated candidates or not
    parser.add_argument('-m', action='store_true', default=False)
 
    # Input: max solve time (s) for MINLPs for non-leaf nodes
    parser.add_argument('-t', dest='time', type=int, default=100)
    
    # Input: max solve time (s) for MINLPs for leaf nodes
    parser.add_argument('-thard', dest='thard', type=int, default=150)
    
    # Input: Number of children to evaluate in parallel, default 1
    parser.add_argument('-pc', type=int, default=1)

    # Input: do not let -pc be reduced when the machine's free memory
    # cannot hold that many worker processes (see cap_worker_count).
    parser.add_argument('-nopccap', action='store_true', default=False)

    # Input: max solve time (s) for algorithm 
    parser.add_argument('-limit', type=int, default=10000)

    # Input: whether to compute displacement lower bound (no caching)
    parser.add_argument('-dlb', action='store_true', default=False)

    # Input: whether to compute displacement lower bound (with caching)
    parser.add_argument('-dlbc', action='store_true', default=False)

    # Input: whether to use enhanced pruning strategy
    parser.add_argument('-lse', action='store_true', default=False)

    # Input: whether to use new eqlb bounding mechanism (without caching)
    parser.add_argument('-eqlb', action='store_true', default=False)

    # Input: whether to use new eqlb bounding mechanism (with caching)
    parser.add_argument('-eqlbc', action='store_true', default=False)

    # Input: whether to precomputed tallies for use in elimination rounds 
    parser.add_argument('-prec_et', action='store_true', default=False)

    # Input: whether to only use lower bounding heuristics during search
    parser.add_argument("-nominlps", action='store_true', default=False)

    # Flag true when we want to solve MINLPs/NLPs for all nodes (if 
    # pre-computed lowerbounds are less than running RUL/UB)
    parser.add_argument("-allminlps", action='store_true', default=False)
    
    parser.add_argument("-just_sim", action='store_true', default=False)

    parser.add_argument("-displayname", dest='displayname', default=None)

    parser.add_argument("-ub", type=int, default=None)

    # Input: whether to include quota achievement as part of the order
    # prefixes created and searched through by the margin computation method.
    parser.add_argument("-useqprefix", action='store_true', default=False)

    # Parallelism granularity for the branch-and-bound expansion phase.
    # Default (off): parallelise over node expansion (one worker per popped
    # node). With --evalpara: parallelise over child evaluation (eval_child)
    # across all children of the popped nodes. Only has effect when -pc > 1.
    parser.add_argument("-evalpara", "--evalpara", dest='evalpara', \
        action='store_true', default=False)

    # Input: whether to add up the quota shortfalls of candidates seated, or
    # required to hold a quota, in a prefix (needs -eqlb or -eqlbc).
    parser.add_argument("-sumq", action='store_true', default=False)

    # Input: whether to compare an eliminated candidate against several
    # continuing candidates at once in the elimination bound (needs -eqlb or
    # -eqlbc).
    parser.add_argument("-multielim", action='store_true', default=False)

    # Input: whether to add up the amounts by which candidates exceed the
    # quota in an elimination round, rather than take the largest (needs
    # -useqprefix and -eqlb or -eqlbc).
    parser.add_argument("-sumnq", action='store_true', default=False)

    # Input: whether to combine, in an elimination round, the gaps between
    # the eliminated candidate and those still standing with the amounts by
    # which the others exceed the quota (needs -useqprefix and -eqlb or
    # -eqlbc; earlier quota shortfalls join in with -sumq).
    parser.add_argument("-elimnq", action='store_true', default=False)

    # Output: file to which each node expansion appends whether its
    # children could be replaced by blocks of eliminations (see
    # seed_check in stvtree.py). The search itself is unchanged.
    parser.add_argument('-seedcheck', dest='seedcheck', type=str, \
        default=None)

    # Input: for -seedcheck, the smallest budget allowed, as a fraction of
    # the running upper bound.
    parser.add_argument('-seedfrac', type=float, default=None)

    # Input: the most block children a node may have under -seedcheck and
    # -weakseed (2 to the number of 'other' candidates).
    parser.add_argument('-seedmaxchildren', type=int, default=10000)

    # Input: expand a node whose prefix is empty or ends with a seating
    # into blocks of eliminations when a strong/weak/other split proves a
    # budget of at least -seedf times the starting upper bound. Results
    # are then capped at that budget.
    parser.add_argument('-weakseed', action='store_true', default=False)
    parser.add_argument('-seedf', type=float, default=0.25)

    # Input: search each run of eliminations between seatings by deciding,
    # one candidate at a time, whether it is eliminated in the run or still
    # standing when it ends, so a node covers every order of the run's
    # eliminations (needs -useqprefix, -eqlbc, and -nominlps or -m; with -m,
    # merged MINLPs are solved at outcomes only).
    parser.add_argument('-membership', action='store_true', default=False)

    # Input: with -membership or -weakseed, when a complete outcome is first
    # refined, also put every block in order of the tallies at its start
    # (smallest first) and evaluate that ordered outcome as a leaf.
    parser.add_argument('-dive', action='store_true', default=False)

    # Input: with -membership, take an outcome that still has blocks of two
    # or more as final with the bound it has (after its merged MINLP when
    # MINLPs are on), instead of refining it (for measuring refinement).
    parser.add_argument('-norefine', action='store_true', default=False)

    # Output: file to write, at the end of the run, the election orders
    # behind the final lower and upper bounds.
    parser.add_argument('-orders', dest='orders', type=str, default=None)

    # Output: Log file
    parser.add_argument('-log', dest='log', type=str)

    args = parser.parse_args()

    if args.displayname is None:
        args.displayname = args.data

    log = open(args.log, "w")

    # Read STV data file: check for given input data type
    if args.data.endswith(".blt"):
        candidates, ballots, _, _, _, _, ballot_metadata = read_ballots_blt(args.data)

    elif args.data.endswith(".json"):
        candidates, ballots, _, _, _, ballot_metadata = read_ballots_json(args.data)

    else:
        candidates, ballots, _, _, _, ballot_metadata = read_ballots_txt(args.data)

    # The ballot list lives for the whole run and is never collectable, but a
    # cyclic collection still has to traverse all of it. Move it to gc's
    # permanent generation so it is skipped from here on (this also keeps the
    # pages shared with forked workers under -pc > 1).
    gc.freeze()

    # Simulated election outcome: order_c contains candidates in order
    # of when they are elected/eliminated; order_a contains a series of 1s/0s
    # where 1 represents an election/0 an elimination. 
    order_c: list[int] = []
    order_a: list[int] = []

    winners: list[int] = []

    # Simulate election, return quota, candidate tallies per round, and
    # the total valid ballots cast.
    quota, tallies, totvotes = simulate_stv(ballots, candidates, args.seats,\
        order_c, order_a, winners, log=log)

    if args.just_sim:
        if log != None:
            print("{}".format(candidates[order_c[0]].id), end='', file=log)

            for i in range(1, len(candidates)):
                print(",{}".format(candidates[order_c[i]].id), end='',file=log)

            print("", file=log)

            print("{}".format(order_a[0]), end='', file=log)
            for i in range(1, len(candidates)):
                print(",{}".format(order_a[i]), end='', file=log)

        exit(0)

    # Heuristics for computing initial upper bounds on the margin.
    # WEUB stands for "winner elimination upper bound".
    weub = compute_weub(candidates, winners, order_c, order_a, tallies)
    simple_ub = compute_simple_ub(candidates, quota, winners)

    upper_bound = math.ceil(min(weub, simple_ub))
    external_upper_bound = False
    if args.ub is not None:
        external_upper_bound = True
        upper_bound = math.ceil(min(upper_bound, args.ub))
    original_upper_bound = upper_bound

    print("WEUB {}, simple UB {}, external UB {}.".format(weub, simple_ub, args.ub if external_upper_bound else "absent"),file=log,flush=True)


    # Start branch and bound.
    tstart = time.time()
    # -orders: the alternative outcome behind the starting upper bound.
    start_ub = starting_ub_order(candidates, winners, order_c, order_a, \
        tallies, quota, weub, simple_ub, args.ub) if args.orders else None

    lb, ub, nexps, nsolves, ignores, agg_prunes = treestv(ballots, ballot_metadata, candidates, \
        winners, order_c, order_a, upper_bound, args, quota, totvotes, log=log, \
        start_ub=start_ub)
    tend = time.time()

    print("{}--{}, {}, {}, {}, {}".format(lb, ub, nexps, nsolves, ignores, \
        agg_prunes),file=log)

    t0_end = perf_counter()

    # datafile, candidates, seats, quota, init_ub, found_lb, found_ub, nodes_exp, minlps_solved, time(s)
    print(f"{args.displayname}, {len(candidates)}, {args.seats}, {quota}, {original_upper_bound}, {lb}, {ub}, {nexps}, {nsolves}, "
          f"{tend-tstart}, {t0_end-t0_start}, {args.lse}, {args.dlb}, {args.eqlb}, {args.dlbc}, {args.eqlbc}, {args.prec_et}, {args.useqprefix}, {args.nominlps}, {external_upper_bound}")

    log.close()


