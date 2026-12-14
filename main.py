import os
import sys

BITS = [1 << i for i in range(128)]


def mis_component(mask, adj):
    """Exact maximum independent set size of one connected component.

    Kernelize first: some maximum independent set contains every isolated
    vertex and every leaf; a degree-2 vertex whose neighbours are adjacent
    can be taken with them; a degree-2 vertex whose neighbours are not
    adjacent folds with them into one new vertex.  The remaining graph is
    solved by a Tomita maximum-clique search with a greedy colouring bound
    on the complement graph.
    """
    taken = 0
    while mask:
        progress = False
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = adj[v] & mask
            d = nb.bit_count()
            if d <= 1:
                taken += 1
                mask &= ~(nb | lsb)
                progress = True
                break
            if d == 2:
                a_lsb = nb & -nb
                a = a_lsb.bit_length() - 1
                b = (nb ^ a_lsb).bit_length() - 1
                if (adj[a] >> b) & 1:
                    taken += 1
                    mask &= ~(lsb | a_lsb | BITS[b])
                else:
                    x = len(adj)
                    xnb = (adj[a] | adj[b]) & mask & ~(lsb | a_lsb | BITS[b])
                    adj.append(xnb)
                    mm = xnb
                    while mm:
                        w_lsb = mm & -mm
                        adj[w_lsb.bit_length() - 1] |= BITS[x]
                        mm ^= w_lsb
                    taken += 1
                    mask = (mask & ~(lsb | a_lsb | BITS[b])) | BITS[x]
                progress = True
                break
            m ^= lsb
        if not progress:
            break
    if not mask:
        return taken

    # Cheap greedy incumbent: take vertices in index order when possible.
    cnt = 0
    avail = mask
    while avail:
        lsb = avail & -avail
        v = lsb.bit_length() - 1
        cnt += 1
        avail &= ~(adj[v] | lsb)
    best = [cnt]

    # Complement adjacency within the remaining mask.
    ca = [0] * len(adj)
    m = mask
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        ca[v] = mask & ~adj[v] & ~lsb
        m ^= lsb

    def expand(cands, depth):
        # Greedy colouring of the complement: colour classes are cliques
        # of the original graph, so depth + colour bounds the clique size.
        verts = []
        colors = []
        rest = cands
        color = 0
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest ^= lsb
                avail &= ~(lsb | ca[v])
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = verts[i]
            new = cands & ca[v]
            if new:
                expand(new, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            cands &= ~BITS[v]

    expand(mask, 0)
    return taken + best[0]


def solve_graph(n, adj):
    """Exact minimum vertex cover size = n - size of a maximum independent set."""
    active = 0
    for v in range(n):
        if adj[v]:
            active |= BITS[v]
    if not active:
        return 0
    isolated = n - active.bit_count()
    mis = 0
    rest = active
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            frontier = nxt & rest & ~comp
            comp |= frontier
        rest &= ~comp
        mis += mis_component(comp, adj)
    return n - isolated - mis


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    data = None
    out_path = None
    if os.path.isdir(in_dir):
        for name in os.listdir(in_dir):
            if name.endswith(".in"):
                with open(os.path.join(in_dir, name), "rb") as fh:
                    data = fh.read()
                out_path = os.path.join(out_dir, name[:-3] + ".out")
                break
    if data is None:
        data = sys.stdin.buffer.read()
    if len(data) > 16384:
        # Every token is a small integer (at most 1560); a lookup table
        # beats int() per token on large batches.
        table = {str(i).encode(): i for i in range(1561)}
        nums = list(map(table.__getitem__, data.split()))
    else:
        nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    answers = []
    bits = BITS
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        while pos < end:
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        answers.append(str(solve_graph(n, adj)))
    text = "\n".join(answers) + "\n"
    if out_path is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
