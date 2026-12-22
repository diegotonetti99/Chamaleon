// The block denoise on the GPU. Each entry point is one step of `denoise.rs`, with the same integer arithmetic, thus
// the result is the same to the byte. The planes are bytes in arrays of u32 (4 samples in each word).

struct P {
    w: u32, h: u32, cols: u32, rows: u32,
    centre: u32, count: u32, n0: u32, n1: u32,
    n2: u32, n3: u32, n4: u32, n5: u32,
    // The level of this step: its size, its byte offset in a slot, its grid of blocks and the word offset of its shifts.
    lw: u32, lh: u32, loff: u32, gcols: u32,
    grows: u32, sh: u32, coarser: u32, ccols: u32,
    // The level before (coarser), and the shift ranges of this level and of the level before.
    crows: u32, csh: u32, range: i32, crange: i32,
    // The source of `halve`, and the slot it writes.
    sw: u32, shs: u32, soff: u32, slot: u32,
    // The word offsets of the parts of `work`.
    glob: u32, found: u32, motion: u32, thr: u32,
    table: u32, limit: i32, climit: i32, pad0: u32,
    pad1: u32, pad2: u32, pad3: u32, pad4: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> s0: array<u32>;
@group(0) @binding(2) var<storage, read_write> s1: array<u32>;
@group(0) @binding(3) var<storage, read_write> s2: array<u32>;
@group(0) @binding(4) var<storage, read_write> s3: array<u32>;
@group(0) @binding(5) var<storage, read_write> s4: array<u32>;
@group(0) @binding(6) var<storage, read_write> s5: array<u32>;
@group(0) @binding(7) var<storage, read_write> s6: array<u32>;
@group(0) @binding(8) var<storage, read_write> work: array<i32>;
@group(0) @binding(9) var<storage, read_write> outw: array<u32>;

fn word(s: u32, i: u32) -> u32 {
    var v: u32;
    switch s {
        case 0u: { v = s0[i]; }
        case 1u: { v = s1[i]; }
        case 2u: { v = s2[i]; }
        case 3u: { v = s3[i]; }
        case 4u: { v = s4[i]; }
        case 5u: { v = s5[i]; }
        default: { v = s6[i]; }
    }
    return v;
}

fn put(s: u32, i: u32, v: u32) {
    switch s {
        case 0u: { s0[i] = v; }
        case 1u: { s1[i] = v; }
        case 2u: { s2[i] = v; }
        case 3u: { s3[i] = v; }
        case 4u: { s4[i] = v; }
        case 5u: { s5[i] = v; }
        default: { s6[i] = v; }
    }
}

// The byte `i` of the slot `s`.
fn rd(s: u32, i: u32) -> i32 {
    return i32((word(s, i >> 2u) >> ((i & 3u) * 8u)) & 255u);
}

// The slot of the other frame `n`.
fn nslot(n: u32) -> u32 {
    var v: u32;
    switch n {
        case 0u: { v = p.n0; }
        case 1u: { v = p.n1; }
        case 2u: { v = p.n2; }
        case 3u: { v = p.n3; }
        case 4u: { v = p.n4; }
        default: { v = p.n5; }
    }
    return v;
}

fn linear(wid: vec3<u32>, nwg: vec3<u32>, li: u32, size: u32) -> u32 {
    return (wid.y * nwg.x + wid.x) * size + li;
}

// `halve`: the level at (loff, lw, lh) from the plane at (soff, sw, shs), 4 samples for each invocation.
@compute @workgroup_size(256)
fn halve(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    let wi = linear(wid, nwg, li, 256u);
    let n = p.lw * p.lh;
    if (wi * 4u >= n) {
        return;
    }
    var v = 0u;
    for (var k = 0u; k < 4u; k++) {
        let i = wi * 4u + k;
        if (i < n) {
            let x = i % p.lw;
            let y = i / p.lw;
            let x0 = min(2u * x, p.sw - 1u);
            let x1 = min(2u * x + 1u, p.sw - 1u);
            let y0 = p.soff + min(2u * y, p.shs - 1u) * p.sw;
            let y1 = p.soff + min(2u * y + 1u, p.shs - 1u) * p.sw;
            let s = rd(p.slot, y0 + x0) + rd(p.slot, y0 + x1) + rd(p.slot, y1 + x0) + rd(p.slot, y1 + x1);
            v |= u32((s + 2) / 4) << (8u * k);
        }
    }
    put(p.slot, p.loff / 4u + wi, v);
}

var<workgroup> count: atomic<u32>;
var<workgroup> total: u32;

// `median`: the median shift of the level before, times 2, for the other frame `wid.x`. A binary search finds the
// smallest value v with more than len / 2 shifts at most v; this is the element len / 2 of the sorted shifts.
@compute @workgroup_size(256)
fn median(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = wid.x;
    let len = p.ccols * p.crows;
    let base = p.csh + n * len * 2u;
    let k = len / 2u;
    for (var axis = 0u; axis < 2u; axis++) {
        var lo = -p.crange;
        var hi = p.crange;
        loop {
            if (lo >= hi) {
                break;
            }
            let mid = (lo + hi) >> 1u;
            if (li == 0u) {
                atomicStore(&count, 0u);
            }
            workgroupBarrier();
            var c = 0u;
            for (var i = li; i < len; i += 256u) {
                if (work[base + 2u * i + axis] <= mid) {
                    c++;
                }
            }
            atomicAdd(&count, c);
            workgroupBarrier();
            if (li == 0u) {
                total = atomicLoad(&count);
            }
            if (workgroupUniformLoad(&total) > k) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if (li == 0u) {
            work[p.glob + 2u * n + axis] = 2 * lo;
        }
    }
}

const NEAR5 = array<vec2<i32>, 5>(vec2(0, 0), vec2(-1, 0), vec2(1, 0), vec2(0, -1), vec2(0, 1));
const HEX = array<vec2<i32>, 6>(vec2(-2, 0), vec2(-1, -2), vec2(1, -2), vec2(2, 0), vec2(1, 2), vec2(-1, 2));
const NEAR8 = array<vec2<i32>, 8>(vec2(-1, -1), vec2(0, -1), vec2(1, -1), vec2(-1, 0), vec2(1, 0), vec2(-1, 1),
                                  vec2(0, 1), vec2(1, 1));

var<workgroup> cand: array<vec2<i32>, 8>;
var<workgroup> ncand: u32;
var<workgroup> sums: array<atomic<u32>, 8>;
var<workgroup> best: vec2<i32>;
var<workgroup> bestv: u32;
var<workgroup> start: vec2<i32>;
var<workgroup> done: u32;

fn lim(s: vec2<i32>) -> vec2<i32> {
    return clamp(s, vec2(-p.range), vec2(p.range));
}

fn pen(v: u32) -> u32 {
    return v + ((v * 50u) >> 8u);
}

// Adds the difference of the pixel `li` of the block (bx, by) to the SAD of each candidate.
fn accumulate(c: u32, o: u32, bx: u32, by: u32, li: u32) {
    let x = bx * 8u + li % 8u;
    let y = by * 8u + li / 8u;
    if (x < p.lw && y < p.lh) {
        let a = rd(c, p.loff + y * p.lw + x);
        for (var j = 0u; j < ncand; j++) {
            let d = cand[j];
            let qx = u32(clamp(i32(x) + d.x, 0, i32(p.lw) - 1));
            let qy = u32(clamp(i32(y) + d.y, 0, i32(p.lh) - 1));
            atomicAdd(&sums[j], u32(abs(a - rd(o, p.loff + qy * p.lw + qx))));
        }
    }
}

fn take(j: u32) -> u32 {
    let v = atomicLoad(&sums[j]);
    atomicStore(&sums[j], 0u);
    return v;
}

// A new shift (not the start) with its penalty, as `try_new` of `search_level`. Only the invocation 0 calls it.
fn try_new(j: u32) {
    let v = take(j);
    if (any(cand[j] != start)) {
        let q = pen(v);
        if (q < bestv) {
            bestv = q;
            best = cand[j];
        }
    }
}

// `search`: the row `wid.x` of blocks of one level for the other frame `wid.y`, as `search_level`. The 64 invocations
// are the pixels of a block; the invocation 0 makes the choices.
@compute @workgroup_size(64)
fn search(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let by = wid.x;
    let n = wid.y;
    let c = p.centre;
    let o = nslot(n);
    let out = p.sh + (n * p.grows + by) * p.gcols * 2u;
    for (var bx = 0u; bx < p.gcols; bx++) {
        if (li == 0u) {
            cand[0] = vec2(0);
            var k = 1u;
            var g = vec2(0);
            if (p.coarser == 1u) {
                g = vec2(work[p.glob + 2u * n], work[p.glob + 2u * n + 1u]);
            }
            cand[k] = lim(g);
            k++;
            if (p.coarser == 1u) {
                let base = p.csh + n * p.ccols * p.crows * 2u;
                for (var j = 0u; j < 5u; j++) {
                    let q = vec2(i32(bx / 2u), i32(by / 2u)) + NEAR5[j];
                    if (q.x >= 0 && q.y >= 0) {
                        let i = base + (min(u32(q.y), p.crows - 1u) * p.ccols + min(u32(q.x), p.ccols - 1u)) * 2u;
                        cand[k] = lim(2 * vec2(work[i], work[i + 1u]));
                        k++;
                    }
                }
            }
            if (bx > 0u) {
                // The shift of the block to the left.
                cand[k] = lim(best);
                k++;
            }
            ncand = k;
        }
        workgroupBarrier();
        accumulate(c, o, bx, by, li);
        workgroupBarrier();
        if (li == 0u) {
            bestv = pen(take(0u));
            best = vec2(0);
            for (var j = 1u; j < ncand; j++) {
                let v = take(j);
                if (v < bestv) {
                    bestv = v;
                    best = cand[j];
                }
            }
            start = best;
        }
        for (var step = 0u; step < 8u; step++) {
            if (li == 0u) {
                for (var j = 0u; j < 6u; j++) {
                    cand[j] = lim(best + HEX[j]);
                }
                ncand = 6u;
            }
            workgroupBarrier();
            accumulate(c, o, bx, by, li);
            workgroupBarrier();
            if (li == 0u) {
                let was = best;
                for (var j = 0u; j < 6u; j++) {
                    try_new(j);
                }
                done = select(0u, 1u, all(best == was));
            }
            if (workgroupUniformLoad(&done) == 1u) {
                break;
            }
        }
        if (li == 0u) {
            for (var j = 0u; j < 8u; j++) {
                cand[j] = lim(best + NEAR8[j]);
            }
            ncand = 8u;
        }
        workgroupBarrier();
        accumulate(c, o, bx, by, li);
        workgroupBarrier();
        if (li == 0u) {
            for (var j = 0u; j < 8u; j++) {
                try_new(j);
            }
            work[out + 2u * bx] = best.x;
            work[out + 2u * bx + 1u] = best.y;
        }
    }
}

// The SAD of the 16 x 16 block (bx, by) of the full luma plane for the shift d.
fn sad16(c: u32, o: u32, bx: u32, by: u32, d: vec2<i32>) -> u32 {
    let x1 = min(bx * 16u + 16u, p.w);
    let y1 = min(by * 16u + 16u, p.h);
    var s = 0u;
    for (var y = by * 16u; y < y1; y++) {
        let qy = u32(clamp(i32(y) + d.y, 0, i32(p.h) - 1));
        for (var x = bx * 16u; x < x1; x++) {
            let qx = u32(clamp(i32(x) + d.x, 0, i32(p.w) - 1));
            s += u32(abs(rd(c, y * p.w + x) - rd(o, qy * p.w + qx)));
        }
    }
    return s;
}

// `full`: the shift of the half size times 2 and its SAD at the full size, for each block and other frame.
@compute @workgroup_size(64)
fn full(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wid.x * 64u + li;
    let n = wid.y;
    let blocks = p.cols * p.rows;
    if (i >= blocks) {
        return;
    }
    let h = p.sh + (n * blocks + i) * 2u;
    let d = 2 * vec2(work[h], work[h + 1u]);
    let f = p.found + (n * blocks + i) * 3u;
    work[f] = d.x;
    work[f + 1u] = d.y;
    work[f + 2u] = i32(sad16(p.centre, nslot(n), i % p.cols, i / p.cols, d));
}

// The limit of a block with the SAD s: the largest L with s below the threshold L of the table, or 0.
fn limit_of(n: u32, plane: u32, s: u32) -> i32 {
    let t = p.thr + (n * 2u + plane) * 257u;
    var lo = 0;
    var hi = 256;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi + 1) / 2;
        if (s < u32(work[t + u32(mid)])) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

fn sort9(a: ptr<function, array<i32, 9>>, k: u32) {
    for (var i = 1u; i < k; i++) {
        let v = (*a)[i];
        var j = i;
        loop {
            if (j == 0u || (*a)[j - 1u] <= v) {
                break;
            }
            (*a)[j] = (*a)[j - 1u];
            j--;
        }
        (*a)[j] = v;
    }
}

// `median3`: the median shift of the 3 x 3 blocks, its SAD and the limits of the block, as `median3`.
@compute @workgroup_size(64)
fn median3(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wid.x * 64u + li;
    let n = wid.y;
    let blocks = p.cols * p.rows;
    if (i >= blocks) {
        return;
    }
    let bx = i % p.cols;
    let by = i / p.cols;
    let base = p.found + n * blocks * 3u;
    var xs: array<i32, 9>;
    var ys: array<i32, 9>;
    var k = 0u;
    for (var ny = select(by - 1u, 0u, by == 0u); ny < min(by + 2u, p.rows); ny++) {
        for (var nx = select(bx - 1u, 0u, bx == 0u); nx < min(bx + 2u, p.cols); nx++) {
            let f = base + (ny * p.cols + nx) * 3u;
            xs[k] = work[f];
            ys[k] = work[f + 1u];
            k++;
        }
    }
    sort9(&xs, k);
    sort9(&ys, k);
    let d = vec2(xs[k / 2u], ys[k / 2u]);
    let f = base + i * 3u;
    var s = u32(work[f + 2u]);
    if (d.x != work[f] || d.y != work[f + 1u]) {
        s = sad16(p.centre, nslot(n), bx, by, d);
    }
    let m = p.motion + (n * blocks + i) * 4u;
    work[m] = d.x;
    work[m + 1u] = d.y;
    work[m + 2u] = limit_of(n, 0u, s);
    work[m + 3u] = limit_of(n, 1u, s);
}

// The filtered byte `i` of the frame, as `Stack::row`.
fn pixel(i: u32) -> i32 {
    let luma = p.w * p.h;
    var base = 0u;
    var pw = p.w;
    var ph = p.h;
    var bs = 16u;
    var div = 1;
    var plane = 0u;
    var lmax = p.limit;
    if (i >= luma) {
        base = select(luma, luma + luma / 4u, i >= luma + luma / 4u);
        pw = p.w / 2u;
        ph = p.h / 2u;
        bs = 8u;
        div = 2;
        plane = 1u;
        lmax = p.climit;
    }
    let j = i - base;
    let x = j % pw;
    let y = j / pw;
    let blk = (y / bs) * p.cols + x / bs;
    let c = rd(p.centre, i);
    var sw = 256;
    var sv = 256 * c;
    for (var n = 0u; n < p.count; n++) {
        let m = p.motion + (n * p.cols * p.rows + blk) * 4u;
        let l = work[m + 2u + plane];
        if (l > 0) {
            let qx = u32(clamp(i32(x) + work[m] / div, 0, i32(pw) - 1));
            let qy = u32(clamp(i32(y) + work[m + 1u] / div, 0, i32(ph) - 1));
            let v = rd(nslot(n), base + qy * pw + qx);
            let wt = min(work[p.table + u32(v - c + 255)], l);
            sw += wt;
            sv += wt * v;
        }
    }
    return clamp((sv + sw / 2) / sw, c - lmax, c + lmax);
}

// `stack`: 4 bytes of the filtered frame for each invocation.
@compute @workgroup_size(256)
fn stack(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    let wi = linear(wid, nwg, li, 256u);
    let size = p.w * p.h * 3u / 2u;
    if (wi * 4u >= size) {
        return;
    }
    var v = 0u;
    for (var k = 0u; k < 4u; k++) {
        let i = wi * 4u + k;
        if (i < size) {
            v |= u32(pixel(i)) << (8u * k);
        }
    }
    outw[wi] = v;
}
