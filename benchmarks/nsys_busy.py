"""GPU busy fraction per NVTX request range from an nsys SQLite export."""
import sqlite3, sys, statistics as st, bisect
db = sqlite3.connect(sys.argv[1])
def table_has(t):
    return db.execute("select count(*) from sqlite_master where name=?", (t,)).fetchone()[0]
txt = "coalesce(e.text, s.value)" if table_has("StringIds") else "e.text"
join = "left join StringIds s on e.textId = s.id" if table_has("StringIds") else ""
ranges = db.execute(f"select e.start, e.end, {txt} from NVTX_EVENTS e {join} where e.end is not null").fetchall()
k = db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
starts = [a for a, _ in k]
out = {}
for s, e, name in ranges:
    if not name or not name.startswith("C="):
        continue
    i = bisect.bisect_left(starts, s)
    busy, n, cur_end = 0, 0, s
    while i < len(k) and k[i][0] < e:
        a, b = k[i]
        b = min(b, e)
        if b > cur_end:
            busy += b - max(a, cur_end)
            cur_end = b
        n += 1
        i += 1
    out.setdefault(name, []).append((e - s, busy, n))
print(f"{'range':14} {'wall ms':>8} {'GPU busy ms':>12} {'busy %':>7} {'kernels':>8}")
for name, v in out.items():
    w = st.median(x[0] for x in v) / 1e6; b = st.median(x[1] for x in v) / 1e6
    n = st.median(x[2] for x in v)
    print(f"{name:14} {w:8.1f} {b:12.1f} {100*b/w:6.0f}% {n:8.0f}")
