import argparse
import collections
import csv
import datetime
import itertools
import json
import os
import re
import statistics
import sys

from export_counts import Books, as_date, find_files, header_ok, norm_id, pick_header, pick_id

ROLES = ["scan_date", "scan_id", "dx_name", "dx_date", "dx_fallback", "dob", "age", "sex"]
DATE_ROLES = {"scan_date", "dx_date", "dx_fallback", "dob"}
SCAN_WORDS = {"scan", "scans", "exam", "exams", "study", "studies", "image", "images", "imaging", "oct", "acquisition", "acq", "procedure", "procedures", "proc", "series"}
DX_WORDS = {"diagnosis", "diagnoses", "dx", "icd", "problem", "problems", "condition", "conditions", "disease", "diseases", "noted", "onset"}
DX_CONTEXT = {"diagnosis", "diagnoses", "dx", "icd", "problem", "problems"}
DATE_WORDS = {"date", "dt", "dttm", "datetime", "time", "day"}
ID_WORDS = {"id", "uid", "number", "num", "no", "key"}
SUMMARY_WORDS = {"last", "latest", "recent", "first", "earliest", "count", "total", "number", "num", "n"}
STOP_WORDS = {"stopped", "stop", "resolved", "resolution", "end", "ended", "inactive", "deleted"}
FALLBACK_WORDS = {"observation", "observed", "entry", "entered", "added", "recorded"}
PID_NAMES = {"patientid", "patid", "patientkey", "personid", "pid"}
PREFER = {
    "scan_date": ["scan", "exam", "study", "oct", "acquisition", "image", "imaging", "procedure", "proc"],
    "dx_name": ["icd", "code", "name", "description", "desc", "diagnosis", "dx"],
    "dx_date": ["noted", "diagnosis", "dx", "onset"],
    "dx_fallback": ["record", "added", "entry", "entered", "observation", "observed"],
}
DX_MAP = {
    "AD|Alz.*": r"\bG30|\b331\.?0\b",
    "AMD|ARMD|.*macular.?degen.*": r"\bH35\.?3[0-2]|\b362\.?5[0-2]\b",
    "DR|.*retinopathy.*": r"\bE(08|09|10|11|13)\.?3[1-5]|\b362\.?0[1-6]\b",
    "diab.*|DM|T[12]DM": r"\bE(08|09|10|11|13)|\b250\.?\d",
    "(ischemic.?)?stroke|CVA": r"\bI63|\bI69\.?3|\bZ86\.?73|\b43[34]\.?\d1\b|\bV12\.?54",
    "ckd|.*kidney.*": r"\bN18|\b585",
    "copd": r"\bJ4[34]|\b491\.?2|\b492|\b496\b",
    "glauc.*": r"\bH40\.?[1-9]|\bH42|\b365\.?[1-9]",
    "catar.*": r"\bH2[568]|\bE(08|09|10|11|13)\.?36|\b366",
    "myop.*": r"\bH52\.?1|\bH44\.?2|\b367\.?1\b|\b360\.?21\b",
}
AGE_BINS = [(18, "<18"), (40, "18-39"), (60, "40-59"), (80, "60-79"), (90, "80-89"), (10 ** 6, "90+")]
SAMPLE = 200


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.expanduser("~/oct-logs/export_cohorts"))
    ap.add_argument("--id-column", default=None)
    ap.add_argument("--normal", default="plaquenil|hydroxychloroquine")
    ap.add_argument("--group-by", choices=["auto", "file", "folder"], default="auto")
    ap.add_argument("--group-regex", default=None)
    ap.add_argument("--target", type=int, default=1500)
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--col", action="append", default=[])
    ap.add_argument("--ignore", action="append", default=[])
    ap.add_argument("--dx-map", default=None)
    ap.add_argument("--no-dx-map", action="store_true")
    ap.add_argument("--allow", action="append", default=[])
    return ap.parse_args()


def tokens(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.findall(r"[a-z]+|[0-9]+", s.lower())


def compact(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_dx(t):
    return bool(set(t) & DX_WORDS) or any(w.startswith("diag") for w in t)


def guess_role(name):
    t = tokens(name)
    s = set(t)
    if not t or "mrn" in s or compact(name) in PID_NAMES:
        return None
    date = bool(s & DATE_WORDS)
    if {"record", "added"} <= s or (date and s & FALLBACK_WORDS):
        return "dx_fallback"
    if s & {"sex", "gender"}:
        return "sex"
    if "birth" in s or "dob" in s:
        return "dob"
    if "age" in s and not date:
        return "age"
    if is_dx(t):
        if s & STOP_WORDS:
            return None
        return "dx_date" if date or s & {"noted", "onset"} else "dx_name"
    if "accession" in s:
        return "scan_id"
    if s & SUMMARY_WORDS:
        return None
    if s & SCAN_WORDS and date:
        return "scan_date"
    if s & SCAN_WORDS and s & ID_WORDS:
        return "scan_id"
    return None


def pick_pid(names, skip):
    for j, n in enumerate(names):
        if j != skip and compact(n) in PID_NAMES:
            return j
    return None


def rank(role, name):
    t = tokens(name)
    for i, w in enumerate(PREFER.get(role, [])):
        if w in t:
            return i
    return len(PREFER.get(role, []))


def date_share(rows, j):
    vals = [r[j] for r in rows if j < len(r) and r[j] not in (None, "")]
    if not vals:
        return 0.0
    return sum(as_date(v) is not None for v in vals) / len(vals)


def assign(names, sample, context, overrides, ignore, skip):
    lower = [n.strip().lower() for n in names]
    guessed = collections.defaultdict(list)
    for j, n in enumerate(names):
        if j not in skip and lower[j] not in ignore:
            r = guess_role(n)
            if r:
                guessed[r].append(j)
    roles, notes = {}, []
    for r in ROLES:
        if r in overrides and overrides[r] in lower:
            roles[r] = lower.index(overrides[r])
            continue
        js = guessed.get(r, [])
        if r in DATE_ROLES:
            for j in js:
                if date_share(sample, j) < 0.8:
                    notes.append("%s looks like %s by name but holds no dates in the first rows, not used" % (names[j], r))
            js = [j for j in js if date_share(sample, j) >= 0.8]
        js = sorted(js, key=lambda j: rank(r, names[j]))
        if js:
            roles[r] = js[0]
            if len(js) > 1:
                notes.append("%s also matched %s, not used" % (r, ", ".join(names[j] for j in js[1:])))
    ctx = tokens(context)
    scan_ctx = bool(set(ctx) & SCAN_WORDS)
    dx_ctx = bool(set(ctx) & DX_CONTEXT) or any(w.startswith("diag") for w in ctx)
    used = set(roles.values()) | set(skip)
    free = [j for j in range(len(names)) if j not in used and lower[j] not in ignore and date_share(sample, j) >= 0.8]
    if "scan_date" not in roles and scan_ctx and not dx_ctx and "dx_name" not in roles and free:
        roles["scan_date"] = free.pop(0)
        notes.append("scan_date is %s, chosen because the file or sheet name mentions scans" % names[roles["scan_date"]])
    if "dx_date" not in roles and dx_ctx and not scan_ctx and free:
        roles["dx_date"] = free.pop(0)
        notes.append("dx_date is %s, chosen because the file or sheet name mentions diagnoses" % names[roles["dx_date"]])
    return roles, notes


def to_day(v):
    d = as_date(v)
    return d.date() if d is not None else None


def to_num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.match(r"\s*(\d+(\.\d+)?)", v)
        return float(m.group(1)) if m else None
    return None


def norm_sex(v):
    s = str(v).strip().lower()
    if s in ("f", "female", "woman", "w"):
        return "female"
    if s in ("m", "male", "man"):
        return "male"
    return "other or unknown"


def shape(v):
    s = re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "A", str(v).strip()))
    return s if len(s) <= 14 else s[:14] + "..."


def earliest(a, b):
    return b if a is None else a if b is None else min(a, b)


class Store:
    def __init__(self, dx_map):
        self.dx_map = dx_map
        self.label_groups = {}
        self.groups = collections.defaultdict(set)
        self.scans = collections.defaultdict(set)
        self.scan_ids = collections.defaultdict(set)
        self.dx = collections.defaultdict(dict)
        self.dob = collections.defaultdict(set)
        self.age = collections.defaultdict(list)
        self.sex = collections.defaultdict(collections.Counter)
        self.found = collections.Counter()
        self.scan_rows_undated = 0
        self.dx_rows = 0
        self.dx_rows_mapped = 0

    def mapped(self, label):
        got = self.label_groups.get(label)
        if got is None:
            got = tuple(g for g, pat in self.dx_map.items() if label and pat.search(label))
            self.label_groups[label] = got
        return got

    def add(self, group, k, v):
        self.groups[group].add(k)
        day = None
        if "scan_date" in v:
            day = to_day(v["scan_date"])
            if day is None:
                self.scan_rows_undated += 1
            else:
                self.scans[k].add(day)
        if "scan_id" in v and v["scan_id"] not in (None, ""):
            self.scan_ids[k].add((str(v["scan_id"]).strip(), day))
        if "dx_name" in v or "dx_date" in v:
            self.dx_rows += 1
            label = v.get("dx_name")
            label = None if label in (None, "") else str(label).strip()
            if self.mapped(label):
                self.dx_rows_mapped += 1
                dd = to_day(v.get("dx_date"))
                fb = to_day(v.get("dx_fallback")) if dd is None else None
                e = self.dx[k].get(label)
                if e is None:
                    self.dx[k][label] = [dd, fb, {group}]
                else:
                    e[0], e[1] = earliest(e[0], dd), earliest(e[1], fb)
                    e[2].add(group)
        if "dob" in v:
            d = to_day(v["dob"])
            if d is not None:
                self.dob[k].add(d)
        if "age" in v:
            a = to_num(v["age"])
            if a is not None:
                self.age[k].append(a)
        if "sex" in v and v["sex"] not in (None, ""):
            self.sex[k][norm_sex(v["sex"])] += 1


def open_sheet(ws, args):
    ws.reset_dimensions()
    rows = ws.iter_rows(values_only=True)
    buffer = list(itertools.islice(rows, 10))
    h = pick_header(buffer, args.id_column)
    if h is None:
        return None, "empty"
    if not header_ok(buffer[h]):
        return None, "first row does not look like column names, skipped"
    names = [("" if c is None else str(c).strip()) or "(column %d)" % (j + 1) for j, c in enumerate(buffer[h])]
    return (rows, buffer[h + 1:], names), None


def link_ids(wb, args):
    link, conflicts, where = {}, 0, None
    for ws in wb.worksheets:
        got, _ = open_sheet(ws, args)
        if not got:
            continue
        rows, first, names = got
        i = pick_id(names, args.id_column)
        p = pick_pid(names, i)
        if i is None or p is None:
            continue
        where = ws.title
        for r in itertools.chain(first, rows):
            a = norm_id(r[p]) if p < len(r) else None
            b = norm_id(r[i]) if i < len(r) else None
            if a and b:
                if link.get(a, b) != b:
                    conflicts += 1
                link[a] = b
    return link, conflicts, where


def read_sheet(ws, label, context, args, overrides, ignore, store, link, link_sheet):
    got, why = open_sheet(ws, args)
    if not got:
        print("  sheet %s: %s" % (ws.title, why))
        return
    rows, first, names = got
    idx = pick_id(names, args.id_column)
    pid = pick_pid(names, idx)
    via = None
    if idx is None:
        if pid is None or not link:
            print("  sheet %s: no patient column, skipped" % ws.title)
            return
        idx, via = pid, link
    skip = {idx} | ({pid} if pid is not None else set())
    sample = first + list(itertools.islice(rows, SAMPLE))
    roles, notes = assign(names, sample, context + " " + ws.title, overrides, ignore, skip)
    n_rows = no_id = unlinked = 0
    shapes = collections.Counter()
    for r in itertools.chain(sample, rows):
        if not any(c not in (None, "") for c in r):
            continue
        n_rows += 1
        k = norm_id(r[idx]) if idx < len(r) else None
        if k is None:
            no_id += 1
            continue
        if via is not None:
            k = via.get(k)
            if k is None:
                unlinked += 1
                continue
        v = {role: (r[j] if j < len(r) else None) for role, j in roles.items()}
        if v.get("dx_name") not in (None, ""):
            shapes[shape(v["dx_name"])] += 1
        store.add(label, k, v)
    for role in roles:
        store.found[role] += 1
    used = ", ".join("%s=%s" % (role, names[j]) for role, j in sorted(roles.items(), key=lambda x: ROLES.index(x[0]))) or "none"
    how = "%s, linked to MRN through %s (%d rows not linked)" % (names[idx], link_sheet, unlinked) if via is not None else names[idx]
    print("  sheet %s: %d rows, %d without patient, patient column %s" % (ws.title, n_rows, no_id, how))
    print("    columns used: %s" % used)
    if shapes:
        print("    dx_name formats (letters as A, digits as 9): " + ", ".join("%s %d" % s for s in shapes.most_common(5)))
    for n in notes:
        print("    note: " + n)


def med_iqr(xs):
    if not xs:
        return "-"
    if len(xs) == 1:
        return "%g" % round(xs[0], 1)
    q = statistics.quantiles(xs, n=4)
    return "%g (%g-%g)" % tuple(round(x, 1) for x in (statistics.median(xs), q[0], q[2]))


def table(title, header, rows, path):
    print("\n" + title)
    cells = [header] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(header))]
    for n, r in enumerate(cells):
        print("  " + "  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)))
        if n == 0:
            print("  " + "  ".join("-" * x for x in w))
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + [list(r) for r in rows])


def short(s, n=28):
    return s if len(s) <= n else s[:n - 3] + "..."


def resolve(pattern, names):
    if pattern.strip() == "*":
        return list(names)
    return [g for g in names if re.fullmatch(pattern.strip(), g, re.I)]


def main():
    args = parse_args()
    os.umask(0o077)
    os.makedirs(args.out, exist_ok=True)
    start = datetime.datetime.strptime(args.start, "%Y-%m-%d").date()
    overrides = []
    for c in args.col:
        left, _, name = c.partition("=")
        where, _, role = left.rpartition(":")
        if role not in ROLES or not name:
            sys.exit("--col must be ROLE=COLUMN or FILE:ROLE=COLUMN, with ROLE one of %s" % ", ".join(ROLES))
        overrides.append((re.compile(where, re.I) if where else None, role, name.strip().lower()))
    ignore = {c.strip().lower() for c in args.ignore}

    files, other = find_files(args.root, args.group_by, args.group_regex)
    labels = sorted({f[0] for f in files})
    normal = [l for l in labels if re.search(args.normal, l, re.I)]
    inclusion = [l for l in labels if l not in normal]
    print("export folder: %d Excel files, %d other files" % (len(files), other))
    print("groups: %s" % ", ".join(inclusion))
    print("normal pool: %s" % (", ".join(normal) or "none"))

    dx_map = {}
    entries = {} if args.no_dx_map else DX_MAP
    if args.dx_map:
        with open(args.dx_map) as f:
            entries = json.load(f)
    if entries:
        for g in inclusion:
            key = next((key for key in entries if re.fullmatch(key, g, re.I)), None)
            if key is not None:
                dx_map[g] = re.compile(entries[key], re.I)
                print("dx map: %s uses entry %s" % (g, key))
        unused = [key for key in entries if not any(re.fullmatch(key, g, re.I) for g in inclusion)]
        if unused:
            print("dx map entries that match no group: %s" % ", ".join(unused))
    unmapped = [g for g in inclusion if g not in dx_map]
    if unmapped:
        print("no dx map entry (no diagnosis dates or code-based comorbidity) for: %s" % ", ".join(unmapped))
    allow = collections.defaultdict(set)
    for a in args.allow:
        left, _, right = a.partition(":")
        for g in resolve(left, inclusion):
            for o in right.split(","):
                if o.strip():
                    hit = resolve(o, inclusion)
                    if not hit:
                        print("--allow %s: %s matches no group" % (a, o))
                    allow[g] |= set(hit) - {g}
    for g in inclusion:
        if allow[g]:
            print("allowed with %s: %s" % (g, ", ".join(sorted(allow[g]))))

    books, store, failed = Books(), Store(dx_map), []
    for label, rel, path in files:
        print("\n== %s  (group %s)" % (rel, label))
        sys.stdout.flush()
        try:
            wb = books.open(path)
        except Exception as e:
            print("  could not open: %s" % type(e).__name__)
            failed.append(rel)
            continue
        link, conflicts, link_sheet = link_ids(wb, args)
        if link:
            print("  %d patient IDs linked to MRNs in sheet %s, %d conflicts" % (len(link), link_sheet, conflicts))
        here = {role: name for where, role, name in overrides if where is None or where.search(rel)}
        for ws in wb.worksheets:
            read_sheet(ws, label, os.path.basename(rel), args, here, ignore, store, link, link_sheet)
        wb.close()
    if failed:
        print("\nfiles that could not be opened: %d" % len(failed))
    print("\nsheets with each kind of column: " + ", ".join("%s %d" % (r, store.found[r]) for r in ROLES))
    for r, why in (("scan_date", "scan counts"), ("dx_name", "diagnosis codes"), ("dob", "ages")):
        if not store.found[r]:
            print("  no %s column found, so %s are missing; rerun with --col %s=COLUMN" % (r, why, r))
    print("diagnosis rows %d, of which matched by the dx map %d" % (store.dx_rows, store.dx_rows_mapped))

    member = collections.defaultdict(set)
    for g in inclusion:
        for k in store.groups[g]:
            member[k].add(g)
    by_dx = collections.Counter()
    for k, d in store.dx.items():
        for lab in d:
            for g in store.mapped(lab):
                if g not in member[k]:
                    member[k].add(g)
                    by_dx[g] += 1

    def own(g, k):
        return [e for lab, e in store.dx.get(k, {}).items() if g in store.mapped(lab)]

    def first_dx(g, k):
        best, src = None, None
        for dd, fb, _ in own(g, k):
            for d, s in ((dd, "dx"), (fb, "fallback")):
                if d is not None and (best is None or d < best):
                    best, src = d, s
        return best, src

    def days(k):
        return sorted(d for d in store.scans.get(k, ()) if d >= start)

    scan_rows, dx_rows, demo_rows, cohort_rows, year_rows = [], [], [], [], []
    years = sorted({d.year for s in store.scans.values() for d in s})
    for g in inclusion + normal:
        P = store.groups[g]
        n_days = {k: len(days(k)) for k in P}
        with_scan = [k for k in P if n_days[k]]
        ids = sum(1 for k in P for i, d in store.scan_ids.get(k, ()) if d is None or d >= start)
        before = sum(1 for k in P for d in store.scans.get(k, ()) if d < start)
        scan_rows.append([short(g), len(P), sum(1 for k in P if store.scans.get(k)), len(with_scan), sum(n_days.values()), ids or "-",
                          med_iqr([n_days[k] for k in with_scan]), sum(1 for k in with_scan if n_days[k] >= 2), before])
        by_year = collections.Counter(d.year for k in P for d in store.scans.get(k, ()))
        year_rows.append([short(g)] + [by_year.get(y, 0) for y in years])

        firsts = {}
        if g in dx_map:
            src = collections.Counter()
            after = only_before = 0
            codes = set()
            for k in P:
                rows = own(g, k)
                if not rows:
                    continue
                codes |= {lab for lab, e in store.dx[k].items() if g in store.mapped(lab)}
                d, s = first_dx(g, k)
                src[s or "none"] += 1
                if d is None:
                    continue
                firsts[k] = d
                ds = days(k)
                if ds and ds[-1] >= d:
                    after += 1
                elif ds:
                    only_before += 1
            yrs = sorted(d.year for d in firsts.values())
            dx_rows.append([short(g), len(P), sum(src.values()), "%.1f" % (100.0 * sum(src.values()) / max(len(P), 1)), len(codes),
                            src["dx"], src["fallback"], src["none"], "%s-%s" % (yrs[0], yrs[-1]) if yrs else "-",
                            sum(1 for y in yrs if y < start.year), after, only_before])

        sexes = collections.Counter()
        for k in P:
            c = store.sex.get(k)
            sexes[c.most_common(1)[0][0] if c else "missing"] += 1
        ages, from_col, conflict = [], 0, 0
        for k in with_scan:
            dob = store.dob.get(k)
            if dob:
                conflict += len(dob) > 1
                ages.append(round((days(k)[0] - min(dob)).days / 365.25, 1))
            elif store.age.get(k):
                from_col += 1
                ages.append(statistics.median(store.age[k]))
        bins = collections.Counter()
        for a in ages:
            bins[next(b for top, b in AGE_BINS if a < top)] += 1
        demo_rows.append([short(g), sexes["female"], sexes["male"], sexes["other or unknown"], sexes["missing"],
                          len(ages), med_iqr(ages)] + [bins[b] for _, b in AGE_BINS] + [from_col, conflict])

        if g in inclusion:
            only = [k for k in P if not (member[k] - {g} - allow[g])]
            elig = [k for k in only if n_days[k]]
            post = [k for k in elig if k in firsts and days(k)[-1] >= firsts[k]] if g in dx_map else None
            cohort_rows.append([short(g), "diagnosis", len(P), by_dx[g] if g in dx_map else "-", len(only), len(elig),
                                "-" if post is None else len(post), sum(n_days[k] for k in elig),
                                "-" if post is None else ("yes" if len(post) >= args.target else "no")])
        else:
            free = [k for k in P if not member.get(k)]
            elig = [k for k in free if n_days[k]]
            cohort_rows.append([short(g), "normal", len(P), "-", len(free), len(elig), "-", sum(n_days[k] for k in elig), "-"])

    s = start.isoformat()
    table("Scans (scan days are distinct dates per patient; scan IDs count distinct IDs from %s)" % s,
          ["group", "patients", "any scan", "scan from " + s, "scan days", "scan IDs", "days per patient", "2+ days", "dates before " + s],
          scan_rows, os.path.join(args.out, "scans.csv"))
    table("Scan days per year (all patients in the group)", ["group"] + [str(y) for y in years], year_rows,
          os.path.join(args.out, "scans_by_year.csv"))
    if dx_rows:
        table("Diagnosis dates from the group's own codes (each code's noted date, or its earliest fallback date when the noted date is missing)",
              ["group", "patients", "with own code", "%", "codes", "from noted date", "from fallback", "no date", "years", "before " + str(start.year), "scan on/after dx", "scans only before dx"],
              dx_rows, os.path.join(args.out, "diagnosis.csv"))
    table("Sex (per patient) and age at first scan from %s (years)" % s,
          ["group", "female", "male", "other", "no sex", "aged", "median (IQR)"] + [b for _, b in AGE_BINS] + ["from age column", "DOB conflicts"],
          demo_rows, os.path.join(args.out, "demographics.csv"))

    rows_of = inclusion + normal
    idx = ["[%d]" % (i + 1) for i in range(len(inclusion))]
    print("\nGroup index: " + ", ".join("%s %s" % (idx[i], g) for i, g in enumerate(inclusion)))
    table("Patients of the row group who also belong to the column group (its export list, or one of its codes)",
          ["group"] + idx, [[short(a)] + [len(store.groups[a]) if a == b else sum(1 for k in store.groups[a] if b in member[k]) for b in inclusion] for a in rows_of],
          os.path.join(args.out, "overlap.csv"))
    table("Patients of the row group whose only other group is the column group",
          ["group"] + idx, [[short(a)] + ["-" if a == b else sum(1 for k in store.groups[a] if member[k] - {a} == {b}) for b in inclusion] for a in inclusion],
          os.path.join(args.out, "only_with.csv"))
    per_patient = collections.Counter(len(m) for m in member.values() if m)
    print("\nGroups per patient (patients in at least one): " + ", ".join("%d: %d" % (n, per_patient[n]) for n in sorted(per_patient)))
    table("Cohorts (only = in no other group%s; eligible = only + a scan from %s; post-dx = eligible + a scan on/after the first diagnosis date)" %
          (", --allow pairs ignored" if any(allow.values()) else "", s),
          ["group", "kind", "patients", "added by codes", "only / no group", "eligible", "post-dx", "eligible scan days", "%d post-dx" % args.target],
          cohort_rows, os.path.join(args.out, "cohorts.csv"))

    everyone = set().union(*store.groups.values()) if store.groups else set()
    scanned = [k for k in everyone if days(k)]
    print("\nAll groups together: %d patients, %d with a scan from %s, %d scan days from %s" %
          (len(everyone), len(scanned), s, sum(len(days(k)) for k in scanned), s))
    print("scan rows with no readable date: %d" % store.scan_rows_undated)

    if dx_map:
        per_code = collections.defaultdict(lambda: collections.defaultdict(set))
        for k, d in store.dx.items():
            for lab, e in d.items():
                for g in e[2]:
                    per_code[lab][g].add(k)
        with open(os.path.join(args.out, "dx_codes.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["code", "mapped to", "patients"] + labels)
            for lab in sorted(per_code, key=lambda x: -len(set().union(*per_code[x].values()))):
                w.writerow([lab, " ".join(store.mapped(lab)), len(set().union(*per_code[lab].values()))] + [len(per_code[lab].get(g, ())) for g in labels])
        print("%d distinct codes matched the dx map; listed with patient counts in %s (stays on this machine)" %
              (len(per_code), os.path.join(args.out, "dx_codes.csv")))
    print("\ncounts written to %s (no patient identifiers)" % args.out)


if __name__ == "__main__":
    main()
