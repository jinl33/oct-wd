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

ROLES = ["scan_date", "scan_id", "dx_name", "dx_date", "record_added", "dob", "age", "sex"]
DATE_ROLES = {"scan_date", "dx_date", "record_added", "dob"}
SCAN_WORDS = {"scan", "scans", "exam", "exams", "study", "studies", "image", "images", "imaging", "oct", "acquisition", "acq", "procedure", "procedures", "proc", "series"}
DX_WORDS = {"diagnosis", "diagnoses", "dx", "icd", "problem", "problems", "condition", "conditions", "disease", "diseases", "noted", "onset"}
DX_CONTEXT = {"diagnosis", "diagnoses", "dx", "icd", "problem", "problems"}
DATE_WORDS = {"date", "dt", "dttm", "datetime", "time", "day"}
ID_WORDS = {"id", "uid", "number", "num", "no", "key"}
SUMMARY_WORDS = {"last", "latest", "recent", "first", "earliest", "count", "total", "number", "num", "n"}
PREFER = {
    "scan_date": ["scan", "exam", "study", "oct", "acquisition", "image", "imaging", "procedure", "proc"],
    "dx_name": ["name", "description", "desc", "diagnosis", "dx", "icd", "code"],
    "dx_date": ["diagnosis", "dx", "noted", "onset"],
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
    ap.add_argument("--allow", action="append", default=[])
    return ap.parse_args()


def tokens(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.findall(r"[a-z]+|[0-9]+", s.lower())


def is_dx(t):
    return bool(set(t) & DX_WORDS) or any(w.startswith("diag") for w in t)


def guess_role(name):
    t = tokens(name)
    s = set(t)
    if not t or "mrn" in s:
        return None
    if {"record", "added"} <= s:
        return "record_added"
    if "birth" in s or "dob" in s:
        return "dob"
    if s & {"sex", "gender"}:
        return "sex"
    date = bool(s & DATE_WORDS)
    if "age" in s and not date:
        return "age"
    if is_dx(t):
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


def assign(names, sample, context, overrides, ignore, idx):
    lower = [n.strip().lower() for n in names]
    guessed = collections.defaultdict(list)
    for j, n in enumerate(names):
        if j != idx and lower[j] not in ignore:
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
    used = set(roles.values()) | {idx}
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


class Store:
    def __init__(self):
        self.groups = collections.defaultdict(set)
        self.scans = collections.defaultdict(set)
        self.scan_ids = collections.defaultdict(set)
        self.dx = collections.defaultdict(set)
        self.dob = collections.defaultdict(set)
        self.age = collections.defaultdict(list)
        self.sex = collections.defaultdict(collections.Counter)
        self.found = collections.Counter()
        self.scan_rows_undated = 0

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
            label = v.get("dx_name")
            label = None if label in (None, "") else str(label).strip()
            self.dx[k].add((group, label, to_day(v.get("dx_date")), to_day(v.get("record_added"))))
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


def read_sheet(ws, label, context, args, overrides, store):
    ws.reset_dimensions()
    rows = ws.iter_rows(values_only=True)
    buffer = list(itertools.islice(rows, 10))
    h = pick_header(buffer, args.id_column)
    if h is None:
        print("  sheet %s: empty" % ws.title)
        return
    head = buffer[h]
    if not header_ok(head):
        print("  sheet %s: first row does not look like column names, skipped" % ws.title)
        return
    names = [("" if c is None else str(c).strip()) or "(column %d)" % (j + 1) for j, c in enumerate(head)]
    idx = pick_id(names, args.id_column)
    if idx is None:
        print("  sheet %s: no patient column, skipped" % ws.title)
        return
    sample = buffer[h + 1:] + list(itertools.islice(rows, SAMPLE))
    roles, notes = assign(names, sample, context + " " + ws.title, overrides, {c.strip().lower() for c in args.ignore}, idx)
    n_rows = no_id = 0
    for r in itertools.chain(sample, rows):
        if not any(c not in (None, "") for c in r):
            continue
        n_rows += 1
        k = norm_id(r[idx]) if idx < len(r) else None
        if k is None:
            no_id += 1
            continue
        store.add(label, k, {role: (r[j] if j < len(r) else None) for role, j in roles.items()})
    for role in roles:
        store.found[role] += 1
    used = ", ".join("%s=%s" % (role, names[j]) for role, j in sorted(roles.items(), key=lambda x: ROLES.index(x[0]))) or "none"
    print("  sheet %s: %d rows, %d without patient, patient column %s" % (ws.title, n_rows, no_id, names[idx]))
    print("    columns used: %s" % used)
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
    dx_map = {}
    if args.dx_map:
        with open(args.dx_map) as f:
            dx_map = {g: re.compile(p, re.I) for g, p in json.load(f).items()}
    allow = collections.defaultdict(set)
    for a in args.allow:
        g, _, others = a.partition(":")
        allow[g.strip()] |= {o.strip() for o in others.split(",") if o.strip()}

    files, other = find_files(args.root, args.group_by, args.group_regex)
    print("export folder: %d Excel files, %d other files" % (len(files), other))
    books, store, failed = Books(), Store(), []
    for label, rel, path in files:
        print("\n== %s  (group %s)" % (rel, label))
        sys.stdout.flush()
        try:
            wb = books.open(path)
        except Exception as e:
            print("  could not open: %s" % type(e).__name__)
            failed.append(rel)
            continue
        here = {role: name for where, role, name in overrides if where is None or where.search(rel)}
        for ws in wb.worksheets:
            read_sheet(ws, label, os.path.basename(rel), args, here, store)
        wb.close()
    if failed:
        print("\nfiles that could not be opened: %d" % len(failed))
    print("\nsheets with each kind of column: " + ", ".join("%s %d" % (r, store.found[r]) for r in ROLES))
    for r, why in (("scan_date", "scan counts"), ("dx_date", "diagnosis dates"), ("dob", "ages")):
        if not store.found[r]:
            print("  no %s column found, so %s are missing; rerun with --col %s=COLUMN" % (r, why, r))

    labels = sorted(store.groups)
    for g in list(dx_map) + list(allow):
        if g not in labels:
            print("  warning: %s is not a group name" % g)
    normal = [l for l in labels if re.search(args.normal, l, re.I)]
    inclusion = [l for l in labels if l not in normal]

    def own_rows(g, k):
        if g in dx_map:
            return [x for x in store.dx.get(k, ()) if x[1] and dx_map[g].search(x[1])]
        return [x for x in store.dx.get(k, ()) if x[0] == g]

    def first_dx(g, k):
        best, src = None, None
        for _, _, dd, ra in own_rows(g, k):
            for d, s in ((dd, "dx"), (ra if dd is None else None, "added")):
                if d is not None and (best is None or d < best):
                    best, src = d, s
        return best, src

    member = collections.defaultdict(set)
    for g in inclusion:
        for k in store.groups[g]:
            member[k].add(g)
    by_dx = collections.Counter()
    if dx_map:
        for k, rows in store.dx.items():
            for g, pat in dx_map.items():
                if g in inclusion and g not in member[k] and any(x[1] and pat.search(x[1]) for x in rows):
                    member[k].add(g)
                    by_dx[g] += 1

    def days(k):
        return sorted(d for d in store.scans.get(k, ()) if d >= start)

    scan_rows, dx_rows, demo_rows, cohort_rows, year_rows = [], [], [], [], []
    years = sorted({d.year for s in store.scans.values() for d in s})
    for g in inclusion + normal:
        P = store.groups[g]
        n_days = {k: len(days(k)) for k in P}
        with_any = sum(1 for k in P if store.scans.get(k))
        with_scan = [k for k in P if n_days[k]]
        ids = sum(1 for k in P for i, d in store.scan_ids.get(k, ()) if d is None or d >= start)
        before = sum(1 for k in P for d in store.scans.get(k, ()) if d < start)
        scan_rows.append([short(g), len(P), with_any, len(with_scan), sum(n_days.values()), ids or "-",
                          med_iqr([n_days[k] for k in with_scan]), sum(1 for k in with_scan if n_days[k] >= 2), before])
        by_year = collections.Counter(d.year for k in P for d in store.scans.get(k, ()))
        year_rows.append([short(g)] + [by_year.get(y, 0) for y in years])

        src = collections.Counter()
        firsts, after, only_before, labels_seen = {}, 0, 0, set()
        for k in P:
            for x in own_rows(g, k):
                labels_seen.add(x[1])
            d, s = first_dx(g, k)
            if own_rows(g, k):
                src[s or "none"] += 1
            if d is not None:
                firsts[k] = d
                ds = days(k)
                if ds and ds[-1] >= d:
                    after += 1
                elif ds:
                    only_before += 1
        yrs = sorted(d.year for d in firsts.values())
        dx_rows.append([short(g), sum(src.values()), len(labels_seen - {None}), src["dx"], src["added"], src["none"],
                        "%s-%s" % (yrs[0], yrs[-1]) if yrs else "-", sum(1 for y in yrs if y < start.year), after, only_before])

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
            only = [k for k in P if not (member[k] - {g} - allow.get(g, set()))]
            elig = [k for k in only if n_days[k]]
            post = [k for k in elig if k in firsts and days(k)[-1] >= firsts[k]]
            cohort_rows.append([short(g), "diagnosis", len(P), by_dx[g] if dx_map else "-", len(only), len(elig), len(post),
                                sum(n_days[k] for k in elig), "yes" if len(post) >= args.target else "no"])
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
    table("Diagnosis dates (first date from the diagnosis date, or recordAdded when it is missing; %s)" %
          ("rows matched by --dx-map" if dx_map else "all diagnosis rows in the group's own files"),
          ["group", "with rows", "labels", "from dx date", "from recordAdded", "no date", "years", "before " + str(start.year), "scan on/after dx", "scans only before dx"],
          dx_rows, os.path.join(args.out, "diagnosis.csv"))
    table("Sex (per patient) and age at first scan from %s (years)" % s,
          ["group", "female", "male", "other", "no sex", "aged", "median (IQR)"] + [b for _, b in AGE_BINS] + ["from age column", "DOB conflicts"],
          demo_rows, os.path.join(args.out, "demographics.csv"))
    table("Cohorts (only = in no other diagnosis group%s; eligible = only + a scan from %s; post-dx = eligible + a scan on/after the diagnosis date)" %
          (", ignoring --allow pairs" if allow else "", s),
          ["group", "kind", "patients", "added by dx rows", "only / no dx group", "eligible", "post-dx", "eligible scan days", "%d post-dx" % args.target],
          cohort_rows, os.path.join(args.out, "cohorts.csv"))

    everyone = set().union(*store.groups.values()) if labels else set()
    scanned = [k for k in everyone if days(k)]
    print("\nAll groups together: %d patients, %d with a scan from %s, %d scan days from %s" %
          (len(everyone), len(scanned), s, sum(len(days(k)) for k in scanned), s))
    print("scan rows with no readable date: %d" % store.scan_rows_undated)

    per_label = collections.defaultdict(lambda: collections.defaultdict(set))
    for k, rows in store.dx.items():
        for g, lab, _, _ in rows:
            per_label[lab or "(empty)"][g].add(k)
    with open(os.path.join(args.out, "dx_labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "patients"] + labels)
        for lab in sorted(per_label, key=lambda x: -len(set().union(*per_label[x].values()))):
            w.writerow([lab, len(set().union(*per_label[lab].values()))] + [len(per_label[lab].get(g, ())) for g in labels])
    print("%d distinct diagnosis labels; listed with patient counts in %s (labels stay on this machine)" %
          (len(per_label), os.path.join(args.out, "dx_labels.csv")))
    print("\ncounts written to %s (no patient identifiers)" % args.out)


if __name__ == "__main__":
    main()
