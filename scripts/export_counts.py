import argparse
import collections
import csv
import datetime
import getpass
import io
import itertools
import os
import re
import sys

import openpyxl

OLE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
TEXT_DATES = ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%y"]
DISTINCT_CAP = 500000


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.expanduser("~/oct-logs/export_counts"))
    ap.add_argument("--id-column", default=None)
    ap.add_argument("--normal", default="plaquenil|hydroxychloroquine")
    ap.add_argument("--group-by", choices=["auto", "file", "folder"], default="auto")
    ap.add_argument("--group-regex", default=None)
    ap.add_argument("--target", type=int, default=1500)
    return ap.parse_args()


class Books:
    def __init__(self):
        self.password = None

    def open(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        if raw[:8] == OLE:
            import msoffcrypto
            if self.password is None:
                self.password = getpass.getpass("Excel password (not shown): ")
            office = msoffcrypto.OfficeFile(io.BytesIO(raw))
            office.load_key(password=self.password)
            data = io.BytesIO()
            office.decrypt(data)
            data.seek(0)
        else:
            data = io.BytesIO(raw)
        del raw
        return openpyxl.load_workbook(data, read_only=True, data_only=True)


def find_files(root, group_by, pattern=None):
    found, other = [], 0
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            if name.startswith("~$") or name.startswith("."):
                continue
            path = os.path.join(d, name)
            if not name.lower().endswith((".xlsx", ".xlsm")):
                other += 1
                continue
            rel = os.path.relpath(path, root)
            parts = rel.split(os.sep)
            m = re.search(pattern, rel) if pattern else None
            if pattern:
                label = (m.group(1) if m.groups() else m.group(0)) if m else "(no group)"
            elif group_by == "folder" or (group_by == "auto" and len(parts) > 1):
                label = parts[0]
            else:
                label = os.path.splitext(parts[-1])[0]
            found.append((label, rel, path))
    return found, other


def norm_id(v):
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    s = s.lstrip("0")
    return s or None


def as_date(v):
    if isinstance(v, datetime.datetime):
        return v
    if isinstance(v, datetime.date):
        return datetime.datetime(v.year, v.month, v.day)
    if isinstance(v, str):
        s = v.strip()
        for fmt in TEXT_DATES:
            try:
                return datetime.datetime.strptime(s, fmt)
            except ValueError:
                pass
    return None


def header_ok(cells):
    for c in cells:
        if c is None:
            continue
        if not isinstance(c, str):
            return False
        s = c.strip()
        if re.fullmatch(r"\d{4,}", s) or as_date(s) is not None:
            return False
    return True


def pick_header(buffer, id_column):
    pat = re.compile(re.escape(id_column), re.I) if id_column else re.compile(r"mrn", re.I)
    for i, r in enumerate(buffer):
        if any(isinstance(c, str) and pat.search(c) for c in r):
            return i
    for i, r in enumerate(buffer):
        if any(c not in (None, "") for c in r):
            return i
    return None


def pick_id(names, id_column):
    if id_column:
        hits = [i for i, n in enumerate(names) if n.strip().lower() == id_column.strip().lower()]
        return hits[0] if hits else None
    exact = [i for i, n in enumerate(names) if n.strip().lower() == "mrn"]
    if exact:
        return exact[0]
    loose = [i for i, n in enumerate(names) if "mrn" in n.lower()]
    return loose[0] if loose else None


def read_sheet(ws, id_column):
    ws.reset_dimensions()
    rows = ws.iter_rows(values_only=True)
    buffer = list(itertools.islice(rows, 10))
    h = pick_header(buffer, id_column)
    if h is None:
        return {"empty": True}
    head = buffer[h]
    if not header_ok(head):
        n = 0
        for _ in itertools.chain(buffer[h:], rows):
            n += 1
        return {"empty": False, "no_header": True, "rows": n, "columns": len(head)}
    names = [("" if c is None else str(c).strip()) or "(column %d)" % (j + 1) for j, c in enumerate(head)]
    idx = pick_id(names, id_column)
    filled = [0] * len(names)
    distinct = [set() for _ in names]
    capped = [False] * len(names)
    dates = [[0, None, None, 0] for _ in names]
    ids, n_rows, no_id = set(), 0, 0
    for r in itertools.chain(buffer[h + 1:], rows):
        if not any(c not in (None, "") for c in r):
            continue
        n_rows += 1
        for j in range(min(len(r), len(names))):
            v = r[j]
            if v in (None, ""):
                continue
            filled[j] += 1
            if not capped[j]:
                distinct[j].add(v if not isinstance(v, str) else v.strip())
                if len(distinct[j]) > DISTINCT_CAP:
                    capped[j] = True
                    distinct[j] = set()
            d = as_date(v)
            if d is not None:
                st = dates[j]
                st[0] += 1
                st[1] = d.year if st[1] is None else min(st[1], d.year)
                st[2] = d.year if st[2] is None else max(st[2], d.year)
                if d.year < 2014:
                    st[3] += 1
        if idx is not None:
            k = norm_id(r[idx]) if idx < len(r) else None
            if k is None:
                no_id += 1
            else:
                ids.add(k)
    cols = []
    for j, n in enumerate(names):
        cols.append({"name": n, "filled": filled[j], "distinct": None if capped[j] else len(distinct[j]),
                     "dates": dates[j][0], "first_year": dates[j][1], "last_year": dates[j][2], "before_2014": dates[j][3]})
    return {"empty": False, "no_header": False, "header_row": h + 1, "rows": n_rows, "columns": cols,
            "id_name": names[idx] if idx is not None else None, "ids": ids, "no_id": no_id}


def short(s, n=40):
    return s if len(s) <= n else s[:n - 3] + "..."


def matrix(title, labels, cell, out_path):
    print("\n" + title)
    print("  " + " " * 6 + "".join("%9s" % ("[%d]" % (k + 1)) for k in range(len(labels))))
    rows = []
    for i, a in enumerate(labels):
        vals = [cell(a, b) for b in labels]
        rows.append([a] + vals)
        print("  %-6s" % ("[%d]" % (i + 1)) + "".join("%9s" % ("-" if v is None else v) for v in vals))
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        w.writerows([[r[0]] + ["" if v is None else v for v in r[1:]] for r in rows])


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    files, other = find_files(args.root, args.group_by, args.group_regex)
    print("export folder: %d Excel files, %d other files" % (len(files), other))
    books = Books()
    sets = collections.defaultdict(set)
    schema, failed = [], []
    for label, rel, path in files:
        print("\n== %s  (group %s)" % (rel, label))
        sys.stdout.flush()
        try:
            wb = books.open(path)
        except Exception as e:
            print("  could not open: %s" % type(e).__name__)
            failed.append(rel)
            continue
        for ws in wb.worksheets:
            info = read_sheet(ws, args.id_column)
            if info["empty"]:
                print("  sheet %s: empty" % ws.title)
                continue
            if info["no_header"]:
                print("  sheet %s: %d rows, %d columns, first row does not look like column names (not shown)" % (ws.title, info["rows"], info["columns"]))
                continue
            print("  sheet %s: %d rows, header in row %d, patient column: %s" % (ws.title, info["rows"], info["header_row"], info["id_name"] or "NOT FOUND"))
            if info["id_name"]:
                print("    distinct patients %d, rows without patient %d" % (len(info["ids"]), info["no_id"]))
                sets[label] |= info["ids"]
            for c in info["columns"]:
                extra = ""
                if c["dates"]:
                    extra = "  dates %d, years %s to %s, before 2014: %d" % (c["dates"], c["first_year"], c["last_year"], c["before_2014"])
                print("    %-40s filled %8d  distinct %9s%s" % (short(c["name"]), c["filled"], "many" if c["distinct"] is None else c["distinct"], extra))
                schema.append([rel, ws.title, c["name"], c["filled"], "" if c["distinct"] is None else c["distinct"], c["dates"], c["first_year"] or "", c["last_year"] or "", c["before_2014"]])
        wb.close()
    with open(os.path.join(args.out, "schema.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "sheet", "column", "filled", "distinct", "dates", "first_year", "last_year", "dates_before_2014"])
        w.writerows(schema)
    if failed:
        print("\nfiles that could not be opened: %d" % len(failed))
        for rel in failed:
            print("  " + rel)
    labels = sorted(sets)
    if not labels:
        print("\nno patient column found in any sheet; rerun with --id-column set to the column name")
        return
    normal = [l for l in labels if re.search(args.normal, l, re.I)]
    inclusion = [l for l in labels if l not in normal]
    member = collections.defaultdict(set)
    for l in inclusion:
        for k in sets[l]:
            member[k].add(l)
    exclusive = {l: sum(1 for k in sets[l] if len(member[k]) == 1) for l in inclusion}
    only_with = collections.defaultdict(collections.Counter)
    for k, m in member.items():
        if len(m) == 2:
            a, b = sorted(m)
            only_with[a][b] += 1
            only_with[b][a] += 1
    order = inclusion + normal
    print("\nGroups (%d with a diagnosis, %d normal pool):" % (len(inclusion), len(normal)))
    summary = []
    for i, l in enumerate(order):
        if l in normal:
            in_any = sum(1 for k in sets[l] if member.get(k))
            line = [l, "normal", len(sets[l]), len(sets[l]) - in_any, in_any, ""]
            print("  [%d] %-34s normal pool  patients %7d  in no diagnosis group %7d  in a diagnosis group %7d" % (i + 1, short(l, 34), len(sets[l]), len(sets[l]) - in_any, in_any))
        else:
            ok = "yes" if exclusive[l] >= args.target else "no"
            line = [l, "diagnosis", len(sets[l]), exclusive[l], len(sets[l]) - exclusive[l], ok]
            print("  [%d] %-34s patients %7d  only this group %7d  also another group %7d  %d reachable after exclusion: %s" % (i + 1, short(l, 34), len(sets[l]), exclusive[l], len(sets[l]) - exclusive[l], args.target, ok))
        summary.append(line)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "kind", "patients", "only_this_group_or_no_diagnosis_group", "also_in_a_diagnosis_group", "target_reachable"])
        w.writerows(summary)
    matrix("Patients in both groups (row and column):", order, lambda a, b: len(sets[a] & sets[b]), os.path.join(args.out, "overlap.csv"))
    matrix("Patients whose only other diagnosis group is the column group (row group plus exactly one other):", inclusion,
           lambda a, b: None if a == b else only_with[a][b], os.path.join(args.out, "only_with.csv"))
    hist = collections.Counter(len(m) for m in member.values())
    print("\nDiagnosis groups per patient (patients in at least one): %d in all" % len(member))
    for n in sorted(hist):
        print("  %d group%s: %d" % (n, "" if n == 1 else "s", hist[n]))
    print("\ncounts written to %s (no patient identifiers)" % args.out)


if __name__ == "__main__":
    main()
