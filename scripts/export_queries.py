import argparse

from export_counts import Books, find_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sheet", default="Query Specifications")
    args = ap.parse_args()
    files, _ = find_files(args.root, "file")
    books = Books()
    for label, rel, path in files:
        print("\n== %s" % rel)
        try:
            wb = books.open(path)
        except Exception as e:
            print("  could not open: %s" % type(e).__name__)
            continue
        if args.sheet not in wb.sheetnames:
            print("  no sheet named %s" % args.sheet)
        else:
            ws = wb[args.sheet]
            ws.reset_dimensions()
            for r in ws.iter_rows(values_only=True):
                cells = [str(c).strip() for c in r if c not in (None, "")]
                if cells:
                    print("  " + " | ".join(cells))
        wb.close()


if __name__ == "__main__":
    main()
