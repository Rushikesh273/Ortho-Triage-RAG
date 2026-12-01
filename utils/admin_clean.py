"""
Remove old test rows (no patient name) from the database.
Dry run by default. Add --apply to delete. A backup is always made before deleting.

Run from project root:
    python -m utils.admin_clean            # shows what would be removed
    python -m utils.admin_clean --apply    # backs up, then removes
"""

import shutil
import sys
from datetime import datetime

from utils.store import DB_FILE, _connect

TEST_ROW = "patient_name IS NULL OR TRIM(patient_name) = '' OR patient_name = 'Unnamed patient'"


def main():
    apply = "--apply" in sys.argv
    if not DB_FILE.exists():
        print("No database found. Nothing to clean.")
        return

    conn = _connect()  # also adds any missing columns
    try:
        rows = conn.execute(
            f"SELECT id, created_at, urgency, clinician_urgency FROM cases WHERE {TEST_ROW} "
            "ORDER BY created_at"
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

        print(f"Total cases: {total}. Test rows found: {len(rows)}")
        for r in rows:
            status = "reviewed" if r["clinician_urgency"] else "waiting"
            print(f"  {r['id'][:8]}  {r['created_at']}  AI: {r['urgency']:<6}  {status}")

        if not apply:
            print("\nDry run. Nothing deleted. Run with --apply to remove these rows.")
            return
        if not rows:
            print("Nothing to delete.")
            return

        conn.close()
        backup = DB_FILE.with_name(f"cases_backup_{datetime.now():%Y%m%d_%H%M%S}.db")
        shutil.copy2(DB_FILE, backup)
        print(f"\nBackup saved: {backup.name}")

        conn = _connect()
        conn.execute(f"DELETE FROM cases WHERE {TEST_ROW}")
        conn.commit()
        remaining = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        print(f"Deleted {len(rows)} test row(s). Remaining cases: {remaining}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()