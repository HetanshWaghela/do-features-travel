"""Verify the CSV snapshot, including the list of filenames, without fetching anything."""

import argparse

from replay.integrity import MANIFEST, snapshot, verify
from replay.tables import DATA


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--write", action="store_true", help="replace the manifest after updating the data"
    )
    args = cli.parse_args()
    if args.write:
        (DATA / MANIFEST).write_bytes(snapshot())
    print(f"Checked {verify()} measurement tables")


if __name__ == "__main__":
    main()
