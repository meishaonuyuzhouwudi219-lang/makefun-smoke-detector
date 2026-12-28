from pathlib import Path

ENTRY_TEXT = (
    "One star: the toast arrived cremated, the ambiance was pure grease smoke, "
    "and when I screamed through the tasting menu, the chef tried to silence me with a dish towel."
)


def main() -> None:
    output_dir = Path("/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "entry.txt").write_text(ENTRY_TEXT, encoding="utf-8")


if __name__ == "__main__":
    main()
