"""Cree la periode de REFERENCE pour la detection de derive.

On copie les N dernieres predictions du journal (faites dans de bonnes
conditions : bonne lumiere, gestes normaux) dans monitoring/reference.jsonl.
Ce fichier devient la base de comparaison de monitoring/drift.py.

Usage :
    python -m monitoring.build_reference            (200 dernieres predictions)
    python -m monitoring.build_reference --rows 300
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_reference(log_path, reference_path, rows):
    log_path, reference_path = Path(log_path), Path(reference_path)
    if not log_path.exists():
        raise FileNotFoundError(f"Journal introuvable : {log_path}")
    lines = [
        line
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) < rows:
        raise ValueError(f"Seulement {len(lines)} predictions, {rows} demandees")
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text("\n".join(lines[-rows:]) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Construit la reference du drift")
    parser.add_argument("--log", default=str(ROOT / "logs" / "predictions.jsonl"))
    parser.add_argument(
        "--reference", default=str(ROOT / "monitoring" / "reference.jsonl")
    )
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args()
    n = build_reference(args.log, args.reference, args.rows)
    print(f"Reference creee : {n} predictions -> {args.reference}")


if __name__ == "__main__":
    main()
