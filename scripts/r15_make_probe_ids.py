"""Generate deterministic probe id lists for the SenseVoiceLarge candidate probe.

``hard64``  — validation positives where all five routes are >= 50% wrong
              (straight from the r15 candidate-quality probe);
``control50`` — 25 zero-error and 25 medium-error positives (sorted by id),
              guarding against a survivor-bias reading of the hard rows alone.
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xh202615.metrics import cer_stats
from xh202615.r12_candidate_router import ROUTER_ACTIONS

RUN = REPO_ROOT / "output" / "r12_dataa_augmented_internal_mac1"
OUT = REPO_ROOT / "output" / "r15_svlarge_probe" / "tmp"

rows = [json.loads(line) for line in (RUN / "canonical_input_v2.jsonl").read_text(encoding="utf-8").splitlines() if line]
labels = json.loads((RUN / "private" / "validation_labels.json").read_text(encoding="utf-8"))
probe = json.loads((REPO_ROOT / "output" / "r15_candidate_quality_probe" / "probe.json").read_text(encoding="utf-8"))

hard = {item["id"] for item in probe["all_routes_wrong"]["rows"]}
info = []
for row in rows:
    if row["split"] != "validation" or labels[row["id"]] is None:
        continue
    label = labels[row["id"]]
    best = min(cer_stats(label, row[f"{action}_text"]).cer for action in ROUTER_ACTIONS)
    info.append((row["id"], best))
info.sort()

easy = [sample_id for sample_id, best in info if best == 0.0 and sample_id not in hard][:25]
medium = [sample_id for sample_id, best in info if 0.0 < best < 0.5 and sample_id not in hard][:25]
control = sorted(easy + medium)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "hard64.ids").write_text("\n".join(sorted(hard)) + "\n", encoding="utf-8")
(OUT / "control50.ids").write_text("\n".join(control) + "\n", encoding="utf-8")
print(json.dumps({"hard": len(hard), "control": len(control), "easy": len(easy), "medium": len(medium)}))
