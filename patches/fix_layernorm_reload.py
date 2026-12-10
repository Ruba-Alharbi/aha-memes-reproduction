"""Fix the best-checkpoint reload for BERT-style text encoders (Transformers 5.5).

Problem
-------
Transformers 5.5 saves MARBERTv2's LayerNorm weights under their legacy names
(`gamma` / `beta`). With `load_best_model_at_end=True`, the Trainer reloads the
best checkpoint with a non-strict `load_state_dict`, which expects
`weight` / `bias`. Every weight of the best epoch is restored except LayerNorm,
which silently keeps its last-epoch values.

Fix
---
After `trainer.train()`, reload the best checkpoint with `from_pretrained`,
which maps the legacy names correctly.

Usage (run once, from the root of the official AHA-Memes repository):
    python /path/to/fix_layernorm_reload.py

Effect in our runs (MARBERTv2, Task A1, 3 seeds):
    test Macro-F1 0.710 +/- 0.022 (unfixed) -> 0.718 +/- 0.013 (fixed)
The image-only and fusion scripts are not affected.
"""
from pathlib import Path

p = Path("src/aha/baselines/train_text.py")
s = p.read_text()
marker = "    trainer.train()\n"
fix = marker + (
    "    # FIX (reproduction): transformers 5.5 saves BERT LayerNorm as gamma/beta, so Trainer's\n"
    "    # load_best_model_at_end restores every weight except LayerNorm. Reload the best\n"
    "    # checkpoint with from_pretrained, which maps gamma/beta correctly.\n"
    "    if trainer.state.best_model_checkpoint:\n"
    "        print(f\"[fix] reloading best checkpoint: {trainer.state.best_model_checkpoint}\")\n"
    "        trainer.model = AutoModelForSequenceClassification.from_pretrained(\n"
    "            trainer.state.best_model_checkpoint).to(trainer.args.device)\n"
    "        trainer.model_wrapped = trainer.model\n"
)

if "[fix] reloading best checkpoint" in s:
    print("already patched")
else:
    assert s.count(marker) == 1, "marker not found: run this from the AHA-Memes repo root"
    p.write_text(s.replace(marker, fix))
    print("patched")
