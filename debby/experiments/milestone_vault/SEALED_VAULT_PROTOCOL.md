# Sealed Milestone Test Vault Protocol (v1)

**Status:** LOCKED / UNRUN (Created 2026-12-26)  
**Rule:** **NEVER** evaluate, inspect per-example errors, or tune hyperparameters/architectures against this vault during Phase 6–N development. This vault may ONLY be opened once at major pre-registered scale milestones (**10M** and **100M** parameter checkpoints).

## 1. Sealed Books Sub-Vault (`results/milestone_vault_manifest.json`)
Five classic books with **zero author or title overlap** with our 17-book development corpus (`train_books.txt` + `test_books.txt`):
1. *Jane Eyre* — Charlotte Brontë (Gutenberg `#1260`, Victorian novel)
2. *Crime and Punishment* — Fyodor Dostoevsky (Gutenberg `#2554`, translated psychological fiction)
3. *Twenty Thousand Leagues Under the Sea* — Jules Verne (Gutenberg `#164`, science adventure)
4. *The Prince* — Niccolò Machiavelli (Gutenberg `#1232`, political treatise)
5. *Meditations* — Marcus Aurelius (Gutenberg `#2680`, philosophy)

## 2. Sealed Needle Sub-Vault (Locked Specification)
* **Seed Range:** `777000+` (disjoint from all dev seeds `1..3`, `95000..98000`)
* **Distractor Stream:** Drawn exclusively from `milestone_vault_books.txt`
* **Key/Value Space:** `32` keys × `32` values (2× larger than the 16×16 dev Needle benchmark)
* **Evaluation Grid:** Distances `{256, 512, 1024, 2048, 4096}` × Loads `{4, 8, 16, 24}` simultaneous facts with separate unchanged vs. multi-hop overwritten accuracy.
