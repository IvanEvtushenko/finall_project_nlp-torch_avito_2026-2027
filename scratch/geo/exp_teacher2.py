"""Замер учителя зоны без меток (teacher2.py) на стенде harness: V8 (главный), E16, V.

Запуск: python exp_teacher2.py [фолды через запятую] [W2]   — W2 (например 30) добавляет второго учителя.
"""
import sys

import geo
import harness
import teacher2

FOLDS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("V8", "E16", "V")
W2 = int(sys.argv[2]) if len(sys.argv) > 2 else None


def flag(D, blocks):
    return teacher2.zone_flag_feats(D, blocks)


def t5(D, blocks):
    return teacher2.zone_teacher_feats(D, blocks, 5)


def both(D, blocks):
    f = teacher2.zone_flag_feats(D, blocks)
    return f[[c for c in f.columns if not c.endswith("_n")]]     # число строк зоны уже есть у учителя


def t30(D, blocks):
    f = teacher2.zone_teacher_feats(D, blocks, W2)
    return f[[c for c in f.columns if not c.endswith("_n")]]


D = harness.data()
blocks = sorted(set(harness.TRAIN) | {harness.FOLDS[f] for f in FOLDS})
geo.log("блоки", blocks)
teacher2.zone_teacher_feats(D, blocks, 5)          # учителя и кеш по всем блокам
bad = teacher2.selfcheck(D, harness.FOLDS["V8"]) + teacher2.selfcheck(D, harness.TRAIN[0])
assert bad == 0, bad
if W2 is None:
    harness.measure(D, "+сырой флаг в зоне", block_feats=[flag], folds=FOLDS)
    harness.measure(D, "+учитель W=5", block_feats=[t5], folds=FOLDS)
    harness.measure(D, "+оба (флаг и W=5)", block_feats=[t5, both], folds=FOLDS)
else:
    teacher2.zone_teacher_feats(D, blocks, W2)
    harness.measure(D, f"+учитель W=5 и W={W2}", block_feats=[t5, t30], folds=FOLDS)
