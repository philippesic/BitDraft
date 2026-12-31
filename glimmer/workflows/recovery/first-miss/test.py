from metrics import classify, paired, prefix, run
import unittest


def fixture(gold=(5, 6, 7), draft=(5, 6, 7), omit=(), rescue=()):
    ids = [tuple(j for j in range(17) if j != (gold[i] if i in omit else 16)) for i in range(3)]
    walk = [[s.index(d)] * 16 for d, s in zip(draft, ids)]
    for i in rescue:
        walk[i][ids[i - 1].index(gold[i - 1])] = ids[i].index(gold[i])
    return gold, ids, walk, draft, 0


class Test(unittest.TestCase):
    def test_missing(self):
        row = fixture(draft=(2, 3, 7), omit=(0,))
        m = classify(row)
        self.assertEqual((m["m1"], m["noPred"], m["recover"]), (1, 1, 1))
        self.assertEqual(paired(fixture(), row)["netm"], 3)

    def test_selection(self):
        row = fixture(draft=(5, 9, 8), rescue=(2,))
        m = classify(row)
        self.assertEqual((m["s2"], m["rescue"], m["prefix"]), (1, 1, 1))
        self.assertEqual(paired(row, fixture())["nets"], -2)

    def test_chance_recovery(self):
        m = classify(fixture(draft=(0, 6, 8)))
        self.assertEqual((m["s1"], m["recover"], m["rightPred"]), (1, 1, 1))

    def test_corrupt(self):
        row = fixture()
        record = [2, 40, 2, 1, 6656]
        for i in range(3):
            record += [row[3][i], *row[1][i], *row[2][i]]
        tail = run.REC.pack(3, 5, 1, 1, 6656, *record[5:], 0)
        buf = run.REC.pack(*record, 0) + tail
        args = ([4, 4], [40, 5, 6, 7], True)
        self.assertEqual(len(run.parse(buf, *args)[0]), 2)
        for j in (0, 1, 2, 3, 4, 5, 6, 22):
            altered = record.copy()
            altered[j] += 1
            with self.assertRaises(AssertionError):
                run.parse(run.REC.pack(*altered, 0) + tail, *args)


if __name__ == "__main__":
    unittest.main()
