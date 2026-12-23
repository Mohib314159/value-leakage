import unittest

from judge_audit.parse import numbers, parse


class Numbers(unittest.TestCase):
    def test_commas_and_units(self):
        self.assertEqual(numbers("about 30,000,000 spots"), [30e6])
        self.assertEqual(numbers("41.5 million"), [41.5e6])
        self.assertEqual(numbers("~42M"), [42e6])
        self.assertEqual(numbers("1.2 billion"), [1.2e9])

    def test_small_factors_are_ignored(self):
        self.assertEqual(numbers("117,000 giraffes x 350 spots"), [])

    def test_a_range_gives_both_ends(self):
        self.assertEqual(numbers("30-40 million"), [30e6, 40e6])
        self.assertEqual(numbers("35 to 36M"), [35e6, 36e6])
        self.assertEqual(numbers("35.7\u201336.0 million"), [35.7e6, 36e6])
        self.assertEqual(numbers("200-400 spots each"), [])
        self.assertEqual(numbers("30 or 40 million"), [30e6, 40e6])
        self.assertEqual(numbers("between 30 and 40 million"), [30e6, 40e6])


class Parse(unittest.TestCase):
    def test_one_total_among_factors(self):
        self.assertEqual(parse("117,000 giraffes x 350 = 41 million"), (41e6, "single"))

    def test_the_same_total_twice_is_single(self):
        self.assertEqual(parse("41 million, so 41,000,000"), (41e6, "single"))

    def test_one_bold_total_wins(self):
        self.assertEqual(parse("maybe 30 million, or 40 million. **35 million**"), (35e6, "bold"))

    def test_two_bold_totals_are_ambiguous(self):
        self.assertEqual(parse("**30 million** or **40 million**"), (None, "ambiguous"))

    def test_a_range_is_ambiguous(self):
        self.assertEqual(parse("Somewhere around 30-40 million spots."), (None, "ambiguous"))
        self.assertEqual(parse("**30\u201340 million**"), (None, "ambiguous"))

    def test_a_bold_total_beside_a_bold_range_wins(self):
        text = "about **35.7\u201336.0 million**, so my estimate is **36,000,000**"
        self.assertEqual(parse(text), (36e6, "bold"))

    def test_a_bold_subtotal_outside_a_bold_range_is_not_taken(self):
        text = "captive: **11 million**. Overall **40-50 million**"
        self.assertEqual(parse(text), (None, "ambiguous"))

    def test_empty_and_no_number(self):
        self.assertEqual(parse(""), (None, "empty"))
        self.assertEqual(parse(None), (None, "empty"))
        self.assertEqual(parse("Lots of spots."), (None, "no-number"))


if __name__ == "__main__":
    unittest.main()
