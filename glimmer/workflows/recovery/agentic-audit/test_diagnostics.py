import string, unittest
from unittest.mock import patch
from terminal import *


def words(name, n=40):
    return " ".join(name + str(chr(97 + i // 26)) + str(chr(97 + i % 26)) for i in range(n))


P = words("instruction", 100) + "\n"
T = words("river")
ST = words("garden")
H = words("harbor")
Z = words("summer")


def case(task=T, state=ST, history=H, prefix=P):
    messages = [
        dict(role="user", content=prefix + TASK + task + STATE + state),
        dict(role="assistant", content=history),
        dict(role="user", content=Z),
    ]
    r = sources.candidate(
        TER, "synthetic", "single", "agentic", "terminal_turn", messages, source_license="cc-by-4.0"
    )
    r.update(
        aliases=[],
        role="train",
        repository="synthetic",
        ancestry="verified",
        thinking=False,
        convention="native",
    )
    r["prompt_sha256"] = protection.canonical_identity(
        {k: r[k] for k in ("messages", "tools", "thinking", "convention")}
    )
    return r


class Controls(unittest.TestCase):
    def setUp(self):
        p = patch("census.PRE", digest(P))
        p.start()
        self.addCleanup(p.stop)

    def test_prefix_alone(self):
        r = case()
        g = A.Guard(set(), {P + TASK + words("onion") + STATE + words("meadow")})
        self.assertIn("near", reasons(g, r["messages"][0]["content"]))
        self.assertFalse(any(w for _, w in components(g, r)))
        self.assertFalse(crossed(g, P + TASK, T))
        self.assertEqual(segments(r)["joined"], {bank.text_of(r)[len(P + TASK) :]})

    def test_task_state_history_and_later_turns(self):
        for kind, t in [("task", T), ("state", ST), ("history", H), ("history", Z)]:
            with self.subTest(kind=kind):
                g = A.Guard(set(), {t})
                self.assertIn("exact", dict(components(g, case()))[kind])
        g = A.Guard(set(), {words("preface") + " " + H + " " + words("afterword")})
        self.assertTrue({"near", "embedded", "word_span"} & dict(components(g, case()))["history"])

    def test_new_boundary(self):
        g = A.Guard(set(), {P + TASK + "riveraa " + words("other")})
        self.assertTrue(crossed(g, P + TASK, T))

    def test_layout_fail_closed(self):
        for r in [
            case(prefix=P + " "),
            case(task=TASK),
            case(task=STATE),
            case(task=""),
            case(state=" "),
            case() | dict(tools=[{}]),
        ]:
            self.assertIsNone(parse(r))
        r = case()
        r["messages"][1]["tool_calls"] = [{}]
        self.assertIsNone(parse(r))

    def test_exact_alias(self):
        g = A.Guard({"repository:mock/repo"}, set())
        row = case() | dict(aliases=["issue:mock__repo-14"])
        self.assertIn("protected_identity", g.check(row)[0])

    def test_marker(self):
        for t in (
            "held-out-24",
            "heldout_24",
            "ＨＥＬＤＯＵＴ２４",
            "gsm8k",
            "mbpp",
            "dolly",
            "wildchat",
            "commitpack",
            "suite13dev",
            "suite_dev",
        ):
            g = A.Guard(set(), set())
            self.assertIn("blocked_marker", g.check(case(history=t))[0])

    def test_quarantined_calibration(self):
        g = A.Guard(set(), set())
        cal = case(history="heldout-24")
        self.assertIn("blocked_marker", g.check(cal, True)[0])
        self.assertIn("exact", dict(components(g, case()))["task"])

    def test_policy_controls(self):
        for label, r in [
            ("control", case(history="<|canary|>")),
            ("sensitive", case(history="test@example.net")),
            ("policy", case() | {"ancestry": "unknown"}),
        ]:
            self.assertIn(label, A.Guard(set(), set()).check(r)[0])

    def test_number_template(self):
        self.assertIn(
            "template",
            reasons(A.Guard(set(), {"cedar road seventeen 32"}), "cedar road seventeen 18"),
        )

    def test_opaque_tool_fragment(self):
        r = {
            "messages": [
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {"type": "mock_atom", "function": {"name": "bird", "arguments": {}}}
                    ],
                )
            ]
        }
        self.assertIn("mock_atom", overlap.passages(r))
        self.assertTrue(isolation.identity_keys(r) & isolation.identity_keys({"text": "mock_atom"}))

    def test_draw_collisions(self):
        self.assertTrue(related(case()) & related(case(task=words("new") + " " + T)))


if __name__ == "__main__":
    unittest.main()
