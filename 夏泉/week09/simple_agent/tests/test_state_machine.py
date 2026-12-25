"""状态机本身的单元测试。"""

import unittest

from calculator.state_machine import (
    InvalidTransition,
    StateMachine,
    Transition,
    TransitionStep,
)


class StateMachineTest(unittest.TestCase):
    def make(self) -> StateMachine:
        return StateMachine(
            "idle",
            [
                Transition("idle", "start", "running"),
                Transition("running", "finish", "done"),
            ],
            name="demo",
        )

    def test_fire_moves_to_target(self) -> None:
        fsm = self.make()
        self.assertEqual(fsm.state, "idle")
        self.assertEqual(fsm.fire("start"), "running")
        self.assertEqual(fsm.state, "running")

    def test_path_records_every_step(self) -> None:
        fsm = self.make()
        fsm.fire("start")
        fsm.fire("finish")
        self.assertEqual(fsm.path(), ["idle", "running", "done"])
        self.assertEqual(len(fsm.history), 2)
        self.assertIsInstance(fsm.history[0], TransitionStep)

    def test_invalid_event_raises_and_keeps_state(self) -> None:
        fsm = self.make()
        with self.assertRaises(InvalidTransition) as ctx:
            fsm.fire("finish")
        message = str(ctx.exception)
        self.assertIn("idle", message)  # 当前状态
        self.assertIn("start", message)  # 提示可用事件
        self.assertEqual(fsm.state, "idle")
        self.assertEqual(fsm.history, ())

    def test_can_and_events(self) -> None:
        fsm = self.make()
        self.assertTrue(fsm.can("start"))
        self.assertFalse(fsm.can("finish"))
        self.assertEqual(fsm.events(), ["start"])

    def test_listener_receives_payload(self) -> None:
        fsm = self.make()
        seen = []
        fsm.bind(lambda step, payload: seen.append((step.event, payload["value"])))
        fsm.fire("start", value=42)
        self.assertEqual(seen, [("start", 42)])

    def test_reset_clears_history(self) -> None:
        fsm = self.make()
        fsm.fire("start")
        self.assertEqual(fsm.reset(), "idle")
        self.assertEqual(fsm.history, ())
        self.assertEqual(fsm.path(), ["idle"])

    def test_duplicate_transition_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StateMachine(
                "a",
                [Transition("a", "go", "b"), Transition("a", "go", "c")],
            )

    def test_to_mermaid(self) -> None:
        diagram = self.make().to_mermaid()
        self.assertTrue(diagram.startswith("stateDiagram-v2"))
        self.assertIn("idle --> running: start", diagram)


if __name__ == "__main__":
    unittest.main()
