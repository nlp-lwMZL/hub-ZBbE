"""工具注册表与计算器的单元测试。"""

import unittest

from calculator.tools import (
    CALCULATOR,
    Tool,
    ToolAlreadyRegistered,
    ToolError,
    ToolNotFound,
    ToolRegistry,
    build_default_registry,
    calculate,
    format_number,
)


class CalculatorTest(unittest.TestCase):
    def value(self, expression: str):
        return calculate(expression)["value"]

    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(self.value("1+2*3"), 7)
        self.assertEqual(self.value("(1+2)*3"), 9)
        self.assertEqual(calculate("(12+8)*3/4")["display"], "15")

    def test_integer_and_modulo(self) -> None:
        self.assertEqual(self.value("7//2"), 3)
        self.assertEqual(self.value("7%2"), 1)
        self.assertEqual(self.value("2**10"), 1024)

    def test_power_and_fullwidth(self) -> None:
        self.assertEqual(self.value("2^10"), 1024)
        self.assertEqual(self.value("（1+2）×3"), 9)
        self.assertEqual(self.value("10÷4"), 2.5)

    def test_functions_and_constants(self) -> None:
        self.assertEqual(calculate("sqrt(16)")["display"], "4")
        self.assertEqual(self.value("round(3.14159, 2)"), 3.14)
        self.assertEqual(self.value("max(3, 8, 5)"), 8)
        self.assertTrue(calculate("pi")["display"].startswith("3.14159"))

    def test_float_is_formatted_nicely(self) -> None:
        self.assertEqual(calculate("0.1+0.2")["display"], "0.3")
        self.assertEqual(calculate("1/3")["display"], "0.333333333333")

    def test_division_by_zero(self) -> None:
        with self.assertRaises(ToolError) as ctx:
            calculate("1/0")
        self.assertIn("除数", str(ctx.exception))

    def test_math_domain_error(self) -> None:
        with self.assertRaises(ToolError):
            calculate("sqrt(-1)")

    def test_huge_exponent_rejected(self) -> None:
        with self.assertRaises(ToolError):
            calculate("2**10000")

    def test_code_injection_rejected(self) -> None:
        for evil in ("__import__('os').system('echo hi')", "(1).bit_length()", "'a'*3"):
            with self.subTest(evil=evil), self.assertRaises(ToolError):
                calculate(evil)

    def test_bad_input(self) -> None:
        for bad in ("", "   ", "1+", "(1+2"):
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                calculate(bad)

    def test_format_number(self) -> None:
        self.assertEqual(format_number(3.0), "3")
        self.assertEqual(format_number(3.5), "3.5")
        self.assertTrue(format_number(10**50).endswith("e+50"))


class RegistryTest(unittest.TestCase):
    def test_default_registry_has_calculator_and_web_search(self) -> None:
        registry = build_default_registry()
        self.assertIn("calculator", registry)
        self.assertIn("web_search", registry)
        self.assertEqual(registry.names(), ["calculator", "web_search"])
        self.assertEqual(len(registry), 2)

    def test_duplicate_registration_rejected(self) -> None:
        registry = build_default_registry()
        with self.assertRaises(ToolAlreadyRegistered):
            registry.register(CALCULATOR)

    def test_unknown_tool(self) -> None:
        with self.assertRaises(ToolNotFound) as ctx:
            ToolRegistry().get("search")
        self.assertIn("可用", str(ctx.exception))

    def test_schema_is_function_calling_ready(self) -> None:
        schema = CALCULATOR.schema()
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "calculator")
        self.assertEqual(schema["function"]["parameters"]["required"], ["expression"])

    def test_run_wraps_errors_instead_of_raising(self) -> None:
        result = CALCULATOR.run(expression="1/0")
        self.assertFalse(result.ok)
        self.assertIn("除数", result.error or "")

        missing = CALCULATOR.run()
        self.assertFalse(missing.ok)
        self.assertIn("缺少必需参数", missing.error or "")

        ok = CALCULATOR.run(expression="2+2")
        self.assertTrue(ok.ok)
        self.assertEqual(ok.value["display"], "4")

    def test_decorator_registration(self) -> None:
        registry = ToolRegistry()

        @registry.tool(name="echo", description="原样返回")
        def echo(text: str = "") -> str:
            return text

        self.assertEqual(registry.get("echo").run(text="hi").value, "hi")

    def test_catalog(self) -> None:
        catalog = build_default_registry().catalog()
        self.assertEqual(len(catalog), 2)
        self.assertEqual(
            [item["function"]["name"] for item in catalog],
            ["calculator", "web_search"],
        )


if __name__ == "__main__":
    unittest.main()
