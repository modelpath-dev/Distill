"""Three-tilde Python fences, matching the backtick rules."""

import pytest

from distill import checks


@pytest.mark.parametrize("label", ["python", "python3", "python  ", "py", "", "Python", "PYTHON3", "Py"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_tilde_python_fence_labels(label, newline):
    answer = newline.join(
        [f"~~~{label}", "def test_add():", '    """Test addition."""', "    assert 1 + 1 == 2", "~~~"]
    )
    assert checks.unit_test(answer)
    assert checks.parses(answer)
    assert checks.docstring(answer)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_tilde_fence_checks_a_broken_block_after_a_backtick_block(newline):
    code = newline.join(["def test_ok():", '    """Check a sum."""', "    assert 1 + 1 == 2"])
    valid = newline.join(["```python", code, "```"])
    broken = newline.join(["~~~py", "def broken(:", "~~~"])
    mixed = valid + newline * 2 + broken
    assert not checks.parses(mixed)
    assert not checks.unit_test(mixed)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(("opening", "closing"), [("```python", "~~~"), ("~~~python", "```")])
def test_mismatched_fence_markers_do_not_pair(opening, closing, newline):
    answer = newline.join([opening, "def test_ok():", "    assert True", closing])
    assert not checks.parses(answer)
    assert not checks.unit_test(answer)
    assert not checks.docstring(answer)
