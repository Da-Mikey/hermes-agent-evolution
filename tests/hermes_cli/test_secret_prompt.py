import pytest

from hermes_cli.secret_prompt import _collect_masked_input, masked_secret_prompt


def _run_collect(chars: str):
    output: list[str] = []
    iterator = iter(chars)

    def read_char() -> str:
        return next(iterator, "")

    def write(text: str) -> None:
        output.append(text)

    value = _collect_masked_input(
        read_char,
        write,
        "API key: ",
    )
    return value, "".join(output)


def test_collect_masked_input_shows_feedback_without_echoing_secret():
    value, output = _run_collect("secret\n")

    assert value == "secret"
    assert output == "API key: ******\r\n"
    assert "secret" not in output




def test_collect_masked_input_raises_keyboard_interrupt():
    output: list[str] = []

    with pytest.raises(KeyboardInterrupt):
        _collect_masked_input(
            lambda: "\x03",
            output.append,
            "API key: ",
        )

    assert "".join(output) == "API key: \r\n"


def test_masked_secret_prompt_falls_back_to_getpass_for_non_tty(monkeypatch):
    class NonTty:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", NonTty())
    monkeypatch.setattr("sys.stdout", NonTty())
    monkeypatch.setattr("getpass.getpass", lambda prompt: f"value from {prompt}")

    assert masked_secret_prompt("API key: ") == "value from API key: "


@pytest.mark.parametrize(
    ("control", "name"),
    [
        ("\x15", "Ctrl-U"),
        ("\x17", "Ctrl-W"),
        ("\x01", "Ctrl-A"),
        ("\t", "TAB"),
        ("\x0c", "Ctrl-L"),
    ],
)
def test_collect_masked_input_drops_bare_control_keys(control, name):
    value, output = _run_collect(f"ab{control}cd\n")

    assert value == "abcd", f"{name} was stored verbatim inside the secret"
    # The mask is written once per stored character, so a leaked control byte also renders an
    # extra bullet the user has no way to account for.
    assert output == "API key: ****\r\n"


def test_collect_masked_input_stores_no_control_byte_outside_the_handled_cases():
    handled = {"\r", "\n", "\b", "\x03", "\x04", "\x1a", "\x1b"}
    sweep = "".join(chr(i) for i in range(0x20) if chr(i) not in handled) + "\n"

    value, _ = _run_collect(sweep)

    assert value == ""
