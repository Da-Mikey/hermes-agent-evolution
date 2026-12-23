"""SQL rules judge statement text, not a grep pattern that merely names it (#653).

`grep -rn "DELETE FROM" file.py` is a read-only search; a quoted grep/egrep operand is data.
`sqlite3 state.db "DELETE FROM messages"` reaches a SQL client and must stay flagged.
"""

import pytest

from tools.approval_detection import detect_dangerous_command

DELETE = "SQL DELETE without WHERE"
DROP = "SQL DROP"
TRUNCATE = "SQL TRUNCATE"


@pytest.mark.parametrize("command", [
    'grep -rn "DELETE FROM" file.py',
    'grep -rn "def .*delete\\|DELETE FROM\\|delete_memory\\|remove_memory" tools/memory_tool.py',
    'egrep -n "DROP TABLE" schema.sql',
    'grep -rn --include="*.py" "TRUNCATE TABLE" .',
    'grep -e "DELETE FROM" -r .',
    "grep -rn 'DELETE FROM' file.py",
    'grep -rn "DELETE FROM" x.py | head -20',
])
def test_grep_pattern_naming_sql_is_not_dangerous(command):
    assert detect_dangerous_command(command)[0] is False


@pytest.mark.parametrize("command,key", [
    ('sqlite3 state.db "DELETE FROM messages"', DELETE),
    ('sqlite3 state.db "DROP TABLE users"', DROP),
    ('sqlite3 state.db "TRUNCATE TABLE users"', TRUNCATE),
    ("python3 -c \"import sqlite3; c.execute('DELETE FROM messages')\"", DELETE),
    # A real statement in the same line as a harmless grep is still caught.
    ('grep -rn "DELETE FROM" x.py && sqlite3 state.db "DELETE FROM messages"', DELETE),
    ('grep -rn "DELETE FROM" x.py; sqlite3 state.db "DROP TABLE t"', DROP),
    # A command substitution inside the grep pattern really runs — never masked.
    ('grep -rn "$(sqlite3 state.db \'DELETE FROM messages\')" x.py', DELETE),
    ('grep -rn `sqlite3 state.db "DROP TABLE t"` x.py', DROP),
])
def test_real_sql_still_flagged(command, key):
    is_dangerous, pattern_key, _ = detect_dangerous_command(command)
    assert is_dangerous is True
    assert pattern_key == key


def test_delete_with_where_stays_allowed():
    assert detect_dangerous_command('sqlite3 state.db "DELETE FROM messages WHERE id=1"')[0] is False
