# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Splitting SQL text into statements, shared by the schema loader and the SQL client."""


def split_statements(sql):
    """Split a SQL script on top-level ';'.

    Comments ('--' to the end of the line, '/* ... */') are dropped, and quoted text ('...' or
    "...") is kept as written, so neither a ';' nor a '--' inside a literal splits or truncates a
    statement. Each statement is returned stripped, with its ';' appended.
    """
    out, cur, quote, i, n = [], [], None, 0, len(sql)
    while i < n:
        c = sql[i]
        if quote:
            cur.append(c)
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j  # drop the comment, keep the newline
            continue
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            cur.append(" ")  # a comment still separates two tokens
            i = n if j < 0 else j + 2  # an unterminated comment runs to the end
            continue
        elif c == ";":
            stmt = "".join(cur).strip()
            if stmt:
                out.append(stmt + ";")
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        out.append(tail + ";")
    return out
