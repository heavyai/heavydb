# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks for user-supplied paths and names, shared by the runtimes and the report."""

import os
import re


def safe_name(text):
    """Text for use in a file name: anything but letters, digits, '.', '_' and '-' becomes '_'."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def check_mountable(path, what):
    """docker -v and enroot -m take 'host:container', so a ':' in the host path would split it."""
    if ":" in str(path):
        raise SystemExit("%s must not contain ':' (it cannot be bind-mounted): %s" % (what, path))


def container_path(root, host_path, mount):
    """Path under `mount` of a host path that must resolve inside `root` (the mounted directory)."""
    real = os.path.realpath(host_path)
    rel = os.path.relpath(real, root)
    if rel == ".." or rel.startswith(".." + os.sep):
        raise SystemExit("%s resolves to %s, outside the dataset directory %s: symlinks to other "
                         "locations are not visible in the container" % (host_path, real, root))
    return "%s/%s" % (mount, rel)
