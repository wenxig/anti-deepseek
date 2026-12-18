"""Shared Bilibili comment cleanup for collection and historical snapshots."""
import re

_REPLY_PREFIX = re.compile(r"^(?:\s*回复[ \t　]*[@＠][^\s:：]+[ \t　]*[:：]\s*)+")


def strip_reply_prefix(text):
    return _REPLY_PREFIX.sub("", text)
