"""Identify short manual substitutions in a transcript."""
from difflib import SequenceMatcher
import re

from PySide6.QtWidgets import QPlainTextEdit


class Transcript(QPlainTextEdit):
    composing = False
    selected_pair = None

    def inputMethodEvent(self, event):
        self.composing = bool(event.preeditString())
        super().inputMethodEvent(event)

    def remember_selection(self):
        cursor = self.textCursor()
        if cursor.hasSelection():
            self.selected_pair = cursor.selectedText(), len(self.toPlainText().encode("utf-16-le")[:cursor.selectionStart()*2].decode("utf-16-le"))


def eligible(old, new):
    def key(value):
        return re.sub(r"[\W_]", "", value)
    return (bool(key(old) and key(new)) and key(old) != key(new)
            and all(len(value) <= 48 and len(value.split()) <= 5
                    and len(re.findall(r"[\u3400-\u9fff]", value)) <= 12
                    and not re.search(r"[。！？!?;\n；]|=>", value) for value in (old, new)))


def trim_pair(old, new):
    punctuation = " \t\n.,，。!?！？"
    return old.strip(punctuation), new.strip(punctuation)


def replacements(before, after, selection=None):
    if before == after:
        return set()
    if selection:
        text, pos = selection
        tail = before[pos + len(text):]
        if (before.startswith(text, pos) and after.startswith(before[:pos])
                and after.endswith(tail) and len(after) >= pos + len(tail)):
            pair = trim_pair(text, after[pos:len(after)-len(tail)])
            return {pair} if eligible(*pair) else set()
    # Compare English words as units and individual Han characters within clauses.
    pattern = r"[a-zA-Z0-9]+|."
    left, right = [re.findall(pattern, value, re.S) for value in (before, after)]
    changes = []
    for tag, i, j, k, l in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if changes and i - changes[-1][1] <= 1 and "".join(left[changes[-1][1]:i]).isspace():
            i, _, k, _ = changes.pop()
        changes.append((i, j, k, l))
    pairs = set()
    for i, j, k, l in changes:
        old, new = trim_pair("".join(left[i:j]), "".join(right[k:l]))
        if not eligible(old, new):
            continue
        if re.fullmatch(r"[\u3400-\u9fff]", old):
            # Recover a short phrase bounded by punctuation or a grammatical marker.
            boundary = r"[^\u3400-\u9fff]|[了的在和与到去从是向把给跟]"
            start = i
            end = j
            while start and not re.fullmatch(boundary, left[start-1]):
                start -= 1
            while end < len(left) and not re.fullmatch(boundary, left[end]):
                end += 1
            prefix, suffix = left[start:i], left[j:end]
            if (2 <= end - start <= 6 and prefix == right[k-len(prefix):k]
                    and suffix == right[l:l+len(suffix)] and not re.search(r"[开说来要会]", "".join(suffix))):
                old, new = "".join(left[start:end]), "".join(prefix) + new + "".join(suffix)
            elif i and k and left[i-1] == right[k-1] and left[i-1] in "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦许何吕张孔曹严华金魏陶姜谢邹苏潘范彭鲁马方唐罗黄林高梁郭刘徐胡宋萧董程叶肖":
                old, new = left[i-1] + old, right[k-1] + new
            else:
                continue
        pairs.add((old, new))
    return pairs
