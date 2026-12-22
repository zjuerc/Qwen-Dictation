from pathlib import Path
from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout,
)
from glossary import (
    add_corrected_spellings, new_correction_pairs, read_glossary, save_glossary, unique_terms, validate_term,
    validate_new_corrections,
)
from learning import Transcript


class GlossaryDialog(QDialog):
    def __init__(self, parent, path, data):
        super().__init__(parent)
        self.path = path
        self.setWindowTitle("Glossary")
        self.resize(590, 460)
        layout = QVBoxLayout(self)
        self.timer = QTimer(self, singleShot=True, interval=600)
        self.timer.timeout.connect(self.persist)
        self.terms = Transcript(placeholderText="张玮\n西溪湿地\nDeepSeek")
        self.pairs = Transcript(placeholderText="张伟 => 张玮\n张伟 => 张炜")
        for title, editor in (("Vocabulary hints for Qwen3-ASR · one term per line", self.terms),
                              ("Corrections for Qwen3.5 · recognized => correct", self.pairs)):
            layout.addWidget(QLabel(title))
            layout.addWidget(editor)
            editor.textChanged.connect(self.changed)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        for title, action in (("Load JSON…", self.load), ("Save JSON…", self.export), ("Close", self.reject)):
            row.addWidget(QPushButton(title, clicked=action, autoDefault=False))
        layout.addLayout(row)
        self.show_data(*data)

    def show_data(self, terms, pairs):
        self.terms.setPlainText("\n".join(terms))
        self.pairs.setPlainText("\n".join(f"{key} => {value}" for key, values in pairs.items() for value in values))
        self.timer.stop()
        self.status.setText("Saved locally")
        self.dirty = False

    def changed(self):
        self.dirty = True
        self.status.setText("Saving…")
        self.timer.start()

    def persist(self):
        self.timer.stop()
        if not self.dirty:
            return True
        if self.terms.composing or self.pairs.composing:
            self.timer.start()
            return False
        try:
            terms = [validate_term(t) for t in self.terms.toPlainText().splitlines() if t.strip()]
            pairs = {}
            for n, line in enumerate(self.pairs.toPlainText().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    key, value = map(validate_term, line.split("=>"))
                except ValueError:
                    raise ValueError(f"Correction line {n} needs recognized => correct.") from None
                pairs[key] = unique_terms([*pairs.get(key, []), value])
            _, previous = read_glossary(self.path)
            additions = list(new_correction_pairs(pairs, previous))
            validate_new_corrections(additions)
            vocabulary = add_corrected_spellings(terms, additions)
            save_glossary(self.path, vocabulary, pairs)
        except (OSError, ValueError) as error:
            self.status.setText(f"Unsaved changes. {error}")
            return False
        added_terms = [term for term in vocabulary if term not in terms]
        if added_terms:
            with QSignalBlocker(self.terms):
                self.terms.appendPlainText("\n".join(added_terms))
        self.status.setText("Saved locally")
        self.dirty = False
        return True

    def reject(self):
        if self.persist() or QMessageBox.question(
            self, "Discard unsaved edits?", self.status.text() + "\nDiscard unsaved edits and close?",
            defaultButton=QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            self.timer.stop()
            super().reject()

    def load(self):
        if not self.persist():
            return
        name, _ = QFileDialog.getOpenFileName(self, "Load glossary", "", "JSON (*.json)")
        if not name:
            return
        try:
            terms, pairs = read_glossary(Path(name), importing=True)
            existing, previous = read_glossary(self.path)
            additions = list(new_correction_pairs(pairs, previous))
            validate_new_corrections(additions)
            box = QMessageBox(self)
            box.setWindowTitle("Load glossary")
            box.setText("Merge entries or replace both glossary boxes?")
            merge = box.addButton("Merge", QMessageBox.ButtonRole.AcceptRole)
            replace = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() == merge:
                terms = unique_terms(existing + terms)
                current = previous.copy()
                for key, values in pairs.items():
                    current[key] = unique_terms(current.get(key, []) + values)
                pairs = current
            elif box.clickedButton() == replace:
                additions = new_correction_pairs(pairs, {})
            else:
                return
            terms = add_corrected_spellings(terms, additions)
            save_glossary(self.path, terms, pairs)
            self.show_data(terms, pairs)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Load failed", str(error))

    def export(self):
        if not self.persist():
            return
        name, _ = QFileDialog.getSaveFileName(self, "Export glossary", "glossary-export.json", "JSON (*.json)")
        if name:
            try:
                save_glossary(Path(name), *read_glossary(self.path))
                self.status.setText("Exported both boxes to " + name)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Export failed", str(error))
