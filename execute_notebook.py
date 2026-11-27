"""Исполняет ячейки в отдельном IPython-процессе без сервера и сетевых сокетов.

Сохраняет stdout/stderr, Markdown, таблицы и PNG-графики в исходный ipynb.
Каждый вызов начинает с чистого пространства имён.
"""
import contextlib
import io
from pathlib import Path
import sys
import traceback

import nbformat
from IPython.core.interactiveshell import InteractiveShell


class NotebookShell(InteractiveShell):
    def enable_gui(self, gui=None):
        if gui not in (None, 'inline'):
            raise ValueError('Для пакетного запуска используется только inline-графика')


def execute(path):
    path = Path(path).resolve()
    nb = nbformat.read(path, as_version=4)
    nb.nbformat_minor = max(nb.nbformat_minor, 5)  # ids ячеек входят в формат 4.5
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.execution_count, cell.outputs = None, []
    shell = NotebookShell.instance()
    shell.run_line_magic('matplotlib', 'inline')
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats('png')
    shell.user_ns.update(__name__='__main__')
    events = []

    class Stream(io.TextIOBase):
        def __init__(self, name):
            self.name = name
        def write(self, text):
            if text:
                if events and events[-1].output_type == 'stream' and events[-1].name == self.name:
                    events[-1].text += text
                else:
                    events.append(nbformat.v4.new_output('stream', name=self.name, text=text))
            return len(text)
        def flush(self):
            pass

    def publish(data, metadata=None, **kwargs):
        events.append(nbformat.v4.new_output('display_data', data=data, metadata=metadata or {}))

    shell.display_pub.publish = publish
    shell.displayhook.write_output_prompt = lambda: None
    shell.displayhook.write_format_data = lambda data, md_dict=None: events.append(
        nbformat.v4.new_output('execute_result', data=data, metadata=md_dict or {}, execution_count=count))
    count = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != 'code':
            continue
        events = []
        count += 1
        cell.execution_count = count
        cell.outputs = []
        print(f'  [{i+1}/{len(nb.cells)}] {cell.source.splitlines()[0]}', flush=True)
        with contextlib.redirect_stdout(Stream('stdout')), contextlib.redirect_stderr(Stream('stderr')):
            result = shell.run_cell(cell.source, store_history=False)
        cell.outputs = events
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            cell.outputs.append(nbformat.v4.new_output('error', ename=type(error).__name__, evalue=str(error),
                                traceback=traceback.format_exception(type(error), error, error.__traceback__)))
            nbformat.write(nb, path)
            raise RuntimeError(f'{path.name}, ячейка {i+1}: {error}') from error
        nbformat.write(nb, path)  # сохраняем завершённые ячейки при длительном расчёте
    nbformat.validate(nb)
    nbformat.write(nb, path)


if __name__ == '__main__':
    execute(sys.argv[1])
